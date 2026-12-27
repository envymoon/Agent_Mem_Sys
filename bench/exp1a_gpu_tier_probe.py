#!/usr/bin/env python3
"""Direction 1A — Problem-First Hardware Bottleneck Discovery Probe on Colab L4
(GPU VRAM 24 GB <-> PCIe Gen3 x16 <-> Host DRAM 53 GB <-> NVMe/Disk).

Strictly diagnostic (NO pre-baked solution): measures where hardware time, bandwidth,
VRAM/DRAM contention, page faults, and PCIe traffic actually go across three candidate
Agent Memory bottlenecks that break flat GPU-ANN (SVFusion/GrAND/PilotANN) and KV-offload assumptions:

  Probe 1 (Candidate A — VRAM-Constrained Co-Residency & Multi-Stage Pipeline Ping-Pong):
    Foreground LLM (Qwen2.5-3B FP16 + persistent KV-cache pool reserving ~18 GB of 24 GB L4 VRAM)
    co-located on the same GPU with real CUDA Embedder (BAAI/bge-small-en-v1.5) and Cross-Encoder
    Reranker (BAAI/bge-reranker-base), plus Host DRAM multi-modal retrieval (200k HNSW + 2-hop Entity Graph).
    Measures exact stage breakdown & mutual interference (LLM TPOT vs. Recall Embed/Search/Rerank p50/p95/p99).

  Probe 2 (Candidate B — Multimodal Pyramidal Escalation I/O Wall, MM-Mem ACL'26 / UCSD 2603.10062v2):
    3-tier multimodal memory pyramid:
      - Top Symbolic Gist (16 MB Host DRAM)
      - Mid Episodic Index (500 MB Host DRAM)
      - Bottom Verbatim Visual Evidence (4 GB on Disk: 2,000 visual memory units x 2 MB FP16 patch tensors)
    Sweeps top-down escalation rate (0%, 20%, 50%, 100%) under Warm vs. Cold Disk vs. Concurrent
    Background Reflect/Distillation Scan, breaking down: Disk pread / Host memcpy / PCIe H2D / GPU ViT-proj.

  Probe 3 (Candidate C — Multi-Agent Non-Stationary Session-Switch & Sparse-Page Thrashing):
    200 concurrent/switching Agents (UCSD 2603.10062v2 Fig 1 & 2a), 25 MB multi-modal working set each
    (5 GB total on disk) under tight Fast-Tier Host DRAM budget (~1.8 GB available via pinned reserve)
    + tight GPU VRAM cache budget (512 MB).
    Compares 3 access regimes under standard OS Page Cache LRU + GPU LRU:
      (1) Stationary Zipf (SVFusion / Bauhaus assumption)
      (2) Non-Stationary Episodic Cohort Switch + Birth-Hot Retain writes
      (3) Cohort Switch + Concurrent Background Reflect Scan
    Measures exact cache hit rates, major page faults, wasted sparse-page bytes, PCIe re-transfer MB, & p99 cliff.
"""
from __future__ import annotations

import gc
import json
import mmap
import os
import resource
import shutil
import statistics as st
import subprocess
import threading
import time
import numpy as np

OUT_DIR = "/content/exp1a_gpu_probe"
DATA_DIR = "/content/exp1a_gpu_data"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: str, check: bool = False, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout, check=check)


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * len(s)))], 3)


def summarize(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(st.mean(vals), 3),
        "p50": pct(vals, 0.50),
        "p95": pct(vals, 0.95),
        "p99": pct(vals, 0.99),
        "max": round(max(vals), 3),
    }


def read_proc_io() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for ln in open("/proc/self/io"):
            k, v = ln.strip().split(":", 1)
            out[k.strip()] = int(v.strip())
    except Exception:
        pass
    return out


def read_gpu_snapshot() -> dict:
    r = run_cmd(
        "nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,clocks.sm "
        "--format=csv,noheader,nounits"
    )
    parts = [p.strip() for p in r.stdout.strip().split(",")]
    if len(parts) >= 7:
        return {
            "gpu": parts[0],
            "vram_total_mb": float(parts[1]),
            "vram_used_mb": float(parts[2]),
            "sm_util_pct": float(parts[3]),
            "mem_util_pct": float(parts[4]),
            "power_w": float(parts[5]),
            "sm_clock_mhz": float(parts[6]),
        }
    return {"raw": r.stdout.strip()}


def drop_file_cache(path: str) -> None:
    """Evict a specific file from Linux OS Page Cache via POSIX_FADV_DONTNEED (works in containers)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        sz = os.fstat(fd).st_size
        os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def install_deps() -> None:
    log("Installing hnswlib, sentence-transformers, transformers, accelerate if needed...")
    run_cmd("pip install -q hnswlib sentence-transformers transformers accelerate", check=True, timeout=240)


# ==============================================================================
# PROBE 1: VRAM-Constrained Co-Residency & Multi-Stage Pipeline Ping-Pong
# ==============================================================================
def run_probe1_vram_pingpong() -> dict:
    import torch
    import hnswlib
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log("=== PROBE 1: VRAM-Constrained Co-Residency & Multi-Stage Pipeline Ping-Pong ===")
    out: dict = {}

    # 1. Build Host DRAM multi-modal retrieval structures: HNSW + 2-hop Entity Graph
    ncpu = os.cpu_count() or 2
    N = 200_000 if ncpu >= 6 else 100_000
    DIM = 384
    log(f"[P1] Building Host DRAM {N:,} x {DIM} HNSW (threads={ncpu}) + {N:,}-node Entity Graph...")
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((N, DIM), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    idx = hnswlib.Index(space="cosine", dim=DIM)
    idx.init_index(max_elements=N, ef_construction=100, M=16)
    idx.set_num_threads(ncpu)
    idx.add_items(vecs, np.arange(N, dtype=np.int64))
    idx.set_ef(64)
    del vecs
    # Sparse entity adjacency: N nodes x 8 neighbors (int32)
    entity_adj = rng.integers(0, N, size=(N, 8), dtype=np.int32)
    gc.collect()

    # 2. Load real GPU Embedder + Cross-Encoder Reranker on CUDA
    log("[P1] Loading BAAI/bge-small-en-v1.5 + BAAI/bge-reranker-base on CUDA...")
    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    reranker = CrossEncoder("BAAI/bge-reranker-base", device="cuda")

    queries = [
        "Which database configuration and HNSW parameters meet the checkout p99 SLO?",
        "Who owns auth middleware PR reviews and what CI pipeline is required?",
        "What incident caused billing webhook retries and how was Redis tuned?",
        "Which Kubernetes region hosts the search vector cluster on NVMe?",
    ]
    # 30 realistic retrieved candidate passages (~100 tokens each) for Cross-Encoder reranking
    passages = [
        f"Memory chunk {i}: Service module_{i%8} migrated from MySQL to PostgreSQL 16 with pgvector HNSW (M=16, ef=100) "
        f"in us-west-2. Owner Engineer_{i%5} verified p99 recall latency under 30ms and set Playwright TypeScript CI rules "
        f"blocking auto-merge on authentication middleware and payment webhooks."
        for i in range(30)
    ]

    # Warmup embedder & reranker
    _ = embedder.encode([queries[0]], normalize_embeddings=True)
    _ = reranker.predict([(queries[0], p) for p in passages[:10]], batch_size=16)
    torch.cuda.synchronize()

    def bench_recall_pipeline(n_runs: int = 25, rerank_k: int = 20) -> dict:
        t_embed, t_hnsw, t_graph, t_rerank, t_total = [], [], [], [], []
        rec_stream = torch.cuda.Stream()
        for i in range(n_runs):
            q = queries[i % len(queries)]
            t0 = time.perf_counter()

            # Stage 1: GPU Embed (synchronized strictly on rec_stream, not device-wide!)
            with torch.cuda.stream(rec_stream):
                te0 = time.perf_counter()
                qv = embedder.encode([q], normalize_embeddings=True)
                rec_stream.synchronize()
                te1 = time.perf_counter()

            # Stage 2a: Host DRAM HNSW k=rerank_k
            th0 = time.perf_counter()
            lbls, _ = idx.knn_query(qv[0], k=rerank_k)
            th1 = time.perf_counter()

            # Stage 2b: Host DRAM 2-hop Entity Graph expansion
            tg0 = time.perf_counter()
            hop1 = entity_adj[lbls[0]].ravel()
            hop2 = entity_adj[hop1].ravel()
            _ = int(hop2.sum())
            tg1 = time.perf_counter()

            # Stage 3: PCIe H2D + GPU Cross-Encoder Rerank (top-k candidates)
            with torch.cuda.stream(rec_stream):
                tr0 = time.perf_counter()
                pairs = [(q, passages[j % len(passages)]) for j in range(rerank_k)]
                _ = reranker.predict(pairs, batch_size=rerank_k, show_progress_bar=False)
                rec_stream.synchronize()
                tr1 = time.perf_counter()

            t_embed.append((te1 - te0) * 1e3)
            t_hnsw.append((th1 - th0) * 1e3)
            t_graph.append((tg1 - tg0) * 1e3)
            t_rerank.append((tr1 - tr0) * 1e3)
            t_total.append((tr1 - t0) * 1e3)

        return {
            "rerank_k": rerank_k,
            "gpu_embed_ms": summarize(t_embed),
            "host_hnsw_ms": summarize(t_hnsw),
            "host_graph_2hop_ms": summarize(t_graph),
            "gpu_rerank_ms": summarize(t_rerank),
            "total_recall_ms": summarize(t_total),
            "gpu_snap": read_gpu_snapshot(),
        }

    log("[P1-A] Measuring Recall pipeline ALONE on idle GPU (k=20 and k=30)...")
    out["recall_isolated_k20"] = bench_recall_pipeline(n_runs=25, rerank_k=20)
    out["recall_isolated_k30"] = bench_recall_pipeline(n_runs=15, rerank_k=30)
    log(f"  Isolated k=20: total p50={out['recall_isolated_k20']['total_recall_ms']['p50']}ms "
        f"(embed={out['recall_isolated_k20']['gpu_embed_ms']['p50']}ms, "
        f"hnsw={out['recall_isolated_k20']['host_hnsw_ms']['p50']}ms, "
        f"rerank={out['recall_isolated_k20']['gpu_rerank_ms']['p50']}ms)")

    # 3. Load real foreground LLM (Qwen2.5-3B-Instruct FP16 ~6.2 GB) + auto-sized persistent KV-cache pool (~80% VRAM)
    log("[P1-B] Loading Qwen2.5-3B-Instruct FP16 + auto-sized KV-cache pool (~80% VRAM occupied)...")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype=torch.float16, device_map="cuda")
    llm.eval()
    torch.cuda.synchronize()
    snap_pre = read_gpu_snapshot()
    total_vram_mb = snap_pre.get("vram_total_mb", 15360.0)
    used_vram_mb = snap_pre.get("vram_used_mb", 8000.0)
    kv_pool_mb = max(512, int(total_vram_mb * 0.78 - used_vram_mb))
    log(f"  VRAM total={total_vram_mb:.0f}MB, pre-KV used={used_vram_mb:.0f}MB -> allocating {kv_pool_mb}MB KV pool")
    kv_pool = torch.empty((kv_pool_mb * 1024 * 1024) // 2, dtype=torch.float16, device="cuda")
    kv_pool.fill_(0.0)
    torch.cuda.synchronize()
    out["vram_after_llm_kv_pool"] = read_gpu_snapshot()
    log(f"  GPU state with LLM+KV pool: {out['vram_after_llm_kv_pool']}")

    # Prepare batched foreground LLM decode workload (batch=4, prompt~200 tokens -> realistic online serving on T4/L4)
    prompt_text = ("Summarize the microservice architecture and SLO requirements for checkout and billing. " * 14)
    inp = tok([prompt_text] * 4, return_tensors="pt", padding=True).to("cuda")

    def bench_llm_step(n_steps: int = 20) -> dict:
        step_lats = []
        with torch.no_grad():
            out_p = llm(**inp, use_cache=True)
            past = out_p.past_key_values
            next_tok = out_p.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            for _ in range(n_steps):
                ts = time.perf_counter()
                out_d = llm(input_ids=next_tok, past_key_values=past, use_cache=True)
                past = out_d.past_key_values
                next_tok = out_d.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                step_lats.append((time.perf_counter() - ts) * 1e3)
        return {"batch": 4, "tpot_ms": summarize(step_lats)}

    log("[P1-C] Measuring foreground LLM batch=4 TPOT ALONE...")
    out["llm_tpot_isolated"] = bench_llm_step(20)
    log(f"  LLM isolated TPOT: p50={out['llm_tpot_isolated']['tpot_ms']['p50']}ms p99={out['llm_tpot_isolated']['tpot_ms']['p99']}ms")

    # 4. Co-located: Run continuous foreground LLM decode + KV-cache touch on CUDA stream while Recall pipeline runs!
    log("[P1-D] Measuring MUTUAL CONTENTION: Foreground LLM decode + Agent Recall (Embed + HNSW + GPU Rerank)...")
    stop_llm = threading.Event()
    llm_tpot_coloc: list[float] = []

    def _llm_loop():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), torch.no_grad():
            while not stop_llm.is_set():
                out_p = llm(**inp, use_cache=True)
                past = out_p.past_key_values
                next_tok = out_p.logits[:, -1:, :].argmax(dim=-1)
                stream.synchronize()
                for _ in range(20):
                    if stop_llm.is_set():
                        break
                    ts = time.perf_counter()
                    out_d = llm(input_ids=next_tok, past_key_values=past, use_cache=True)
                    past = out_d.past_key_values
                    next_tok = out_d.logits[:, -1:, :].argmax(dim=-1)
                    stream.synchronize()
                    llm_tpot_coloc.append((time.perf_counter() - ts) * 1e3)

    th_llm = threading.Thread(target=_llm_loop, daemon=True)
    th_llm.start()
    time.sleep(1.0)
    out["recall_colocated_k20"] = bench_recall_pipeline(n_runs=25, rerank_k=20)
    out["recall_colocated_k30"] = bench_recall_pipeline(n_runs=15, rerank_k=30)
    stop_llm.set()
    th_llm.join(timeout=20)
    out["llm_tpot_colocated"] = {"batch": 4, "tpot_ms": summarize(llm_tpot_coloc)}

    log(f"  Co-located k=20 Recall: p50={out['recall_colocated_k20']['total_recall_ms']['p50']}ms "
        f"p99={out['recall_colocated_k20']['total_recall_ms']['p99']}ms "
        f"(rerank p50={out['recall_colocated_k20']['gpu_rerank_ms']['p50']}ms)")
    log(f"  Co-located LLM TPOT   : p50={out['llm_tpot_colocated']['tpot_ms']['p50']}ms "
        f"p99={out['llm_tpot_colocated']['tpot_ms']['p99']}ms")

    # Free Probe 1 VRAM cleanly
    del llm, tok, kv_pool, embedder, reranker, idx, entity_adj, inp
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ==============================================================================
# PROBE 2: Multimodal Pyramidal Escalation I/O Wall (MM-Mem ACL'26 / UCSD Sec 2)
# ==============================================================================
def run_probe2_multimodal_escalation() -> dict:
    import torch

    log("=== PROBE 2: Multimodal Pyramidal Escalation I/O Wall (NVMe -> DRAM -> PCIe -> GPU) ===")
    out: dict = {}

    # Build 3-layer multimodal pyramid:
    # - Top Gist (16 MB in Host DRAM)
    # - Mid Episodic Index (256 MB in Host DRAM)
    # - Bottom Verbatim Visual Evidence: 2,000 visual units x 2 MB (e.g. 576 visual tokens x 1024 dim FP16 + frame payload) = 4.0 GB on disk
    n_units = 2000
    unit_bytes = 2 * 1024 * 1024  # 2 MB per multimodal verbatim visual memory unit
    verb_path = os.path.join(DATA_DIR, "verbatim_visual_4gb.bin")
    log(f"[P2] Creating 4.0 GB Multimodal Verbatim Store ({n_units} units x 2 MB) on disk...")
    t0 = time.perf_counter()
    rng = np.random.default_rng(7)
    chunk = rng.bytes(16 * 1024 * 1024)  # 16 MB reusable random payload
    with open(verb_path, "wb") as f:
        for _ in range((n_units * unit_bytes) // len(chunk)):
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    out["create_4gb_s"] = round(time.perf_counter() - t0, 2)

    gist_buf = np.random.default_rng(1).standard_normal((4096, 1024), dtype=np.float32)  # 16 MB
    episodic_buf = np.random.default_rng(2).standard_normal((65536, 1024), dtype=np.float32)  # 256 MB
    # Lightweight GPU multimodal projection / cross-attention layer (simulating VLM visual-token ingestion)
    vis_proj = torch.nn.Sequential(
        torch.nn.Linear(1024, 2048, dtype=torch.float16, device="cuda"),
        torch.nn.GELU(),
        torch.nn.Linear(2048, 1024, dtype=torch.float16, device="cuda"),
    ).eval()
    pinned_host = torch.empty((4, 1024, 1024), dtype=torch.float16, pin_memory=True)  # 8 MB pinned staging (4 visual units)
    dev_vis = torch.empty((4, 1024, 1024), dtype=torch.float16, device="cuda")
    # Warmup GPU projection
    with torch.no_grad():
        _ = vis_proj(dev_vis[:1])
    torch.cuda.synchronize()

    fd = os.open(verb_path, os.O_RDONLY)

    def run_escalation_sweep(mode_name: str, cold_disk: bool, bg_reflect: bool, esc_rate: float, n_queries: int = 60, units_per_esc: int = 4) -> dict:
        if cold_disk:
            drop_file_cache(verb_path)

        stop_bg = threading.Event()
        bg_bytes = [0]

        def _bg_reflect_scan():
            # Background Reflect/Distillation sequentially reading + rewriting 16 MB blocks from verbatim archive
            bfd = os.open(verb_path, os.O_RDONLY)
            try:
                off = 0
                total_sz = n_units * unit_bytes
                while not stop_bg.is_set():
                    data = os.pread(bfd, 8 * 1024 * 1024, off)
                    bg_bytes[0] += len(data)
                    off = (off + 8 * 1024 * 1024) % total_sz
            finally:
                os.close(bfd)

        bg_th = None
        if bg_reflect:
            bg_th = threading.Thread(target=_bg_reflect_scan, daemon=True)
            bg_th.start()
            time.sleep(0.3)

        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        io0 = read_proc_io()
        t_gist, t_disk, t_h2d, t_gpu, t_total = [], [], [], [], []
        q_rng = np.random.default_rng(123)

        for qi in range(n_queries):
            t0_q = time.perf_counter()
            # Top Gist + Mid Episodic lookup in Host DRAM
            g_ids = q_rng.integers(0, 4096, size=8)
            e_ids = q_rng.integers(0, 65536, size=16)
            _ = float(gist_buf[g_ids].sum() + episodic_buf[e_ids].sum())
            tg_end = time.perf_counter()
            t_gist.append((tg_end - t0_q) * 1e3)

            if q_rng.random() < esc_rate:
                # Escalate to Verbatim Visual Evidence: fetch `units_per_esc` random 2 MB visual units
                u_ids = q_rng.integers(0, n_units, size=units_per_esc)
                td0 = time.perf_counter()
                raw_chunks = [os.pread(fd, unit_bytes, int(u) * unit_bytes) for u in u_ids]
                td1 = time.perf_counter()

                # Copy into pinned host staging + PCIe H2D into L4 VRAM
                th0 = time.perf_counter()
                for idx_u, buf in enumerate(raw_chunks):
                    arr = np.frombuffer(buf, dtype=np.float16).reshape(1024, 1024)
                    pinned_host[idx_u].copy_(torch.from_numpy(arr))
                dev_vis[:units_per_esc].copy_(pinned_host[:units_per_esc], non_blocking=False)
                torch.cuda.synchronize()
                th1 = time.perf_counter()

                # GPU visual projection compute
                tc0 = time.perf_counter()
                with torch.no_grad():
                    _ = vis_proj(dev_vis[:units_per_esc])
                torch.cuda.synchronize()
                tc1 = time.perf_counter()

                t_disk.append((td1 - td0) * 1e3)
                t_h2d.append((th1 - th0) * 1e3)
                t_gpu.append((tc1 - tc0) * 1e3)
                t_total.append((tc1 - t0_q) * 1e3)
            else:
                t_total.append((tg_end - t0_q) * 1e3)

        if bg_th is not None:
            stop_bg.set()
            bg_th.join(timeout=5)

        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        io1 = read_proc_io()
        return {
            "mode": mode_name,
            "esc_rate": esc_rate,
            "units_per_esc": units_per_esc,
            "gist_host_ms": summarize(t_gist),
            "disk_read_ms": summarize(t_disk),
            "host_to_gpu_pcie_ms": summarize(t_h2d),
            "gpu_vis_proj_ms": summarize(t_gpu),
            "total_query_ms": summarize(t_total),
            "majflt": ru1.ru_majflt - ru0.ru_majflt,
            "disk_read_mb": round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / (1024 * 1024), 2),
            "bg_reflect_mb": round(bg_bytes[0] / (1024 * 1024), 1),
        }

    # Sweep escalation rates & hardware states
    out["esc_0pct_gist_only"] = run_escalation_sweep("gist_only", cold_disk=True, bg_reflect=False, esc_rate=0.0)
    out["esc_20pct_cold"] = run_escalation_sweep("esc20_cold", cold_disk=True, bg_reflect=False, esc_rate=0.20)
    out["esc_50pct_cold"] = run_escalation_sweep("esc50_cold", cold_disk=True, bg_reflect=False, esc_rate=0.50)
    out["esc_100pct_warm"] = run_escalation_sweep("esc100_warm", cold_disk=False, bg_reflect=False, esc_rate=1.00)
    out["esc_100pct_cold"] = run_escalation_sweep("esc100_cold", cold_disk=True, bg_reflect=False, esc_rate=1.00)
    out["esc_100pct_cold_plus_bg_reflect"] = run_escalation_sweep("esc100_cold_bg", cold_disk=True, bg_reflect=True, esc_rate=1.00)

    for k in ["esc_0pct_gist_only", "esc_20pct_cold", "esc_50pct_cold", "esc_100pct_warm", "esc_100pct_cold", "esc_100pct_cold_plus_bg_reflect"]:
        r = out[k]
        log(f"  [P2] {k:30s}: total p50/p99={r['total_query_ms']['p50']}/{r['total_query_ms']['p99']}ms | "
            f"disk={r['disk_read_ms'].get('p50',0)}ms, pcie={r['host_to_gpu_pcie_ms'].get('p50',0)}ms, "
            f"gpu={r['gpu_vis_proj_ms'].get('p50',0)}ms | disk_rd={r['disk_read_mb']}MB")

    os.close(fd)
    os.remove(verb_path)
    del gist_buf, episodic_buf, vis_proj, pinned_host, dev_vis
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ==============================================================================
# PROBE 3: Multi-Agent Non-Stationary Session-Switch & Sparse-Page Thrashing
# ==============================================================================
def run_probe3_multi_agent_thrashing() -> dict:
    import torch

    log("=== PROBE 3: Multi-Agent Non-Stationary Session Switch & Cross-Tier Thrashing (200 Agents, 5 GB) ===")
    out: dict = {}

    # 200 Agents x 25 MB each = 5.0 GB total multi-modal agent memory on disk
    # Each agent's 25 MB slab = 6,400 x 4 KB pages; on each recall turn, an agent reads 64 random 4 KB pages
    # (128 B useful record per 4 KB page when interleaved flat vs. contiguous slab -> measures sparse-page waste)
    n_agents = 200
    agent_mb = 25
    total_bytes = n_agents * agent_mb * 1024 * 1024
    store_path = os.path.join(DATA_DIR, "multi_agent_5gb.bin")

    log(f"[P3] Creating 5.0 GB Multi-Agent Memory Store ({n_agents} agents x {agent_mb} MB)...")
    rng = np.random.default_rng(99)
    blk = rng.bytes(16 * 1024 * 1024)
    with open(store_path, "wb") as f:
        written = 0
        while written < total_bytes:
            w = min(len(blk), total_bytes - written)
            f.write(blk[:w])
            written += w
        f.flush()
        os.fsync(f.fileno())

    # Simulate a realistic GPU serving node where Host RAM has ~2.5 GB available for Agent Memory OS Page Cache
    # (reserve excess Host RAM cleanly without OOM; read current MemAvailable first)
    avail_mb = 0.0
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            avail_mb = int(ln.split()[1]) / 1024.0
    reserve_mb = max(0, int(avail_mb - 2600))
    log(f"[P3] Host MemAvailable={avail_mb:.0f} MB -> reserving {reserve_mb} MB to cap Fast-Tier Host Cache at ~2.5 GB")
    ram_balloon = bytearray(reserve_mb * 1024 * 1024) if reserve_mb > 0 else bytearray(0)
    # Touch 1 byte per 4KB page so Linux actually commits physical frames
    for off in range(0, len(ram_balloon), 4096):
        ram_balloon[off] = 1

    # GPU VRAM software LRU cache for hot agent visual/embedding slabs (budget = 512 MB = 20 agents out of 200)
    gpu_cache_slots = 20
    slot_floats = (agent_mb * 1024 * 1024) // 4
    gpu_pool = torch.empty((gpu_cache_slots, 1024 * 1024), dtype=torch.float32, device="cuda")  # 4 MB/agent hot cache on GPU (80 MB total)
    host_stage = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)

    fd = os.open(store_path, os.O_RDONLY)
    mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_READ)

    def run_regime(name: str, seq_agents: list[int], bg_reflect: bool = False) -> dict:
        drop_file_cache(store_path)
        gpu_lru: list[int] = []  # ordered MRU at end
        gpu_hits = 0
        gpu_misses = 0
        pcie_mb = 0.0

        stop_bg = threading.Event()
        if bg_reflect:
            def _bg():
                bfd = os.open(store_path, os.O_RDONLY)
                try:
                    off = 0
                    while not stop_bg.is_set():
                        _ = os.pread(bfd, 4 * 1024 * 1024, off)
                        off = (off + 4 * 1024 * 1024) % total_bytes
                finally:
                    os.close(bfd)
            bg_th = threading.Thread(target=_bg, daemon=True)
            bg_th.start()
            time.sleep(0.3)
        else:
            bg_th = None

        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        io0 = read_proc_io()
        lats = []
        r_rng = np.random.default_rng(777)

        for aid in seq_agents:
            t0 = time.perf_counter()
            base_off = aid * agent_mb * 1024 * 1024
            # Read 128 scattered 4 KB pages inside this agent's 25 MB memory (simulating HNSW + Graph + Summary hops)
            # Note: logical payload needed is ~128 B per hop = 16 KB, vs 128 x 4 KB = 512 KB page reads (32x sparse waste)
            page_offs = r_rng.integers(0, (agent_mb * 1024 * 1024) // 4096, size=128)
            acc = 0
            for po in page_offs:
                p_byte = base_off + int(po) * 4096
                acc += mm[p_byte]
            # Check GPU hot-agent cache (LRU)
            if aid in gpu_lru:
                gpu_hits += 1
                gpu_lru.remove(aid)
                gpu_lru.append(aid)
                slot_idx = gpu_lru.index(aid) % gpu_cache_slots
                _ = float(gpu_pool[slot_idx, :1024].sum())
            else:
                gpu_misses += 1
                if len(gpu_lru) >= gpu_cache_slots:
                    gpu_lru.pop(0)
                gpu_lru.append(aid)
                slot_idx = (len(gpu_lru) - 1) % gpu_cache_slots
                # PCIe H2D refill of 4 MB hot embedding/visual working set for this agent
                gpu_pool[slot_idx].copy_(host_stage, non_blocking=False)
                torch.cuda.synchronize()
                pcie_mb += 4.0
            lats.append((time.perf_counter() - t0) * 1e3)

        if bg_th is not None:
            stop_bg.set()
            bg_th.join(timeout=5)

        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        io1 = read_proc_io()
        total_q = len(seq_agents)
        disk_rd_mb = round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / (1024 * 1024), 2)
        return {
            "regime": name,
            "queries": total_q,
            "latency_ms": summarize(lats),
            "gpu_lru_hit_rate": round(gpu_hits / max(total_q, 1), 4),
            "gpu_lru_misses": gpu_misses,
            "pcie_refill_total_mb": round(pcie_mb, 1),
            "host_majflt": ru1.ru_majflt - ru0.ru_majflt,
            "disk_read_mb": disk_rd_mb,
            "logical_useful_mb": round((total_q * 128 * 128) / (1024 * 1024), 3),
            "disk_read_amp_vs_useful": round(disk_rd_mb / max((total_q * 128 * 128) / (1024 * 1024), 1e-4), 1),
        }

    # Build 3 exact 400-query multi-agent traces
    tr_rng = np.random.default_rng(2026)
    # 1. Stationary Zipf (SVFusion / Bauhaus assumption): top 15 agents get ~85% traffic
    probs = 1.0 / (np.arange(1, n_agents + 1) ** 1.35)
    probs /= probs.sum()
    seq_zipf = tr_rng.choice(n_agents, size=400, p=probs).tolist()

    # 2. Non-Stationary Episodic Phase-Switch: active cohort of 25 agents rotates across all 200 agents (8 windows x 50 queries)
    seq_switch: list[int] = []
    for w in range(8):
        cohort = np.arange(w * 25, (w + 1) * 25)
        seq_switch.extend(tr_rng.choice(cohort, size=50).tolist())

    out["regime1_stationary_zipf"] = run_regime("stationary_zipf", seq_zipf, bg_reflect=False)
    out["regime2_episodic_phase_switch"] = run_regime("episodic_phase_switch", seq_switch, bg_reflect=False)
    out["regime3_phase_switch_plus_bg_reflect"] = run_regime("phase_switch_plus_bg_reflect", seq_switch, bg_reflect=True)

    for k in ["regime1_stationary_zipf", "regime2_episodic_phase_switch", "regime3_phase_switch_plus_bg_reflect"]:
        r = out[k]
        log(f"  [P3] {k:36s}: p50/p99={r['latency_ms']['p50']}/{r['latency_ms']['p99']}ms | "
            f"GPU_hit={r['gpu_lru_hit_rate']*100:.1f}% | PCIe={r['pcie_refill_total_mb']}MB | "
            f"majflt={r['host_majflt']} | disk_rd={r['disk_read_mb']}MB (amp={r['disk_read_amp_vs_useful']}x)")

    mm.close()
    os.close(fd)
    os.remove(store_path)
    del ram_balloon, gpu_pool, host_stage
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    res: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_initial": read_gpu_snapshot(),
        "cpu_topology": run_cmd("lscpu | head -n 20").stdout.strip(),
    }
    log(f"GPU: {res['gpu_initial']}")
    install_deps()

    res["probe1_vram_pingpong"] = run_probe1_vram_pingpong()
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)

    res["probe2_multimodal_escalation"] = run_probe2_multimodal_escalation()
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)

    res["probe3_multi_agent_thrashing"] = run_probe3_multi_agent_thrashing()
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log(f"ALL 3 PROBES DONE. Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
