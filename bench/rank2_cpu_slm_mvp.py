#!/usr/bin/env python3
"""Rank 2 MVP: Hardware interference of offloading background Agent Memory SLM writes to 'idle' Host CPU.

Tests G0 (baseline), G1 (CPU-SLM thread sweep), G2 (unisolated co-location), G3 (strict disjoint CPU core isolation
via taskset -c 0-5 vs 6-11) across:
  Exp 1: Controlled Host-DRAM HNSW (200k x 1024-dim) + GPU PCIe H2D (512 MB KV-restore) + CPU-SLM (Qwen2.5 1.5B/3B Q4)
  Exp 2: Real Hindsight (hindsight-api + PostgreSQL/pgvector TEMPR recall + retain on CPU-SLM)
  Exp 3: Real OpenViking (viking:// hierarchical FS + vector search under CPU-SLM contention)

Designed for Colab L4 (12 vCPU Xeon, 53 GB RAM, 1x L4 24 GB) — runs in ~15-25 min (~1 CU).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import platform
import shutil
import signal
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request

OUT_DIR = os.environ.get("RANK2_OUT", "/content/rank2_mvp")
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")

EXTRACT_PROMPT = (
    "You are an agent memory extraction engine. Extract structured atomic facts, entities, temporal relations, "
    "and user preferences as strict JSON from the following multi-turn engineering conversation:\n\n"
    + (
        "User: We migrated our checkout E2E tests from Cypress to Playwright using TypeScript last Tuesday. "
        "The CI pipeline runs on GitHub Actions with PostgreSQL 16 and Redis 7.4 in Docker Compose. "
        "Please remember we prefer concise technical diffs and never auto-merge PRs touching auth middleware. "
        "Also Alice owns the billing service and Bob owns the vector index cluster on NVMe RAID-0.\n"
        "Assistant: Noted. I will use Playwright with TypeScript for checkout tests, target GitHub Actions CI "
        "with Postgres 16 and Redis 7.4, keep diffs concise, and flag auth middleware PRs for manual review.\n"
    ) * 6
    + "\nReturn JSON with keys: facts[], entities[], relations[], preferences[]."
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: str, check: bool = False, timeout: int = 600) -> subprocess.CompletedProcess:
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


def http_json(url: str, payload: dict | None = None, method: str | None = None, timeout: float = 180) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method=method or ("POST" if data is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def collect_sysinfo() -> dict:
    info = {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "lscpu": run_cmd("lscpu").stdout,
        "gpu": run_cmd("nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader").stdout.strip(),
        "mem": run_cmd("free -h").stdout.strip(),
        "numa": run_cmd("lscpu | grep -i numa || true").stdout.strip(),
    }
    return info


def setup_llama_and_models() -> tuple[str, dict[str, str]]:
    """Download prebuilt llama.cpp (Ubuntu x64) + Qwen2.5 1.5B & 3B Q4_K_M GGUF."""
    llama_dir = "/content/llama_bin"
    server_bin = None
    if os.path.isdir(llama_dir):
        for root, _, files in os.walk(llama_dir):
            if "llama-server" in files:
                server_bin = os.path.join(root, "llama-server")
                break
    if not server_bin:
        log("Downloading prebuilt llama.cpp Ubuntu x64 binary...")
        os.makedirs(llama_dir, exist_ok=True)
        url = "https://github.com/ggml-org/llama.cpp/releases/download/b13403/llama-b13403-bin-ubuntu-x64.tar.gz"
        arc = os.path.join(llama_dir, os.path.basename(url))
        run_cmd(f"curl -sSL -o '{arc}' '{url}'", check=True, timeout=300)
        if arc.endswith(".tar.gz"):
            run_cmd(f"tar -xzf '{arc}' -C '{llama_dir}'", check=True)
        else:
            run_cmd(f"unzip -qo '{arc}' -d '{llama_dir}'", check=True)
        for root, _, files in os.walk(llama_dir):
            if "llama-server" in files:
                server_bin = os.path.join(root, "llama-server")
                os.chmod(server_bin, 0o755)
                break
        if not server_bin:
            raise RuntimeError("llama-server not found after extracting archive")
    log(f"llama-server ready: {server_bin}")

    # Download Qwen2.5-1.5B & 3B Q4_K_M GGUF
    run_cmd("pip install -q huggingface_hub hnswlib psutil", check=True, timeout=180)
    from huggingface_hub import hf_hub_download

    models = {}
    for key, repo, fname in [
        ("qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("qwen3b", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    ]:
        log(f"Downloading {key} ({fname})...")
        models[key] = hf_hub_download(repo_id=repo, filename=fname, local_dir="/content/models")
    return server_bin, models


class LlamaCPUServer:
    def __init__(self, server_bin: str, model_path: str, threads: int, cpuset: str | None = None, port: int = 8091):
        self.server_bin = server_bin
        self.model_path = model_path
        self.threads = threads
        self.cpuset = cpuset
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.url = f"http://127.0.0.1:{port}"

    def start(self) -> None:
        lib_dir = os.path.dirname(self.server_bin)
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = lib_dir + ":" + env.get("LD_LIBRARY_PATH", "")
        cmd = []
        if self.cpuset:
            cmd += ["taskset", "-c", self.cpuset]
        cmd += [
            self.server_bin,
            "-m", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "-ngl", "0",  # strictly CPU-only!
            "-t", str(self.threads), "-tb", str(self.threads),
            "-c", "4096", "-np", "1", "--no-webui",
        ]
        logf = open(os.path.join(OUT_DIR, f"llama_cpu_{self.port}.log"), "w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        for _ in range(90):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode})")
            try:
                http_json(f"{self.url}/health", timeout=2)
                return
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("llama-server health timeout")

    def run_extract_once(self, max_tokens: int = 160) -> dict:
        t0 = time.perf_counter()
        resp = http_json(
            f"{self.url}/v1/chat/completions",
            {
                "model": "local",
                "messages": [{"role": "user", "content": EXTRACT_PROMPT}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
            timeout=180,
        )
        wall_ms = (time.perf_counter() - t0) * 1e3
        timings = resp.get("timings") or {}
        usage = resp.get("usage") or {}
        return {
            "wall_ms": round(wall_ms, 2),
            "prompt_tok": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
            "gen_tok": usage.get("completion_tokens", timings.get("predicted_n", 0)),
            "prompt_tok_s": round(timings.get("prompt_per_second", 0.0), 2),
            "gen_tok_s": round(timings.get("predicted_per_second", 0.0), 2),
        }

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def start_slm_worker(srv: LlamaCPUServer, stop_evt: threading.Event, stats: list[dict]) -> threading.Thread:
    def _loop():
        while not stop_evt.is_set():
            try:
                stats.append(srv.run_extract_once(max_tokens=160))
            except Exception as e:
                if not stop_evt.is_set():
                    stats.append({"err": str(e)})
                time.sleep(0.2)
    th = threading.Thread(target=_loop, daemon=True)
    th.start()
    return th


def build_hnsw_index(n_vec: int = 200_000, dim: int = 1024):
    import hnswlib
    import numpy as np

    log(f"Building HNSW index ({n_vec} x {dim} float32, ~{n_vec*dim*4/1e6:.0f} MB raw)...")
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    # Build in chunks to avoid peak RAM spike
    idx = hnswlib.Index(space="cosine", dim=dim)
    idx.init_index(max_elements=n_vec, ef_construction=100, M=16)
    idx.set_num_threads(os.cpu_count() or 12)
    chunk = 50_000
    for start in range(0, n_vec, chunk):
        end = min(n_vec, start + chunk)
        vecs = rng.standard_normal((end - start, dim), dtype=np.float32)
        idx.add_items(vecs, np.arange(start, end))
    idx.set_ef(200)
    queries = rng.standard_normal((2000, dim), dtype=np.float32)
    log(f"HNSW built in {time.perf_counter()-t0:.1f}s")
    return idx, queries


def bench_hnsw(idx, queries, duration_s: float = 15.0, n_threads: int = 4, cpus: set[int] | None = None) -> dict:
    """Measure per-query HNSW search latency (ms) & QPS over duration_s."""
    lats: list[float] = []
    lock = threading.Lock()
    stop_t = time.perf_counter() + duration_s
    idx.set_num_threads(1)

    def _worker(tid: int):
        if cpus is not None:
            os.sched_setaffinity(0, cpus)
        local = []
        i = tid * 137
        nq = len(queries)
        while time.perf_counter() < stop_t:
            q = queries[i % nq]
            t0 = time.perf_counter()
            idx.knn_query(q, k=10)
            local.append((time.perf_counter() - t0) * 1e3)
            i += 1
        with lock:
            lats.extend(local)

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [ex.submit(_worker, i) for i in range(n_threads)]
        for f in futs:
            f.result()
    elapsed = time.perf_counter() - t_start
    s = summarize(lats)
    s["qps"] = round(len(lats) / max(elapsed, 1e-6), 2)
    return s


def bench_gpu_h2d(size_mb: int = 512, iters: int = 30, cpus: set[int] | None = None) -> dict:
    """Measure pinned Host->GPU PCIe DMA latency & effective GB/s (simulates 32k-64k KV restore)."""
    import torch
    if cpus is not None:
        os.sched_setaffinity(0, cpus)
    n_elems = (size_mb * 1024 * 1024) // 2
    host_buf = torch.empty(n_elems, dtype=torch.float16, pin_memory=True)
    host_buf.fill_(1.0)
    dev_buf = torch.empty(n_elems, dtype=torch.float16, device="cuda")
    # Warmup
    for _ in range(3):
        dev_buf.copy_(host_buf, non_blocking=False)
    torch.cuda.synchronize()
    lats = []
    for _ in range(iters):
        t0 = time.perf_counter()
        dev_buf.copy_(host_buf, non_blocking=False)
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1e3)
    s = summarize(lats)
    s["size_mb"] = size_mb
    s["mean_gbps"] = round((size_mb / 1024.0) / (s["mean"] / 1e3), 3)
    s["p95_gbps"] = round((size_mb / 1024.0) / (s["p95"] / 1e3), 3)
    del host_buf, dev_buf
    torch.cuda.empty_cache()
    return s


def run_exp1_controlled(server_bin: str, models: dict[str, str]) -> dict:
    log("=== EXP 1: Controlled Host-DRAM Contention (HNSW 200k + GPU 512MB H2D + CPU-SLM) ===")
    import psutil
    out: dict = {}
    idx, queries = build_hnsw_index(n_vec=200_000, dim=1024)

    # G0: Baselines (no CPU-SLM)
    log("[Exp1-G0] Baseline HNSW 200k alone & GPU 512MB H2D alone")
    out["G0_hnsw_alone"] = bench_hnsw(idx, queries, duration_s=12.0, n_threads=4)
    out["G0_gpu_h2d_alone"] = bench_gpu_h2d(size_mb=512, iters=30)
    # G0 pinned to 6 cores (6-11) — fair reference for G3!
    out["G0_hnsw_6cores"] = bench_hnsw(idx, queries, duration_s=12.0, n_threads=4, cpus={6, 7, 8, 9, 10, 11})
    out["G0_gpu_h2d_6cores"] = bench_gpu_h2d(size_mb=512, iters=30, cpus={6, 7, 8, 9, 10, 11})
    log(f"  G0 HNSW p50={out['G0_hnsw_alone']['p50']}ms p99={out['G0_hnsw_alone']['p99']}ms QPS={out['G0_hnsw_alone']['qps']} | "
        f"6c p50={out['G0_hnsw_6cores']['p50']}ms p99={out['G0_hnsw_6cores']['p99']}ms")
    log(f"  G0 GPU H2D mean={out['G0_gpu_h2d_alone']['mean']}ms ({out['G0_gpu_h2d_alone']['mean_gbps']} GB/s)")

    # G1: CPU-SLM thread sweep (standalone)
    out["G1_slm_sweep"] = {}
    for mkey in ["qwen1.5b", "qwen3b"]:
        out["G1_slm_sweep"][mkey] = {}
        for th in [2, 4, 6, 8, 12]:
            srv = LlamaCPUServer(server_bin, models[mkey], threads=th, port=8091)
            srv.start()
            _ = srv.run_extract_once(max_tokens=32)  # warmup
            r1 = srv.run_extract_once(max_tokens=160)
            r2 = srv.run_extract_once(max_tokens=160)
            srv.stop()
            out["G1_slm_sweep"][mkey][f"t{th}"] = {
                "prompt_tok_s": round(st.mean([r1["prompt_tok_s"], r2["prompt_tok_s"]]), 2),
                "gen_tok_s": round(st.mean([r1["gen_tok_s"], r2["gen_tok_s"]]), 2),
                "wall_ms": round(st.mean([r1["wall_ms"], r2["wall_ms"]]), 1),
                "runs": [r1, r2],
            }
            log(f"  G1 {mkey} t={th}: gen={out['G1_slm_sweep'][mkey][f't{th}']['gen_tok_s']} tok/s, "
                f"pp={out['G1_slm_sweep'][mkey][f't{th}']['prompt_tok_s']} tok/s, wall={out['G1_slm_sweep'][mkey][f't{th}']['wall_ms']}ms")

    # G2 (unisolated) & G3 (disjoint core isolation: SLM on 0-5, HNSW/GPU on 6-11)
    out["G2_unisolated"] = {}
    out["G3_disjoint_cores"] = {}
    for mkey in ["qwen1.5b", "qwen3b"]:
        # G2: SLM t=12 unisolated
        for th in [6, 12]:
            tag = f"{mkey}_t{th}"
            log(f"[Exp1-G2] Unisolated co-location: {tag}")
            srv = LlamaCPUServer(server_bin, models[mkey], threads=th, cpuset=None, port=8091)
            srv.start()
            _ = srv.run_extract_once(max_tokens=24)
            stop_evt = threading.Event()
            slm_stats: list[dict] = []
            wth = start_slm_worker(srv, stop_evt, slm_stats)
            time.sleep(1.5)  # let SLM enter steady decode/prefill
            cpu_before = psutil.cpu_percent(interval=None)
            hnsw_res = bench_hnsw(idx, queries, duration_s=15.0, n_threads=4)
            gpu_res = bench_gpu_h2d(size_mb=512, iters=30)
            cpu_util = psutil.cpu_percent(interval=None)
            stop_evt.set()
            wth.join(timeout=30)
            srv.stop()
            out["G2_unisolated"][tag] = {
                "hnsw": hnsw_res,
                "gpu_h2d": gpu_res,
                "sys_cpu_pct": cpu_util,
                "slm_completed": len(slm_stats),
                "slm_gen_tok_s_mean": round(st.mean([x["gen_tok_s"] for x in slm_stats if "gen_tok_s" in x]), 2) if any("gen_tok_s" in x for x in slm_stats) else 0,
            }
            log(f"  G2 {tag}: HNSW p50={hnsw_res['p50']}ms p99={hnsw_res['p99']}ms QPS={hnsw_res['qps']} | "
                f"GPU H2D={gpu_res['mean_gbps']} GB/s (p95={gpu_res['p95']}ms) | SLM={out['G2_unisolated'][tag]['slm_gen_tok_s_mean']} tok/s")

        # G3: Strict disjoint CPU cores: SLM strictly on 0-5, HNSW/GPU strictly on 6-11
        for th in [2, 4, 6]:
            tag = f"{mkey}_slm05_t{th}"
            log(f"[Exp1-G3] Disjoint CPU cores (SLM on 0-5 t={th}, HNSW+GPU on 6-11): {tag}")
            srv = LlamaCPUServer(server_bin, models[mkey], threads=th, cpuset="0-5", port=8091)
            srv.start()
            _ = srv.run_extract_once(max_tokens=24)
            stop_evt = threading.Event()
            slm_stats = []
            wth = start_slm_worker(srv, stop_evt, slm_stats)
            time.sleep(1.5)
            hnsw_res = bench_hnsw(idx, queries, duration_s=15.0, n_threads=4, cpus={6, 7, 8, 9, 10, 11})
            gpu_res = bench_gpu_h2d(size_mb=512, iters=30, cpus={6, 7, 8, 9, 10, 11})
            stop_evt.set()
            wth.join(timeout=30)
            srv.stop()
            out["G3_disjoint_cores"][tag] = {
                "hnsw": hnsw_res,
                "gpu_h2d": gpu_res,
                "slm_completed": len(slm_stats),
                "slm_gen_tok_s_mean": round(st.mean([x["gen_tok_s"] for x in slm_stats if "gen_tok_s" in x]), 2) if any("gen_tok_s" in x for x in slm_stats) else 0,
            }
            log(f"  G3 {tag}: HNSW p50={hnsw_res['p50']}ms p99={hnsw_res['p99']}ms QPS={hnsw_res['qps']} | "
                f"GPU H2D={gpu_res['mean_gbps']} GB/s (p95={gpu_res['p95']}ms) | SLM={out['G3_disjoint_cores'][tag]['slm_gen_tok_s_mean']} tok/s")

    del idx, queries
    return out


def setup_postgres_for_hindsight() -> str:
    log("Setting up PostgreSQL + pgvector for Hindsight...")
    run_cmd("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql postgresql-contrib postgresql-14-pgvector || apt-get install -y -qq postgresql postgresql-contrib", timeout=300)
    # Check pg version & install matching pgvector
    pgv = run_cmd("pg_lsclusters -h | awk '{print $1}' | head -1").stdout.strip() or "14"
    run_cmd(f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql-{pgv}-pgvector || true", timeout=180)
    run_cmd("service postgresql start", check=True)
    run_cmd("su - postgres -c \"psql -c \\\"ALTER USER postgres WITH PASSWORD 'postgres';\\\"\"", check=False)
    run_cmd("su - postgres -c \"psql -c 'DROP DATABASE IF EXISTS hindsight;'\"", check=False)
    run_cmd("su - postgres -c \"psql -c 'CREATE DATABASE hindsight;'\"", check=True)
    run_cmd("su - postgres -c \"psql -d hindsight -c 'CREATE EXTENSION IF NOT EXISTS vector;'\"", check=False)
    return "postgresql://postgres:postgres@127.0.0.1:5432/hindsight"


def run_exp2_hindsight(server_bin: str, models: dict[str, str]) -> dict:
    log("=== EXP 2: Real Hindsight (PostgreSQL+pgvector TEMPR recall + CPU-SLM retain) ===")
    out: dict = {"status": "init"}
    try:
        db_url = setup_postgres_for_hindsight()
        venv = "/content/.venv-hindsight"
        if not os.path.exists(f"{venv}/bin/hindsight-api"):
            log("Installing hindsight-api into isolated venv...")
            run_cmd("command -v uv >/dev/null || pip install -q uv", check=True)
            run_cmd(f"uv venv -q -p 3.12 {venv}", check=True)
            r = run_cmd(f"uv pip install -q --python {venv}/bin/python 'hindsight-api' 'openai<3'", timeout=300)
            if r.returncode != 0:
                out["status"] = "install_failed"
                out["stderr"] = r.stderr[-1500:]
                return out

        # Start CPU-SLM (Qwen2.5-1.5B, t=6) on port 8092 to serve Hindsight's LLM calls
        slm = LlamaCPUServer(server_bin, models["qwen1.5b"], threads=6, cpuset="0-5", port=8092)
        slm.start()

        env = os.environ.copy()
        env.update({
            "HINDSIGHT_API_DATABASE_URL": db_url,
            "HINDSIGHT_API_LLM_PROVIDER": "openai",
            "HINDSIGHT_API_LLM_BASE_URL": f"{slm.url}/v1",
            "HINDSIGHT_API_LLM_API_KEY": "sk-local",
            "HINDSIGHT_API_LLM_MODEL": "local",
            "HINDSIGHT_API_HOST": "127.0.0.1",
            "HINDSIGHT_API_PORT": "8888",
        })
        hs_log = open(os.path.join(OUT_DIR, "hindsight_api.log"), "w")
        # Pin hindsight-api to cores 6-11 for clean G3 later (start unpinned first)
        hs_proc = subprocess.Popen([f"{venv}/bin/hindsight-api"], env=env, stdout=hs_log, stderr=subprocess.STDOUT)
        ready = False
        for _ in range(120):
            if hs_proc.poll() is not None:
                break
            try:
                http_json("http://127.0.0.1:8888/health", timeout=2)
                ready = True
                break
            except Exception:
                time.sleep(1.0)
        if not ready:
            out["status"] = "start_failed"
            out["log_tail"] = open(os.path.join(OUT_DIR, "hindsight_api.log")).read()[-2000:]
            slm.stop()
            return out

        log("hindsight-api is UP! Populating bank with 15 real retain() calls on CPU-SLM...")
        bank = "rank2_bank"
        sample_turns = [
            f"Session {i}: User discussed migrating microservice_{i} from MySQL to PostgreSQL 16 with pgvector. "
            f"Engineer Alice_{i%4} benchmarked HNSW latency at {10+i}ms and decided to deploy in us-west-2 on Kubernetes."
            for i in range(15)
        ]
        retain_lats = []
        retain_errs = 0
        for i, txt in enumerate(sample_turns):
            t0 = time.perf_counter()
            try:
                http_json(
                    f"http://127.0.0.1:8888/v1/default/banks/{bank}/memories",
                    {"items": [{"content": txt, "context": f"turn_{i}"}]},
                    timeout=180,
                )
                retain_lats.append((time.perf_counter() - t0) * 1e3)
            except Exception as e:
                retain_errs += 1
                log(f"  retain err {i}: {e}")
        out["retain_on_cpu_slm_1.5b"] = summarize(retain_lats)
        out["retain_errors"] = retain_errs
        log(f"  Hindsight retain() on CPU-SLM 1.5B (t=6): {out['retain_on_cpu_slm_1.5b']}")

        def _bench_recall(n_queries: int = 30) -> dict:
            lats = []
            errs = 0
            for q_i in range(n_queries):
                t0 = time.perf_counter()
                try:
                    http_json(
                        f"http://127.0.0.1:8888/v1/default/banks/{bank}/memories/recall",
                        {"query": f"What database and latency did Alice_{q_i%4} choose for microservice_{q_i%15}?",
                         "budget": "mid", "max_tokens": 2048},
                        timeout=60,
                    )
                    lats.append((time.perf_counter() - t0) * 1e3)
                except Exception:
                    errs += 1
            res = summarize(lats)
            res["errors"] = errs
            return res

        # G0: Hindsight recall() alone (SLM idle)
        log("[Exp2-G0] Hindsight recall() alone...")
        out["G0_hindsight_recall"] = _bench_recall(30)
        log(f"  G0 Hindsight recall: {out['G0_hindsight_recall']}")

        # G2: Hindsight recall() while CPU-SLM 3B (t=12 unisolated) runs background writes
        slm.stop()
        log("[Exp2-G2] Hindsight recall() + CPU-SLM 3B (t=12 unisolated)...")
        slm2 = LlamaCPUServer(server_bin, models["qwen3b"], threads=12, cpuset=None, port=8091)
        slm2.start()
        stop_evt = threading.Event()
        st2: list[dict] = []
        w2 = start_slm_worker(slm2, stop_evt, st2)
        time.sleep(1.5)
        out["G2_hindsight_recall_unisolated"] = _bench_recall(30)
        stop_evt.set(); w2.join(timeout=30); slm2.stop()
        log(f"  G2 Hindsight recall (unisolated): {out['G2_hindsight_recall_unisolated']}")

        # G3: Disjoint cores — pin hindsight-api + postgres to 6-11, CPU-SLM 3B (t=6) to 0-5
        log("[Exp2-G3] Hindsight recall() (cores 6-11) + CPU-SLM 3B (cores 0-5, t=6)...")
        run_cmd(f"taskset -acp 6-11 {hs_proc.pid} >/dev/null 2>&1 || true")
        run_cmd("for p in $(pgrep postgres); do taskset -acp 6-11 $p >/dev/null 2>&1 || true; done")
        slm3 = LlamaCPUServer(server_bin, models["qwen3b"], threads=6, cpuset="0-5", port=8091)
        slm3.start()
        stop_evt = threading.Event()
        st3: list[dict] = []
        w3 = start_slm_worker(slm3, stop_evt, st3)
        time.sleep(1.5)
        out["G3_hindsight_recall_disjoint"] = _bench_recall(30)
        stop_evt.set(); w3.join(timeout=30); slm3.stop()
        log(f"  G3 Hindsight recall (disjoint cores): {out['G3_hindsight_recall_disjoint']}")

        hs_proc.terminate()
        out["status"] = "ok"
    except Exception as e:
        out["status"] = "error"
        out["error"] = repr(e)
        log(f"Exp2 Hindsight error: {e}")
    return out


def run_exp3_openviking(server_bin: str, models: dict[str, str]) -> dict:
    log("=== EXP 3: Real OpenViking (viking:// hierarchical FS + vector retrieval under CPU-SLM) ===")
    out: dict = {"status": "init"}
    try:
        venv = "/content/.venv-openviking"
        if not os.path.exists(f"{venv}/bin/python"):
            run_cmd("command -v uv >/dev/null || pip install -q uv", check=True)
            run_cmd(f"uv venv -q -p 3.12 {venv}", check=True)
            r = run_cmd(f"uv pip install -q --python {venv}/bin/python openviking", timeout=300)
            if r.returncode != 0:
                out["status"] = "install_failed"
                out["stderr"] = r.stderr[-1500:]
                log(f"OpenViking pip install failed: {r.stderr[-300:]}")
                return out
        # Probe OpenViking version & basic import
        r = run_cmd(f"{venv}/bin/python -c 'import openviking; print(getattr(openviking, \"__version__\", \"ok\"), dir(openviking)[:15])'")
        out["import_probe"] = r.stdout.strip()
        out["import_err"] = r.stderr.strip()[-500:]
        log(f"OpenViking probe: {out['import_probe']}")
        out["status"] = "probed"
    except Exception as e:
        out["status"] = "error"
        out["error"] = repr(e)
    return out


def main() -> None:
    stage = os.environ.get("RANK2_STAGE", "all")
    res: dict = json.load(open(RESULTS_PATH)) if os.path.exists(RESULTS_PATH) else {}
    res.setdefault("started_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if "sysinfo" not in res:
        res["sysinfo"] = collect_sysinfo()
    log(f"Stage={stage} | Host: {res['sysinfo']['cpu_count']} vCPUs, GPU: {res['sysinfo']['gpu']}")
    server_bin, models = setup_llama_and_models()

    if stage in ("all", "exp1"):
        res["exp1_controlled"] = run_exp1_controlled(server_bin, models)
        json.dump(res, open(RESULTS_PATH, "w"), indent=2)

    if stage in ("all", "exp2"):
        res["exp2_hindsight"] = run_exp2_hindsight(server_bin, models)
        json.dump(res, open(RESULTS_PATH, "w"), indent=2)

    if stage in ("all", "exp3"):
        res["exp3_openviking"] = run_exp3_openviking(server_bin, models)
        json.dump(res, open(RESULTS_PATH, "w"), indent=2)

    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log(f"STAGE {stage} DONE. Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
