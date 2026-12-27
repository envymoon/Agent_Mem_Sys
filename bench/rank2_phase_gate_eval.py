#!/usr/bin/env python3
"""Track #2 (Rank 2) — Phase-Aware Atomic & Black-Box Retrieval Gate (G6) vs. Static Core/BW Isolation
on Multi-Core Shared-L3 / Shared-DDR Xeon Hardware.

Tests the core assumption-breaking thesis for Track #2:
  - Prior hardware isolation (static core pinning G3b, static RDT MBA G5) assumes continuous contention and
    statically carves up host physical cores & DDR bandwidth — throwing away 50-80% of background CPU-SLM
    memory-write capacity during the 75-95% inter-query idle gaps of bursty online Agent Memory Recall!
  - Meanwhile, unisolated full-host co-location (G2, t=N_cpus) achieves high SLM throughput but severely
    inflates online Recall p95/p99 latency via CPU preemption + L3 LLC / DDR IMC thrashing.
  - Our Cooperative Phase-Aware Atomic Retrieval Gate (G6_Atomic_FullHost, t=N_cpus) lets background CPU-SLM
    use 100% of host physical cores + 100% of DDR bandwidth between Recalls, and pauses all SLM threads at
    2 MB AVX2 tile boundaries (~0.15 ms) via a single user-space cache-line atomic store (zero syscalls,
    zero IPIs) only while an online Recall is active!

Compares 6 policies across realistic bursty Agent serving arrival rates (10 / 30 / 60 QPS):
  1. G0_Isolated              : Online Recall alone (ideal latency floor; 0% bg SLM)
  2. G2_Unisolated_CFS        : Full-host SLM (t=N_cpus) unpinned via Linux CFS
  3. G3b_StaticCorePin        : Static 50/50 physical-core split (Core 0 Recall, Core 1 SLM t=1)
  4. G5_StaticThrottle_30pct  : Core 0 Recall + Core 1 SLM statically capped at 30% duty (models static MBA)
  5. G6_BlackBox_SIGSTOP      : Full-host SLM (t=N_cpus) gated via OS SIGSTOP/SIGCONT (unmodified binary)
  6. G6_Atomic_FullHost       : Full-host SLM (t=N_cpus) gated via user-space POSIX-shm cache-line atomic counter
"""
from __future__ import annotations

import ctypes
import gc
import json
import mmap
import os
import signal
import statistics as st
import subprocess
import time
import numpy as np
import hnswlib

OUT_DIR = "results/local/rank2_phase_gate_eval"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")
WORKER_SRC = "bench/slm_gemv_worker.c"
WORKER_BIN = "/tmp/slm_gemv_worker"
SHM_PATH = "/tmp/rank2_gate_shm.bin"

QWEN3B_Q4_BYTES_PER_TOK = 1.93 * (1024 ** 3)  # 1.93 GB weight sweep per decode token (Qwen2.5-3B Q4_K_M)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    }


def compile_worker() -> None:
    cmd = ["gcc", "-O3", "-march=native", "-mavx2", "-mfma", "-pthread", WORKER_SRC, "-o", WORKER_BIN]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gcc failed: {r.stderr}")
    log(f"Compiled AVX2+FMA worker: {WORKER_SRC} -> {WORKER_BIN}")


class GateShmView:
    def __init__(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(b"\x00" * 4096)
        self.fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(self.fd, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE, flags=mmap.MAP_SHARED)
        self.active = ctypes.c_int32.from_buffer(self.mm, 0)
        self.stop = ctypes.c_int32.from_buffer(self.mm, 4)
        self.tiles = ctypes.c_uint64.from_buffer(self.mm, 8)
        self.bytes_streamed = ctypes.c_uint64.from_buffer(self.mm, 16)
        self.gate_pauses = ctypes.c_uint64.from_buffer(self.mm, 24)

    def reset(self) -> None:
        self.active.value = 0
        self.stop.value = 0
        self.tiles.value = 0
        self.bytes_streamed.value = 0
        self.gate_pauses.value = 0

    def close(self) -> None:
        del self.active, self.stop, self.tiles, self.bytes_streamed, self.gate_pauses
        self.mm.close()
        os.close(self.fd)


def start_worker(mode: str, weight_mb: int, throttle_pct: int, n_threads: int, pin_csv: str) -> subprocess.Popen:
    args = [WORKER_BIN, SHM_PATH, mode, str(weight_mb), str(throttle_pct), str(n_threads), pin_csv]
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = p.stdout.readline().strip()
    if not line.startswith("READY"):
        err = p.stderr.read()
        p.kill()
        raise RuntimeError(f"Worker failed: stdout={line!r} stderr={err!r}")
    return p


def stop_worker(p: subprocess.Popen, shm: GateShmView) -> None:
    try:
        os.kill(p.pid, signal.SIGCONT)
    except ProcessLookupError:
        pass
    shm.stop.value = 1
    try:
        p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        p.terminate()
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def main() -> None:
    compile_worker()
    n_cpus = os.cpu_count() or 2
    ret_cpu = 0
    slm_cpu = 1 if n_cpus >= 2 else 0
    all_cpus_csv = ",".join(str(c) for c in range(n_cpus))
    log(f"Hardware: {n_cpus} physical cores (Ret core={ret_cpu}, Disjoint SLM core={slm_cpu}, FullHost={all_cpus_csv})")

    # Online Agent Memory: 200k x 384 HNSW (ef_search=256) + 200k-node 2-hop Entity Graph (~390 MB >> 45 MiB L3)
    # Realistic multi-modal Recall (~1.5-2.5 ms isolated, matching Hindsight/OpenViking HNSW+Graph retrieval)
    N = 200_000
    DIM = 384
    EF_SEARCH = 256
    WEIGHT_MB = 512

    log(f"Building Online Agent Memory ({N:,}x{DIM} HNSW ef_search={EF_SEARCH} + {N:,}-node Entity Graph)...")
    rng = np.random.default_rng(42)
    inv_s = float(1.0 / np.sqrt(DIM))
    centroids = rng.standard_normal((250, DIM), dtype=np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
    base_vecs = centroids[np.arange(N) % 250] + (0.45 * inv_s) * rng.standard_normal((N, DIM), dtype=np.float32)
    base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True) + 1e-9
    entity_adj = rng.integers(0, N, size=(N, 8), dtype=np.int32)

    t0 = time.perf_counter()
    idx = hnswlib.Index(space="cosine", dim=DIM)
    idx.init_index(max_elements=N, ef_construction=80, M=16)
    idx.set_num_threads(n_cpus)
    idx.add_items(base_vecs, np.arange(N, dtype=np.int64))
    idx.set_ef(EF_SEARCH)
    idx.set_num_threads(1)

    queries = centroids[np.arange(500) % 250] + (0.35 * inv_s) * rng.standard_normal((500, DIM), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-9
    del base_vecs
    gc.collect()
    log(f"Online Agent Memory ready in {time.perf_counter() - t0:.2f}s")

    shm = GateShmView(SHM_PATH)

    # Measure Isolated Peak Background SLM Throughput:
    # (a) Full-Host peak (t = n_cpus = 2 threads across all physical cores)
    # (b) Half-Host peak (t = 1 thread pinned to Core 1, as forced by G3b static core split)
    def measure_peak(n_t: int, pin_csv: str) -> tuple[float, float]:
        shm.reset()
        w = start_worker("free", WEIGHT_MB, 100, n_t, pin_csv)
        time.sleep(0.3)
        b0 = shm.bytes_streamed.value
        t_s0 = time.perf_counter()
        time.sleep(3.5)
        dt = time.perf_counter() - t_s0
        b1 = shm.bytes_streamed.value
        stop_worker(w, shm)
        gb_s = (b1 - b0) / dt / (1024 ** 3)
        tok_s = (b1 - b0) / dt / QWEN3B_Q4_BYTES_PER_TOK
        return gb_s, tok_s

    peak_full_gb, peak_full_tok = measure_peak(n_cpus, all_cpus_csv)
    peak_half_gb, peak_half_tok = measure_peak(1, str(slm_cpu))
    log(f"Isolated Peak SLM Full-Host (t={n_cpus}): {peak_full_gb:.2f} GB/s ({peak_full_tok:.2f} Qwen3B-Q4 eq tok/s)")
    log(f"Isolated Peak SLM Half-Host (t=1):  {peak_half_gb:.2f} GB/s ({peak_half_tok:.2f} eq tok/s = {100.0*peak_half_gb/peak_full_gb:.1f}% of full host)")

    def exec_one_recall(qi: int) -> int:
        """One realistic multi-modal Agent Memory Recall: 2x sub-query HNSW top-16 + 2-hop Entity Graph."""
        lbls1, _ = idx.knn_query(queries[qi % len(queries)], k=16)
        lbls2, _ = idx.knn_query(queries[(qi + 7) % len(queries)], k=16)
        seeds = np.concatenate([lbls1[0], lbls2[0]]).astype(np.int64)
        hop1 = entity_adj[seeds].ravel()
        hop2 = entity_adj[hop1].ravel()
        return int(hop2.sum())

    def run_policy(policy: str, target_qps: float, window_s: float = 7.0) -> dict:
        shm.reset()
        if policy == "G2_Unisolated_CFS":
            os.sched_setaffinity(0, set(range(n_cpus)))
        else:
            os.sched_setaffinity(0, {ret_cpu})

        proc = None
        if policy == "G0_Isolated":
            pass
        elif policy == "G2_Unisolated_CFS":
            proc = start_worker("free", WEIGHT_MB, 100, n_cpus, "-1")
        elif policy == "G3b_StaticCorePin":
            proc = start_worker("free", WEIGHT_MB, 100, 1, str(slm_cpu))
        elif policy == "G5_StaticThrottle_30pct":
            proc = start_worker("static", WEIGHT_MB, 30, 1, str(slm_cpu))
        elif policy == "G6_BlackBox_SIGSTOP":
            proc = start_worker("free", WEIGHT_MB, 100, n_cpus, all_cpus_csv)
        elif policy == "G6_Atomic_FullHost":
            proc = start_worker("atomic", WEIGHT_MB, 100, n_cpus, all_cpus_csv)
        else:
            raise ValueError(policy)

        time.sleep(0.25)
        for wi in range(6):
            exec_one_recall(wi)

        b_start = shm.bytes_streamed.value
        pauses_start = shm.gate_pauses.value
        t_win0 = time.perf_counter()

        interval_s = 1.0 / target_qps
        next_t = t_win0
        lats_ms: list[float] = []
        qi = 0
        while True:
            now = time.perf_counter()
            if now - t_win0 >= window_s:
                break
            if now < next_t:
                sleep_amt = next_t - now
                if sleep_amt > 0.0005:
                    time.sleep(sleep_amt)
                continue

            tq0 = time.perf_counter()
            if policy == "G6_BlackBox_SIGSTOP" and proc is not None:
                os.kill(proc.pid, signal.SIGSTOP)
                _ = exec_one_recall(qi)
                os.kill(proc.pid, signal.SIGCONT)
            elif policy == "G6_Atomic_FullHost":
                shm.active.value = 1
                _ = exec_one_recall(qi)
                shm.active.value = 0
            else:
                _ = exec_one_recall(qi)
            lats_ms.append((time.perf_counter() - tq0) * 1e3)
            qi += 1
            next_t += interval_s
            if next_t < time.perf_counter() - 0.15:
                next_t = time.perf_counter()

        elapsed_s = time.perf_counter() - t_win0
        b_end = shm.bytes_streamed.value
        pauses_end = shm.gate_pauses.value

        if proc is not None:
            stop_worker(proc, shm)

        slm_gb_s = (b_end - b_start) / max(elapsed_s, 1e-6) / (1024 ** 3)
        slm_tok_s = (b_end - b_start) / max(elapsed_s, 1e-6) / QWEN3B_Q4_BYTES_PER_TOK
        slm_pct_full = round(100.0 * slm_gb_s / max(peak_full_gb, 1e-6), 1) if proc is not None else 0.0

        return {
            "policy": policy,
            "target_qps": target_qps,
            "achieved_qps": round(len(lats_ms) / max(elapsed_s, 1e-6), 2),
            "recall_latency_ms": summarize(lats_ms),
            "slm_stream_gb_s": round(slm_gb_s, 3),
            "slm_eq_qwen3b_tok_s": round(slm_tok_s, 3),
            "slm_pct_of_full_host_peak": slm_pct_full,
            "atomic_gate_pauses": int(pauses_end - pauses_start),
        }

    policies = [
        "G0_Isolated",
        "G2_Unisolated_CFS",
        "G3b_StaticCorePin",
        "G5_StaticThrottle_30pct",
        "G6_BlackBox_SIGSTOP",
        "G6_Atomic_FullHost",
    ]

    all_sweeps: dict = {}
    for qps_label, qps_val in [("low_15qps", 15.0), ("med_40qps", 40.0), ("high_80qps", 80.0)]:
        log(f"=== Arrival Rate Sweep: {qps_label} (target={qps_val} QPS, 7s window per policy) ===")
        rows = {}
        g0_p50 = g0_p95 = g0_p99 = 1.0
        for pol in policies:
            r = run_policy(pol, qps_val, window_s=7.0)
            if pol == "G0_Isolated":
                g0_p50 = r["recall_latency_ms"]["p50"]
                g0_p95 = r["recall_latency_ms"]["p95"]
                g0_p99 = r["recall_latency_ms"]["p99"]
            r["inflation_vs_g0_p50_pct"] = round(100.0 * (r["recall_latency_ms"]["p50"] - g0_p50) / max(g0_p50, 1e-4), 1)
            r["inflation_vs_g0_p95_pct"] = round(100.0 * (r["recall_latency_ms"]["p95"] - g0_p95) / max(g0_p95, 1e-4), 1)
            r["inflation_vs_g0_p99_pct"] = round(100.0 * (r["recall_latency_ms"]["p99"] - g0_p99) / max(g0_p99, 1e-4), 1)
            rows[pol] = r
            lat = r["recall_latency_ms"]
            log(f"  {pol:24s} | p50={lat['p50']:5.2f}ms ({r['inflation_vs_g0_p50_pct']:+6.1f}%) "
                f"| p95={lat['p95']:5.2f}ms ({r['inflation_vs_g0_p95_pct']:+6.1f}%) "
                f"| p99={lat['p99']:5.2f}ms ({r['inflation_vs_g0_p99_pct']:+6.1f}%) "
                f"| SLM={r['slm_stream_gb_s']:5.2f}GB/s ({r['slm_pct_of_full_host_peak']:5.1f}% full-host)")
        all_sweeps[qps_label] = rows

    os.sched_setaffinity(0, set(range(n_cpus)))
    shm.close()
    for p in [SHM_PATH, WORKER_BIN]:
        if os.path.exists(p):
            os.remove(p)

    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "cpus_total": n_cpus,
            "ret_phys_core": ret_cpu,
            "slm_phys_core": slm_cpu,
            "weight_matrix_mb": WEIGHT_MB,
            "hnsw_n": N,
            "hnsw_dim": DIM,
            "hnsw_ef_search": EF_SEARCH,
        },
        "isolated_peak_slm": {
            "full_host_gb_s": round(peak_full_gb, 3),
            "full_host_eq_qwen3b_tok_s": round(peak_full_tok, 3),
            "half_host_gb_s": round(peak_half_gb, 3),
            "half_host_eq_qwen3b_tok_s": round(peak_half_tok, 3),
        },
        "sweeps": all_sweeps,
    }
    json.dump(out, open(RESULTS_PATH, "w"), indent=2)
    log(f"ALL DONE. Saved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
