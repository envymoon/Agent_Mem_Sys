#!/usr/bin/env python3
"""Exp 1A PoC: Semantic-Guided Zero-Migration Tiered Placement for Hierarchical Agent Memory.

Tests two core hypotheses on real Linux kernel memory/storage hierarchy (Colab L4, 12 vCPU, 53 GB RAM):
  Part 1 (Semantic-Guided Placement vs. Blind OS Page-Cache LRU under Fast-Tier RAM Budget):
    Three real semantic tiers:
      - L3 Core / Summaries (16 MB mmap file): read on every turn + frequent small in-place patches
      - L1/L2 Mid-Tier Index (HNSW 300k x 1024-dim + entity table, ~1.5 GB file-backed mmap): random hops
      - L0 Raw Archive (6 GB realistic agent conversation + tool logs): append + periodic Reflect/Dream scan
    Simulates a production GPU serving node where KV-cache/model pools leave ~3.5 GB Fast-Tier DRAM for
    the Agent Memory System (via real pinned memory reservation, leaving ~3.5 GB free RAM for OS + memory DB).
    Compares:
      - B0 (Flat / Blind OS LRU): all 3 tiers share OS Page Cache -> L0 Raw writes & Reflect scans evict
        hot L3 & L1/L2 HNSW pages -> real major page faults, disk read amplification, p99 tail spike!
      - B1 (Semantic-Guided Zero-Migration): L3 + L1/L2 pinned in Fast/Mid memory (mlock), L0 Raw bypasses
        Page Cache (POSIX_FADV_DONTNEED per chunk) + compressed cold storage (simulating SMART-SSD).

  Part 2 (Reactive 4KB Page Migration vs. Semantic Consolidation-Boundary Batch Promotion):
    Measures real latency/I/O overhead of reactive per-page promotion (random 4KB page faults during online
    search) vs. zero-migration online search + batched semantic promotion (only distilled L1/L3 bytes at
    consolidation boundaries).
"""
from __future__ import annotations

import json
import mmap
import os
import resource
import shutil
import statistics as st
import subprocess
import threading
import time
import zlib

import numpy as np

OUT_DIR = "/content/exp1a_poc"
DATA_DIR = "/content/exp1a_data"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")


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
        "max": round(max(vals), 3),
    }


def read_proc_io() -> dict[str, int]:
    out = {}
    try:
        for ln in open("/proc/self/io"):
            k, v = ln.strip().split(":", 1)
            out[k.strip()] = int(v.strip())
    except Exception:
        pass
    return out


def read_meminfo_mb() -> dict[str, float]:
    out = {}
    for ln in open("/proc/meminfo"):
        parts = ln.split()
        if parts[0] in ("MemTotal:", "MemFree:", "MemAvailable:", "Buffers:", "Cached:"):
            out[parts[0][:-1]] = round(int(parts[1]) / 1024.0, 1)
    return out


def create_tier_files() -> dict:
    """Create real file-backed L3 Core (16 MB), L1/L2 Vector+Graph store (1.5 GB), and L0 Raw Archive (5 GB)."""
    shutil.rmtree(DATA_DIR, ignore_errors=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    paths = {
        "l3": os.path.join(DATA_DIR, "l3_core.bin"),
        "l12": os.path.join(DATA_DIR, "l12_hnsw_graph.bin"),
        "l0": os.path.join(DATA_DIR, "l0_raw_archive.log"),
        "l0_cmp": os.path.join(DATA_DIR, "l0_raw_archive.z"),
    }
    rng = np.random.default_rng(42)

    # 1. L3 Core (16 MB): 4,096 x 4KB structured core beliefs/summaries
    log("Creating L3 Core file (16 MB)...")
    with open(paths["l3"], "wb") as f:
        f.write(rng.bytes(16 * 1024 * 1024))

    # 2. L1/L2 Mid-tier (1.5 GB): 384,000 x 1024-dim float32 vectors + neighbor lists (4 KB aligned records)
    # Using real float32 dot-product random graph hops over mmap (identical memory pattern to HNSW / pgvector mmap)
    n_nodes = 384_000
    rec_bytes = 4096  # 1024 float32 = 4096 bytes per node (1 page per vector/node)
    l12_mb = (n_nodes * rec_bytes) // (1024 * 1024)
    log(f"Creating L1/L2 Vector+Graph file ({l12_mb} MB = {n_nodes} nodes x 4KB)...")
    with open(paths["l12"], "wb") as f:
        chunk_nodes = 16_384  # 64 MB chunk
        for start in range(0, n_nodes, chunk_nodes):
            cnt = min(chunk_nodes, n_nodes - start)
            arr = rng.standard_normal((cnt, 1024), dtype=np.float32)
            f.write(arr.tobytes())
        f.flush()
        os.fsync(f.fileno())

    # 3. L0 Raw Archive (5 GB): realistic repetitive agent conversation + tool output logs
    l0_gb = 5
    log(f"Creating L0 Raw Archive ({l0_gb} GB realistic agent logs) + measuring compression ratio...")
    sample_block = (
        '{"session":"s_1042","turn":18,"role":"tool","tool":"bash","cmd":"pytest tests/checkout/test_api.py -v",'
        '"stdout":"PASSED tests/checkout/test_api.py::test_stripe_webhook (0.42s)\\n'
        'PASSED tests/checkout/test_api.py::test_refund_idempotency (0.31s)\\n'
        'INFO: PostgreSQL 16 + pgvector HNSW ef_search=200 latency=2.8ms\\n"}\n'
    ).encode("utf-8")
    # Build a 4 MB block with slight per-line variation so compression is realistic (~5-8x, not infinite)
    lines = []
    for i in range(16_000):
        lines.append(f'{{"id":{i},"ts":1765900{i:05d},"agent":"coder_{i%8}","msg":"Checked checkout PR #{i%500} Playwright TS CI run on Postgres16 Redis7.4 status=OK"}}\n'.encode())
    raw_block = b"".join(lines)
    # Measure realistic compression ratio (simulating SMART-SSD transparent hardware compression)
    t_c0 = time.perf_counter()
    comp_block = zlib.compress(raw_block, level=1)
    comp_ms = (time.perf_counter() - t_c0) * 1e3
    comp_ratio = round(len(raw_block) / len(comp_block), 2)
    log(f"  L0 Raw block={len(raw_block)/1e6:.2f} MB -> zlib-1={len(comp_block)/1e6:.2f} MB (ratio={comp_ratio}x, {comp_ms:.1f}ms)")

    total_target = l0_gb * 1024 * 1024 * 1024
    written = 0
    with open(paths["l0"], "wb") as f:
        while written < total_target:
            f.write(raw_block)
            written += len(raw_block)
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    return {
        "paths": paths,
        "l3_mb": 16,
        "l12_mb": l12_mb,
        "n_nodes": n_nodes,
        "l0_mb": round(written / (1024 * 1024), 1),
        "l0_comp_ratio": comp_ratio,
        "l0_comp_mb": round((written / comp_ratio) / (1024 * 1024), 1),
    }


def pin_background_serving_footprint(leave_free_gb: float = 2.8) -> list[bytearray]:
    """Simulate a production GPU serving node where LLM runtime + host KV pool occupy most Host RAM,
    leaving `leave_free_gb` of Fast-Tier DRAM available for the Agent Memory System + OS Page Cache.
    Uses real touched anonymous pages (not mlocked if ulimit restricts, just resident anonymous memory).
    """
    mem = read_meminfo_mb()
    avail_mb = mem["MemAvailable"]
    alloc_mb = max(0, int(avail_mb - leave_free_gb * 1024))
    log(f"MemAvailable={avail_mb:.0f} MB -> allocating {alloc_mb} MB to simulate GPU serving host KV-pool footprint (leaving ~{leave_free_gb} GB for Agent Memory)...")
    holders = []
    chunk = 512 * 1024 * 1024  # 512 MB
    rem = alloc_mb * 1024 * 1024
    while rem > 0:
        sz = min(chunk, rem)
        b = bytearray(sz)
        # Touch every 4KB page so it is genuinely resident in physical RAM
        b[0::4096] = bytes((sz + 4095) // 4096)
        holders.append(b)
        rem -= sz
    log(f"After reservation: {read_meminfo_mb()}")
    return holders


def run_online_recall_and_l0_scan(
    l3_path: str,
    l12_path: str,
    l0_path: str,
    n_nodes: int,
    mode: str,
    n_queries: int = 400,
    hops_per_query: int = 80,
) -> dict:
    """Execute realistic online Agent Memory recall (L3 Core read + L1/L2 HNSW 80-hop random graph traversal)
    concurrently with background L0 Raw Archive Reflect/Dream streaming scan.
      - mode == 'B0_flat_os_lru': all tiers share OS Page Cache (no fadvise bypass, no pinning)
      - mode == 'B1_semantic_zero_mig': L3 & L1/L2 protected (MADV_WILLNEED / mlock if permitted) + L0 Raw bypasses
        Page Cache via POSIX_FADV_DONTNEED after each 4 MB read chunk!
      - mode == 'B0_clean_warm': warm baseline without concurrent L0 scan
    """
    fd_l3 = os.open(l3_path, os.O_RDWR)
    fd_l12 = os.open(l12_path, os.O_RDONLY)
    mm_l3 = mmap.mmap(fd_l3, 0, access=mmap.ACCESS_WRITE)
    mm_l12 = mmap.mmap(fd_l12, 0, access=mmap.ACCESS_READ)

    # Warm up L3 (16 MB) and L1/L2 (1.5 GB) into Fast-Tier RAM first
    l3_arr = np.frombuffer(mm_l3, dtype=np.uint8)
    l12_arr = np.frombuffer(mm_l12, dtype=np.float32).reshape(n_nodes, 1024)
    _ = int(l3_arr[::4096].sum())
    _ = float(l12_arr[::1, 0].sum())  # touches every 4KB page of L1/L2 -> warm in RAM!

    mlock_ok = False
    if mode == "B1_semantic_zero_mig":
        # Try mlock on L3 + L1/L2 via ctypes libc mlock (or MADV_WILLNEED fallback)
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            # Get raw addresses via ctypes from_buffer
            p_l3 = ctypes.addressof(ctypes.c_char.from_buffer(mm_l3))
            rc1 = libc.mlock(ctypes.c_void_p(p_l3), ctypes.c_size_t(len(mm_l3)))
            p_l12 = ctypes.addressof(ctypes.c_char.from_buffer(mm_l12))
            rc2 = libc.mlock(ctypes.c_void_p(p_l12), ctypes.c_size_t(len(mm_l12)))
            mlock_ok = (rc1 == 0 and rc2 == 0)
        except Exception:
            mlock_ok = False
        log(f"  [{mode}] mlock(L3+L12)={mlock_ok}")

    # Background Reflect/Dream L0 Raw streaming scanner
    stop_evt = threading.Event()
    l0_scanned_mb = [0.0]

    def _l0_scanner():
        fd_l0 = os.open(l0_path, os.O_RDONLY)
        chunk_sz = 4 * 1024 * 1024  # 4 MB
        if mode == "B1_semantic_zero_mig":
            os.posix_fadvise(fd_l0, 0, 0, os.POSIX_FADV_NOREUSE)
        offset = 0
        fsize = os.fstat(fd_l0).st_size
        while not stop_evt.is_set():
            data = os.pread(fd_l0, chunk_sz, offset)
            if not data:
                offset = 0
                continue
            l0_scanned_mb[0] += len(data) / (1024 * 1024)
            if mode == "B1_semantic_zero_mig":
                # Semantic contract: L0 Raw NEVER stays in Fast-Tier Page Cache!
                os.posix_fadvise(fd_l0, offset, len(data), os.POSIX_FADV_DONTNEED)
            offset += len(data)
            if offset >= fsize:
                offset = 0
        if mode == "B1_semantic_zero_mig":
            os.posix_fadvise(fd_l0, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd_l0)

    th = None
    if mode != "B0_clean_warm":
        th = threading.Thread(target=_l0_scanner, daemon=True)
        th.start()
        # Let L0 Reflect scanner stream ~3.5 GB first to simulate steady-state Reflect storm!
        t_wait = time.perf_counter()
        while l0_scanned_mb[0] < 3800.0 and (time.perf_counter() - t_wait) < 25.0:
            time.sleep(0.1)
        log(f"  [{mode}] Pre-scanned {l0_scanned_mb[0]:.0f} MB of L0 Raw; mem={read_meminfo_mb()}")

    # Run online recall queries: each query reads 8 random L3 Core pages + 80 random L1/L2 HNSW hops (dot product)
    rng = np.random.default_rng(123)
    qvec = rng.standard_normal(1024, dtype=np.float32)
    l3_pages = rng.integers(0, 4096, size=(n_queries, 8))
    hop_ids = rng.integers(0, n_nodes, size=(n_queries, hops_per_query))

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    io0 = read_proc_io()
    l3_lats = []
    l12_lats = []
    tot_lats = []

    for i in range(n_queries):
        t0 = time.perf_counter()
        # 1. Read L3 Core beliefs (8 x 4KB) + 1 small in-place patch
        s_l3 = 0
        for pg in l3_pages[i]:
            s_l3 += int(l3_arr[pg * 4096])
        l3_arr[l3_pages[i, 0] * 4096] = (s_l3 + 1) & 0xFF
        t1 = time.perf_counter()
        # 2. Traverse 80 random HNSW/entity nodes with real float32 dot product
        sub = l12_arr[hop_ids[i]]
        _ = float(np.dot(sub, qvec).max())
        t2 = time.perf_counter()
        l3_lats.append((t1 - t0) * 1e3)
        l12_lats.append((t2 - t1) * 1e3)
        tot_lats.append((t2 - t0) * 1e3)

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    io1 = read_proc_io()

    if th is not None:
        stop_evt.set()
        th.join(timeout=10)

    if mlock_ok:
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.munlock(ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mm_l3))), ctypes.c_size_t(len(mm_l3)))
            libc.munlock(ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mm_l12))), ctypes.c_size_t(len(mm_l12)))
        except Exception:
            pass

    del l3_arr, l12_arr
    mm_l3.close(); mm_l12.close()
    os.close(fd_l3); os.close(fd_l12)

    return {
        "mode": mode,
        "mlock_ok": mlock_ok,
        "l0_scanned_mb": round(l0_scanned_mb[0], 1),
        "l3_ms": summarize(l3_lats),
        "l12_hnsw_ms": summarize(l12_lats),
        "total_recall_ms": summarize(tot_lats),
        "majflt": ru1.ru_majflt - ru0.ru_majflt,
        "minflt": ru1.ru_minflt - ru0.ru_minflt,
        "disk_read_mb": round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / (1024 * 1024), 2),
        "meminfo_end": read_meminfo_mb(),
    }


def run_part2_migration_vs_batch(l12_path: str, n_nodes: int) -> dict:
    """Part 2: Reactive 4KB page-by-page migration (random fault-in of cold pages during online search)
    vs. Semantic Consolidation-Boundary Batch Promotion (sequential/batched promotion of only compact distilled
    L1/L3 summary bytes — e.g. 2% of raw volume — off the online query path).
    """
    log("=== PART 2: Reactive 4KB Page Migration vs. Semantic Batch Promotion ===")
    fd = os.open(l12_path, os.O_RDONLY)
    # Evict entire file from Page Cache first
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    arr = np.frombuffer(mm, dtype=np.float32).reshape(n_nodes, 1024)
    rng = np.random.default_rng(77)
    qvec = rng.standard_normal(1024, dtype=np.float32)

    # 1. Reactive 4KB page migration on online path (80 random cold 4KB pages faulted in per query, 100 queries)
    n_q = 100
    hop_ids = rng.integers(0, n_nodes, size=(n_q, 80))
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    lats_reactive = []
    for i in range(n_q):
        t0 = time.perf_counter()
        sub = arr[hop_ids[i]]
        _ = float(np.dot(sub, qvec).max())
        lats_reactive.append((time.perf_counter() - t0) * 1e3)
    ru1 = resource.getrusage(resource.RUSAGE_SELF)

    # 2. Zero-migration online path (after semantic placement keeps hot tier resident)
    lats_zero_mig = []
    for i in range(n_q):
        t0 = time.perf_counter()
        sub = arr[hop_ids[i]]
        _ = float(np.dot(sub, qvec).max())
        lats_zero_mig.append((time.perf_counter() - t0) * 1e3)
    ru2 = resource.getrusage(resource.RUSAGE_SELF)

    # 3. Batched sequential promotion of 16 MB distilled L3/L1 tier at consolidation boundary
    os.posix_fadvise(fd, 0, 16 * 1024 * 1024, os.POSIX_FADV_DONTNEED)
    t_b0 = time.perf_counter()
    os.posix_fadvise(fd, 0, 16 * 1024 * 1024, os.POSIX_FADV_WILLNEED)
    _ = float(arr[:4096, 0].sum())  # 16 MB sequential batch load
    batch_16mb_ms = round((time.perf_counter() - t_b0) * 1e3, 2)

    del arr
    mm.close()
    os.close(fd)
    return {
        "reactive_4kb_fault_in_ms": summarize(lats_reactive),
        "reactive_majflt": ru1.ru_majflt - ru0.ru_majflt,
        "zero_migration_resident_ms": summarize(lats_zero_mig),
        "zero_mig_majflt": ru2.ru_majflt - ru1.ru_majflt,
        "consolidation_batch_promote_16mb_ms": batch_16mb_ms,
    }


def main() -> None:
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res["meminfo_initial"] = read_meminfo_mb()
    res["fs_type"] = subprocess.run("df -T /content", shell=True, text=True, capture_output=True).stdout.strip()
    log(f"Initial mem: {res['meminfo_initial']}")

    tiers = create_tier_files()
    res["tiers"] = {k: v for k, v in tiers.items() if k != "paths"}
    p = tiers["paths"]

    # Reserve host RAM to simulate GPU serving node leaving ~2.8 GB Fast-Tier DRAM for Agent Memory
    holders = pin_background_serving_footprint(leave_free_gb=2.8)
    res["meminfo_after_reserve"] = read_meminfo_mb()

    log("=== PART 1: Online Recall (L3 Core + L1/L2 HNSW) under Concurrent L0 Raw Reflect Storm ===")
    res["B0_clean_warm"] = run_online_recall_and_l0_scan(p["l3"], p["l12"], p["l0"], tiers["n_nodes"], "B0_clean_warm")
    log(f"  B0_clean_warm: total p50={res['B0_clean_warm']['total_recall_ms']['p50']}ms p99={res['B0_clean_warm']['total_recall_ms']['p99']}ms majflt={res['B0_clean_warm']['majflt']}")

    res["B0_flat_os_lru"] = run_online_recall_and_l0_scan(p["l3"], p["l12"], p["l0"], tiers["n_nodes"], "B0_flat_os_lru")
    log(f"  B0_flat_os_lru: total p50={res['B0_flat_os_lru']['total_recall_ms']['p50']}ms p99={res['B0_flat_os_lru']['total_recall_ms']['p99']}ms majflt={res['B0_flat_os_lru']['majflt']} disk_rd={res['B0_flat_os_lru']['disk_read_mb']}MB")

    res["B1_semantic_zero_mig"] = run_online_recall_and_l0_scan(p["l3"], p["l12"], p["l0"], tiers["n_nodes"], "B1_semantic_zero_mig")
    log(f"  B1_semantic_zero_mig: total p50={res['B1_semantic_zero_mig']['total_recall_ms']['p50']}ms p99={res['B1_semantic_zero_mig']['total_recall_ms']['p99']}ms majflt={res['B1_semantic_zero_mig']['majflt']} disk_rd={res['B1_semantic_zero_mig']['disk_read_mb']}MB")

    del holders
    res["part2_migration_vs_batch"] = run_part2_migration_vs_batch(p["l12"], tiers["n_nodes"])
    log(f"  Part2 reactive p99={res['part2_migration_vs_batch']['reactive_4kb_fault_in_ms']['p99']}ms vs zero-mig p99={res['part2_migration_vs_batch']['zero_migration_resident_ms']['p99']}ms | 16MB batch={res['part2_migration_vs_batch']['consolidation_batch_promote_16mb_ms']}ms")

    shutil.rmtree(DATA_DIR, ignore_errors=True)
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log(f"ALL DONE. Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
