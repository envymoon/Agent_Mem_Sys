#!/usr/bin/env python3
"""Direction 1A — Probe 3 Standalone on Colab T4 (~90s):
Multi-Agent Non-Stationary Session Switch & Cross-Tier Thrashing (160 Agents x 25 MB = 4.0 GB).

Compares 3 access regimes under standard OS Page Cache LRU (~1.8 GB Fast-Tier Host RAM budget)
+ GPU VRAM LRU Cache (16 slots x 4 MB = 64 MB active hot cache; 10% of 160 agents):
  1. Stationary Zipf (SVFusion / Bauhaus assumption)
  2. Non-Stationary Episodic Cohort Switch (8 windows x 20 active agents rotating across all 160 agents)
  3. Cohort Switch + Concurrent Background Reflect/Dream Sequential Scan
"""
from __future__ import annotations

import gc
import json
import mmap
import os
import resource
import statistics as st
import threading
import time
import numpy as np
import torch

OUT_DIR = "/content/exp1a_p3"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * len(s)))], 3) if s else 0.0


def summarize(vals: list[float]) -> dict:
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
    for ln in open("/proc/self/io"):
        k, v = ln.strip().split(":", 1)
        out[k.strip()] = int(v.strip())
    return out


def drop_file_cache(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, os.fstat(fd).st_size, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main() -> None:
    n_agents = 160
    agent_mb = 25
    total_bytes = n_agents * agent_mb * 1024 * 1024  # 4.0 GB
    store_path = "/content/multi_agent_4gb.bin"

    log(f"[P3] Creating 4.0 GB Multi-Agent Memory Store ({n_agents} agents x {agent_mb} MB)...")
    t0 = time.perf_counter()
    blk = np.random.default_rng(99).bytes(16 * 1024 * 1024)
    with open(store_path, "wb") as f:
        for _ in range(total_bytes // len(blk)):
            f.write(blk)
        f.flush()
        os.fsync(f.fileno())
    log(f"  Created 4.0 GB store in {time.perf_counter() - t0:.1f}s")

    # Reserve excess Host RAM using fast C-speed numpy allocation to cap Fast-Tier OS Page Cache at ~1.8 GB
    avail_mb = 0.0
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            avail_mb = int(ln.split()[1]) / 1024.0
    reserve_mb = max(0, int(avail_mb - 1900))
    log(f"[P3] Host MemAvailable={avail_mb:.0f} MB -> reserving {reserve_mb} MB (fast numpy) -> ~1.8 GB Fast-Tier Host Cache")
    ram_balloon = np.ones(reserve_mb * 1024 * 1024, dtype=np.uint8) if reserve_mb > 0 else np.empty(0, dtype=np.uint8)

    # GPU VRAM software LRU cache: 16 slots (10% of 160 agents) x 4 MB/agent hot embedding/visual slab
    gpu_cache_slots = 16
    gpu_pool = torch.empty((gpu_cache_slots, 1024 * 1024), dtype=torch.float32, device="cuda")
    host_stage = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)
    torch.cuda.synchronize()

    fd = os.open(store_path, os.O_RDONLY)
    mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_READ)

    def run_regime(name: str, seq_agents: list[int], bg_reflect: bool = False) -> dict:
        drop_file_cache(store_path)
        gpu_lru: list[int] = []
        gpu_hits = 0
        gpu_misses = 0
        pcie_mb = 0.0

        stop_bg = threading.Event()
        bg_scan_mb = [0.0]
        bg_th = None
        if bg_reflect:
            def _bg():
                bfd = os.open(store_path, os.O_RDONLY)
                try:
                    off = 0
                    while not stop_bg.is_set():
                        data = os.pread(bfd, 4 * 1024 * 1024, off)
                        bg_scan_mb[0] += len(data) / (1024 * 1024)
                        off = (off + 4 * 1024 * 1024) % total_bytes
                finally:
                    os.close(bfd)
            bg_th = threading.Thread(target=_bg, daemon=True)
            bg_th.start()
            time.sleep(0.3)

        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        io0 = read_proc_io()
        lats = []
        r_rng = np.random.default_rng(777)

        for aid in seq_agents:
            tq = time.perf_counter()
            base_off = aid * agent_mb * 1024 * 1024
            # 64 scattered 4 KB pages per recall inside this agent's 25 MB multi-modal store
            # Logical useful payload: 64 x 128 B = 8 KB vs. 64 x 4 KB = 256 KB page reads (32x sparse waste)
            page_offs = r_rng.integers(0, (agent_mb * 1024 * 1024) // 4096, size=64)
            acc = 0
            for po in page_offs:
                acc += mm[base_off + int(po) * 4096]
            # GPU hot-agent cache lookup (LRU)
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
                gpu_pool[slot_idx].copy_(host_stage, non_blocking=False)
                torch.cuda.synchronize()
                pcie_mb += 4.0
            lats.append((time.perf_counter() - tq) * 1e3)

        if bg_th is not None:
            stop_bg.set()
            bg_th.join(timeout=5)

        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        io1 = read_proc_io()
        total_q = len(seq_agents)
        disk_rd_mb = round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / (1024 * 1024), 2)
        useful_mb = round((total_q * 64 * 128) / (1024 * 1024), 3)
        return {
            "regime": name,
            "queries": total_q,
            "latency_ms": summarize(lats),
            "gpu_lru_hit_rate": round(gpu_hits / max(total_q, 1), 4),
            "gpu_lru_misses": gpu_misses,
            "pcie_refill_total_mb": round(pcie_mb, 1),
            "host_majflt": ru1.ru_majflt - ru0.ru_majflt,
            "disk_read_mb": disk_rd_mb,
            "logical_useful_mb": useful_mb,
            "disk_read_amp_vs_useful": round(disk_rd_mb / max(useful_mb, 1e-4), 1),
            "bg_reflect_scan_mb": round(bg_scan_mb[0], 1),
        }

    tr_rng = np.random.default_rng(2026)
    # 1. Stationary Zipf (SVFusion / Bauhaus assumption): top ~12 agents get ~85% traffic
    probs = 1.0 / (np.arange(1, n_agents + 1) ** 1.40)
    probs /= probs.sum()
    seq_zipf = tr_rng.choice(n_agents, size=320, p=probs).tolist()

    # 2. Non-Stationary Episodic Cohort Switch: 8 windows x 20 active agents rotating across all 160 agents (40 queries/window)
    seq_switch: list[int] = []
    for w in range(8):
        cohort = np.arange(w * 20, (w + 1) * 20)
        seq_switch.extend(tr_rng.choice(cohort, size=40).tolist())

    res: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "config": {"n_agents": n_agents, "agent_mb": agent_mb, "store_gb": 4.0, "host_cache_cap_gb": 1.8, "gpu_lru_slots": gpu_cache_slots},
        "regime1_stationary_zipf": run_regime("stationary_zipf", seq_zipf, bg_reflect=False),
        "regime2_episodic_phase_switch": run_regime("episodic_phase_switch", seq_switch, bg_reflect=False),
        "regime3_phase_switch_plus_bg_reflect": run_regime("phase_switch_plus_bg_reflect", seq_switch, bg_reflect=True),
    }
    for k in ["regime1_stationary_zipf", "regime2_episodic_phase_switch", "regime3_phase_switch_plus_bg_reflect"]:
        r = res[k]
        log(f"  [P3] {k:36s}: p50/p99={r['latency_ms']['p50']}/{r['latency_ms']['p99']}ms | "
            f"GPU_hit={r['gpu_lru_hit_rate']*100:.1f}% | PCIe={r['pcie_refill_total_mb']}MB | "
            f"majflt={r['host_majflt']} | disk_rd={r['disk_read_mb']}MB (amp={r['disk_read_amp_vs_useful']}x)")

    mm.close()
    os.close(fd)
    os.remove(store_path)
    del ram_balloon, gpu_pool, host_stage
    gc.collect()
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log(f"PROBE 3 DONE. Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
