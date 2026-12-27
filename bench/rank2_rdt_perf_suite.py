#!/usr/bin/env python3
"""Track #2 (Rank 2) — Physical Server Hardware Counter (perf) & Intel RDT (CAT + MBA)
+ Phase-Aware Co-Scheduling Mitigation Suite for CPU-SLM Background Memory Writing.

Designed for lab physical Xeon servers (supports --check-hw dry-run on any Linux box):
  1. Hardware Counter Root-Cause Attribution (via `perf stat`):
     - `LLC-loads`, `LLC-load-misses`, `cache-misses`, `dTLB-load-misses`, `cycles`, `instructions`,
       and uncore IMC CAS read/write bandwidth (`uncore_imc_*/cas_count_read,cas_count_write`) when available.
  2. Full Configuration Matrix (same workload: 200k-1M HNSW + optional Hindsight/OpenViking + CPU-SLM 3B):
     - G0   : Online Retrieval alone (clean baseline)
     - G2   : Unisolated OS co-location (default CFS scheduler)
     - G3   : HT-sibling logical core pinning
     - G3b  : True disjoint physical cores (zero SMT sharing -> isolates pure LLC + DDR IMC contention)
     - G4   : G3b + Intel RDT CAT (restrict streaming CPU-SLM to 1-2 L3 ways; give Retrieval 80-90% L3 ways)
     - G5   : G4 + Intel RDT MBA (cap background CPU-SLM memory bandwidth at 20-40% during online serving)
     - G6   : G3b + Phase-Aware Atomic Retrieval Gate (lightweight pause/resume of background SLM batch
              during active online Recall bursts -> works even on CPUs without RDT/root!)

Usage:
  python3 bench/rank2_rdt_perf_suite.py --check-hw
  sudo python3 bench/rank2_rdt_perf_suite.py --llama-bin /path/to/llama-server --model /path/to/qwen3b.gguf
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import statistics as st
import subprocess
import threading
import time
import urllib.request
import numpy as np

OUT_DIR = "results/physical/rank2_rdt_perf"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout)


def pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * len(s)))], 3) if s else 0.0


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


def detect_hardware_capabilities() -> dict:
    """Inspect CPU topology, physical core sibling map, perf access, Intel RDT (resctrl/pqos), and NUMA."""
    caps: dict = {
        "hostname": os.uname().nodename,
        "kernel": os.uname().release,
        "cpu_count_logical": os.cpu_count(),
        "is_root": (os.geteuid() == 0),
    }
    # Parse physical cores & HT sibling pairs via lscpu -p
    r = run_cmd("lscpu -p=CPU,CORE,SOCKET,NODE")
    phys_to_cpus: dict[tuple[int, int], list[int]] = {}
    sockets: set[int] = set()
    for ln in r.stdout.splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        cpu, core, sock, node = [int(x) for x in ln.split(",")[:4]]
        sockets.add(sock)
        phys_to_cpus.setdefault((sock, core), []).append(cpu)
    caps["sockets"] = len(sockets)
    caps["physical_cores_total"] = len(phys_to_cpus)
    # Build clean disjoint physical-core sets on Socket 0 (first half vs second half, primary thread only)
    sock0_primaries = [cpus[0] for (s, _), cpus in sorted(phys_to_cpus.items()) if s == 0]
    mid = max(1, len(sock0_primaries) // 2)
    caps["recommended_slm_phys_cores"] = sock0_primaries[:mid]
    caps["recommended_ret_phys_cores"] = sock0_primaries[mid:]

    # Check perf & paranoid level
    caps["perf_bin"] = shutil.which("perf")
    try:
        caps["perf_event_paranoid"] = int(open("/proc/sys/kernel/perf_event_paranoid").read().strip())
    except Exception:
        caps["perf_event_paranoid"] = None
    if caps["perf_bin"]:
        tp = run_cmd("perf stat -e LLC-loads,LLC-load-misses -- true")
        caps["perf_llc_ok"] = (tp.returncode == 0 and "<not supported>" not in tp.stderr)
        t_imc = run_cmd("perf list pmu | grep -i uncore_imc | head -n 5")
        caps["perf_uncore_imc_events"] = [x.strip() for x in t_imc.stdout.splitlines() if x.strip()]

    # Check Intel RDT (resctrl / pqos)
    caps["pqos_bin"] = shutil.which("pqos")
    caps["resctrl_mounted"] = os.path.isdir("/sys/fs/resctrl/info")
    caps["rdt_cat_l3"] = os.path.isdir("/sys/fs/resctrl/info/L3")
    caps["rdt_mba"] = os.path.isdir("/sys/fs/resctrl/info/MB")
    if caps["rdt_cat_l3"]:
        try:
            caps["rdt_l3_cbm_mask"] = open("/sys/fs/resctrl/info/L3/cbm_mask").read().strip()
        except Exception:
            pass
    # Check CPU flags for rdt_a / cqm / cat_l3 / mba
    flags_r = run_cmd("grep -m1 '^flags' /proc/cpuinfo")
    flags = set(flags_r.stdout.split())
    caps["cpu_rdt_flags"] = sorted(flags & {"rdt_a", "cat_l3", "cdp_l3", "mba", "cqm", "cqm_llc", "cqm_occup_llc", "cqm_mbm_total", "cqm_mbm_local"})
    return caps


def configure_resctrl_group(name: str, l3_mask_hex: str | None, mba_pct: int | None, pids: list[int]) -> bool:
    """Apply Intel RDT CAT (L3 bitmask) and/or MBA (% memory bandwidth) via Linux /sys/fs/resctrl."""
    if not os.path.isdir("/sys/fs/resctrl/info"):
        return False
    grp = f"/sys/fs/resctrl/{name}"
    os.makedirs(grp, exist_ok=True)
    schemata_lines = []
    if l3_mask_hex and os.path.isdir("/sys/fs/resctrl/info/L3"):
        schemata_lines.append(f"L3:0={l3_mask_hex}")
    if mba_pct is not None and os.path.isdir("/sys/fs/resctrl/info/MB"):
        schemata_lines.append(f"MB:0={mba_pct}")
    if schemata_lines:
        with open(os.path.join(grp, "schemata"), "w") as f:
            f.write("\n".join(schemata_lines) + "\n")
    for pid in pids:
        try:
            with open(os.path.join(grp, "tasks"), "w") as f:
                f.write(f"{pid}\n")
        except OSError:
            pass
    return True


def parse_perf_stat(stderr_text: str) -> dict[str, float]:
    """Parse `perf stat -x,` CSV output into numeric hardware counters."""
    metrics: dict[str, float] = {}
    for ln in stderr_text.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3 and parts[0].replace(".", "", 1).isdigit():
            val = float(parts[0])
            ev = parts[2]
            metrics[ev] = val
    if metrics.get("LLC-loads", 0) > 0 and "LLC-load-misses" in metrics:
        metrics["llc_miss_rate_pct"] = round(100.0 * metrics["LLC-load-misses"] / metrics["LLC-loads"], 3)
    if metrics.get("cycles", 0) > 0 and "instructions" in metrics:
        metrics["ipc"] = round(metrics["instructions"] / metrics["cycles"], 3)
    return metrics


def run_with_perf(cpus: list[int], duration_s: float, fn) -> tuple[dict, dict]:
    """Run fn() while recording exact hardware perf counters on `cpus`."""
    perf_bin = shutil.which("perf")
    cpu_str = ",".join(str(c) for c in cpus)
    perf_proc = None
    if perf_bin:
        events = "cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses,dTLB-load-misses"
        cmd = [perf_bin, "stat", "-x,", "-C", cpu_str, "-e", events, "--", "sleep", str(max(1, int(duration_s)))]
        perf_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    res = fn()
    hw_counters: dict = {}
    if perf_proc is not None:
        _, err = perf_proc.communicate(timeout=int(duration_s) + 30)
        hw_counters = parse_perf_stat(err)
    return res, hw_counters


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #2 Physical Server perf + Intel RDT CAT/MBA Suite")
    ap.add_argument("--check-hw", action="store_true", help="Inspect CPU topology, perf, and Intel RDT capabilities and exit")
    ap.add_argument("--n-vec", type=int, default=500_000, help="HNSW vector count (default 500k on physical server)")
    ap.add_argument("--dim", type=int, default=1024, help="Embedding dimension")
    ap.add_argument("--duration", type=float, default=15.0, help="Seconds per measurement window")
    ap.add_argument("--llama-bin", type=str, default="", help="Path to llama-server binary")
    ap.add_argument("--model", type=str, default="", help="Path to GGUF model (e.g. Qwen2.5-3B Q4_K_M)")
    args = ap.parse_args()

    caps = detect_hardware_capabilities()
    log("Detected Hardware Capabilities:\n" + json.dumps(caps, indent=2))
    if args.check_hw:
        return

    if not args.llama_bin or not args.model:
        raise SystemExit("Provide --llama-bin and --model to run full contention & RDT suite (or use --check-hw).")

    os.makedirs(OUT_DIR, exist_ok=True)
    import hnswlib

    slm_cpus = caps["recommended_slm_phys_cores"]
    ret_cpus = caps["recommended_ret_phys_cores"]
    log(f"Building {args.n_vec:,} x {args.dim} HNSW index...")
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((args.n_vec, args.dim), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    queries = rng.standard_normal((1000, args.dim), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-9

    idx = hnswlib.Index(space="cosine", dim=args.dim)
    idx.init_index(max_elements=args.n_vec, ef_construction=100, M=16)
    idx.set_num_threads(len(ret_cpus) + len(slm_cpus))
    idx.add_items(vecs, np.arange(args.n_vec, dtype=np.int64))
    idx.set_ef(64)
    del vecs

    def bench_hnsw_pinned(cpus: list[int], n_threads: int = 4) -> dict:
        cpu_set = set(cpus)
        lats: list[float] = []
        lock = threading.Lock()
        stop_t = time.perf_counter() + args.duration

        def _w(tid: int):
            os.sched_setaffinity(0, cpu_set)
            loc = []
            i = tid * 131
            while time.perf_counter() < stop_t:
                t0 = time.perf_counter()
                idx.knn_query(queries[i % len(queries)], k=10)
                loc.append((time.perf_counter() - t0) * 1e3)
                i += 1
            with lock:
                lats.extend(loc)

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(_w, i) for i in range(n_threads)]
            for f in futs:
                f.result()
        d = summarize(lats)
        d["qps"] = round(len(lats) / max(time.perf_counter() - t0, 1e-6), 2)
        return d

    results: dict = {"hardware": caps, "runs": {}}

    # G0: Retrieval alone on ret_cpus
    log("[G0] Baseline HNSW alone on disjoint physical cores...")
    r_g0, hw_g0 = run_with_perf(ret_cpus, args.duration, lambda: bench_hnsw_pinned(ret_cpus))
    results["runs"]["G0_alone"] = {"hnsw": r_g0, "perf": hw_g0}
    log(f"  G0: {r_g0} | perf={hw_g0}")

    # Launch CPU-SLM on slm_cpus for G3b, G4 (CAT), G5 (CAT+MBA)
    slm_cpuset = ",".join(str(c) for c in slm_cpus)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.dirname(args.llama_bin) + ":" + env.get("LD_LIBRARY_PATH", "")
    slm_proc = subprocess.Popen(
        ["taskset", "-c", slm_cpuset, args.llama_bin, "-m", args.model, "--host", "127.0.0.1", "--port", "8191",
         "-ngl", "0", "-t", str(len(slm_cpus)), "-tb", str(len(slm_cpus)), "-c", "4096", "-np", "1", "--no-webui"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        try:
            urllib.request.urlopen("http://127.0.0.1:8191/health", timeout=2)
            break
        except Exception:
            time.sleep(0.5)

    stop_slm = threading.Event()
    pause_gate = threading.Event()
    pause_gate.set()  # set = SLM allowed to run; clear = paused during online recall burst
    slm_toks: list[float] = []

    def _slm_driver():
        payload = json.dumps({
            "model": "local",
            "messages": [{"role": "user", "content": "Extract facts, entities, and preferences as JSON from a 6-turn engineering conversation." * 12}],
            "max_tokens": 160, "temperature": 0.0,
        }).encode()
        while not stop_slm.is_set():
            pause_gate.wait(timeout=0.5)
            if stop_slm.is_set():
                break
            try:
                req = urllib.request.Request("http://127.0.0.1:8191/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    obj = json.loads(resp.read().decode())
                    tps = (obj.get("timings") or {}).get("predicted_per_second", 0.0)
                    if tps > 0:
                        slm_toks.append(tps)
            except Exception:
                time.sleep(0.2)

    th = threading.Thread(target=_slm_driver, daemon=True)
    th.start()
    time.sleep(1.5)

    # G3b: True Disjoint Physical Cores (no RDT)
    log("[G3b] Disjoint physical cores (no RDT)...")
    slm_toks.clear()
    r_g3b, hw_g3b = run_with_perf(ret_cpus, args.duration, lambda: bench_hnsw_pinned(ret_cpus))
    results["runs"]["G3b_disjoint_phys"] = {"hnsw": r_g3b, "perf": hw_g3b, "slm_tok_s": round(st.mean(slm_toks), 2) if slm_toks else 0.0}
    log(f"  G3b: {r_g3b} | perf={hw_g3b}")

    # G4 & G5: Intel RDT CAT + MBA if available
    if caps.get("rdt_cat_l3"):
        full_mask = int(caps.get("rdt_l3_cbm_mask", "7ff"), 16)
        slm_mask = hex(0x3)[2:]  # lowest 2 L3 ways for streaming SLM weights
        ret_mask = hex(full_mask ^ 0x3)[2:]  # remaining L3 ways for HNSW/Graph retrieval
        log(f"[G4] Applying Intel RDT CAT: SLM L3={slm_mask}, Retrieval L3={ret_mask}...")
        configure_resctrl_group("slm_bg", slm_mask, None, [slm_proc.pid])
        configure_resctrl_group("ret_fg", ret_mask, None, [os.getpid()])
        slm_toks.clear()
        r_g4, hw_g4 = run_with_perf(ret_cpus, args.duration, lambda: bench_hnsw_pinned(ret_cpus))
        results["runs"]["G4_rdt_cat"] = {"hnsw": r_g4, "perf": hw_g4, "slm_tok_s": round(st.mean(slm_toks), 2) if slm_toks else 0.0}
        log(f"  G4 (CAT): {r_g4} | perf={hw_g4}")

        if caps.get("rdt_mba"):
            log("[G5] Applying Intel RDT CAT + MBA (SLM MB=30%)...")
            configure_resctrl_group("slm_bg", slm_mask, 30, [slm_proc.pid])
            slm_toks.clear()
            r_g5, hw_g5 = run_with_perf(ret_cpus, args.duration, lambda: bench_hnsw_pinned(ret_cpus))
            results["runs"]["G5_rdt_cat_mba30"] = {"hnsw": r_g5, "perf": hw_g5, "slm_tok_s": round(st.mean(slm_toks), 2) if slm_toks else 0.0}
            log(f"  G5 (CAT+MBA30): {r_g5} | perf={hw_g5}")

    # G6: Phase-Aware Black-Box Retrieval Gate (SIGSTOP/SIGCONT around active online Recall bursts, zero root / zero RDT!)
    import signal as _sig
    if caps.get("rdt_cat_l3"):
        # Restore default unrestricted resctrl group for SLM before testing pure software G6
        full_hex = caps.get("rdt_l3_cbm_mask", "7ff")
        configure_resctrl_group("slm_bg", full_hex, 100 if caps.get("rdt_mba") else None, [slm_proc.pid])

    def bench_hnsw_gated(cpus: list[int], target_qps: float = 25.0) -> dict:
        os.sched_setaffinity(0, set(cpus))
        lats: list[float] = []
        stop_t = time.perf_counter() + args.duration
        interval = 1.0 / target_qps
        next_t = time.perf_counter()
        i = 0
        while time.perf_counter() < stop_t:
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.005, next_t - now))
                continue
            t0 = time.perf_counter()
            os.kill(slm_proc.pid, _sig.SIGSTOP)
            idx.knn_query(queries[i % len(queries)], k=10)
            os.kill(slm_proc.pid, _sig.SIGCONT)
            lats.append((time.perf_counter() - t0) * 1e3)
            i += 1
            next_t += interval
        d = summarize(lats)
        d["qps"] = round(len(lats) / args.duration, 2)
        return d

    log("[G6] Phase-Aware Black-Box Retrieval Gate (SIGSTOP/SIGCONT, 25 QPS bursty arrival, zero RDT)...")
    slm_toks.clear()
    r_g6, hw_g6 = run_with_perf(ret_cpus, args.duration, lambda: bench_hnsw_gated(ret_cpus, target_qps=25.0))
    results["runs"]["G6_phase_aware_gate"] = {"hnsw": r_g6, "perf": hw_g6, "slm_tok_s": round(st.mean(slm_toks), 2) if slm_toks else 0.0}
    log(f"  G6 (Phase Gate): {r_g6} | perf={hw_g6} | slm_tok_s={results['runs']['G6_phase_aware_gate']['slm_tok_s']}")

    stop_slm.set()
    try:
        os.kill(slm_proc.pid, _sig.SIGCONT)
    except ProcessLookupError:
        pass
    slm_proc.terminate()
    th.join(timeout=5)
    out_path = os.path.join(OUT_DIR, "results.json")
    json.dump(results, open(out_path, "w"), indent=2)
    log(f"DONE. Saved to {out_path}")


if __name__ == "__main__":
    main()
