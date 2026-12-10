"""Full-machine 5-subsystem hardware supplement:
  1. Host DRAM bandwidth (STREAM-style C/OpenMP copy & triad on 512 MB buffers > LLC)
  2. Loopback TCP/socket throughput & RTT (1 KB, 64 KB, 1 MB payloads)
  3. CPU PMU probe (`perf stat` availability in container)
  4. Per-process CPU user/sys split, voluntary/involuntary context switches, thread counts,
     and `/proc/net/dev` loopback traffic during live rag-pg & mem0-pg turns.

Usage:
  python bench/hw_full_prof.py --out results/colab/L4/hw_full_prof --turns 10
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import workloads  # noqa: E402
from bench.systems import make  # noqa: E402
from bench.systems.base import default_cfg  # noqa: E402


STREAM_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    size_t n = 67108864; // 64M doubles = 512 MB per array (> LLC)
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    omp_set_num_threads(threads);
    double *a = (double *)aligned_alloc(64, n * sizeof(double));
    double *b = (double *)aligned_alloc(64, n * sizeof(double));
    double *c = (double *)aligned_alloc(64, n * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }

    double best_copy = 1e9, best_triad = 1e9;
    double scalar = 3.0;
    for (int r = 0; r < 5; r++) {
        double t0 = now_s();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) c[i] = a[i];
        double dt = now_s() - t0;
        if (dt < best_copy) best_copy = dt;

        t0 = now_s();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) a[i] = b[i] + scalar * c[i];
        dt = now_s() - t0;
        if (dt < best_triad) best_triad = dt;
    }
    double copy_gbps = (2.0 * n * sizeof(double) / 1e9) / best_copy;
    double triad_gbps = (3.0 * n * sizeof(double) / 1e9) / best_triad;
    printf("{\"threads\": %d, \"array_mb\": %.1f, \"copy_gbps\": %.2f, \"triad_gbps\": %.2f}\n",
           threads, (n * sizeof(double)) / 1e6, copy_gbps, triad_gbps);
    free(a); free(b); free(c);
    return 0;
}
"""


def bench_dram_bw() -> list[dict]:
    out = []
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "stream.c")
        exe = os.path.join(td, "stream")
        open(src, "w").write(STREAM_C)
        r = subprocess.run(["gcc", "-O3", "-fopenmp", src, "-o", exe], capture_output=True, text=True)
        if r.returncode != 0:
            return [{"error": r.stderr[-300:]}]
        nproc = os.cpu_count() or 4
        for th in sorted({1, min(4, nproc), nproc}):
            p = subprocess.run([exe, str(th)], capture_output=True, text=True, timeout=60)
            if p.returncode == 0 and p.stdout.strip():
                out.append(json.loads(p.stdout.strip()))
    return out


def bench_loopback() -> dict:
    # 1. TCP ping-pong RTT for 1 KB, 64 KB, 1 MB
    rtts = {}
    for sz in (1024, 65536, 1048576):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        reps = 200 if sz <= 65536 else 50

        def echo():
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for _ in range(reps):
                buf = bytearray()
                while len(buf) < sz:
                    chunk = conn.recv(min(65536, sz - len(buf)))
                    if not chunk:
                        break
                    buf.extend(chunk)
                conn.sendall(b"ok")
            conn.close()
            srv.close()

        t = threading.Thread(target=echo, daemon=True)
        t.start()
        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        cli.connect(("127.0.0.1", port))
        payload = b"x" * sz
        xs = []
        for _ in range(reps):
            t0 = time.perf_counter()
            cli.sendall(payload)
            cli.recv(2)
            xs.append((time.perf_counter() - t0) * 1e6)  # us
        cli.close()
        t.join(timeout=5)
        xs.sort()
        rtts[str(sz)] = {
            "p50_us": round(xs[len(xs) // 2], 1),
            "p95_us": round(xs[int(len(xs) * 0.95)], 1),
            "eff_gbps": round((sz / 1e9) / (xs[len(xs) // 2] / 1e6), 2),
        }

    # 2. Bulk TCP stream throughput (256 MB)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    total_bytes = 256 * 1024 * 1024

    def sink():
        conn, _ = srv.accept()
        rem = total_bytes
        while rem > 0:
            data = conn.recv(min(262144, rem))
            if not data:
                break
            rem -= len(data)
        conn.close()
        srv.close()

    t = threading.Thread(target=sink, daemon=True)
    t.start()
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.connect(("127.0.0.1", port))
    chunk = b"y" * 262144
    t0 = time.perf_counter()
    for _ in range(total_bytes // len(chunk)):
        cli.sendall(chunk)
    cli.close()
    t.join(timeout=10)
    dt = time.perf_counter() - t0
    return {"rtt": rtts, "bulk_256mb_gbps": round((total_bytes / 1e9) / dt, 2)}


def probe_perf() -> dict:
    if not shutil.which("perf"):
        return {"available": False, "reason": "perf binary not installed"}
    r = subprocess.run(
        ["perf", "stat", "-e", "cycles,instructions,cache-misses", "--", "python3", "-c", "sum(range(1000000))"],
        capture_output=True, text=True, timeout=15,
    )
    return {
        "available": r.returncode == 0 and ("not supported" not in r.stderr.lower()) and ("permission" not in r.stderr.lower()),
        "rc": r.returncode,
        "stderr": r.stderr[-400:],
    }


def read_lo_net() -> dict:
    for line in open("/proc/net/dev"):
        if line.strip().startswith("lo:"):
            parts = line.split(":")[1].split()
            return {"rx_bytes": int(parts[0]), "rx_pkts": int(parts[1]), "tx_bytes": int(parts[8]), "tx_pkts": int(parts[9])}
    return {"rx_bytes": 0, "rx_pkts": 0, "tx_bytes": 0, "tx_pkts": 0}


def read_proc_groups() -> dict:
    import psutil
    groups = {"llm_server": [], "embed_server": [], "proxy": [], "postgres": [], "qdrant": [], "harness": []}
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline", "name"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            pid = p.info["pid"]
            if pid == me:
                groups["harness"].append(pid)
            elif "llama-server" in cmd and "--port 8000" in cmd:
                groups["llm_server"].append(pid)
            elif "llama-server" in cmd and "--port 8001" in cmd:
                groups["embed_server"].append(pid)
            elif "memprof.llm_proxy" in cmd:
                groups["proxy"].append(pid)
            elif "postgres" in cmd:
                groups["postgres"].append(pid)
            elif "qdrant" in cmd:
                groups["qdrant"].append(pid)
        except Exception:
            pass

    clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    snap = {}
    for g, pids in groups.items():
        ut = st_t = vol = nonvol = thr = rss = 0
        for pid in pids:
            try:
                stat = open(f"/proc/{pid}/stat").read()
                rest = stat[stat.rfind(")") + 2:].split()
                ut += int(rest[11]) / clk
                st_t += int(rest[12]) / clk
                for ln in open(f"/proc/{pid}/status"):
                    if ln.startswith("voluntary_ctxt_switches:"):
                        vol += int(ln.split()[1])
                    elif ln.startswith("nonvoluntary_ctxt_switches:"):
                        nonvol += int(ln.split()[1])
                    elif ln.startswith("Threads:"):
                        thr += int(ln.split()[1])
                    elif ln.startswith("VmRSS:"):
                        rss += int(ln.split()[1]) / 1024.0  # MB
            except Exception:
                pass
        snap[g] = {"user_s": ut, "sys_s": st_t, "vol_cs": vol, "nonvol_cs": nonvol, "threads": thr, "rss_mb": round(rss, 1)}
    return snap


def bench_live_cpu_comm(system: str, turns: int, out_dir: str) -> dict:
    data = os.environ.get("LOCOMO", os.path.expanduser("~/locomo/data/locomo10.json"))
    _, trs, _ = workloads.load("locomo", data, 0, turns)
    cfg = default_cfg()
    sdir = os.path.join(out_dir, f"_tmp_{system}")
    shutil.rmtree(sdir, ignore_errors=True)
    os.makedirs(sdir)
    sysm = make(system, cfg, sdir)
    sysm.start()

    lo0 = read_lo_net()
    pr0 = read_proc_groups()
    t0 = time.perf_counter()
    for tr in trs:
        dt = workloads.parse_date(tr.get("date"))
        sysm.search(tr["text"], "u0", 10)
        sysm.add([{"role": "user", "content": tr["text"]}], "u0", dt)
    wall_s = time.perf_counter() - t0
    lo1 = read_lo_net()
    pr1 = read_proc_groups()
    sysm.stop()
    shutil.rmtree(sdir, ignore_errors=True)

    procs_delta = {}
    for g in pr1:
        a, b = pr0[g], pr1[g]
        procs_delta[g] = {
            "user_s": round(max(0.0, b["user_s"] - a["user_s"]), 3),
            "sys_s": round(max(0.0, b["sys_s"] - a["sys_s"]), 3),
            "vol_cs": max(0, b["vol_cs"] - a["vol_cs"]),
            "nonvol_cs": max(0, b["nonvol_cs"] - a["nonvol_cs"]),
            "threads": b["threads"],
            "rss_mb": b["rss_mb"],
        }
    return {
        "system": system,
        "turns": len(trs),
        "wall_s": round(wall_s, 2),
        "loopback_delta": {
            "rx_mb": round((lo1["rx_bytes"] - lo0["rx_bytes"]) / 1e6, 2),
            "tx_mb": round((lo1["tx_bytes"] - lo0["tx_bytes"]) / 1e6, 2),
            "rx_pkts": lo1["rx_pkts"] - lo0["rx_pkts"],
            "tx_pkts": lo1["tx_pkts"] - lo0["tx_pkts"],
            "mb_per_turn": round(((lo1["rx_bytes"] - lo0["rx_bytes"]) / 1e6) / max(1, len(trs)), 3),
            "pkts_per_turn": round((lo1["rx_pkts"] - lo0["rx_pkts"]) / max(1, len(trs)), 1),
        },
        "procs_delta": procs_delta,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("[1/4] Host DRAM bandwidth (STREAM)...", flush=True)
    dram = bench_dram_bw()
    print("  DRAM:", dram, flush=True)

    print("[2/4] Loopback TCP RTT & throughput...", flush=True)
    net = bench_loopback()
    print("  Loopback:", net, flush=True)

    print("[3/4] CPU PMU (perf stat) probe...", flush=True)
    perf = probe_perf()
    print("  perf:", perf, flush=True)

    print("[4/4] Live CPU user/sys, context switches & loopback traffic...", flush=True)
    live = {}
    for s in ("rag-pg", "mem0-pg"):
        live[s] = bench_live_cpu_comm(s, a.turns, a.out)
        print(f"  live {s}: wall={live[s]['wall_s']}s lo={live[s]['loopback_delta']}", flush=True)

    res = {"dram_bw": dram, "loopback_net": net, "perf_probe": perf, "live_cpu_comm": live}
    json.dump(res, open(os.path.join(a.out, "hw_full_prof.json"), "w"), indent=1)
    print("Saved ->", os.path.join(a.out, "hw_full_prof.json"), flush=True)


if __name__ == "__main__":
    main()
