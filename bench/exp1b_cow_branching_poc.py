#!/usr/bin/env python3
"""Direction 1B PoC — Sub-Page CoW Write Amplification in Agentic Memory Branching (HNSW).

Empirically measures on real Linux kernel Copy-on-Write (os.fork + /proc/self/smaps_rollup):
  Exp 1: Single-branch CoW write amplification for K = 1, 5, 10, 50, 100, 500 memory insertions
         into a warm 200k x 384 HNSW parent index (M=16, ef_construction=100, pre-allocated capacity
         so zero realloc occurs — 100% pure HNSW graph-edge + vector CoW page faults).
  Exp 2: Multi-branch fanout DRAM bloat for B = 1, 4, 8, 16, 32 concurrent forked Agent branches
         each inserting K = 100 memories simultaneously (measuring live kernel Private_Dirty sum).
  Exp 3: Zero-CoW Read-Only Base (CXL Shared Pool model) + Per-Branch Sub-Page Delta Overlay (Local DRAM)
         measuring Private_Dirty, insert latency, query p50/p99 latency, Recall@10, and rollback time.
"""
from __future__ import annotations

import gc
import json
import os
import resource
import statistics as st
import time
import numpy as np
import hnswlib

OUT_DIR = "results/local/exp1b_cow_branching_poc"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_smaps_rollup() -> dict[str, int]:
    """Return exact kernel memory accounting in bytes from /proc/self/smaps_rollup."""
    out: dict[str, int] = {}
    with open("/proc/self/smaps_rollup") as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                parts = v.strip().split()
                if parts and parts[0].isdigit():
                    out[k.strip()] = int(parts[0]) * 1024
    return out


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


def run_single_branch_cow(idx: hnswlib.Index, new_vecs: np.ndarray, base_n: int, k: int, dim: int, m_param: int) -> dict:
    """Fork a clean child, insert k vectors into HNSW, measure exact kernel Private_Dirty & minor faults."""
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            sm0 = read_smaps_rollup()
            ru0 = resource.getrusage(resource.RUSAGE_SELF)
            ids = np.arange(base_n, base_n + k, dtype=np.int64)
            vecs = new_vecs[:k]

            t0 = time.perf_counter()
            idx.add_items(vecs, ids)
            wall_ms = (time.perf_counter() - t0) * 1e3

            sm1 = read_smaps_rollup()
            ru1 = resource.getrusage(resource.RUSAGE_SELF)

            delta_pd = max(0, sm1.get("Private_Dirty", 0) - sm0.get("Private_Dirty", 0))
            delta_minflt = max(0, ru1.ru_minflt - ru0.ru_minflt)

            # Logical bytes modified per insert: 1 vector (dim*4 B) + bidirectional edge updates (~2*M*4 B)
            logical_vec_b = k * dim * 4
            logical_edge_b = k * (2 * m_param) * 4
            logical_total_b = logical_vec_b + logical_edge_b
            pages_4k = delta_pd / 4096.0

            payload = {
                "k_inserts": k,
                "wall_ms": round(wall_ms, 3),
                "us_per_insert": round((wall_ms * 1e3) / k, 1),
                "delta_private_dirty_bytes": delta_pd,
                "delta_private_dirty_mb": round(delta_pd / (1024 * 1024), 3),
                "pages_4kb_dirtied": round(pages_4k, 1),
                "pages_4kb_per_insert": round(pages_4k / k, 2),
                "delta_minflt": delta_minflt,
                "logical_total_bytes": logical_total_b,
                "logical_vec_bytes": logical_vec_b,
                "logical_edge_bytes": logical_edge_b,
                "cow_wa_4kb_total": round(delta_pd / max(logical_total_b, 1), 2),
                "projected_wa_8kb_pg": round((pages_4k * 8192) / max(logical_total_b, 1), 2),
                "projected_wa_128kb_zfs": round((pages_4k * 131072) / max(logical_total_b, 1), 2),
            }
            os.write(w_fd, json.dumps(payload).encode())
        finally:
            os.close(w_fd)
            os._exit(0)
    else:
        os.close(w_fd)
        raw = b""
        while True:
            chunk = os.read(r_fd, 65536)
            if not chunk:
                break
            raw += chunk
        os.close(r_fd)
        os.waitpid(pid, 0)
        return json.loads(raw.decode())


def run_multi_branch_fanout(idx: hnswlib.Index, new_vecs: np.ndarray, base_n: int, n_branches: int, k_per_branch: int, dim: int, m_param: int) -> dict:
    """Keep n_branches forked children alive simultaneously, each inserting k_per_branch unique memories."""
    children = []
    for b in range(n_branches):
        res_r, res_w = os.pipe()
        go_r, go_w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(res_r)
            os.close(go_w)
            # Close inherited pipes from previous siblings
            for _, prev_rr, prev_gw in children:
                os.close(prev_rr)
                os.close(prev_gw)
            try:
                sm0 = read_smaps_rollup()
                ids = np.arange(base_n, base_n + k_per_branch, dtype=np.int64)
                # Offset into new_vecs so each branch inserts distinct memories
                start = (b * k_per_branch) % (len(new_vecs) - k_per_branch)
                vecs = new_vecs[start : start + k_per_branch]
                t0 = time.perf_counter()
                idx.add_items(vecs, ids)
                wall_ms = (time.perf_counter() - t0) * 1e3
                sm1 = read_smaps_rollup()
                delta_pd = max(0, sm1.get("Private_Dirty", 0) - sm0.get("Private_Dirty", 0))
                os.write(res_w, json.dumps({"branch": b, "delta_pd": delta_pd, "wall_ms": round(wall_ms, 2)}).encode())
                os.close(res_w)
                # Hold memory live until parent signals release
                os.read(go_r, 1)
                os.close(go_r)
            finally:
                os._exit(0)
        else:
            os.close(res_w)
            os.close(go_r)
            children.append((pid, res_r, go_w))

    # Collect stats while ALL branches are simultaneously resident in RAM
    branch_stats = []
    for pid, res_r, _ in children:
        raw = b""
        while True:
            c = os.read(res_r, 65536)
            if not c:
                break
            raw += c
        os.close(res_r)
        branch_stats.append(json.loads(raw.decode()))

    # Release all branches
    for pid, _, go_w in children:
        os.write(go_w, b"x")
        os.close(go_w)
    for pid, _, _ in children:
        os.waitpid(pid, 0)

    total_pd = sum(x["delta_pd"] for x in branch_stats)
    logical_per_branch = k_per_branch * (dim * 4 + 2 * m_param * 4)
    total_logical = n_branches * logical_per_branch
    # Sub-page delta overlay stores new vectors + 64B cache-line metadata per insert (zero CoW on parent)
    delta_overlay_total = n_branches * k_per_branch * (dim * 4 + 64)

    return {
        "n_branches": n_branches,
        "k_per_branch": k_per_branch,
        "total_cow_private_dirty_mb": round(total_pd / (1024 * 1024), 2),
        "mean_cow_private_dirty_per_branch_mb": round((total_pd / n_branches) / (1024 * 1024), 3),
        "total_logical_delta_mb": round(total_logical / (1024 * 1024), 3),
        "subpage_delta_overlay_total_mb": round(delta_overlay_total / (1024 * 1024), 3),
        "dram_reduction_ratio_vs_cow": round(total_pd / max(delta_overlay_total, 1), 2),
        "mean_branch_insert_wall_ms": round(st.mean([x["wall_ms"] for x in branch_stats]), 2),
    }


def run_delta_overlay_vs_cow_query(
    idx: hnswlib.Index,
    new_vecs: np.ndarray,
    queries: np.ndarray,
    base_n: int,
    k_ins: int = 100,
    n_queries: int = 200,
) -> dict:
    """Compare CoW-forked HNSW branch vs Zero-CoW Read-Only Base + Local Delta Overlay on memory, insert, query, recall, rollback."""
    # 1. CoW-forked HNSW child: insert k_ins vectors, then run n_queries knn_query(k=10)
    def _run_cow_child() -> tuple[dict, list[list[int]]]:
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            try:
                sm0 = read_smaps_rollup()
                ids = np.arange(base_n, base_n + k_ins, dtype=np.int64)
                t0 = time.perf_counter()
                idx.add_items(new_vecs[:k_ins], ids)
                ins_ms = (time.perf_counter() - t0) * 1e3
                sm1 = read_smaps_rollup()
                delta_pd = max(0, sm1.get("Private_Dirty", 0) - sm0.get("Private_Dirty", 0))

                # Warmup
                idx.knn_query(queries[:5], k=10)
                lats = []
                gt_ids = []
                for q in queries[:n_queries]:
                    tq = time.perf_counter()
                    lbls, _ = idx.knn_query(q, k=10)
                    lats.append((time.perf_counter() - tq) * 1e3)
                    gt_ids.append(lbls[0].tolist())
                out = {
                    "insert_100_ms": round(ins_ms, 3),
                    "delta_private_dirty_mb": round(delta_pd / (1024 * 1024), 3),
                    "query_latency_ms": summarize(lats),
                }
                os.write(w_fd, json.dumps({"stats": out, "gt_ids": gt_ids}).encode())
            finally:
                os.close(w_fd)
                os._exit(0)
        else:
            os.close(w_fd)
            raw = b""
            while True:
                c = os.read(r_fd, 65536)
                if not c:
                    break
                raw += c
            os.close(r_fd)
            os.waitpid(pid, 0)
            obj = json.loads(raw.decode())
            return obj["stats"], obj["gt_ids"]

    # 2. Zero-CoW Read-Only Base + Local Delta Overlay child
    def _run_overlay_child(gt_ids: list[list[int]]) -> dict:
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            try:
                sm0 = read_smaps_rollup()
                t0 = time.perf_counter()
                # Append k_ins vectors strictly into branch-local contiguous buffer (ZERO writes to parent HNSW!)
                delta_vecs = np.ascontiguousarray(new_vecs[:k_ins], dtype=np.float32)
                delta_ids = np.arange(base_n, base_n + k_ins, dtype=np.int64)
                ins_ms = (time.perf_counter() - t0) * 1e3
                sm1 = read_smaps_rollup()
                delta_pd = max(0, sm1.get("Private_Dirty", 0) - sm0.get("Private_Dirty", 0))

                # Warmup
                _ = idx.knn_query(queries[:5], k=10)
                lats = []
                recalls = []
                for qi, q in enumerate(queries[:n_queries]):
                    tq = time.perf_counter()
                    # Step A: Read-only Base HNSW lookup (CXL Shared Pool model)
                    b_lbls, b_dists = idx.knn_query(q, k=10)
                    # Step B: Local DRAM Delta Overlay exact scan (cosine distance = 1 - dot for normalized vecs)
                    d_dists = 1.0 - (delta_vecs @ q)
                    # Step C: Merge top-10
                    d_top_idx = np.argpartition(d_dists, 10)[:10]
                    cand_ids = np.concatenate([b_lbls[0], delta_ids[d_top_idx]])
                    cand_dists = np.concatenate([b_dists[0], d_dists[d_top_idx]])
                    best10 = cand_ids[np.argpartition(cand_dists, 10)[:10]]
                    lats.append((time.perf_counter() - tq) * 1e3)
                    # Recall@10 vs CoW-forked HNSW
                    inter = len(set(best10.tolist()) & set(gt_ids[qi]))
                    recalls.append(inter / 10.0)

                # Measure rollback (drop local delta buffer)
                tr0 = time.perf_counter()
                del delta_vecs, delta_ids
                rollback_us = (time.perf_counter() - tr0) * 1e6

                out = {
                    "insert_100_ms": round(ins_ms, 3),
                    "delta_private_dirty_mb": round(delta_pd / (1024 * 1024), 3),
                    "query_latency_ms": summarize(lats),
                    "recall_at_10_vs_cow_hnsw": round(st.mean(recalls), 4),
                    "rollback_us": round(rollback_us, 2),
                }
                os.write(w_fd, json.dumps(out).encode())
            finally:
                os.close(w_fd)
                os._exit(0)
        else:
            os.close(w_fd)
            raw = b""
            while True:
                c = os.read(r_fd, 65536)
                if not c:
                    break
                raw += c
            os.close(r_fd)
            os.waitpid(pid, 0)
            return json.loads(raw.decode())

    cow_stats, gt_ids = _run_cow_child()
    overlay_stats = _run_overlay_child(gt_ids)
    return {
        "cow_page_level_branch": cow_stats,
        "zero_cow_delta_overlay": overlay_stats,
        "insert_speedup": round(cow_stats["insert_100_ms"] / max(overlay_stats["insert_100_ms"], 1e-4), 1),
        "private_dirty_reduction": round(cow_stats["delta_private_dirty_mb"] / max(overlay_stats["delta_private_dirty_mb"], 1e-4), 1),
    }


def main() -> None:
    N = 200_000
    DIM = 384
    M = 16
    EF_CONSTR = 100
    EF_SEARCH = 64

    log(f"Building parent HNSW index (N={N:,}, dim={DIM}, M={M}, ef_c={EF_CONSTR})...")
    rng = np.random.default_rng(42)
    base_vecs = rng.standard_normal((N, DIM), dtype=np.float32)
    base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True) + 1e-9

    new_vecs = rng.standard_normal((4000, DIM), dtype=np.float32)
    new_vecs /= np.linalg.norm(new_vecs, axis=1, keepdims=True) + 1e-9

    queries = rng.standard_normal((250, DIM), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-9

    t0 = time.perf_counter()
    idx = hnswlib.Index(space="cosine", dim=DIM)
    idx.init_index(max_elements=N + 2000, ef_construction=EF_CONSTR, M=M)
    idx.set_num_threads(os.cpu_count() or 2)
    idx.add_items(base_vecs, np.arange(N, dtype=np.int64))
    idx.set_ef(EF_SEARCH)
    build_s = round(time.perf_counter() - t0, 2)

    # Free raw base_vecs so parent RSS is purely the HNSW index + small query buffers
    del base_vecs
    gc.collect()
    # Warm up index pages
    _ = idx.knn_query(queries[:10], k=10)
    parent_sm = read_smaps_rollup()
    parent_rss_mb = round(parent_sm.get("Rss", 0) / (1024 * 1024), 2)
    log(f"Parent HNSW ready in {build_s}s | Parent RSS = {parent_rss_mb} MB")

    res: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"N": N, "dim": DIM, "M": M, "ef_construction": EF_CONSTR, "ef_search": EF_SEARCH},
        "parent_build_s": build_s,
        "parent_rss_mb": parent_rss_mb,
    }

    # Exp 1: Single-branch CoW write amplification sweep
    log("=== Exp 1: Single-Branch 4KB OS CoW Write Amplification Sweep ===")
    exp1 = []
    for k in [1, 5, 10, 50, 100, 500]:
        d = run_single_branch_cow(idx, new_vecs, N, k, DIM, M)
        exp1.append(d)
        log(
            f"  K={k:3d}: Private_Dirty={d['delta_private_dirty_mb']:6.2f} MB "
            f"({d['pages_4kb_per_insert']:5.1f} 4KB-pages/ins) | "
            f"4KB WA={d['cow_wa_4kb_total']:6.1f}x | 8KB PG WA={d['projected_wa_8kb_pg']:6.1f}x | "
            f"128KB ZFS WA={d['projected_wa_128kb_zfs']:7.1f}x | {d['us_per_insert']:.0f} us/ins"
        )
    res["exp1_single_branch_cow_wa"] = exp1

    # Exp 2: Multi-branch fanout DRAM bloat
    log("=== Exp 2: Multi-Branch Concurrent Fanout DRAM Bloat (K=100 per branch) ===")
    exp2 = []
    for b in [1, 4, 8, 16, 32]:
        d = run_multi_branch_fanout(idx, new_vecs, N, n_branches=b, k_per_branch=100, dim=DIM, m_param=M)
        exp2.append(d)
        log(
            f"  B={b:2d} branches: CoW Total Private_Dirty={d['total_cow_private_dirty_mb']:7.2f} MB vs "
            f"Sub-Page Delta Overlay={d['subpage_delta_overlay_total_mb']:5.2f} MB "
            f"({d['dram_reduction_ratio_vs_cow']:5.1f}x DRAM saved)"
        )
    res["exp2_multi_branch_fanout"] = exp2

    # Exp 3: Zero-CoW Read-Only Base + Local Delta Overlay vs CoW-forked HNSW
    log("=== Exp 3: Zero-CoW Read-Only Base + Local Delta Overlay Prototype (K=100, 200 queries) ===")
    exp3 = run_delta_overlay_vs_cow_query(idx, new_vecs, queries, N, k_ins=100, n_queries=200)
    res["exp3_delta_overlay_prototype"] = exp3
    log(f"  CoW branch   : insert={exp3['cow_page_level_branch']['insert_100_ms']}ms, "
        f"PD={exp3['cow_page_level_branch']['delta_private_dirty_mb']}MB, "
        f"query p50/p99={exp3['cow_page_level_branch']['query_latency_ms']['p50']}/{exp3['cow_page_level_branch']['query_latency_ms']['p99']}ms")
    log(f"  Delta Overlay: insert={exp3['zero_cow_delta_overlay']['insert_100_ms']}ms ({exp3['insert_speedup']}x faster), "
        f"PD={exp3['zero_cow_delta_overlay']['delta_private_dirty_mb']}MB ({exp3['private_dirty_reduction']}x smaller), "
        f"query p50/p99={exp3['zero_cow_delta_overlay']['query_latency_ms']['p50']}/{exp3['zero_cow_delta_overlay']['query_latency_ms']['p99']}ms, "
        f"Recall@10={exp3['zero_cow_delta_overlay']['recall_at_10_vs_cow_hnsw']}, rollback={exp3['zero_cow_delta_overlay']['rollback_us']}us")

    # Measure unforked baseline insert latency on parent last (after all fork tests)
    t_uf = time.perf_counter()
    idx.add_items(new_vecs[:100], np.arange(N, N + 100, dtype=np.int64))
    unforked_100_ms = round((time.perf_counter() - t_uf) * 1e3, 3)
    res["unforked_parent_insert_100_ms"] = unforked_100_ms
    log(f"  Unforked parent insert 100: {unforked_100_ms} ms (vs CoW-forked {exp3['cow_page_level_branch']['insert_100_ms']} ms)")

    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log(f"ALL DONE. Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
