"""Access-pattern, locality, reuse-distance, and mutation/churn profiler for Agent Memory Systems.

Measures hardware-relevant memory-hierarchy properties (independent of single-GPU contention):
  1. Item & token reuse ratio across turns (what fraction of retrieved context is repeatedly re-prefilled?)
  2. Zipf / hot-set concentration (top 1% / 5% / 10% / 20% of memory items share of retrievals)
  3. Reuse-distance distribution (turns between consecutive accesses of the same memory ID)
  4. LRU cache hit-rate curve across cache capacities (C = 10..1000 items -> HBM vs Host-DRAM sizing)
  5. Why naive prefix caching fails: consecutive-turn exact prefix match vs. unordered set overlap
  6. Semantic mutation / KV churn (mem0 ADD/UPDATE/DELETE events -> reads before invalidation)

Usage:
  python bench/access_pattern_prof.py --system rag-pg --dataset longmemeval --items 70,233,366,0,1 --out results/colab/L4/access_rag-pg_lme5
  python bench/access_pattern_prof.py --system mem0-pg --dataset longmemeval --items 70 --turns 120 --out results/colab/L4/access_mem0-pg_lme1
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import statistics as st
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import workloads  # noqa: E402
from bench.systems import make  # noqa: E402
from bench.systems.base import default_cfg  # noqa: E402


def _tok_est(text: str) -> int:
    # Fast, deterministic ~4 chars/token approximation when tokenizer isn't invoked per item
    return max(1, (len(text) + 3) // 4)


def _item_id(m: dict) -> str:
    if isinstance(m, dict):
        if m.get("id"):
            return str(m["id"])
        txt = m.get("memory") or m.get("text") or str(m)
    else:
        txt = str(m)
    return hashlib.md5(txt.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _item_text(m) -> str:
    if isinstance(m, dict):
        return str(m.get("memory") or m.get("text") or m)
    return str(m)


def _lru_curve(turn_logs: list[list[tuple[str, int]]], caps: list[int]) -> dict:
    out = {}
    for cap in caps:
        cache: collections.OrderedDict[str, int] = collections.OrderedDict()
        tot_items = hit_items = 0
        tot_toks = hit_toks = 0
        for items in turn_logs:
            for mid, toks in items:
                tot_items += 1
                tot_toks += toks
                if mid in cache:
                    hit_items += 1
                    hit_toks += toks
                    cache.move_to_end(mid)
                else:
                    cache[mid] = toks
                    if len(cache) > cap:
                        cache.popitem(last=False)
        out[str(cap)] = {
            "item_hit_rate": round(hit_items / max(1, tot_items), 4),
            "token_hit_rate": round(hit_toks / max(1, tot_toks), 4),
        }
    return out


def analyze_trace(turn_logs: list[list[tuple[str, int]]], store_size_final: int, mutations: dict) -> dict:
    counts: collections.Counter[str] = collections.Counter()
    last_seen: dict[str, int] = {}
    reuse_dists: list[int] = []
    tot_items = reuse_items = 0
    tot_toks = reuse_toks = 0

    prev_ids: list[str] = []
    prev_toks: list[int] = []
    exact_prefix_item_ratios: list[float] = []
    exact_prefix_tok_ratios: list[float] = []
    consec_set_item_ratios: list[float] = []
    consec_set_tok_ratios: list[float] = []

    ws_windows = {10: [], 25: [], 50: []}
    recent_turns: list[set[str]] = []

    for t_idx, items in enumerate(turn_logs):
        cur_ids = [mid for mid, _ in items]
        cur_toks = [toks for _, toks in items]
        cur_set = set(cur_ids)
        recent_turns.append(cur_set)
        for w in ws_windows:
            if t_idx + 1 >= w:
                union = set().union(*recent_turns[-w:])
                ws_windows[w].append(len(union))

        # Consecutive-turn prefix match vs unordered set overlap
        if t_idx > 0 and cur_ids:
            pref_n = 0
            pref_t = 0
            for a, b, tk in zip(prev_ids, cur_ids, cur_toks):
                if a == b:
                    pref_n += 1
                    pref_t += tk
                else:
                    break
            prev_set = set(prev_ids)
            set_n = sum(1 for a in cur_ids if a in prev_set)
            set_t = sum(tk for a, tk in zip(cur_ids, cur_toks) if a in prev_set)
            sum_t = max(1, sum(cur_toks))
            exact_prefix_item_ratios.append(pref_n / len(cur_ids))
            exact_prefix_tok_ratios.append(pref_t / sum_t)
            consec_set_item_ratios.append(set_n / len(cur_ids))
            consec_set_tok_ratios.append(set_t / sum_t)

        # Global reuse & reuse distance
        for mid, toks in items:
            tot_items += 1
            tot_toks += toks
            if mid in last_seen:
                reuse_items += 1
                reuse_toks += toks
                reuse_dists.append(t_idx - last_seen[mid])
            last_seen[mid] = t_idx
            counts[mid] += 1

        prev_ids, prev_toks = cur_ids, cur_toks

    uniq_ret = len(counts)
    sorted_freqs = [c for _, c in counts.most_common()]

    def top_pct_share(pct: float) -> float:
        if not sorted_freqs or tot_items == 0:
            return 0.0
        k = max(1, int(round(len(sorted_freqs) * pct)))
        return round(sum(sorted_freqs[:k]) / tot_items, 4)

    rd_sorted = sorted(reuse_dists)
    def pct(xs, p):
        return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else None

    return {
        "n_turns": len(turn_logs),
        "store_size_final": store_size_final,
        "total_retrieved_slots": tot_items,
        "total_retrieved_tokens": tot_toks,
        "mean_retrieved_tokens_per_turn": round(tot_toks / max(1, len(turn_logs)), 1),
        "unique_items_retrieved": uniq_ret,
        "item_reuse_rate": round(reuse_items / max(1, tot_items), 4),
        "token_reuse_rate": round(reuse_toks / max(1, tot_toks), 4),
        "hot_concentration": {
            "top_1pct_share": top_pct_share(0.01),
            "top_5pct_share": top_pct_share(0.05),
            "top_10pct_share": top_pct_share(0.10),
            "top_20pct_share": top_pct_share(0.20),
        },
        "reuse_distance_turns": {
            "count": len(rd_sorted),
            "p25": pct(rd_sorted, 0.25),
            "p50": pct(rd_sorted, 0.50),
            "p75": pct(rd_sorted, 0.75),
            "p90": pct(rd_sorted, 0.90),
            "p95": pct(rd_sorted, 0.95),
            "mean": round(st.mean(rd_sorted), 2) if rd_sorted else None,
        },
        "prefix_vs_set_consecutive": {
            "exact_prefix_item_match": round(st.mean(exact_prefix_item_ratios), 4) if exact_prefix_item_ratios else 0.0,
            "exact_prefix_token_match": round(st.mean(exact_prefix_tok_ratios), 4) if exact_prefix_tok_ratios else 0.0,
            "unordered_set_item_overlap": round(st.mean(consec_set_item_ratios), 4) if consec_set_item_ratios else 0.0,
            "unordered_set_token_overlap": round(st.mean(consec_set_tok_ratios), 4) if consec_set_tok_ratios else 0.0,
        },
        "lru_cache_curve": _lru_curve(turn_logs, [10, 25, 50, 100, 250, 500, 1000]),
        "working_set_mean_unique": {str(w): (round(st.mean(v), 1) if v else 0.0) for w, v in ws_windows.items()},
        "mutations": mutations,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["rag-pg", "mem0-pg", "mem0-qdrant", "mem0-local"])
    ap.add_argument("--dataset", default="longmemeval", choices=["locomo", "longmemeval"])
    ap.add_argument("--data", default="")
    ap.add_argument("--items", default="70,233,366,0,1", help="comma list of items/conversations concatenated into one long bank")
    ap.add_argument("--turns", type=int, default=0, help="max total turns across items (0 = all)")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = a.data or (
        os.environ.get("LONGMEMEVAL", os.path.expanduser("~/longmemeval/longmemeval_s_cleaned.json"))
        if a.dataset == "longmemeval"
        else os.environ.get("LOCOMO", os.path.expanduser("~/locomo/data/locomo10.json"))
    )
    out = os.path.abspath(a.out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)

    all_turns = []
    for it in [int(x) for x in a.items.split(",") if x.strip()]:
        _, turns, _ = workloads.load(a.dataset, data, it, 0)
        all_turns.extend(turns)
    if a.turns > 0:
        all_turns = all_turns[: a.turns]

    cfg = default_cfg()
    sysm = make(a.system, cfg, out)
    sysm.start()

    # Hook mem0.Memory.add to capture ADD / UPDATE / DELETE / NONE mutation events
    mut_counts: collections.Counter[str] = collections.Counter()
    mutated_ids: set[str] = set()
    retrieved_before_mut: set[str] = set()
    seen_retrieved_ids: set[str] = set()
    if a.system.startswith("mem0"):
        orig_add = sysm.m.add

        def tracked_add(*args, **kwargs):
            res = orig_add(*args, **kwargs)
            items = res.get("results", []) if isinstance(res, dict) else (res if isinstance(res, list) else [])
            for ev in items:
                if isinstance(ev, dict):
                    kind = str(ev.get("event") or "ADD").upper()
                    mut_counts[kind] += 1
                    mid = str(ev.get("id") or "")
                    if kind in ("UPDATE", "DELETE") and mid:
                        mutated_ids.add(mid)
                        if mid in seen_retrieved_ids:
                            retrieved_before_mut.add(mid)
            return res

        sysm.m.add = tracked_add

    # Also capture raw search dicts for rag-pg and mem0 so we get exact memory IDs
    raw_search_results: list[list[dict]] = []
    if a.system == "rag-pg":
        orig_search = sysm.search

        def tracked_rag_search(q: str, uid: str, k: int):
            (v,) = sysm._embed([q])
            with sysm.conn.cursor() as cur:
                cur.execute(
                    f"SELECT id, text FROM {sysm.tbl} WHERE user_id=%s ORDER BY embedding <=> %s LIMIT %s",
                    (uid, v, k),
                )
                rows = cur.fetchall()
            raw_search_results.append([{"id": str(r[0]), "text": r[1]} for r in rows])
            return [r[1] for r in rows]

        sysm.search = tracked_rag_search
    elif a.system.startswith("mem0"):
        orig_msearch = sysm.m.search

        def tracked_msearch(*args, **kwargs):
            res = orig_msearch(*args, **kwargs)
            items = res.get("results", []) if isinstance(res, dict) else (res if isinstance(res, list) else [])
            raw_search_results.append(items)
            return res

        sysm.m.search = tracked_msearch

    uid = "u0"
    turn_logs: list[list[tuple[str, int]]] = []
    t0 = time.perf_counter()
    for i, tr in enumerate(all_turns):
        dt = workloads.parse_date(tr.get("date"))
        raw_search_results.clear()
        sysm.search(tr["text"], uid, a.topk)
        got = raw_search_results[-1] if raw_search_results else []
        pairs = [(_item_id(m), _tok_est(_item_text(m))) for m in got]
        for mid, _ in pairs:
            seen_retrieved_ids.add(mid)
        turn_logs.append(pairs)

        msgs = [{"role": "user", "content": tr["text"]}]
        if tr.get("ref_reply"):
            msgs.append({"role": "assistant", "content": tr["ref_reply"]})
        sysm.add(msgs, uid, dt)
        if (i + 1) % 25 == 0 or i + 1 == len(all_turns):
            print(f"[{a.system}] turn {i+1}/{len(all_turns)} elapsed={time.perf_counter()-t0:.1f}s uniq_ret={len(seen_retrieved_ids)}", flush=True)

    store_n = sysm.count(uid)
    fp = sysm.footprint()
    sysm.stop()

    mutations = {
        "events": dict(mut_counts),
        "unique_mutated_ids": len(mutated_ids),
        "retrieved_then_mutated_ids": len(retrieved_before_mut),
        "hot_invalidation_rate": round(len(retrieved_before_mut) / max(1, len(seen_retrieved_ids)), 4),
    }
    summary = analyze_trace(turn_logs, store_n, mutations)
    summary["system"] = a.system
    summary["dataset"] = a.dataset
    summary["items"] = a.items
    summary["topk"] = a.topk
    summary["wall_s"] = round(time.perf_counter() - t0, 2)
    summary["footprint"] = fp

    json.dump(summary, open(os.path.join(out, "access_pattern.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("system", "n_turns", "store_size_final", "item_reuse_rate", "token_reuse_rate", "hot_concentration", "prefix_vs_set_consecutive", "mutations")}, indent=2))


if __name__ == "__main__":
    main()
