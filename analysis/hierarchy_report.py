"""Unified summary for Direction A: Semantic-to-Physical Memory Hierarchy Profiling.

Reads:
  - Access pattern & reuse locality runs (access_*)
  - KV hierarchy gap runs (kv_gap_*)
  - Large-scale storage scaling runs (l5_scale_*)
  - Hindsight profiling runs (hindsight_*)
  - Existing FG vs BG prefix cache hit rates across l1_*, lme_*, q14b_*

Usage:
  python analysis/hierarchy_report.py results/colab/L4
"""
from __future__ import annotations

import glob
import json
import os
import sys


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "results/colab/L4"

    print("# Semantic-to-Physical Memory Hierarchy Profiling Summary\n")

    # 1. Access Pattern & Locality
    ap_files = sorted(glob.glob(os.path.join(root, "access_*", "access_pattern.json")))
    if ap_files:
        print("## 1. Memory Access Patterns, Locality & Mutation Churn\n")
        print("| Run | Turns | Store N | Mean Ret Tok/Turn | Item Reuse | Tok Reuse | Top-10% Share | Reuse Dist p50/p90 | Exact Prefix vs Set Overlap | LRU@50 / LRU@250 Tok Hit | Hot Inval Rate |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for f in ap_files:
            d = json.load(open(f))
            name = os.path.basename(os.path.dirname(f))
            rd = d.get("reuse_distance_turns") or {}
            pvs = d.get("prefix_vs_set_consecutive") or {}
            lru = d.get("lru_cache_curve") or {}
            mut = d.get("mutations") or {}
            print(
                f"| {name} | {d['n_turns']} | {d['store_size_final']} | {d['mean_retrieved_tokens_per_turn']:.0f} | "
                f"{d['item_reuse_rate']*100:.1f}% | {d['token_reuse_rate']*100:.1f}% | "
                f"{d['hot_concentration']['top_10pct_share']*100:.1f}% | {rd.get('p50')} / {rd.get('p90')} | "
                f"{pvs.get('exact_prefix_token_match',0)*100:.1f}% vs {pvs.get('unordered_set_token_overlap',0)*100:.1f}% | "
                f"{lru.get('50',{}).get('token_hit_rate',0)*100:.1f}% / {lru.get('250',{}).get('token_hit_rate',0)*100:.1f}% | "
                f"{mut.get('hot_invalidation_rate',0)*100:.1f}% |"
            )
        print()

    # 2. KV Hierarchy Gap (Dynamic Reordering & Mutation Collapse)
    gap_files = sorted(glob.glob(os.path.join(root, "kv_gap_*", "kv_hierarchy_gap.json")))
    if gap_files:
        print("## 2. Prefix-Cache Collapse Under Dynamic Memory Reordering & Mutation\n")
        print("| Run | L (tok) | Exact VRAM Hit | Swap Top-2 (same set!) | Swap Mid | Mutate Pos 0 | Mutate Pos 5 | Mutate Pos 9 | Host RAM Restore |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for f in gap_files:
            d = json.load(open(f))
            name = os.path.basename(os.path.dirname(f))
            for r in d["rows"]:
                m = r["median"]
                print(
                    f"| {name} | {r['L']} | {m['exact_hit']['wall_ms']} ms (hit {m['exact_hit']['cache_n']}) | "
                    f"{m['swap_top2']['wall_ms']} ms (hit {m['swap_top2']['cache_n']}) | "
                    f"{m['swap_mid']['wall_ms']} ms (hit {m['swap_mid']['cache_n']}) | "
                    f"{m['mutate_pos0']['wall_ms']} ms | {m['mutate_pos5']['wall_ms']} ms | "
                    f"{m['mutate_pos9']['wall_ms']} ms | {m['ram_restore']['wall_ms']} ms |"
                )
        print()

    # 3. Large-Scale Storage Scaling (l5_scale_*)
    scale_files = sorted(glob.glob(os.path.join(root, "l5_scale_*", "scale.json")))
    if scale_files:
        print("## 3. Large-Scale Storage & Retrieval Scaling (10^3 -> 10^5 Memories)\n")
        print("| Backend | N | Populate (s) | Hot p50 (ms) | Hot p95 (ms) | DB p50 (ms) | Cold First (ms) | Cold p50 (ms) | Footprint |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for f in scale_files:
            rows = json.load(open(f))
            for r in rows:
                sh = r["summary"]["hot"]
                sc = r["summary"].get("cold") or {}
                fp = r.get("footprint") or {}
                fp_str = ", ".join(f"{k}={v/1e6:.1f}MB" if "bytes" in k else f"{k}={v}" for k, v in list(fp.items())[:2])
                print(
                    f"| {r['backend']} | {r['N']:,} | {r['populate_s']:.1f} | "
                    f"{sh['wall_ms']['p50']:.1f} | {sh['wall_ms']['p95']:.1f} | {sh['db_ms']['p50']:.1f} | "
                    f"{sc.get('wall_ms',{}).get('first',0):.1f} | {sc.get('wall_ms',{}).get('p50',0):.1f} | {fp_str} |"
                )
        print()

    # 4. Hindsight
    hs_files = sorted(glob.glob(os.path.join(root, "hindsight_*", "hindsight_summary.json")))
    if hs_files:
        print("## 4. Hindsight (4-Tier Logical Memory + TEMPR + Reflect)\n")
        for f in hs_files:
            d = json.load(open(f))
            ap = d.get("access_pattern") or {}
            print(f"### {os.path.basename(os.path.dirname(f))}")
            print(f"- Turns: {d['n_turns']}, QA: {d['n_qa']}, Errors: {d['errors']}")
            print(f"- `retain` ms: {d['retain_ms']} | `recall` ms: {d['recall_ms']} | `reflect` ms: {d['reflect_ms']}")
            print(f"- LLM calls: {d['llm_calls']}")
            print(f"- Logical tiers returned: {d['logical_tier_counts']}")
            print(f"- Access pattern: mean_ret_tok={ap.get('mean_retrieved_tokens_per_turn')}, "
                  f"item_reuse={ap.get('item_reuse_rate')}, tok_reuse={ap.get('token_reuse_rate')}, "
                  f"prefix_vs_set={ap.get('prefix_vs_set_consecutive')}\n")


if __name__ == "__main__":
    main()
