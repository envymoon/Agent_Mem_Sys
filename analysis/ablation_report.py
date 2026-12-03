"""Summarize Q1 (decode-stall 2x2 ablation) and Q2 (Qwen3-14B dense no-think + KV hierarchy) runs.

Usage:
  python analysis/ablation_report.py results/colab/L4
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys


def _load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _fmt(v: float | None, fmt: str = ".1f", dash: str = "—") -> str:
    return dash if v is None else format(v, fmt)


def summarize_ablate_stall(root: str) -> None:
    dirs = sorted(glob.glob(os.path.join(root, "ablate_stall_*")))
    if not dirs:
        print("## Q1 Decode-Stall Ablation\n(no ablate_stall_* runs found)\n")
        return

    print("## Q1 Decode-Stall Micro-Ablation (2x2: CUDA Graph x JSON Grammar, solo sync)\n")
    print("| Run | Agent ms/tok | Mem0 total ms/tok | Mem0 reason ms/tok | Mem0 answer ms/tok | Server ms/tok (mem0) | llama-server CPU% | NVML GPU% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for d in dirs:
        name = os.path.basename(d)
        calls = [c for c in _load_jsonl(os.path.join(d, "llm_calls.jsonl")) if c.get("kind") == "chat"]
        # Drop turn-0 warmup (first agent + first mem0 call)
        ag = [c for c in calls if c.get("client") == "agent"][1:]
        mm = [c for c in calls if c.get("client") != "agent"][1:]

        def ms_per_tok(recs, num_k, den_k):
            vals = []
            for r in recs:
                n = r.get(num_k)
                t = r.get(den_k)
                if n and t and n > 0:
                    vals.append(t / n)
            return _mean(vals)

        ag_mpt = ms_per_tok(ag, "completion_tokens", "decode_ms")
        mm_mpt = ms_per_tok(mm, "completion_tokens", "decode_ms")
        mm_r_mpt = ms_per_tok(mm, "reasoning_chunks", "reasoning_ms")
        mm_a_mpt = ms_per_tok(mm, "answer_chunks", "answer_ms")

        srv_vals = []
        for r in mm:
            lt = r.get("llama_timings") or {}
            if lt.get("predicted_n") and lt.get("predicted_ms"):
                srv_vals.append(lt["predicted_ms"] / lt["predicted_n"])
        srv_mpt = _mean(srv_vals)

        hw = _load_jsonl(os.path.join(d, "hw.jsonl"))
        cpus = [h["procs"]["llm_server"]["cpu"] for h in hw if (h.get("procs") or {}).get("llm_server")]
        gpus = [g["util"] for h in hw for g in (h.get("gpu") or [])[:1] if g.get("util") is not None]  # gpu: list per device

        print(
            f"| {name} | {_fmt(ag_mpt, '.2f')} | {_fmt(mm_mpt, '.2f')} | {_fmt(mm_r_mpt, '.2f')} | "
            f"{_fmt(mm_a_mpt, '.2f')} | {_fmt(srv_mpt, '.2f')} | {_fmt(_mean(cpus), '.1f')}% | {_fmt(_mean(gpus), '.1f')}% |"
        )
    print()


def summarize_q14b_kv(root: str) -> None:
    print("## Q2 Dense Model (Qwen3-14B, no-think) + KV Hierarchy\n")
    for name in ("kv_q14b_ram8192", "kv_q14b_ram0"):
        p = os.path.join(root, name, "kv_tier.json")
        if not os.path.exists(p):
            continue
        data = json.load(open(p))
        print(f"### {name}\n")
        print("| L (tok) | KV size (MB) | Recompute (ms) | GPU VRAM hit (ms) | Host RAM hit (ms) | SSD cold (ms) | SSD warm (ms) |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for r in data["rows"]:
            m = r["median"]
            print(
                f"| {r['L']} | {m['kv_bytes']/1e6:.1f} | {m['recompute_ms']:.1f} | "
                f"{m['gpu_hit_ms']:.1f} | {m['ram_hit_ms']:.1f} | {m['ssd_cold_ms']:.1f} | {m['ssd_warm_ms']:.1f} |"
            )
        print()

    dirs = sorted(glob.glob(os.path.join(root, "q14b_*")))
    if not dirs:
        print("(no q14b_* e2e runs found)\n")
        return

    print("### End-to-End Qwen3-14B (LoCoMo async, think=5s)\n")
    print("| Run | User wait (ms) | Agent gen (ms) | Mem add (ms) | Add prefill+q (ms) | Add decode (ms) | Add cache hit | Commit lag p50/max (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for d in dirs:
        bp = os.path.join(d, "breakdown_multi.json")
        if not os.path.exists(bp):
            continue
        b = json.load(open(bp))
        ops = b.get("ops") or {}
        turn = ops.get("agent.turn(chat)") or {}
        gen = ops.get("agent.generate(chat)") or {}
        mem = ops.get("agent.memorize_async(chat)") or ops.get("agent.memorize(chat)") or {}
        meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
        lags = meta.get("commit_lag_s") or []
        lag_str = f"{statistics.median(lags):.2f} / {max(lags):.2f}" if lags else "—"
        ch = mem.get("cache_hit")
        ch_str = f"{ch*100:.1f}%" if ch is not None else "—"
        print(
            f"| {os.path.basename(d)} | {_fmt(turn.get('wall'))} | {_fmt(gen.get('wall'))} | "
            f"{_fmt(mem.get('wall'))} | {_fmt(mem.get('LLM prefill+queue'))} | {_fmt(mem.get('LLM decode'))} | "
            f"{ch_str} | {lag_str} |"
        )
    print()


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "results/colab/L4"
    summarize_ablate_stall(root)
    summarize_q14b_kv(root)


if __name__ == "__main__":
    main()
