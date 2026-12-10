"""Profile Hindsight (vectorize-io/hindsight) through the memprof LLM proxy.

Measures:
  - retain() wall latency & LLM call/token/cache profile (via memprof proxy)
  - recall() (TEMPR 4-way parallel search) wall latency, returned context tokens,
    logical-tier breakdown (world / experience / observation / mental_model),
    and access-pattern reuse / LRU / prefix-vs-set overlap
  - reflect() wall latency & iterative LLM call count on QA questions

Expects a running hindsight-api server (default http://127.0.0.1:8888) pointed at
HINDSIGHT_API_LLM_BASE_URL=http://127.0.0.1:8100/v1.

Usage:
  python bench/hindsight_prof.py --url http://127.0.0.1:8888 --turns 40 --qa 10 --out results/colab/L4/hindsight_locomo_t40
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
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import workloads  # noqa: E402
from bench.access_pattern_prof import analyze_trace, _tok_est  # noqa: E402


def _http_json(url: str, payload: dict | None = None, method: str | None = None, timeout: float = 600) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method=method or ("POST" if data is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def _set_proxy_log(proxy_url: str, path: str) -> None:
    try:
        _http_json(proxy_url.rstrip("/") + "/memprof/log", {"path": path}, timeout=15)
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--proxy", default="http://127.0.0.1:8100")
    ap.add_argument("--dataset", default="locomo", choices=["locomo", "longmemeval"])
    ap.add_argument("--data", default="")
    ap.add_argument("--item", type=int, default=0)
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--qa", type=int, default=10)
    ap.add_argument("--bank", default="memprof_bank")
    ap.add_argument("--budget", default="mid")
    ap.add_argument("--max-tokens", type=int, default=4096)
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

    base = a.url.rstrip("/")
    bank = f"{a.bank}_{int(time.time())}"
    llm_log = os.path.join(out, "llm_calls.jsonl")
    _set_proxy_log(a.proxy, llm_log)

    _, turns, qas = workloads.load(a.dataset, data, a.item, a.turns)
    qas = qas[: a.qa]

    # Ensure bank exists (Hindsight auto-creates on retain, or PUT /v1/default/banks/{bank})
    retain_ms: list[float] = []
    recall_ms: list[float] = []
    reflect_ms: list[float] = []
    tier_counts: collections.Counter[str] = collections.Counter()
    turn_logs: list[list[tuple[str, int]]] = []
    errors = 0

    for i, tr in enumerate(turns):
        # 1. recall (TEMPR)
        t0 = time.perf_counter()
        items: list[dict] = []
        try:
            r = _http_json(
                f"{base}/v1/default/banks/{bank}/memories/recall",
                {"query": tr["text"], "budget": a.budget, "max_tokens": a.max_tokens},
                timeout=180,
            )
            items = r.get("results") or r.get("memories") or []
        except Exception as e:
            errors += 1
            print(f"[hindsight] recall err turn {i}: {e}", flush=True)
        recall_ms.append((time.perf_counter() - t0) * 1e3)

        pairs = []
        for m in items:
            if not isinstance(m, dict):
                continue
            txt = str(m.get("text") or m.get("content") or m.get("fact") or "")
            mid = str(m.get("id") or hashlib.md5(txt.encode("utf-8", errors="ignore")).hexdigest()[:16])
            mtype = str(m.get("type") or m.get("memory_type") or m.get("fact_type") or "unknown")
            tier_counts[mtype] += 1
            pairs.append((mid, _tok_est(txt)))
        turn_logs.append(pairs)

        # 2. retain (sync ingestion)
        content = f"User: {tr['text']}" + (f"\nAssistant: {tr['ref_reply']}" if tr.get("ref_reply") else "")
        dt = workloads.parse_date(tr.get("date")).isoformat()
        t0 = time.perf_counter()
        try:
            _http_json(
                f"{base}/v1/default/banks/{bank}/memories",
                {"items": [{"content": content, "timestamp": dt}]},
                timeout=300,
            )
        except Exception as e:
            errors += 1
            print(f"[hindsight] retain err turn {i}: {e}", flush=True)
        retain_ms.append((time.perf_counter() - t0) * 1e3)

        if (i + 1) % 10 == 0 or i + 1 == len(turns):
            print(f"[hindsight] turn {i+1}/{len(turns)} recall={recall_ms[-1]:.0f}ms retain={retain_ms[-1]:.0f}ms items={len(pairs)}", flush=True)

    # 3. reflect on QA
    qa_out = []
    for j, q in enumerate(qas):
        t0 = time.perf_counter()
        ans = ""
        try:
            r = _http_json(
                f"{base}/v1/default/banks/{bank}/reflect",
                {"query": q["question"], "budget": a.budget},
                timeout=300,
            )
            ans = str(r.get("text") or r.get("answer") or r)
        except Exception as e:
            errors += 1
            print(f"[hindsight] reflect err qa {j}: {e}", flush=True)
        ms = (time.perf_counter() - t0) * 1e3
        reflect_ms.append(ms)
        qa_out.append({"question": q["question"], "gold": q["answer"], "pred": ans, "reflect_ms": round(ms, 1)})

    # Summarize LLM calls from proxy log
    calls = []
    if os.path.exists(llm_log):
        with open(llm_log) as f:
            calls = [json.loads(line) for line in f if line.strip() and json.loads(line).get("kind") == "chat"]
    p_toks = [c.get("prompt_tokens") or 0 for c in calls]
    c_toks = [c.get("completion_tokens") or 0 for c in calls]
    cached = [c.get("cached_tokens") or 0 for c in calls]

    def _s(xs):
        if not xs:
            return {}
        s = sorted(xs)
        return {"mean": round(st.mean(s), 1), "p50": round(s[len(s) // 2], 1), "p95": round(s[min(len(s) - 1, int(len(s) * 0.95))], 1)}

    ap_summary = analyze_trace(turn_logs, len(turns), {"events": {}, "unique_mutated_ids": 0, "retrieved_then_mutated_ids": 0, "hot_invalidation_rate": 0.0})
    out_obj = {
        "system": "hindsight",
        "dataset": a.dataset,
        "n_turns": len(turns),
        "n_qa": len(qas),
        "errors": errors,
        "retain_ms": _s(retain_ms[1:]),
        "recall_ms": _s(recall_ms[1:]),
        "reflect_ms": _s(reflect_ms),
        "logical_tier_counts": dict(tier_counts),
        "llm_calls": {
            "total_chat_calls": len(calls),
            "calls_per_turn_approx": round(len(calls) / max(1, len(turns) + len(qas)), 2),
            "mean_prompt_tokens": round(st.mean(p_toks), 1) if p_toks else 0,
            "mean_completion_tokens": round(st.mean(c_toks), 1) if c_toks else 0,
            "overall_prefix_cache_hit": round(sum(cached) / max(1, sum(p_toks)), 4) if p_toks else 0,
        },
        "access_pattern": ap_summary,
    }
    json.dump(out_obj, open(os.path.join(out, "hindsight_summary.json"), "w"), indent=1)
    json.dump(qa_out, open(os.path.join(out, "qa.json"), "w"), indent=1)
    print(json.dumps({k: out_obj[k] for k in ("n_turns", "errors", "retain_ms", "recall_ms", "reflect_ms", "logical_tier_counts", "llm_calls")}, indent=2))


if __name__ == "__main__":
    main()
