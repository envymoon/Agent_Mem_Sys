"""Semantic-to-Physical KV Hierarchy Gap microbenchmark on llama.cpp server.

Directly quantifies why naive prefix caching breaks on dynamic Agent Memory read paths:
  For k = 10 retrieved memory chunks totaling L tokens (4096 or 8192):
    exact_hit    identical 10 chunks in identical order (VRAM hit)
    swap_top2    swap rank-1 and rank-2 chunks (same exact 10 memories, different order!)
    swap_mid     swap rank-5 and rank-6 chunks (partial prefix survives)
    mutate_pos0  mutate rank-1 chunk (100% prefix invalidation blast radius)
    mutate_pos5  mutate rank-6 chunk (50% prefix invalidation blast radius)
    mutate_pos9  mutate rank-10 chunk (10% prefix invalidation blast radius)
    ram_restore  evict slot with another request, restore from --cache-ram host DRAM

Usage:
  python bench/kv_hierarchy_gap.py --out results/colab/L4/kv_gap_q14b --lens 4096,8192
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import urllib.request


def post(url: str, body: dict, timeout: float = 600) -> tuple[dict, float]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return r, (time.perf_counter() - t0) * 1e3


def corpus_tokens(base: str, data: str, n: int, seed: int) -> list[int]:
    D = json.load(open(data))
    txt = []
    for d in D[seed % len(D):] + D[: seed % len(D)]:
        for k, v in d["conversation"].items():
            if k.startswith("session_") and isinstance(v, list):
                txt += [f"{u['speaker']}: {u['text']}" for u in v]
    toks: list[int] = []
    i = 0
    while len(toks) < n:
        chunk = "\n".join(txt[i: i + 200])
        i += 200
        toks += post(base + "/tokenize", {"content": chunk})[0]["tokens"]
    return toks[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default=os.environ.get("LOCOMO", os.path.expanduser("~/locomo/data/locomo10.json")))
    ap.add_argument("--lens", default="4096,8192")
    ap.add_argument("--chunks", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = a.url.rstrip("/")

    def complete(tokens: list[int], cache: bool = True) -> dict:
        r, ms = post(base + "/completion", {
            "prompt": tokens, "n_predict": 1, "cache_prompt": cache, "id_slot": a.slot, "temperature": 0
        })
        t = r.get("timings", {})
        return {"wall_ms": ms, "prompt_ms": t.get("prompt_ms"), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n")}

    # Warm-up
    complete(corpus_tokens(base, a.data, 256, 99))

    rows = []
    for L in [int(x) for x in a.lens.split(",")]:
        c_len = L // a.chunks
        raw = corpus_tokens(base, a.data, c_len * a.chunks + 128, 1)
        alt = corpus_tokens(base, a.data, c_len + 64, 7)
        evict_toks = corpus_tokens(base, a.data, L, 5)
        chunks = [raw[i * c_len: (i + 1) * c_len] for i in range(a.chunks)]
        suffix = raw[a.chunks * c_len: a.chunks * c_len + 32]
        mut_chunk = alt[:c_len]

        def flatten(cs: list[list[int]]) -> list[int]:
            out: list[int] = []
            for c in cs:
                out.extend(c)
            out.extend(suffix)
            return out

        base_prompt = flatten(chunks)
        swap_top2 = flatten([chunks[1], chunks[0]] + chunks[2:])
        mid = a.chunks // 2
        swap_mid = flatten(chunks[:mid - 1] + [chunks[mid], chunks[mid - 1]] + chunks[mid + 1:])
        mut0 = flatten([mut_chunk] + chunks[1:])
        mut5 = flatten(chunks[:mid] + [mut_chunk] + chunks[mid + 1:])
        mut9 = flatten(chunks[:-1] + [mut_chunk])

        scenarios = [
            ("exact_hit", base_prompt, False),
            ("swap_top2", swap_top2, False),
            ("swap_mid", swap_mid, False),
            ("mutate_pos0", mut0, False),
            ("mutate_pos5", mut5, False),
            ("mutate_pos9", mut9, False),
            ("ram_restore", base_prompt, True),
        ]

        res: dict[str, list[dict]] = {name: [] for name, _, _ in scenarios}
        for _ in range(a.reps):
            for name, prompt, do_evict in scenarios:
                # Prime slot with base_prompt
                complete(base_prompt, cache=True)
                if do_evict:
                    complete(evict_toks, cache=True)
                res[name].append(complete(prompt, cache=True))

        med = {}
        for name, reps in res.items():
            med[name] = {
                "wall_ms": round(st.median([r["wall_ms"] for r in reps]), 1),
                "prompt_ms": round(st.median([r["prompt_ms"] for r in reps if r["prompt_ms"] is not None]), 1),
                "cache_n": int(st.median([r["cache_n"] for r in reps if r["cache_n"] is not None])),
                "prompt_n": int(st.median([r["prompt_n"] for r in reps if r["prompt_n"] is not None])),
            }
        rows.append({"L": L, "chunks": a.chunks, "chunk_len": c_len, "median": med, "reps": res})
        print(f"[L={L}] exact={med['exact_hit']['wall_ms']}ms(hit={med['exact_hit']['cache_n']}) "
              f"swap_top2={med['swap_top2']['wall_ms']}ms(hit={med['swap_top2']['cache_n']}) "
              f"swap_mid={med['swap_mid']['wall_ms']}ms(hit={med['swap_mid']['cache_n']}) "
              f"mut0={med['mutate_pos0']['wall_ms']}ms mut5={med['mutate_pos5']['wall_ms']}ms "
              f"mut9={med['mutate_pos9']['wall_ms']}ms ram={med['ram_restore']['wall_ms']}ms", flush=True)

    json.dump({"label": a.label, "rows": rows}, open(os.path.join(a.out, "kv_hierarchy_gap.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
