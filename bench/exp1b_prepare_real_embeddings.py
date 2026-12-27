#!/usr/bin/env python3
"""Prepare REAL Agent Memory Dataset & REAL Embeddings (LoCoMo + LongMemEval_S + all-MiniLM-L6-v2)
for the Direction 1B C++17 Multi-Level Branch-Tree Engine.

Outputs:
  - /home/antigravity/exp1b_assets/real_agent_mem_384d.bin  (binary pack for zero-overhead C++ loading)
  - results/local/exp1b_cpp_engine/dataset_meta.json         (exact provenance & corpus statistics)
"""
from __future__ import annotations

import json
import os
import re
import struct
import time
from collections import defaultdict
import numpy as np
from fastembed import TextEmbedding

LOCOMO_PATH = "/home/antigravity/exp1b_assets/locomo10.json"
LONGMEMEVAL_PATH = "/home/antigravity/exp1b_assets/longmemeval_s_cleaned.json"
OUT_BIN = "/home/antigravity/exp1b_assets/real_agent_mem_384d.bin"
META_DIR = "results/local/exp1b_cpp_engine"
os.makedirs(META_DIR, exist_ok=True)
META_PATH = os.path.join(META_DIR, "dataset_meta.json")

N_PARENT = 32_000
N_BRANCH_POOL = 8_000
N_QUERIES = 500
DIM = 384
ENTITY_DEG = 8


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_entities(text: str) -> list[str]:
    """Lightweight proper-noun / topic-token extraction for building a real Entity Co-occurrence Graph."""
    # Capture capitalized multi-letter words (skip sentence-initial stop words) + numbers/dates
    stops = {"The", "This", "That", "There", "Their", "These", "Those", "What", "When", "Where",
             "Which", "While", "With", "Would", "Could", "Should", "Have", "Here", "Just", "Like",
             "Also", "Some", "Sure", "Yes", "Yeah", "Well", "Good", "Great", "Thanks", "Thank",
             "Hello", "Please", "Really", "Actually", "Maybe", "About", "After", "Before", "Because"}
    toks = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", text)
    out = []
    for t in toks:
        if t not in stops:
            out.append(t.lower())
    return out[:6]


def load_real_corpus() -> tuple[list[tuple[str, int]], list[str], dict]:
    """Load real LoCoMo + LongMemEval_S agent memory turns with session IDs and real user questions."""
    turns: list[tuple[str, int]] = []  # (text, session_id)
    seen: set[str] = set()
    sess_id = 0

    # 1. All real LoCoMo turns & questions
    locomo = json.load(open(LOCOMO_PATH))
    locomo_qs: list[str] = []
    n_locomo_turns = 0
    for item in locomo:
        conv = item.get("conversation", {})
        for k in sorted(conv.keys()):
            v = conv[k]
            if k.startswith("session_") and isinstance(v, list):
                sess_id += 1
                for u in v:
                    t = u.get("text", "").strip()
                    if t and len(t) >= 15:
                        clean = re.sub(r"\s+", " ", t)[:220]
                        if clean not in seen:
                            seen.add(clean)
                            turns.append((clean, sess_id))
                            n_locomo_turns += 1
        for qa in item.get("qa", []):
            q = (qa.get("question") or "").strip()
            if q:
                locomo_qs.append(re.sub(r"\s+", " ", q)[:220])

    # 2. Real LongMemEval_S turns & questions (prioritizing knowledge-update & multi-session questions!)
    lme = json.load(open(LONGMEMEVAL_PATH))
    lme_ku_qs: list[str] = []
    lme_other_qs: list[str] = []
    n_lme_turns = 0
    need_total = N_PARENT + N_BRANCH_POOL
    for ex in lme:
        q = (ex.get("question") or "").strip()
        if q:
            cq = re.sub(r"\s+", " ", q)[:220]
            if ex.get("question_type") == "knowledge-update":
                lme_ku_qs.append(cq)
            else:
                lme_other_qs.append(cq)
        for sess in ex.get("haystack_sessions", []):
            sess_id += 1
            for turn in sess:
                c = (turn.get("content") or "").strip()
                if c and len(c) >= 25:
                    clean = re.sub(r"\s+", " ", c)[:220]
                    if clean not in seen:
                        seen.add(clean)
                        turns.append((clean, sess_id))
                        n_lme_turns += 1
                        if len(turns) >= need_total:
                            break
            if len(turns) >= need_total:
                break
        if len(turns) >= need_total and len(lme_ku_qs) + len(lme_other_qs) >= 400:
            break

    # Assemble 500 real user queries: all knowledge-update + remaining LongMemEval + LoCoMo QA
    queries = (lme_ku_qs + lme_other_qs[:(250 - len(lme_ku_qs))] + locomo_qs[:250])[:N_QUERIES]
    stats = {
        "locomo_turns_used": n_locomo_turns,
        "longmemeval_turns_used": n_lme_turns,
        "total_unique_real_turns": len(turns),
        "queries_longmemeval_knowledge_update": len(lme_ku_qs),
        "queries_total": len(queries),
        "unique_sessions": sess_id,
    }
    return turns[:need_total], queries, stats


def build_real_entity_graph(parent_turns: list[tuple[str, int]]) -> np.ndarray:
    """Build a real N_PARENT x 8 Entity & Session Co-occurrence Graph from actual memory texts."""
    n = len(parent_turns)
    sess_to_ids: dict[int, list[int]] = defaultdict(list)
    ent_to_ids: dict[str, list[int]] = defaultdict(list)

    for i, (txt, sid) in enumerate(parent_turns):
        sess_to_ids[sid].append(i)
        for e in extract_entities(txt):
            if len(ent_to_ids[e]) < 64:
                ent_to_ids[e].append(i)

    adj = np.zeros((n, ENTITY_DEG), dtype=np.uint32)
    rng = np.random.default_rng(42)
    real_links = 0
    for i, (txt, sid) in enumerate(parent_turns):
        nbrs: list[int] = []
        # 1. Temporal/session neighbors (adjacent turns in the same real conversation session)
        s_list = sess_to_ids[sid]
        for cand in s_list:
            if cand != i and cand not in nbrs:
                nbrs.append(cand)
                if len(nbrs) >= 4:
                    break
        # 2. Cross-session entity co-occurrence neighbors (same real proper noun / topic entity)
        for e in extract_entities(txt):
            for cand in ent_to_ids[e]:
                if cand != i and cand not in nbrs:
                    nbrs.append(cand)
                    if len(nbrs) >= ENTITY_DEG:
                        break
            if len(nbrs) >= ENTITY_DEG:
                break
        real_links += len(nbrs)
        # Fill any sparse degree remainder with deterministic nearby session nodes
        while len(nbrs) < ENTITY_DEG:
            cand = int((i + rng.integers(1, 200)) % n)
            if cand != i and cand not in nbrs:
                nbrs.append(cand)
        adj[i] = np.array(nbrs[:ENTITY_DEG], dtype=np.uint32)

    log(f"Built real Entity+Session Graph: avg real co-occurrence edges/node = {real_links / n:.2f} / {ENTITY_DEG}")
    return adj


def main() -> None:
    t0 = time.perf_counter()
    log("Loading real LoCoMo + LongMemEval_S agent memory turns & queries...")
    turns, queries, stats = load_real_corpus()
    log(f"Corpus loaded: {stats}")

    parent_turns = turns[:N_PARENT]
    branch_turns = turns[N_PARENT:N_PARENT + N_BRANCH_POOL]
    entity_adj = build_real_entity_graph(parent_turns)

    all_texts = [t for t, _ in parent_turns] + [t for t, _ in branch_turns] + queries
    log(f"Encoding {len(all_texts):,} real texts with sentence-transformers/all-MiniLM-L6-v2 (384-D, ONNX AVX2)...")
    model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=2)

    t_enc = time.perf_counter()
    vecs = np.empty((len(all_texts), DIM), dtype=np.float32)
    batch_sz = 256
    idx_out = 0
    for v in model.embed(all_texts, batch_size=batch_sz):
        vecs[idx_out] = v
        idx_out += 1
        if idx_out % 5000 == 0 or idx_out == len(all_texts):
            el = time.perf_counter() - t_enc
            log(f"  Encoded {idx_out:,}/{len(all_texts):,} ({idx_out / max(el, 1e-6):.1f} texts/s)")

    # Ensure exact unit L2 normalization for cosine/IP equivalence
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    vecs = np.ascontiguousarray(vecs / norms, dtype=np.float32)

    parent_vecs = vecs[:N_PARENT]
    branch_vecs = vecs[N_PARENT:N_PARENT + N_BRANCH_POOL]
    query_vecs = vecs[N_PARENT + N_BRANCH_POOL:]

    # Compute exact Top-16 real nearest parent memory IDs per real query (for realistic topic-targeted Reflect/Forget!)
    log("Computing exact top-16 real nearest parent memories per real query (for hot-topic Reflect/Forget traces)...")
    sims = query_vecs @ parent_vecs.T  # (500, 32000)
    top16_idx = np.argpartition(-sims, 16, axis=1)[:, :16]
    # Sort each row's top-16 by descending similarity
    hot_parent_ids = np.empty((N_QUERIES, 16), dtype=np.uint32)
    top1_cos = []
    for qi in range(N_QUERIES):
        cands = top16_idx[qi]
        order = np.argsort(-sims[qi, cands])
        sorted_cands = cands[order]
        hot_parent_ids[qi] = sorted_cands.astype(np.uint32)
        top1_cos.append(float(sims[qi, sorted_cands[0]]))
    mean_top1_cos = round(float(np.mean(top1_cos)), 4)
    log(f"Real query -> parent mean Top-1 cosine similarity = {mean_top1_cos}")

    # Write compact binary pack for C++17 engine
    header = struct.pack("<8I", 0x31424D45, DIM, N_PARENT, N_BRANCH_POOL, N_QUERIES, ENTITY_DEG, 0, 0)
    with open(OUT_BIN, "wb") as f:
        f.write(header)
        f.write(parent_vecs.tobytes())
        f.write(branch_vecs.tobytes())
        f.write(query_vecs.tobytes())
        f.write(entity_adj.tobytes())
        f.write(hot_parent_ids.tobytes())

    bin_mb = round(os.path.getsize(OUT_BIN) / (1024 * 1024), 2)
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": DIM,
        "datasets": ["snap-research/locomo (locomo10.json)", "xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json)"],
        "n_parent": N_PARENT,
        "n_branch_pool": N_BRANCH_POOL,
        "n_queries": N_QUERIES,
        "entity_deg": ENTITY_DEG,
        "mean_query_top1_cosine": mean_top1_cos,
        "binary_file": OUT_BIN,
        "binary_size_mb": bin_mb,
        "total_prep_seconds": round(time.perf_counter() - t0, 2),
        "corpus_stats": stats,
    }
    json.dump(meta, open(META_PATH, "w"), indent=2)
    log(f"DONE. Wrote {OUT_BIN} ({bin_mb} MB) and {META_PATH} in {meta['total_prep_seconds']}s.")


if __name__ == "__main__":
    main()
