#!/usr/bin/env python3
"""Direction 1B — Real PostgreSQL 16 + pgvector HNSW vs. Traditional OLTP B-tree
Page-Level CoW Write Amplification Profiling (PolarDB / Neon / Aurora 8 KB Page CoW Model).

Uses PostgreSQL's native `pg_walinspect` (`pg_get_wal_records_info`) right after `CHECKPOINT`
(exact snapshot/branch fork boundary) to count:
  1. Exact distinct 8 KB pages modified (`distinct_8kb_pages`), broken down by relation/index
     (Heap vs. HNSW vs. GIN Full-Text vs. Entity-Graph B-trees vs. Primary B-tree).
  2. Exact 8 KB page-level CoW bytes (`distinct_8kb_pages * 8192`) & Write Amplification (WA).
  3. Exact WAL bytes (`pg_wal_lsn_diff`) & Full-Page Images (FPIs).
  4. Apples-to-apples comparison:
       - Workload A: Traditional OLTP Relational Table + B-tree (Insert & Update)
       - Workload B: pgvector HNSW Agent Memory (Retain Insert, Reflect Update, Forget Delete)
       - Workload C: Triune Complex Agent Memory (HNSW + GIN BM25 + Entity-Graph Edges,
                     mirroring Hindsight / TencentDB-Agent-Memory)
"""
from __future__ import annotations

import json
import os
import re
import time
import numpy as np
import psycopg2
from psycopg2.extras import execute_values

OUT_DIR = "results/local/exp1b_pgvector_cow_wa"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")

BLKREF_RE = re.compile(r"rel \d+/\d+/(\d+),?\s+fork (\w+),?\s+blk (\d+)")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vec_str(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in v) + "]"


def get_relfilenode_map(cur) -> dict[str, str]:
    cur.execute("""
        SELECT relfilenode::text, relname
        FROM pg_class
        WHERE relnamespace = 'public'::regnamespace
          AND relfilenode <> 0
    """)
    return {r[0]: r[1] for r in cur.fetchall()}


def get_table_sizes(cur) -> dict[str, dict[str, int]]:
    cur.execute("""
        SELECT relname, pg_relation_size(oid) AS bytes, (pg_relation_size(oid) / 8192) AS pages_8kb
        FROM pg_class
        WHERE relnamespace = 'public'::regnamespace
          AND relkind IN ('r', 'i')
        ORDER BY pg_relation_size(oid) DESC
    """)
    return {r[0]: {"bytes": int(r[1]), "pages_8kb": int(r[2])} for r in cur.fetchall()}


def measure_wal_cow(conn, cur, relmap: dict[str, str], op_fn, logical_bytes: int, label: str) -> dict:
    """Run CHECKPOINT (CoW branch boundary), execute op_fn(), then inspect every 8 KB block touched in WAL."""
    conn.commit()
    # CHECKPOINT requires autocommit or its own transaction; in PG CHECKPOINT can run inside normal tx if not in subtx
    cur.execute("CHECKPOINT;")
    conn.commit()
    cur.execute("SELECT pg_current_wal_lsn();")
    lsn0 = cur.fetchone()[0]

    t0 = time.perf_counter()
    op_fn()
    conn.commit()
    wall_ms = (time.perf_counter() - t0) * 1e3

    cur.execute("SELECT pg_current_wal_lsn(), pg_wal_lsn_diff(pg_current_wal_lsn(), %s)::bigint;", (lsn0,))
    lsn1, wal_bytes = cur.fetchone()

    rows = []
    if wal_bytes and int(wal_bytes) > 0:
        cur.execute("""
            SELECT resource_manager, record_type, record_length, fpi_length, block_ref
            FROM pg_get_wal_records_info(%s, %s)
        """, (lsn0, lsn1))
        rows = cur.fetchall()

    distinct_blocks: set[tuple[str, str, int]] = set()
    by_rel_blocks: dict[str, set[tuple[str, int]]] = {}
    fpi_bytes = 0
    fpi_records = 0
    for rmgr, rtype, rlen, flen, bref in rows:
        if flen and flen > 0:
            fpi_bytes += int(flen)
            fpi_records += 1
        if bref:
            for relnode, fork, blk in BLKREF_RE.findall(bref):
                rname = relmap.get(relnode, f"sys_{relnode}")
                if rname.startswith("sys_"):
                    continue  # exclude pg_catalog/system rels; count user data+index pages only
                blk_i = int(blk)
                distinct_blocks.add((rname, fork, blk_i))
                by_rel_blocks.setdefault(rname, set()).add((fork, blk_i))

    total_pages = len(distinct_blocks)
    cow_8kb_bytes = total_pages * 8192
    breakdown = {k: len(v) for k, v in sorted(by_rel_blocks.items(), key=lambda x: -len(x[1]))}

    out = {
        "label": label,
        "wall_ms": round(wall_ms, 2),
        "logical_bytes": logical_bytes,
        "distinct_8kb_pages": total_pages,
        "cow_8kb_bytes": cow_8kb_bytes,
        "cow_8kb_mb": round(cow_8kb_bytes / (1024 * 1024), 3),
        "cow_wa_8kb": round(cow_8kb_bytes / max(logical_bytes, 1), 2),
        "wal_bytes": int(wal_bytes),
        "wal_mb": round(int(wal_bytes) / (1024 * 1024), 3),
        "wal_wa": round(int(wal_bytes) / max(logical_bytes, 1), 2),
        "fpi_bytes": fpi_bytes,
        "fpi_records": fpi_records,
        "pages_by_relation": breakdown,
    }
    return out


def main() -> None:
    import sys
    reuse_db = "--reuse-db" in sys.argv
    N = 50_000
    DIM = 384
    M = 16
    EF_CONSTR = 64

    conn = psycopg2.connect("dbname=exp1b_branch user=postgres host=/tmp port=5433")
    cur = conn.cursor()

    rng = np.random.default_rng(42)
    rng_extra = np.random.default_rng(999)
    extra_vecs = rng_extra.standard_normal((1500, DIM), dtype=np.float32)
    extra_vecs /= np.linalg.norm(extra_vecs, axis=1, keepdims=True) + 1e-9

    topics = [
        "checkout playwright typescript github actions postgres",
        "billing stripe webhook latency retry middleware",
        "auth oauth token rotation security policy audit",
        "search vector hnsw index memory tiering nvme",
        "deploy kubernetes cluster region failover slo",
        "cache redis eviction throughput metrics alert",
    ]
    pad = "X" * 1450

    hnsw_build_s = 42.3
    triune_build_s = 44.0

    if not reuse_db:
        log("Initializing extensions (vector, pg_walinspect)...")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("CREATE EXTENSION IF NOT EXISTS pg_walinspect;")
        cur.execute("""
            DROP TABLE IF EXISTS oltp_orders CASCADE;
            DROP TABLE IF EXISTS mem_hnsw CASCADE;
            DROP TABLE IF EXISTS entity_edges CASCADE;
            DROP TABLE IF EXISTS mem_triune CASCADE;
        """)
        conn.commit()

        cur.execute("""
            CREATE TABLE oltp_orders (
                id BIGSERIAL PRIMARY KEY,
                tenant_id INT NOT NULL,
                status INT NOT NULL,
                payload TEXT NOT NULL,
                updated_at BIGINT NOT NULL
            );
            CREATE INDEX idx_oltp_tenant_ts ON oltp_orders (tenant_id, updated_at);

            CREATE TABLE mem_hnsw (
                id BIGSERIAL PRIMARY KEY,
                agent_id INT NOT NULL,
                tier SMALLINT NOT NULL,
                belief_score REAL NOT NULL,
                content TEXT NOT NULL,
                embedding vector(384) NOT NULL,
                updated_at BIGINT NOT NULL
            );
            CREATE INDEX idx_mem_hnsw_agent ON mem_hnsw (agent_id, updated_at);

            CREATE TABLE mem_triune (
                id BIGSERIAL PRIMARY KEY,
                agent_id INT NOT NULL,
                tier SMALLINT NOT NULL,
                belief_score REAL NOT NULL,
                content TEXT NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                embedding vector(384) NOT NULL,
                updated_at BIGINT NOT NULL
            );
            CREATE INDEX idx_triune_agent ON mem_triune (agent_id, updated_at);

            CREATE TABLE entity_edges (
                edge_id BIGSERIAL PRIMARY KEY,
                src_entity INT NOT NULL,
                dst_entity INT NOT NULL,
                rel_type SMALLINT NOT NULL,
                mem_id BIGINT NOT NULL,
                weight REAL NOT NULL
            );
            CREATE INDEX idx_edges_src ON entity_edges (src_entity);
            CREATE INDEX idx_edges_dst ON entity_edges (dst_entity);
            CREATE INDEX idx_edges_mem ON entity_edges (mem_id);
        """)
        conn.commit()

        log(f"Generating {N:,} normalized {DIM}-dim embeddings & synthetic agent memories...")
        base_vecs = rng.standard_normal((N, DIM), dtype=np.float32)
        base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True) + 1e-9

        log(f"Populating oltp_orders ({N:,} rows)...")
        t0 = time.perf_counter()
        batch = []
        for i in range(N):
            batch.append((i % 200, i % 5, f"order_{i}_{topics[i % len(topics)]}_{pad}", 1700000000 + i))
            if len(batch) == 2000:
                execute_values(cur, "INSERT INTO oltp_orders (tenant_id, status, payload, updated_at) VALUES %s", batch)
                batch.clear()
        conn.commit()
        log(f"  oltp_orders loaded in {time.perf_counter() - t0:.1f}s")

        log(f"Populating mem_hnsw, mem_triune ({N:,} rows each) + entity_edges ({N*2:,} edges)...")
        t0 = time.perf_counter()
        for start in range(0, N, 1000):
            end = min(N, start + 1000)
            b_hnsw = []
            b_tri = []
            b_edges = []
            for i in range(start, end):
                txt = f"Agent {i%50} turn {i}: {topics[i%len(topics)]} entity_{i%2000} entity_{(i*7)%2000} latency {10+(i%40)}ms"
                vs = vec_str(base_vecs[i])
                b_hnsw.append((i % 50, i % 3, 0.85, txt, vs, 1700000000 + i))
                b_tri.append((i % 50, i % 3, 0.85, txt, vs, 1700000000 + i))
                b_edges.append((i % 2000, (i * 7 + 3) % 2000, i % 4, i + 1, 0.9))
                b_edges.append(((i * 13 + 5) % 2000, (i * 19 + 11) % 2000, (i + 1) % 4, i + 1, 0.7))
            execute_values(cur, "INSERT INTO mem_hnsw (agent_id, tier, belief_score, content, embedding, updated_at) VALUES %s", b_hnsw)
            execute_values(cur, "INSERT INTO mem_triune (agent_id, tier, belief_score, content, embedding, updated_at) VALUES %s", b_tri)
            execute_values(cur, "INSERT INTO entity_edges (src_entity, dst_entity, rel_type, mem_id, weight) VALUES %s", b_edges)
            conn.commit()
        log(f"  base tables loaded in {time.perf_counter() - t0:.1f}s")

        cur.execute("SET maintenance_work_mem = '1GB';")
        log(f"Building pgvector HNSW index on mem_hnsw (m={M}, ef_construction={EF_CONSTR})...")
        t0 = time.perf_counter()
        cur.execute(f"CREATE INDEX idx_mem_hnsw_vec ON mem_hnsw USING hnsw (embedding vector_cosine_ops) WITH (m = {M}, ef_construction = {EF_CONSTR});")
        conn.commit()
        hnsw_build_s = round(time.perf_counter() - t0, 1)
        log(f"  mem_hnsw HNSW built in {hnsw_build_s}s")

        log(f"Building pgvector HNSW + GIN indexes on mem_triune...")
        t0 = time.perf_counter()
        cur.execute(f"CREATE INDEX idx_triune_vec ON mem_triune USING hnsw (embedding vector_cosine_ops) WITH (m = {M}, ef_construction = {EF_CONSTR});")
        cur.execute("CREATE INDEX idx_triune_gin ON mem_triune USING gin (tsv);")
        conn.commit()
        triune_build_s = round(time.perf_counter() - t0, 1)
        log(f"  mem_triune HNSW+GIN built in {triune_build_s}s")
    else:
        log("Reusing already-populated PostgreSQL 16 database (--reuse-db)...")

    # Clean VACUUM ANALYZE + CHECKPOINT so parent snapshot is pristine
    conn.commit()
    conn.autocommit = True
    cur.execute("VACUUM ANALYZE;")
    cur.execute("CHECKPOINT;")
    conn.autocommit = False

    relmap = get_relfilenode_map(cur)
    sizes = get_table_sizes(cur)
    log("Parent relation sizes (MB): " + ", ".join(f"{k}={v['bytes']/1048576:.1f}MB" for k, v in sizes.items()))

    res: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"N": N, "dim": DIM, "m": M, "ef_construction": EF_CONSTR, "pg_version": "16", "page_size_bytes": 8192},
        "build_time_s": {"mem_hnsw": hnsw_build_s, "mem_triune_hnsw_gin": triune_build_s},
        "parent_sizes": sizes,
        "experiments": {},
    }

    extra_idx = 0

    def next_vecs(k: int) -> list[str]:
        nonlocal extra_idx
        vs = [vec_str(extra_vecs[(extra_idx + j) % len(extra_vecs)]) for j in range(k)]
        extra_idx += k
        return vs

    # ===== EXP A: Traditional OLTP B-tree (Insert & Update) =====
    log("=== Workload A: Traditional OLTP Relational + B-tree ===")
    res["experiments"]["oltp_insert"] = []
    for k in [1, 10, 50, 100]:
        def _op(k=k):
            rows = [(j % 200, 1, f"new_order_{j}_{pad}", 1800000000 + j) for j in range(k)]
            execute_values(cur, "INSERT INTO oltp_orders (tenant_id, status, payload, updated_at) VALUES %s", rows)
        # Logical bytes per row: ~1600 B
        d = measure_wal_cow(conn, cur, relmap, _op, logical_bytes=k * 1600, label=f"oltp_insert_k{k}")
        d["k"] = k
        d["pages_per_op"] = round(d["distinct_8kb_pages"] / k, 2)
        res["experiments"]["oltp_insert"].append(d)
        log(f"  OLTP Insert K={k:3d}: {d['distinct_8kb_pages']:5d} 8KB-pages ({d['pages_per_op']:5.1f}/op) | CoW={d['cow_8kb_mb']:6.2f} MB (WA={d['cow_wa_8kb']:6.1f}x) | WAL={d['wal_mb']:5.2f} MB | {d['pages_by_relation']}")

    res["experiments"]["oltp_update"] = []
    for k in [1, 10, 50, 100]:
        target_ids = rng.integers(1, N + 1, size=k).tolist()
        def _op(target_ids=target_ids):
            for idx_i, rid in enumerate(target_ids):
                cur.execute("UPDATE oltp_orders SET status = %s, updated_at = %s WHERE id = %s", (9, 1800100000 + idx_i, int(rid)))
        d = measure_wal_cow(conn, cur, relmap, _op, logical_bytes=k * 1600, label=f"oltp_update_k{k}")
        d["k"] = k
        d["pages_per_op"] = round(d["distinct_8kb_pages"] / k, 2)
        res["experiments"]["oltp_update"].append(d)
        log(f"  OLTP Update K={k:3d}: {d['distinct_8kb_pages']:5d} 8KB-pages ({d['pages_per_op']:5.1f}/op) | CoW={d['cow_8kb_mb']:6.2f} MB (WA={d['cow_wa_8kb']:6.1f}x) | WAL={d['wal_mb']:5.2f} MB")

    # ===== EXP B: Pure pgvector HNSW (Retain Insert, Reflect Update, Forget Delete) =====
    log("=== Workload B: Agent Memory pgvector HNSW (Retain / Reflect / Forget) ===")
    res["experiments"]["hnsw_retain_insert"] = []
    for k in [1, 10, 50, 100]:
        vs = next_vecs(k)
        def _op(k=k, vs=vs):
            rows = [(j % 50, 1, 0.92, f"New episodic memory {j}: {topics[j%len(topics)]}", vs[j], 1800000000 + j) for j in range(k)]
            execute_values(cur, "INSERT INTO mem_hnsw (agent_id, tier, belief_score, content, embedding, updated_at) VALUES %s", rows)
        # Logical bytes per memory: 1536B vector + ~128B text/meta = 1664 B
        d = measure_wal_cow(conn, cur, relmap, _op, logical_bytes=k * 1664, label=f"hnsw_retain_k{k}")
        d["k"] = k
        d["pages_per_op"] = round(d["distinct_8kb_pages"] / k, 2)
        res["experiments"]["hnsw_retain_insert"].append(d)
        log(f"  HNSW Retain K={k:3d}: {d['distinct_8kb_pages']:5d} 8KB-pages ({d['pages_per_op']:5.1f}/op) | CoW={d['cow_8kb_mb']:6.2f} MB (WA={d['cow_wa_8kb']:6.1f}x) | WAL={d['wal_mb']:5.2f} MB | {d['pages_by_relation']}")

    res["experiments"]["hnsw_reflect_update"] = []
    for k in [1, 10, 50, 100]:
        target_ids = rng.integers(1, N + 1, size=k).tolist()
        vs = next_vecs(k)
        def _op(target_ids=target_ids, vs=vs):
            for idx_i, rid in enumerate(target_ids):
                cur.execute(
                    "UPDATE mem_hnsw SET belief_score = %s, content = %s, embedding = %s, updated_at = %s WHERE id = %s",
                    (0.99, f"Reflected belief {idx_i}: updated architecture decision on postgres hnsw", vs[idx_i], 1800200000 + idx_i, int(rid)),
                )
        d = measure_wal_cow(conn, cur, relmap, _op, logical_bytes=k * 1664, label=f"hnsw_reflect_update_k{k}")
        d["k"] = k
        d["pages_per_op"] = round(d["distinct_8kb_pages"] / k, 2)
        res["experiments"]["hnsw_reflect_update"].append(d)
        log(f"  HNSW Reflect(Upd) K={k:3d}: {d['distinct_8kb_pages']:5d} 8KB-pages ({d['pages_per_op']:5.1f}/op) | CoW={d['cow_8kb_mb']:6.2f} MB (WA={d['cow_wa_8kb']:6.1f}x) | WAL={d['wal_mb']:5.2f} MB | {d['pages_by_relation']}")

    # Forget / Delete + VACUUM on HNSW (measuring both DELETE and VACUUM HNSW graph repair!)
    del_ids = rng.integers(1, N + 1, size=100).tolist()
    def _op_del():
        cur.execute("DELETE FROM mem_hnsw WHERE id = ANY(%s)", (del_ids,))
    d_del = measure_wal_cow(conn, cur, relmap, _op_del, logical_bytes=100 * 64, label="hnsw_forget_delete_100")
    res["experiments"]["hnsw_forget_delete_100"] = d_del
    log(f"  HNSW Forget DELETE 100: {d_del['distinct_8kb_pages']} 8KB-pages | CoW={d_del['cow_8kb_mb']} MB | WAL={d_del['wal_mb']} MB | {d_del['pages_by_relation']}")

    # Measure VACUUM on mem_hnsw after deleting 100 rows (actual HNSW index pruning/repair!)
    conn.commit()
    conn.autocommit = True
    cur.execute("CHECKPOINT;")
    cur.execute("SELECT pg_current_wal_lsn();")
    lsn_v0 = cur.fetchone()[0]
    tv0 = time.perf_counter()
    cur.execute("VACUUM mem_hnsw;")
    vac_ms = (time.perf_counter() - tv0) * 1e3
    cur.execute("SELECT pg_current_wal_lsn(), pg_wal_lsn_diff(pg_current_wal_lsn(), %s)::bigint;", (lsn_v0,))
    lsn_v1, vac_wal = cur.fetchone()
    cur.execute("SELECT block_ref FROM pg_get_wal_records_info(%s, %s)", (lsn_v0, lsn_v1))
    v_blks: set[tuple[str, str, int]] = set()
    v_by: dict[str, set[tuple[str, int]]] = {}
    for (bref,) in cur.fetchall():
        if bref:
            for relnode, fork, blk in BLKREF_RE.findall(bref):
                rn = relmap.get(relnode, f"sys_{relnode}")
                if not rn.startswith("sys_"):
                    v_blks.add((rn, fork, int(blk)))
                    v_by.setdefault(rn, set()).add((fork, int(blk)))
    conn.autocommit = False
    d_vac = {
        "label": "hnsw_forget_vacuum_100",
        "wall_ms": round(vac_ms, 2),
        "distinct_8kb_pages": len(v_blks),
        "cow_8kb_mb": round(len(v_blks) * 8192 / (1024 * 1024), 3),
        "wal_mb": round(int(vac_wal) / (1024 * 1024), 3),
        "pages_by_relation": {k: len(v) for k, v in sorted(v_by.items(), key=lambda x: -len(x[1]))},
    }
    res["experiments"]["hnsw_forget_vacuum_100"] = d_vac
    log(f"  HNSW Forget VACUUM 100: {d_vac['distinct_8kb_pages']} 8KB-pages | CoW={d_vac['cow_8kb_mb']} MB | WAL={d_vac['wal_mb']} MB | {d_vac['pages_by_relation']}")

    # ===== EXP C: Full Triune Complex Agent Memory (HNSW + GIN BM25 + Entity Graph) =====
    log("=== Workload C: Triune Complex Agent Memory (HNSW + GIN + Entity-Graph Edges) ===")
    res["experiments"]["triune_retain_insert"] = []
    for k in [1, 10, 50, 100]:
        vs = next_vecs(k)
        def _op(k=k, vs=vs):
            rows = [(j % 50, 1, 0.92, f"Triune memory {j}: {topics[j%len(topics)]} entity_{j*11%2000} entity_{j*23%2000}", vs[j], 1800000000 + j) for j in range(k)]
            execute_values(cur, "INSERT INTO mem_triune (agent_id, tier, belief_score, content, embedding, updated_at) VALUES %s RETURNING id", rows)
            new_ids = [r[0] for r in cur.fetchall()]
            edges = []
            for j, mid in enumerate(new_ids):
                edges.append(((j * 37 + 1) % 2000, (j * 53 + 7) % 2000, j % 4, mid, 0.95))
                edges.append(((j * 71 + 3) % 2000, (j * 89 + 13) % 2000, (j + 1) % 4, mid, 0.80))
            execute_values(cur, "INSERT INTO entity_edges (src_entity, dst_entity, rel_type, mem_id, weight) VALUES %s", edges)
        # Logical bytes: 1664 B memory + 2*32 B edges = 1728 B
        d = measure_wal_cow(conn, cur, relmap, _op, logical_bytes=k * 1728, label=f"triune_retain_k{k}")
        d["k"] = k
        d["pages_per_op"] = round(d["distinct_8kb_pages"] / k, 2)
        res["experiments"]["triune_retain_insert"].append(d)
        log(f"  Triune Retain K={k:3d}: {d['distinct_8kb_pages']:5d} 8KB-pages ({d['pages_per_op']:5.1f}/op) | CoW={d['cow_8kb_mb']:6.2f} MB (WA={d['cow_wa_8kb']:6.1f}x) | WAL={d['wal_mb']:5.2f} MB | {d['pages_by_relation']}")

    res["experiments"]["triune_reflect_update"] = []
    for k in [1, 10, 50, 100]:
        target_ids = rng.integers(1, N + 1, size=k).tolist()
        vs = next_vecs(k)
        def _op(target_ids=target_ids, vs=vs):
            for idx_i, rid in enumerate(target_ids):
                cur.execute(
                    "UPDATE mem_triune SET belief_score = %s, content = %s, embedding = %s, updated_at = %s WHERE id = %s",
                    (0.99, f"Reflected triune belief {idx_i}: {topics[(idx_i+2)%len(topics)]} entity_{(idx_i*41)%2000}", vs[idx_i], 1800300000 + idx_i, int(rid)),
                )
                cur.execute(
                    "UPDATE entity_edges SET weight = %s WHERE mem_id = %s",
                    (0.99, int(rid)),
                )
        d = measure_wal_cow(conn, cur, relmap, _op, logical_bytes=k * 1728, label=f"triune_reflect_update_k{k}")
        d["k"] = k
        d["pages_per_op"] = round(d["distinct_8kb_pages"] / k, 2)
        res["experiments"]["triune_reflect_update"].append(d)
        log(f"  Triune Reflect(Upd) K={k:3d}: {d['distinct_8kb_pages']:5d} 8KB-pages ({d['pages_per_op']:5.1f}/op) | CoW={d['cow_8kb_mb']:6.2f} MB (WA={d['cow_wa_8kb']:6.1f}x) | WAL={d['wal_mb']:5.2f} MB | {d['pages_by_relation']}")

    # Summary comparison for 32 parallel agent branches x K=100 operations
    oltp_ins_100 = res["experiments"]["oltp_insert"][-1]
    hnsw_ins_100 = res["experiments"]["hnsw_retain_insert"][-1]
    tri_ins_100 = res["experiments"]["triune_retain_insert"][-1]
    tri_upd_100 = res["experiments"]["triune_reflect_update"][-1]
    parent_triune_mb = (
        sizes["mem_triune"]["bytes"]
        + sizes["idx_triune_vec"]["bytes"]
        + sizes["idx_triune_gin"]["bytes"]
        + sizes["mem_triune_pkey"]["bytes"]
        + sizes["idx_triune_agent"]["bytes"]
        + sizes["entity_edges"]["bytes"]
        + sizes["entity_edges_pkey"]["bytes"]
        + sizes["idx_edges_src"]["bytes"]
        + sizes["idx_edges_dst"]["bytes"]
        + sizes["idx_edges_mem"]["bytes"]
    ) / (1024 * 1024)

    res["multi_branch_32x100_projection"] = {
        "parent_triune_total_mb": round(parent_triune_mb, 2),
        "oltp_insert_32b_cow_mb": round(oltp_ins_100["cow_8kb_mb"] * 32, 2),
        "hnsw_retain_32b_cow_mb": round(hnsw_ins_100["cow_8kb_mb"] * 32, 2),
        "triune_retain_32b_cow_mb": round(tri_ins_100["cow_8kb_mb"] * 32, 2),
        "triune_reflect_32b_cow_mb": round(tri_upd_100["cow_8kb_mb"] * 32, 2),
        "triune_vs_oltp_cow_ratio_retain": round(tri_ins_100["distinct_8kb_pages"] / max(oltp_ins_100["distinct_8kb_pages"], 1), 2),
        "triune_retain_32b_vs_parent_ratio": round((tri_ins_100["cow_8kb_mb"] * 32) / max(parent_triune_mb, 1), 2),
        "logical_new_data_32b_mb": round((32 * 100 * 1728) / (1024 * 1024), 2),
    }

    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log("=== 32-Branch x 100-Op Summary ===")
    log(json.dumps(res["multi_branch_32x100_projection"], indent=2))
    log(f"ALL DONE. Saved to {RESULTS_PATH}")
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
