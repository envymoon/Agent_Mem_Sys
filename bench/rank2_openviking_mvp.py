#!/usr/bin/env python3
"""Rank 2 MVP — OpenViking (volcengine/OpenViking 0.5.9) under CPU-SLM background memory write contention.

Measures:
  1. Real OpenViking hierarchical ingestion: add_resource() + session.commit() (L0/L1/L2 generation + RAGFS + Vector Index)
     driven by CPU-SLM (Qwen2.5-1.5B-Instruct Q4 on 6 physical cores).
  2. Real OpenViking online retrieval: find() (hierarchical directory + vector search) & L0/L1/L2 reads under:
       - G0:  Baseline alone
       - G2:  Unisolated co-location with CPU-SLM 3B (t=6 & t=12)
       - G3:  OS logical core split (SLM on 0-5 vs OpenViking on 6-11 — HT siblings)
       - G3b: TRUE disjoint physical core split (SLM on physical cores 0,1,2 vs OpenViking on 3,4,5 — zero HT sharing)
  3. On-disk storage & RSS breakdown of OpenViking (RAGFS vs Vector Index vs L0/L1/L2).

Fast GPU embedding microservice (BAAI/bge-small-en-v1.5 on L4 CUDA, ~1-2 ms) is used so retrieval latency reflects
OpenViking's host CPU/DRAM/storage path cleanly without CPU embedding bottleneck.
"""
from __future__ import annotations

import http.server
import json
import os
import shutil
import socketserver
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request

OUT_DIR = "/content/rank2_ov_mvp"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")

EXTRACT_PROMPT = (
    "You are an agent memory extraction engine. Extract structured atomic facts, entities, temporal relations, "
    "and user preferences as strict JSON from the following multi-turn engineering conversation:\n\n"
    + (
        "User: We migrated our checkout E2E tests from Cypress to Playwright using TypeScript last Tuesday. "
        "The CI pipeline runs on GitHub Actions with PostgreSQL 16 and Redis 7.4 in Docker Compose. "
        "Please remember we prefer concise technical diffs and never auto-merge PRs touching auth middleware. "
        "Also Alice owns the billing service and Bob owns the vector index cluster on NVMe RAID-0.\n"
        "Assistant: Noted. I will use Playwright with TypeScript for checkout tests, target GitHub Actions CI "
        "with Postgres 16 and Redis 7.4, keep diffs concise, and flag auth middleware PRs for manual review.\n"
    ) * 6
    + "\nReturn JSON with keys: facts[], entities[], relations[], preferences[]."
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: str, check: bool = False, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout, check=check)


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
        "max": round(max(vals), 3),
    }


def http_json(url: str, payload: dict | None = None, method: str | None = None, timeout: float = 180) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method=method or ("POST" if data is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def start_gpu_embed_server(port: int = 8094) -> threading.Thread:
    """Tiny OpenAI-compatible /v1/embeddings server on GPU L4 (384-dim, ~1 ms/call)."""
    log("Loading BAAI/bge-small-en-v1.5 on GPU L4 for fast embedding endpoint...")
    run_cmd("pip install -q sentence-transformers", check=True, timeout=180)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    # Warmup
    _ = model.encode(["warmup"], normalize_embeddings=True)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            inp = body.get("input", "")
            if isinstance(inp, str):
                inp = [inp]
            vecs = model.encode(inp, normalize_embeddings=True).tolist()
            resp = {
                "object": "list",
                "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
                "model": body.get("model", "bge-small-en-v1.5"),
                "usage": {"prompt_tokens": sum(len(x.split()) for x in inp), "total_tokens": sum(len(x.split()) for x in inp)},
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = ThreadedServer(("127.0.0.1", port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    log(f"GPU embed server ready at http://127.0.0.1:{port}/v1/embeddings (dim=384)")
    return th


def setup_llama_and_models() -> tuple[str, dict[str, str]]:
    llama_dir = "/content/llama_bin"
    server_bin = None
    if os.path.isdir(llama_dir):
        for root, _, files in os.walk(llama_dir):
            if "llama-server" in files:
                server_bin = os.path.join(root, "llama-server")
                break
    if not server_bin:
        log("Downloading llama.cpp b13403 Ubuntu x64 binary...")
        os.makedirs(llama_dir, exist_ok=True)
        url = "https://github.com/ggml-org/llama.cpp/releases/download/b13403/llama-b13403-bin-ubuntu-x64.tar.gz"
        arc = os.path.join(llama_dir, os.path.basename(url))
        run_cmd(f"curl -sSL -o '{arc}' '{url}'", check=True, timeout=300)
        run_cmd(f"tar -xzf '{arc}' -C '{llama_dir}'", check=True)
        for root, _, files in os.walk(llama_dir):
            if "llama-server" in files:
                server_bin = os.path.join(root, "llama-server")
                os.chmod(server_bin, 0o755)
                break
    run_cmd("pip install -q huggingface_hub psutil", check=True, timeout=120)
    from huggingface_hub import hf_hub_download
    models = {}
    for key, repo, fname in [
        ("qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("qwen3b", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    ]:
        models[key] = hf_hub_download(repo_id=repo, filename=fname, local_dir="/content/models")
    log(f"llama-server + models ready")
    return server_bin, models


class LlamaCPUServer:
    def __init__(self, server_bin: str, model_path: str, threads: int, cpuset: str | None = None, port: int = 8091):
        self.server_bin = server_bin
        self.model_path = model_path
        self.threads = threads
        self.cpuset = cpuset
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.url = f"http://127.0.0.1:{port}"

    def start(self) -> None:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.path.dirname(self.server_bin) + ":" + env.get("LD_LIBRARY_PATH", "")
        cmd = (["taskset", "-c", self.cpuset] if self.cpuset else []) + [
            self.server_bin, "-m", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "-ngl", "0", "-t", str(self.threads), "-tb", str(self.threads),
            "-c", "4096", "-np", "1", "--no-webui",
        ]
        self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited ({self.proc.returncode})")
            try:
                http_json(f"{self.url}/health", timeout=2)
                return
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("llama-server health timeout")

    def run_extract_once(self, max_tokens: int = 160) -> dict:
        t0 = time.perf_counter()
        resp = http_json(
            f"{self.url}/v1/chat/completions",
            {"model": "local", "messages": [{"role": "user", "content": EXTRACT_PROMPT}], "max_tokens": max_tokens, "temperature": 0.0},
            timeout=180,
        )
        timings = resp.get("timings") or {}
        return {"wall_ms": round((time.perf_counter() - t0) * 1e3, 2), "gen_tok_s": round(timings.get("predicted_per_second", 0.0), 2)}

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def start_slm_worker(srv: LlamaCPUServer, stop_evt: threading.Event, stats: list[dict]) -> threading.Thread:
    def _loop():
        while not stop_evt.is_set():
            try:
                stats.append(srv.run_extract_once(max_tokens=160))
            except Exception:
                time.sleep(0.2)
    th = threading.Thread(target=_loop, daemon=True)
    th.start()
    return th


def dir_size_bytes(path: str) -> int:
    total = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return total


def main() -> None:
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res["cpu_topology"] = run_cmd("lscpu -e").stdout.strip()
    server_bin, models = setup_llama_and_models()
    start_gpu_embed_server(port=8094)

    # Install openviking in isolated venv
    venv = "/content/.venv-openviking"
    if not os.path.exists(f"{venv}/bin/openviking-server"):
        log("Installing openviking into isolated venv...")
        run_cmd("command -v uv >/dev/null || pip install -q uv", check=True)
        run_cmd(f"uv venv -q -p 3.12 {venv}", check=True)
        r = run_cmd(f"uv pip install -q --python {venv}/bin/python openviking openviking-sdk", timeout=300)
        if r.returncode != 0:
            r = run_cmd(f"uv pip install -q --python {venv}/bin/python openviking", timeout=300)
        res["ov_version"] = run_cmd(f"{venv}/bin/python -c 'import openviking; print(openviking.__version__)'").stdout.strip()
    log(f"OpenViking version: {res.get('ov_version')}")

    # Write ~/.openviking/ov.conf pointing embedding -> GPU 8094 and vlm -> CPU-SLM 8091
    ov_data = "/content/ov_workspace"
    shutil.rmtree(ov_data, ignore_errors=True)
    os.makedirs(ov_data, exist_ok=True)
    ov_conf_dir = os.path.expanduser("~/.openviking")
    os.makedirs(ov_conf_dir, exist_ok=True)
    ov_conf = {
        "server": {"host": "127.0.0.1", "port": 1933},
        "storage": {"workspace": ov_data},
        "embedding": {
            "dense": {
                "provider": "openai",
                "api_base": "http://127.0.0.1:8094/v1",
                "api_key": "sk-local",
                "model": "bge-small-en-v1.5",
                "dimension": 384,
            }
        },
        "vlm": {
            "provider": "openai",
            "api_base": "http://127.0.0.1:8091/v1",
            "api_key": "sk-local",
            "model": "local",
        },
    }
    json.dump(ov_conf, open(os.path.join(ov_conf_dir, "ov.conf"), "w"), indent=2)

    # Start CPU-SLM 1.5B (t=6) for OpenViking ingestion (L0/L1/L2 generation + session commit)
    slm_ingest = LlamaCPUServer(server_bin, models["qwen1.5b"], threads=6, cpuset="0-5", port=8091)
    slm_ingest.start()

    # Start openviking-server
    ov_log = open(os.path.join(OUT_DIR, "openviking_server.log"), "w")
    ov_proc = subprocess.Popen([f"{venv}/bin/openviking-server"], stdout=ov_log, stderr=subprocess.STDOUT)
    ready = False
    for _ in range(90):
        if ov_proc.poll() is not None:
            break
        try:
            http_json("http://127.0.0.1:1933/health", timeout=2)
            ready = True
            break
        except Exception:
            time.sleep(1.0)
    if not ready:
        res["status"] = "server_start_failed"
        res["log_tail"] = open(os.path.join(OUT_DIR, "openviking_server.log")).read()[-2500:]
        slm_ingest.stop()
        json.dump(res, open(RESULTS_PATH, "w"), indent=2)
        log("OpenViking server failed to start! Tail:\n" + res["log_tail"][-800:])
        return

    log("openviking-server is UP on :1933!")

    # Create 8 hierarchical markdown docs (4 modules x 2 services) to populate viking://resources/
    docs_dir = "/content/ov_docs"
    shutil.rmtree(docs_dir, ignore_errors=True)
    for mod in ["billing", "auth", "checkout", "search"]:
        os.makedirs(os.path.join(docs_dir, mod), exist_ok=True)
        for i in range(2):
            p = os.path.join(docs_dir, mod, f"service_{mod}_{i}.md")
            with open(p, "w") as f:
                f.write(
                    f"# Service {mod}_{i} Architecture & Runbook\n\n"
                    f"Owner: Engineer_{i%4}. Primary DB: PostgreSQL 16 + pgvector HNSW (ef=200, M=16).\n"
                    f"Deployment region: us-west-{1 + i%2}. SLO p99 latency target: {20 + i*2}ms.\n"
                    f"Recent incident: Migrated {mod}_{i} E2E tests from Cypress to Playwright TypeScript on GitHub Actions.\n"
                    f"Policy: Never auto-merge PRs touching {mod} authentication middleware or payment webhooks.\n"
                )

    # Helper script executed inside openviking venv so SDK matches server version cleanly
    bench_helper = os.path.join(OUT_DIR, "ov_bench_client.py")
    with open(bench_helper, "w") as f:
        f.write('''import json, os, statistics as st, sys, time
import openviking as ov
mode = sys.argv[1]
def pct(v, q): s = sorted(v); return round(s[min(len(s)-1, int(q*len(s)))], 3) if s else 0.0
def summ(v): return {"n": len(v), "mean": round(st.mean(v), 3), "p50": pct(v, .5), "p95": pct(v, .95), "p99": pct(v, .99)}

client = ov.SyncHTTPClient(url="http://127.0.0.1:1933")
client.initialize()

if mode == "populate":
    t0 = time.perf_counter()
    r = client.add_resource(path="/content/ov_docs", to="viking://resources/eng_kb", wait=True)
    add_ms = (time.perf_counter() - t0) * 1e3
    # Also test 3 session commits (memory extraction via CPU-SLM)
    commit_lats = []
    commit_errs = 0
    for i in range(3):
        ts = time.perf_counter()
        try:
            sess = client.create_session()
            sid = sess["session_id"] if isinstance(sess, dict) else getattr(sess, "session_id", str(sess))
            client.add_message(sid, role="user", content=f"Turn {i}: Remember we use Playwright TS and Postgres 16 for service_{i}, owner is Alice_{i%3}.")
            client.add_message(sid, role="assistant", content=f"Noted for service_{i}: Playwright TS, Postgres 16, owner Alice_{i%3}.")
            client.commit_session(sid)
            commit_lats.append((time.perf_counter() - ts) * 1e3)
        except Exception as e:
            commit_errs += 1
            print("commit err:", e, file=sys.stderr)
    print(json.dumps({"add_resource_8files_ms": round(add_ms, 1), "session_commit_on_cpu_slm": summ(commit_lats), "commit_errs": commit_errs}))
elif mode == "find":
    n = int(sys.argv[2])
    cpus = sys.argv[3] if len(sys.argv) > 3 else ""
    if cpus:
        os.sched_setaffinity(0, {int(x) for x in cpus.split(",")})
    queries = [
        "Which database and SLO does billing service use?",
        "What testing framework is used for checkout E2E tests?",
        "Who owns the auth middleware and what is the PR policy?",
        "What region is search service deployed in?",
    ]
    # Warmup 2 queries
    for wq in range(2):
        try:
            client.find(queries[wq], limit=5)
        except Exception:
            pass
    lats = []
    hits = []
    errs = 0
    for i in range(n):
        t0 = time.perf_counter()
        try:
            res_q = client.find(queries[i % len(queries)], limit=5)
            lats.append((time.perf_counter() - t0) * 1e3)
            if isinstance(res_q, dict):
                h = sum(len(res_q.get(k) or []) for k in ("resources", "memories", "skills", "results"))
            else:
                h = sum(len(getattr(res_q, k, None) or []) for k in ("resources", "memories", "skills", "results"))
            hits.append(h)
        except Exception as e:
            errs += 1
            if errs <= 2: print("find err:", e, file=sys.stderr)
    d = summ(lats); d["errors"] = errs; d["hits_mean"] = round(st.mean(hits), 2) if hits else 0.0
    print(json.dumps(d))
''')

    log("Populating OpenViking (8 hierarchical docs + 3 session commits on CPU-SLM 1.5B)...")
    hb_stop = threading.Event()
    def _hb():
        t0_hb = time.time()
        while not hb_stop.wait(15.0):
            log(f"  ...populate still running ({int(time.time() - t0_hb)}s)")
    threading.Thread(target=_hb, daemon=True).start()
    try:
        r_pop = run_cmd(f"{venv}/bin/python {bench_helper} populate", timeout=420)
    finally:
        hb_stop.set()
    log(f"Populate stdout: {r_pop.stdout.strip()} | stderr: {r_pop.stderr.strip()[-300:]}")
    try:
        res["populate"] = json.loads(r_pop.stdout.strip().splitlines()[-1])
    except Exception:
        res["populate_raw"] = {"stdout": r_pop.stdout[-1000:], "stderr": r_pop.stderr[-1000:]}

    # Check workspace disk footprint & RSS
    res["ov_workspace_bytes"] = dir_size_bytes(ov_data)
    res["ov_rss_mb"] = round(int(run_cmd(f"ps -o rss= -p {ov_proc.pid}").stdout.strip() or 0) / 1024.0, 1)
    log(f"OpenViking disk={res['ov_workspace_bytes']/1024:.1f} KB, RSS={res['ov_rss_mb']} MB")

    # Stop ingestion SLM; run G0 / G2 / G3 / G3b on OpenViking find()
    slm_ingest.stop()

    def run_find_bench(n: int = 40, cpus: str = "") -> dict:
        cmd = f"{venv}/bin/python {bench_helper} find {n} {cpus}"
        r = run_cmd(cmd, timeout=180)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            return {"raw_out": r.stdout[-400:], "raw_err": r.stderr[-400:]}

    def slm_mean(st_list: list[dict]) -> float:
        vals = [x["gen_tok_s"] for x in st_list if x.get("gen_tok_s", 0) > 0]
        return round(st.mean(vals), 2) if vals else 0.0

    # G0: Baseline alone
    log("[OV-G0] OpenViking find() baseline alone...")
    res["G0_ov_find"] = run_find_bench(40)
    log(f"  G0: {res['G0_ov_find']}")

    # G2: Unisolated co-location with CPU-SLM 3B (t=6 & t=12)
    for idx_th, th in enumerate([6, 12]):
        log(f"[OV-G2] OpenViking find() + CPU-SLM 3B (t={th} unisolated)...")
        slm = LlamaCPUServer(server_bin, models["qwen3b"], threads=th, cpuset=None, port=8101 + idx_th)
        slm.start()
        stop_e = threading.Event(); st_list: list[dict] = []
        w = start_slm_worker(slm, stop_e, st_list)
        time.sleep(1.5)
        d = run_find_bench(40)
        stop_e.set(); slm.stop(); w.join(timeout=5)
        d["slm_gen_tok_s_mean"] = slm_mean(st_list)
        res[f"G2_ov_find_slm3b_t{th}"] = d
        log(f"  G2 t={th}: {d}")

    # G3: Logical core split (HT siblings: SLM on 0-5 t=6, OpenViking on 6-11)
    log("[OV-G3] OpenViking (cores 6-11) + CPU-SLM 3B (cores 0-5, t=6 — HT siblings)...")
    run_cmd(f"taskset -acp 6-11 {ov_proc.pid} >/dev/null 2>&1 || true")
    slm = LlamaCPUServer(server_bin, models["qwen3b"], threads=6, cpuset="0-5", port=8103)
    slm.start()
    stop_e = threading.Event(); st_list = []
    w = start_slm_worker(slm, stop_e, st_list)
    time.sleep(1.5)
    d = run_find_bench(40, "6,7,8,9,10,11")
    stop_e.set(); slm.stop(); w.join(timeout=5)
    d["slm_gen_tok_s_mean"] = slm_mean(st_list)
    res["G3_ov_find_ht_siblings"] = d
    log(f"  G3 (HT siblings): {d}")

    # G3b: TRUE disjoint physical cores (SLM on physical cores 0,1,2 t=3; OpenViking on physical cores 3,4,5)
    log("[OV-G3b] OpenViking (phys cores 3,4,5) + CPU-SLM 3B (phys cores 0,1,2, t=3 — TRUE disjoint)...")
    run_cmd(f"taskset -acp 3,4,5 {ov_proc.pid} >/dev/null 2>&1 || true")
    res["G0b_ov_find_phys_3c"] = run_find_bench(40, "3,4,5")
    slm = LlamaCPUServer(server_bin, models["qwen3b"], threads=3, cpuset="0,1,2", port=8104)
    slm.start()
    stop_e = threading.Event(); st_list = []
    w = start_slm_worker(slm, stop_e, st_list)
    time.sleep(1.5)
    d = run_find_bench(40, "3,4,5")
    stop_e.set(); slm.stop(); w.join(timeout=5)
    d["slm_gen_tok_s_mean"] = slm_mean(st_list)
    res["G3b_ov_find_true_disjoint_phys"] = d
    log(f"  G0b (phys 3c alone): {res['G0b_ov_find_phys_3c']}")
    log(f"  G3b (TRUE disjoint phys cores): {res['G3b_ov_find_true_disjoint_phys']}")

    ov_proc.terminate()
    res["status"] = "ok"
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log(f"ALL DONE. Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
