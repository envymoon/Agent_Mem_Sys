#!/usr/bin/env python3
"""Rank 2 G3b Fill-In — Real Hindsight (PostgreSQL+pgvector) on TRUE disjoint physical cores.

Measures:
  - G0b_hindsight_recall_phys_3c: Hindsight + PostgreSQL pinned strictly to physical cores 3,4,5 (no SLM).
  - G3b_hindsight_recall_true_disjoint_phys: Hindsight + PostgreSQL on 3,4,5 while CPU-SLM 3B (t=3) runs on 0,1,2
    (zero SMT/Hyper-Threading sharing; isolates pure shared L3 LLC + Host DDR IMC contention).
"""
from __future__ import annotations

import json
import os
import statistics as st
import subprocess
import threading
import time
import urllib.request

OUT_DIR = "/content/rank2_hindsight_g3b"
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


def find_llama_and_models() -> tuple[str, dict[str, str]]:
    llama_dir = "/content/llama_bin"
    server_bin = None
    if os.path.isdir(llama_dir):
        for root, _, files in os.walk(llama_dir):
            if "llama-server" in files:
                server_bin = os.path.join(root, "llama-server")
                break
    if not server_bin:
        log("Downloading llama.cpp b13403...")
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
    run_cmd("pip install -q huggingface_hub", check=True, timeout=120)
    from huggingface_hub import hf_hub_download
    models = {}
    for key, repo, fname in [
        ("qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("qwen3b", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    ]:
        models[key] = hf_hub_download(repo_id=repo, filename=fname, local_dir="/content/models")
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


def setup_postgres() -> str:
    log("Setting up PostgreSQL + pgvector...")
    run_cmd("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql postgresql-contrib", timeout=300)
    pgv = run_cmd("pg_lsclusters -h | awk '{print $1}' | head -1").stdout.strip() or "14"
    run_cmd(f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql-{pgv}-pgvector || true", timeout=180)
    run_cmd("service postgresql start", check=True)
    run_cmd("su - postgres -c \"psql -c \\\"ALTER USER postgres WITH PASSWORD 'postgres';\\\"\"", check=False)
    run_cmd("su - postgres -c \"psql -c 'DROP DATABASE IF EXISTS hindsight;'\"", check=False)
    run_cmd("su - postgres -c \"psql -c 'CREATE DATABASE hindsight;'\"", check=True)
    run_cmd("su - postgres -c \"psql -d hindsight -c 'CREATE EXTENSION IF NOT EXISTS vector;'\"", check=False)
    return "postgresql://postgres:postgres@127.0.0.1:5432/hindsight"


def main() -> None:
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res["cpu_topology"] = run_cmd("lscpu -e").stdout.strip()
    server_bin, models = find_llama_and_models()
    db_url = setup_postgres()

    venv = "/content/.venv-hindsight"
    if not os.path.exists(f"{venv}/bin/hindsight-api"):
        log("Installing hindsight-api into isolated venv...")
        run_cmd("command -v uv >/dev/null || pip install -q uv", check=True)
        run_cmd(f"uv venv -q -p 3.12 {venv}", check=True)
        run_cmd(f"uv pip install -q --python {venv}/bin/python 'hindsight-api' 'openai<3'", check=True, timeout=300)

    # Start CPU-SLM 1.5B (t=6) for retain() population
    slm = LlamaCPUServer(server_bin, models["qwen1.5b"], threads=6, cpuset="0-5", port=8092)
    slm.start()

    env = os.environ.copy()
    env.update({
        "HINDSIGHT_API_DATABASE_URL": db_url,
        "HINDSIGHT_API_LLM_PROVIDER": "openai",
        "HINDSIGHT_API_LLM_BASE_URL": f"{slm.url}/v1",
        "HINDSIGHT_API_LLM_API_KEY": "sk-local",
        "HINDSIGHT_API_LLM_MODEL": "local",
        "HINDSIGHT_API_HOST": "127.0.0.1",
        "HINDSIGHT_API_PORT": "8888",
    })
    hs_log = open(os.path.join(OUT_DIR, "hindsight_api.log"), "w")
    hs_proc = subprocess.Popen([f"{venv}/bin/hindsight-api"], env=env, stdout=hs_log, stderr=subprocess.STDOUT)
    ready = False
    for _ in range(120):
        if hs_proc.poll() is not None:
            break
        try:
            http_json("http://127.0.0.1:8888/health", timeout=2)
            ready = True
            break
        except Exception:
            time.sleep(1.0)
    if not ready:
        res["status"] = "start_failed"
        res["log_tail"] = open(os.path.join(OUT_DIR, "hindsight_api.log")).read()[-2000:]
        slm.stop()
        json.dump(res, open(RESULTS_PATH, "w"), indent=2)
        log("hindsight-api failed to start!")
        return

    log("hindsight-api UP! Populating bank with 15 real retain() calls on CPU-SLM 1.5B...")
    bank = "rank2_bank"
    retain_lats = []
    retain_errs = 0
    for i in range(15):
        txt = (
            f"Session {i}: User discussed migrating microservice_{i} from MySQL to PostgreSQL 16 with pgvector. "
            f"Engineer Alice_{i%4} benchmarked HNSW latency at {10+i}ms and decided to deploy in us-west-2 on Kubernetes."
        )
        t0 = time.perf_counter()
        try:
            http_json(
                f"http://127.0.0.1:8888/v1/default/banks/{bank}/memories",
                {"items": [{"content": txt, "context": f"turn_{i}"}]},
                timeout=180,
            )
            retain_lats.append((time.perf_counter() - t0) * 1e3)
        except Exception as e:
            retain_errs += 1
            log(f"  retain err {i}: {e}")
    res["retain_on_cpu_slm_1.5b"] = summarize(retain_lats)
    res["retain_errors"] = retain_errs
    slm.stop()
    log(f"Populated 15 memories (errs={retain_errs}): {res['retain_on_cpu_slm_1.5b']}")

    # Pin hindsight-api + ALL postgres workers strictly to physical cores 3,4,5 (zero HT sharing with 0,1,2)
    run_cmd(f"taskset -acp 3,4,5 {hs_proc.pid} >/dev/null 2>&1 || true")
    run_cmd("for p in $(pgrep postgres); do taskset -acp 3,4,5 $p >/dev/null 2>&1 || true; done")
    os.sched_setaffinity(0, {3, 4, 5})

    def _bench_recall(n_queries: int = 30) -> dict:
        # Warmup 3 queries
        for w in range(3):
            try:
                http_json(
                    f"http://127.0.0.1:8888/v1/default/banks/{bank}/memories/recall",
                    {"query": f"Warmup query {w} about PostgreSQL and Alice", "budget": "mid", "max_tokens": 2048},
                    timeout=60,
                )
            except Exception:
                pass
        lats = []
        errs = 0
        for q_i in range(n_queries):
            t0 = time.perf_counter()
            try:
                http_json(
                    f"http://127.0.0.1:8888/v1/default/banks/{bank}/memories/recall",
                    {"query": f"What database and latency did Alice_{q_i%4} choose for microservice_{q_i%15}?",
                     "budget": "mid", "max_tokens": 2048},
                    timeout=60,
                )
                lats.append((time.perf_counter() - t0) * 1e3)
            except Exception:
                errs += 1
        d = summarize(lats)
        d["errors"] = errs
        return d

    # G0b: Fair 3-physical-core baseline (cores 3,4,5 alone, no SLM)
    log("[HS-G0b] Hindsight recall() alone on physical cores 3,4,5...")
    res["G0b_hindsight_recall_phys_3c"] = _bench_recall(30)
    log(f"  G0b (phys 3c alone): {res['G0b_hindsight_recall_phys_3c']}")

    # G3b: TRUE disjoint physical cores (Hindsight+PG on 3,4,5; CPU-SLM 3B t=3 on 0,1,2)
    log("[HS-G3b] Hindsight recall() (3,4,5) + CPU-SLM 3B (0,1,2, t=3 — TRUE disjoint physical cores)...")
    slm3 = LlamaCPUServer(server_bin, models["qwen3b"], threads=3, cpuset="0,1,2", port=8105)
    slm3.start()
    # Measure standalone 3c SLM baseline briefly first
    _ = slm3.run_extract_once(max_tokens=32)
    slm_base_r = slm3.run_extract_once(max_tokens=160)
    res["G0b_slm3b_phys_3c_gen_tok_s"] = slm_base_r["gen_tok_s"]

    stop_evt = threading.Event()
    st_list: list[dict] = []
    w = start_slm_worker(slm3, stop_evt, st_list)
    time.sleep(1.5)
    d = _bench_recall(30)
    stop_evt.set(); slm3.stop(); w.join(timeout=5)
    vals = [x["gen_tok_s"] for x in st_list if x.get("gen_tok_s", 0) > 0]
    d["slm_gen_tok_s_mean"] = round(st.mean(vals), 2) if vals else 0.0
    res["G3b_hindsight_recall_true_disjoint_phys"] = d
    log(f"  G3b (TRUE disjoint phys cores): {d} | SLM standalone 3c={res['G0b_slm3b_phys_3c_gen_tok_s']} tok/s")

    hs_proc.terminate()
    res["status"] = "ok"
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(RESULTS_PATH, "w"), indent=2)
    log(f"ALL DONE. Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
