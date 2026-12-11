#!/usr/bin/env python3
"""Deck: hardware behaviour of the BACKGROUND MEMORY-WRITE path of 5 agent-memory systems.
Single slide spec -> editable PPTX + self-contained HTML. Numbers come from
results/colab/L4/_analysis/mem_phase_hw.json (produced by analysis/mem_phase_hw.py; BG_WRITE = agent.memorize spans).
Usage: python3 analysis/mem_phase_hw.py && python3 analysis/build_bgwrite_deck.py
"""
import base64, html, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "fig_bgwrite"); os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(ROOT, "results/colab/L4/_analysis/mem_phase_hw.json")))
SYS = ["rag-pg", "mem0-pg", "mem0-qdrant", "mem0-local", "graphiti"]
BE = {"rag-pg": "postgres", "mem0-pg": "postgres", "mem0-qdrant": "qdrant", "mem0-local": "harness", "graphiti": "neo4j"}
COL = {"rag-pg": "#64748B", "mem0-pg": "#1D4ED8", "mem0-qdrant": "#0D9488", "mem0-local": "#D97706", "graphiti": "#DC2626"}
L1 = R["l1_sync_t100"]
ops = lambda rs, s: R[rs][s]["ops"]["agent.memorize(chat)"]
bw = lambda rs, s: R[rs][s]["phase_hw"]["BG_WRITE"]
f0 = lambda x: f"{x:,.0f}"
f1 = lambda x: f"{x:,.1f}"

# ---------------------------------------------------------------- charts
def chart_latency():
    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=200)
    parts = [("LLM extraction (prefill+decode+queue)", "#DC2626"), ("DB write", "#1D4ED8"), ("Embedding", "#0D9488"), ("NLP", "#D97706"), ("other", "#94A3B8")]
    left = np.zeros(len(SYS))
    vals = []
    for s in SYS:
        m = ops("l1_sync_t100", s)
        vals.append([(m["LLM decode"] + m["LLM prefill+queue"] + m["LLM queue"]) / 1000, m["DB"] / 1000, m["Embedding"] / 1000, m.get("NLP", 0) / 1000, m["other"] / 1000])
    vals = np.array(vals)
    for i, (n, c) in enumerate(parts):
        ax.barh(SYS, vals[:, i], left=left, color=c, label=n); left += vals[:, i]
    for i, s in enumerate(SYS):
        ax.text(left[i] + 0.2, i, f"{ops('l1_sync_t100', s)['wall']/1000:.2f} s" if s != "rag-pg" else "0.022 s", va="center", fontsize=9, fontweight="bold")
    ax.invert_yaxis(); ax.set_xlabel("mean wall time of one background memory write (s)"); ax.set_xlim(0, 19)
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(axis="x", alpha=.4)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); p = os.path.join(FIG, "latency.png"); fig.savefig(p, facecolor="white"); plt.close(fig); return p


def chart_cpu():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=200, gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(SYS))
    mean = [bw("l1_sync_t100", s)[f"cpu_{BE[s]}_mean"] for s in SYS]
    mx = [bw("l1_sync_t100", s)[f"cpu_{BE[s]}_max"] for s in SYS]
    a.bar(x - .18, mean, .36, color="#1D4ED8", label="mean"); a.bar(x + .18, mx, .36, color="#DC2626", label="peak (4 Hz sample)")
    a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([s.replace("mem0-", "mem0-\n") for s in SYS], fontsize=7.5)
    a.set_ylabel("memory-backend CPU % (100% = 1 core)", fontsize=8); a.set_title("Backend CPU during write (LoCoMo 100 turns)", fontsize=8.5, fontweight="bold")
    a.legend(fontsize=7); a.grid(axis="y", alpha=.4)
    labs = ["60 turns\n(conv 0)", "241 turns\n(conv 70)", "204 turns\n(conv 366)"]; keys = ["lme_i0_t60", "lme_i70_t0", "lme_i366_t0"]
    for s in ["mem0-pg", "mem0-qdrant", "mem0-local"]:
        b.plot(labs, [bw(k, s)[f"cpu_{BE[s]}_mean"] for k in keys], marker="o", color=COL[s], label=s)
    b.set_title("Mean backend CPU vs memory size (LME)", fontsize=8.5, fontweight="bold"); b.set_ylabel("%", fontsize=8); b.legend(fontsize=7); b.grid(alpha=.4)
    b.tick_params(labelsize=7.5)
    for ax in (a, b):
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); p = os.path.join(FIG, "cpu.png"); fig.savefig(p, facecolor="white"); plt.close(fig); return p


def chart_dram():
    fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=200)
    sets = [("l1_sync_t100", "LoCoMo 100t", "#94A3B8"), ("lme_i366_t0", "LME 204t", "#1D4ED8")]
    x = np.arange(len(SYS)); w = .27
    ax.bar(x - w, [bw("l1_sync_t100", s)[f"rss_{BE[s]}_max"] for s in SYS], w, color="#94A3B8", label="LoCoMo 100 turns")
    v2 = [bw("lme_i366_t0", s)[f"rss_{BE[s]}_max"] if s != "graphiti" else 0 for s in SYS]
    ax.bar(x, v2, w, color="#1D4ED8", label="LME 204 turns")
    v3 = [bw("lme_i0_t60", s)[f"rss_{BE[s]}_max"] for s in SYS]
    ax.bar(x + w, v3, w, color="#D97706", label="LME 60 turns")
    for i, s in enumerate(SYS):
        for off, v in ((-w, bw("l1_sync_t100", s)[f"rss_{BE[s]}_max"]), (0, v2[i]), (w, v3[i])):
            if v: ax.text(i + off, v + 40, f0(v), ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([f"{s}\n({BE[s]})" for s in SYS], fontsize=8)
    ax.set_ylabel("peak resident memory of the backend process (MB)", fontsize=8); ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=.4)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); p = os.path.join(FIG, "dram.png"); fig.savefig(p, facecolor="white"); plt.close(fig); return p


def chart_storage():
    fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=200)
    comps = [("io_postgres_wr", "PostgreSQL", "#1D4ED8"), ("io_qdrant_wr", "Qdrant", "#0D9488"), ("io_neo4j_wr", "Neo4j", "#DC2626"), ("io_harness_wr", "harness (in-process store)", "#D97706")]
    bot = np.zeros(len(SYS))
    for k, n, c in comps:
        v = np.array([ops("l1_sync_t100", s).get(k, 0) / 1024 for s in SYS])
        v = np.where(v < 30, 0, v) if k in ("io_neo4j_wr",) and False else v
        ax.bar(SYS, v, bottom=bot, color=c, label=n); bot += v
    for i, s in enumerate(SYS): ax.text(i, bot[i] + 8, f"{bot[i]:.0f} KB", ha="center", fontsize=8, fontweight="bold")
    ax.set_ylabel("block-layer bytes written per memory write (KB)", fontsize=8); ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=.4)
    ax.tick_params(axis="x", labelsize=8)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); p = os.path.join(FIG, "storage.png"); fig.savefig(p, facecolor="white"); plt.close(fig); return p


# ---------------------------------------------------------------- slide spec
def build_spec():
    fl, fc, fd, fcm = chart_latency(), chart_cpu(), chart_dram(), chart_storage()
    M = lambda s: ops("l1_sync_t100", s)
    W = lambda s: bw("l1_sync_t100", s)
    llm_share = lambda s: 100 * (M(s)["LLM decode"] + M(s)["LLM prefill+queue"] + M(s)["LLM queue"]) / M(s)["wall"]
    S = []
    S.append(dict(kind="title", title="Hardware Behaviour of the Background Memory-Write Path in Agent Memory Systems",
                  sub="rag-pg · mem0-pg · mem0-qdrant · mem0-local · graphiti — measured on one NVIDIA L4 (Colab). Every number is attributed to the time window of agent.memorize only; foreground answer generation is excluded.",
                  source="results/colab/L4/_analysis/mem_phase_hw.json"))
    S.append(dict(kicker="Scope & method", title="Observation: the write path can be isolated — and it is a different workload from answering",
                  table=(["Phase (per turn)", "Included?", "What runs"],
                         [["agent.memorize", "YES (this deck)", "memory-extraction LLM call(s), embedding, NLP, DB / index / graph write"],
                          ["agent.retrieve", "no", "embedding + vector / graph search (read path)"],
                          ["agent.generate", "no", "foreground answer decoding"],
                          ["cold.start", "no", "process / index start-up"]]),
                  bullets=["Each 4 Hz hardware sample (GPU NVML, per-process CPU/RSS, io counters) is assigned to the span that contains it; only BG_WRITE samples are used.",
                           "Same turns, same extraction LLM (gpt-oss-20b), sync mode: 5 systems on LoCoMo 100 turns; size sweep 60 / 241 / 204 turns on LongMemEval (graphiti: 60 turns only).",
                           "Single L4 hosts LLM, embedder and DB (simulation of a production backend)."],
                  source="analysis/mem_phase_hw.py ; results/colab/L4/*/spans.jsonl + hw.jsonl"))
    S.append(dict(kicker="Write latency", title=f"Observation: ≥{min(llm_share(s) for s in SYS[1:]):.0f}% of a memory write is the extraction LLM; the database is ≤2% — except graphiti makes it 3.7× longer",
                  chart=fl,
                  bullets=[f"mem0-pg/qdrant/local: {f0(M('mem0-pg')['wall'])} / {f0(M('mem0-qdrant')['wall'])} / {f0(M('mem0-local')['wall'])} ms per write, LLM share {llm_share('mem0-pg'):.0f}–{llm_share('mem0-qdrant'):.0f}%; DB {M('mem0-pg')['DB']:.0f}–{M('mem0-local')['DB']:.0f} ms.",
                           f"graphiti: {f0(M('graphiti')['wall'])} ms mean, p95 {f0(M('graphiti')['p95'])} ms (mem0-pg p95 {f0(M('mem0-pg')['p95'])} ms); {M('graphiti')['n_llm']:.1f} LLM calls and {M('graphiti')['completion_tok']:.0f} generated tokens per write vs 1.0 and ~{M('mem0-pg')['completion_tok']:.0f}.",
                           f"rag-pg has no LLM in its write path: {M('rag-pg')['wall']:.0f} ms (embedding {M('rag-pg')['Embedding']:.0f} ms + DB {M('rag-pg')['DB']:.0f} ms), ~{M('mem0-pg')['wall']/M('rag-pg')['wall']:.0f}× faster than mem0-pg."],
                  source="l1_gptoss20b_*_sync_t100/breakdown_multi.json → ops['agent.memorize(chat)']"))
    g = lambda s: W(s)
    S.append(dict(kicker="GPU during memory writes", title="Observation: memory extraction alone saturates the L4 — ~89% util, 70.7 W (98% of the 72 W cap), SM clock throttled to ~1.45 GHz",
                  table=(["System", "GPU util %", "Mem-BW util %", "Power W", "SM MHz", "PCIe H2D / D2H MB/s", "LLM calls", "prompt / gen tok"],
                         [[s, f1(g(s)["gpu_util_mean"]), f1(g(s)["gpu_mem_bw_util_mean"]), f1(g(s)["gpu_power_w_mean"]), f0(g(s)["gpu_sm_mhz_mean"]),
                           f"{g(s)['pcie_h2d_mbs_mean']:.0f} / {g(s)['pcie_d2h_mbs_mean']:.0f}", f1(M(s)["n_llm"]), f"{M(s)['prompt_tok']:.0f} / {M(s)['completion_tok']:.0f}"] for s in SYS]),
                  bullets=["Util, power and clock are the same (±2%) for the three mem0 backends: the vector store choice does not change GPU state of the write path.",
                           "SM clock sits at 71% of the 2,040 MHz boost while power is pinned at the cap → write-path GPU work is power-limited, memory-bandwidth heavy (BW util ≈ 90%).",
                           "graphiti: 4.1 calls and 3.5× the generated tokens per write → GPU busy ~3.7× longer per memory item.",
                           "PCIe traffic is <100 MB/s (<1% of Gen3 x16).",
                           "rag-pg window is only ~1.5 s (no LLM); its GPU columns are the co-running foreground, not write cost."],
                  source="analysis/mem_phase_hw.py → l1_sync_t100.<system>.phase_hw.BG_WRITE (hw.jsonl gpu[0])"))
    lm = lambda k: bw(k, "mem0-local")["cpu_harness_mean"]
    S.append(dict(kicker="CPU during memory writes", title=f"Observation: the in-process store (mem0-local) bursts to all 12 cores during writes; its mean CPU is {lm('lme_i0_t60'):.0f}% at 60 turns vs {lm('lme_i70_t0'):.0f}–{lm('lme_i366_t0'):.0f}% at 204–241 turns (11% on a 60-turn conversation, 59–66% on 204–241-turn ones); external DBs stay <3%",
                  chart=fc,
                  bullets=[f"mem0-local (different conversations, not a controlled size sweep): peak {bw('lme_i70_t0','mem0-local')['cpu_harness_max']:.0f}% (all 12 cores) in every LME size; mean {lm('lme_i0_t60'):.0f}% (60 turns) → {lm('lme_i70_t0'):.0f}% (241 turns) → {lm('lme_i366_t0'):.0f}% (204 turns).",
                           f"mem0-pg / qdrant backend mean {bw('lme_i366_t0','mem0-pg')['cpu_postgres_mean']:.1f}% / {bw('lme_i366_t0','mem0-qdrant')['cpu_qdrant_mean']:.1f}% (LME 204 turns); peaks {bw('lme_i366_t0','mem0-pg')['cpu_postgres_max']:.0f}% / {bw('lme_i366_t0','mem0-qdrant')['cpu_qdrant_max']:.0f}%.",
                           f"graphiti Neo4j: mean {W('graphiti')['cpu_neo4j_mean']:.1f}% but peak {W('graphiti')['cpu_neo4j_max']:.0f}% (~5 cores) — short bursts.",
                           "llm_server (llama.cpp) uses ~100–115% of a core on the host for the write path in all systems."],
                  source="analysis/mem_phase_hw.py → phase_hw.BG_WRITE.cpu_<proc>_{mean,max}; l1_sync_t100 and lme_i{0,70,366} runs"))
    S.append(dict(kicker="Host DRAM during memory writes", title="Observation: Neo4j keeps ~2.7–2.9 GB resident for a graph of only 31–276 entities — 7–15× any other backend (LoCoMo 100t)",
                  chart=fd,
                  bullets=[f"Peak backend RSS (LoCoMo 100t): graphiti/neo4j {f0(W('graphiti')['rss_neo4j_max'])} MB vs mem0-pg {f0(W('mem0-pg')['rss_postgres_max'])}, mem0-local {f0(W('mem0-local')['rss_harness_max'])}, qdrant {f0(W('mem0-qdrant')['rss_qdrant_max'])}, rag-pg {f0(W('rag-pg')['rss_postgres_max'])} MB.",
                           f"Neo4j RSS barely follows data: {f0(bw('lme_i0_t60','graphiti')['rss_neo4j_max'])} MB at 276 entities / 64 episodes vs {f0(W('graphiti')['rss_neo4j_max'])} MB at 31 entities / 100 episodes → fixed JVM + page-cache footprint.",
                           f"mem0-pg RSS is higher on the longer conversation: {f0(W('mem0-pg')['rss_postgres_max'])} MB (100t) → {f0(bw('lme_i70_t0','mem0-pg')['rss_postgres_max'])} MB (241t).",
                           "Graphiti on-disk store ≈ 543 MB after 100 episodes (footprint.disk_bytes) vs 2.4–5 MB for pgvector tables."],
                  source="analysis/mem_phase_hw.py → phase_hw.BG_WRITE.rss_<proc>_max; breakdown_multi.json footprint"))
    S.append(dict(kicker="Storage during memory writes", title=f"Observation: a write costs only 0.03–1 MB of disk I/O (rag-pg 33 KB) — storage is far from its limits, but the bytes land in very different places",
                  chart=fcm,
                  bullets=[f"Per write: mem0-pg {M('mem0-pg')['io_postgres_wr']/1024:.0f} KB to Postgres (WAL {M('mem0-pg')['pg_wal_bytes']/1024:.0f} KB, {M('mem0-pg')['pg_wal_sync']:.1f} WAL fsyncs), mem0-qdrant {M('mem0-qdrant')['io_qdrant_wr']/1024:.0f} KB to Qdrant, mem0-local {M('mem0-local')['io_harness_wr']/1024:.0f} KB from the harness process, graphiti {M('graphiti')['io_neo4j_wr']/1024:.0f} KB to Neo4j.",
                           f"WAL fsync time is {M('mem0-pg')['pg_wal_sync_ms']:.0f} ms per write = {100*M('mem0-pg')['pg_wal_sync_ms']/M('mem0-pg')['wall']:.1f}% of a {f0(M('mem0-pg')['wall'])} ms write (fio on this disk: 4.8 GB/s seq, 412 fsync/s).",
                           f"mem0-pg writes more per turn on LME (longer turns): {M('mem0-pg')['io_postgres_wr']/1024:.0f} KB (LoCoMo) → {ops('lme_i366_t0','mem0-pg')['io_postgres_wr']/1024:.0f} KB (LME 204t).",
                           "A co-resident Postgres process also writes 65–88 KB/write in non-pg systems (not attributed to a backend; shown in the stacked bar)."],
                  source="breakdown_multi.json ops['agent.memorize(chat)'].io_*_wr / pg_wal_*; l1_gptoss20b_*_sync_t100, lme_*_i366_t0"))
    S.append(dict(kicker="Communication during memory writes", title="Observation: one write is a burst of LLM and embedding round-trips — 1 LLM call for mem0, 4–8 for graphiti — while PCIe stays <1% utilised",
                  table=(["System", "LLM calls / write", "Embed calls / write", "Prompt tok / write", "Gen tok / write", "PCIe H2D MB/s", "Process wchar KB / write"],
                         [[s, f1(M(s)["n_llm"]), f1(M(s)["n_embed"]), f0(M(s)["prompt_tok"]), f0(M(s)["completion_tok"]), f0(W(s)["pcie_h2d_mbs_mean"]), f0(M(s).get("io_wchar", 0) / 1024)] for s in SYS]),
                  bullets=["All traffic is loopback HTTP to the LLM / embedding servers on the same host (6.0 GB/s, 22 µs RTT measured) — payload per write is ~8–24k prompt tokens, i.e. tens of KB.",
                           f"graphiti issues {M('graphiti')['n_llm']:.1f} LLM calls per write on LoCoMo and {ops('lme_i0_t60','graphiti')['n_llm']:.1f} on LME (60 turns), ~{ops('lme_i0_t60','graphiti')['prompt_tok']:.0f} prompt tokens per write.",
                           "Host↔GPU PCIe carries <100 MB/s during writes vs 9–11 GB/s DMA capacity: the write path is not communication-bound at this scale."],
                  source="breakdown_multi.json ops.n_llm/n_embed/prompt_tok; hw.jsonl pcie; hw_full_prof.json (loopback)"))
    S.append(dict(kicker="Summary", title="Observations: the background write path is GPU-power-bound, LLM-dominated, and its host cost depends on where the memory store lives",
                  table=(["Subsystem", "Observation (write path only)", "Evidence"],
                         [["GPU", "~89% util at 70.7 W cap, SM 1.45 GHz; identical across mem0 backends; graphiti 3.7× longer per write", "S4"],
                          ["CPU", "mem0-local in-process store peaks 1,200% and mean grows with memory; pg/qdrant <3%", "S5"],
                          ["Host DRAM", "Neo4j 2.7–2.9 GB resident regardless of graph size; pg grows with data", "S6"],
                          ["Storage", "0.03–1 MB per write; WAL fsync ≈ 0.2% of write time", "S7"],
                          ["Comm", "1 LLM call (mem0) vs 4–8 (graphiti) per write; PCIe <1% used", "S8"],
                          ["Latency", f"LLM ≥{min(llm_share(s) for s in SYS[1:]):.0f}% of write time; DB ≤2% (mem0-local 3.6–7.9% in LME)", "S3"]]),
                  bullets=[], source="slides 3–8"))
    S.append(dict(kicker="Boundaries & proposed supplements (to discuss)", title="Observation: kernel-level GPU data and several scale points are not yet attributable to the write path",
                  bullets=["REMOVED from this deck: llama-bench, nsys / ncu kernel profiles, CUDA-Graph and -np 2 results — they were measured on synthetic foreground decode, not on the memory write path.",
                           "Missing for graphiti: size sweep (only 60 and 100 turns), 100k-item scale run, per-write nsys.",
                           "Proposed (needs your OK, ~1–2 CU-h): (a) nsys + ncu capture restricted to an agent.memorize window for mem0-pg and graphiti; (b) graphiti at 233/366 turns; (c) async-write run with per-phase windows to see write/read overlap.",
                           "Colab limits: no perf PMU, no drop_caches (overlayfs), single GPU shared by LLM + embedder, so GPU numbers include the co-resident embedder (small).",
                           "A co-resident Postgres process writes in all systems; unattributed bytes are shown as such."],
                  source="docs/DATA_INDEX_FOR_QA.md"))
    S.append(dict(kicker="Data provenance", title="Where every number comes from",
                  table=(["Slide", "Raw files (results/colab/L4/…)", "Derived by"],
                         [["3–8", "l1_gptoss20b_{rag-pg,mem0-pg,mem0-qdrant,mem0-local,graphiti}_sync_t100/{spans.jsonl,hw.jsonl,llm_calls.jsonl,breakdown_multi.json}", "analysis/mem_phase_hw.py → _analysis/mem_phase_hw.json"],
                          ["4–7", "lme_gptoss20b_<sys>_i{0_t60,70_t0,233_t0,366_t0}/ (same files)", "same"],
                          ["8", "hw_full_prof/hw_full_prof.json (loopback), preflight/ (fio, PCIe)", "raw"],
                          ["all", "Figures: docs/fig_bgwrite/*.png; deck: analysis/build_bgwrite_deck.py", "this script"]]),
                  bullets=["Open _analysis/mem_phase_hw.json → run → system → phase_hw.BG_WRITE / ops. See docs/DATA_INDEX_FOR_QA.md §12 for jq commands."],
                  source="docs/DATA_INDEX_FOR_QA.md §12"))
    return S


# ---------------------------------------------------------------- PPTX
NAVY, BLUE, SLATE, MUTED, BORDER, WHITE = (RGBColor(*c) for c in [(15, 23, 42), (29, 78, 216), (51, 65, 85), (100, 116, 139), (203, 213, 225), (255, 255, 255)])


def tx(slide, l, t, w, h, text, size, bold=False, color=SLATE):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = text; p.font.size = Pt(size); p.font.bold = bold; p.font.color.rgb = color
    return tf


def make_pptx(S, out):
    prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    n = len(S)
    for i, sp in enumerate(S, 1):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        s.background.fill.solid()
        if sp["kind"] == "title" if "kind" in sp else False:
            s.background.fill.fore_color.rgb = NAVY
            tx(s, .8, 1.6, 11.7, 2.2, sp["title"], 36, True, WHITE)
            tx(s, .8, 4.2, 11.5, 1.5, sp["sub"], 15, False, RGBColor(203, 213, 225))
            tx(s, .8, 7.0, 11, .3, "Data Source: " + sp["source"], 9, False, RGBColor(148, 163, 184)); continue
        s.background.fill.fore_color.rgb = RGBColor(248, 250, 252)
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(.08)); bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
        tx(s, .6, .16, 11, .3, sp["kicker"].upper(), 10, True, BLUE)
        tx(s, .6, .42, 12.1, 1.0, sp["title"], 19, True, NAVY)
        tx(s, .6, 7.08, 11.3, .3, "Data Source: " + sp["source"], 8.5, False, MUTED)
        tx(s, 12.0, 7.08, .8, .3, f"{i} / {n}", 9, False, MUTED)
        has_b = bool(sp.get("bullets"))
        lw = 7.7 if has_b else 12.1
        if sp.get("chart"):
            s.shapes.add_picture(sp["chart"], Inches(.6), Inches(1.6), width=Inches(7.6))
        elif sp.get("table"):
            hd, rows = sp["table"]; w = 12.1 if not has_b or i in (4, 7, 9, 11) else lw
            if sp["kicker"].startswith(("GPU", "Communication", "Summary", "Data prov")): w = 12.1
            t = s.shapes.add_table(len(rows) + 1, len(hd), Inches(.6), Inches(1.65), Inches(w), Inches(.4 * (len(rows) + 1))).table
            for j, h in enumerate(hd):
                c = t.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = NAVY; p = c.text_frame.paragraphs[0]; p.text = h; p.font.size = Pt(9.5); p.font.bold = True; p.font.color.rgb = WHITE
            for r, row in enumerate(rows, 1):
                for j, v in enumerate(row):
                    c = t.cell(r, j); c.fill.solid(); c.fill.fore_color.rgb = WHITE if r % 2 else RGBColor(241, 245, 249)
                    p = c.text_frame.paragraphs[0]; p.text = str(v); p.font.size = Pt(9.5); p.font.color.rgb = NAVY if j == 0 else SLATE; p.font.bold = j == 0
            if sp["kicker"].startswith(("GPU", "Communication", "Summary", "Data prov")):
                tbl_h = .42 * (len(rows) + 1)
                if has_b:
                    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(.6), Inches(1.75 + tbl_h + .35), Inches(12.1), Inches(7.0 - (1.75 + tbl_h + .35)))
                    box.fill.solid(); box.fill.fore_color.rgb = WHITE; box.line.color.rgb = BORDER
                    tf = tx(s, .75, 1.75 + tbl_h + .4, 11.8, 2.5, "What we observed", 11.5, True, BLUE)
                    for b in sp["bullets"]:
                        p = tf.add_paragraph(); p.text = "• " + b; p.font.size = Pt(10.5); p.font.color.rgb = SLATE; p.space_after = Pt(3)
                continue
        if has_b:
            if sp.get("chart") or (sp.get("table") and not sp["kicker"].startswith(("GPU", "Communication", "Summary", "Data prov"))):
                box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.45), Inches(1.6), Inches(4.3), Inches(5.35)); box.fill.solid(); box.fill.fore_color.rgb = WHITE; box.line.color.rgb = BORDER
                tf = tx(s, 8.6, 1.68, 4.05, 5.2, "What we observed", 12, True, BLUE)
                for b in sp["bullets"]:
                    p = tf.add_paragraph(); p.text = "• " + b; p.font.size = Pt(10); p.font.color.rgb = SLATE; p.space_after = Pt(5)
            else:
                tf = tx(s, .6, 1.7, 12.1, 5.2, "", 13)
                for b in sp["bullets"]:
                    p = tf.add_paragraph(); p.text = "• " + b; p.font.size = Pt(13); p.font.color.rgb = SLATE; p.space_after = Pt(9)
    prs.save(out)


# ---------------------------------------------------------------- HTML
CSS = """:root{--bg:#f1f5f9;--card:#fff;--ink:#0f172a;--mut:#64748b;--acc:#1d4ed8;--bd:#cbd5e1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);font-family:Inter,system-ui,sans-serif;color:var(--ink)}
.s{width:min(1280px,96vw);aspect-ratio:16/9;margin:18px auto;background:var(--card);border-radius:10px;box-shadow:0 2px 10px #0002;padding:28px 40px;position:relative;overflow:hidden;display:flex;flex-direction:column}
.s.t{background:#0f172a;color:#fff;justify-content:center}.s.t h1{font-size:34px;margin:0 0 20px}.s.t p{color:#cbd5e1;font-size:16px;max-width:900px}
.k{color:var(--acc);font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase}h2{margin:4px 0 14px;font-size:21px;line-height:1.25}
.b{display:flex;gap:20px;flex:1;min-height:0}.l{flex:1.8;min-width:0;overflow:auto}.l img{width:100%}
.o{flex:1;border:1px solid var(--bd);border-radius:8px;padding:12px 16px;font-size:13px;overflow:auto}.o h3{margin:0 0 6px;color:var(--acc);font-size:14px}.o li{margin-bottom:6px}
table{border-collapse:collapse;width:100%;font-size:12px}th{background:#0f172a;color:#fff;text-align:left;padding:6px 8px}td{padding:6px 8px;border-bottom:1px solid #e2e8f0}tr:nth-child(even) td{background:#f8fafc}td:first-child{font-weight:700}
.f{position:absolute;left:40px;right:40px;bottom:8px;font-size:10px;color:var(--mut);display:flex;justify-content:space-between}.full{margin-top:10px}"""


def make_html(S, out):
    e = html.escape; n = len(S); parts = [f"<!doctype html><meta charset=utf-8><title>BG memory-write hardware profiling</title><style>{CSS}</style>"]
    for i, sp in enumerate(S, 1):
        if sp.get("kind") == "title":
            parts.append(f"<section class='s t'><h1>{e(sp['title'])}</h1><p>{e(sp['sub'])}</p><div class=f><span>Data Source: {e(sp['source'])}</span><span>{i}/{n}</span></div></section>"); continue
        tbl = ""
        if sp.get("table"):
            hd, rows = sp["table"]
            tbl = "<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in hd) + "</tr>" + "".join("<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in r) + "</tr>" for r in rows) + "</table>"
        img = ""
        if sp.get("chart"):
            img = "<img src='data:image/png;base64," + base64.b64encode(open(sp["chart"], "rb").read()).decode() + "'>"
        bl = "<ul>" + "".join(f"<li>{e(b)}</li>" for b in sp.get("bullets", [])) + "</ul>"
        wide = sp["kicker"].startswith(("GPU", "Communication", "Summary", "Data prov"))
        if sp.get("bullets") and not (img or tbl):
            body = f"<div class=b><div class=o style='font-size:15px'><h3>What we observed</h3>{bl}</div></div>"
        elif wide:
            body = f"<div>{tbl}</div>" + (f"<div class='o full'><h3>What we observed</h3>{bl}</div>" if sp.get("bullets") else "")
        else:
            body = f"<div class=b><div class=l>{img}{tbl}</div><div class=o><h3>What we observed</h3>{bl}</div></div>"
        parts.append(f"<section class=s><div class=k>{e(sp['kicker'])}</div><h2>{e(sp['title'])}</h2>{body}<div class=f><span>Data Source: {e(sp['source'])}</span><span>{i}/{n}</span></div></section>")
    open(out, "w").write("".join(parts))


if __name__ == "__main__":
    S = build_spec()
    make_pptx(S, os.path.join(ROOT, "docs", "Agent_Mem_Sys_Hardware_Profiling.pptx"))
    make_html(S, os.path.join(ROOT, "docs", "Agent_Mem_Sys_Hardware_Profiling.html"))
    print("ok", len(S), "slides")
