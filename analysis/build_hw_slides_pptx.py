"""Generate full-machine 5-subsystem (CPU, GPU, Host Memory, Storage, Communication)
15-slide 16:9 PowerPoint (.pptx) deck + 300-DPI hardware charts from results/colab/L4/.

Covers all 5 Agent Memory Systems in the repository:
  1. rag-pg      (External PostgreSQL + pgvector, simple RAG)
  2. mem0-pg     (Mem0 + External PostgreSQL + pgvector)
  3. mem0-qdrant (Mem0 + External Rust Qdrant daemon)
  4. mem0-local  (Mem0 + In-Process Embedded Qdrant/SQLite)
  5. graphiti    (Graphiti + External Neo4j JVM Graph DB)

Usage:
  python3 analysis/build_hw_slides_pptx.py
"""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "docs", "fig_hw_pptx")
os.makedirs(FIG_DIR, exist_ok=True)

C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_SLATE = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
C_BLUE_LT = RGBColor(0xEF, 0xF6, 0xFF)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.85,
})


def build_hw_charts() -> dict[str, str]:
    paths: dict[str, str] = {}

    # --- FIG 0: Measured Full-Machine Bandwidth Hierarchy (Log Scale) ---
    fig, ax = plt.subplots(figsize=(10.8, 3.35), dpi=300)
    labels = [
        "GPU GDDR6\n(L4 Peak / 85% Meas.)",
        "Host DRAM\n(STREAM 12t Triad)",
        "Host DRAM\n(STREAM 1t Triad)",
        "PCIe Gen3 x16\n(Actual DMA D2H/H2D)",
        "Loopback TCP\n(256 MB Bulk)",
        "Cloud Disk\n(fio Seq Read)",
        "KV H2D Restore\n(llama.cpp E2E)",
        "KV File Save\n(GPU -> Disk)",
    ]
    vals = [255.0, 62.59, 12.83, 10.93, 6.01, 4.80, 1.58, 0.41]
    cols = ["#1D4ED8", "#0D9488", "#14B8A6", "#7C3AED", "#64748B", "#D97706", "#DC2626", "#991B1B"]
    y = np.arange(len(labels))[::-1]
    bars = ax.barh(y, vals, color=cols, height=0.62)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 600)
    for b, v in zip(bars, vals):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{v:.2f} GB/s", va="center", fontsize=8.2, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Measured Sustained Bandwidth (GB/s, Log Scale)", fontsize=8.8, fontweight="bold")
    ax.set_title("Measured 5-Subsystem Bandwidth Ceiling on Colab NVIDIA L4 VM (Reference Ruler)", fontsize=10, fontweight="bold")
    ax.grid(axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p0 = os.path.join(FIG_DIR, "hw_fig0_bw_hierarchy.png")
    fig.savefig(p0, dpi=300, facecolor="white"); plt.close(fig)
    paths["bw"] = p0

    # --- FIG 1: llama-bench Throughput vs KV Depth ---
    r_gpt = json.load(open(os.path.join(ROOT, "results/colab/L4/rates_gptoss20b/llama_bench.json")))
    r_q14 = json.load(open(os.path.join(ROOT, "results/colab/L4/rates_q14b/llama_bench.json")))
    depths = [0, 2048, 4096, 8192, 12288, 16384]
    def extract(rows, is_pp):
        m = {r["n_depth"]: r["avg_ts"] for r in rows if (r["n_prompt"] > 0) == is_pp}
        return [m[d] for d in depths]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), dpi=300)
    x_k = [d / 1024 for d in depths]
    ax1.plot(x_k, extract(r_gpt, True), marker="o", lw=2.2, color="#1D4ED8", label="gpt-oss-20b MXFP4 (pp512)")
    ax1.plot(x_k, extract(r_q14, True), marker="s", lw=2.2, color="#0D9488", label="Qwen3-14B Q4_K_M (pp512)")
    ax1.set_title("Engine Ceiling: Prefill Throughput vs. KV Depth", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("KV Depth (k tokens)", fontsize=8.5, fontweight="bold"); ax1.set_ylabel("tok/s", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x_k); ax1.set_xticklabels([f"{int(v)}k" for v in x_k], fontsize=8); ax1.legend(fontsize=8); ax1.grid(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ax2.plot(x_k, extract(r_gpt, False), marker="o", lw=2.2, color="#1D4ED8", label="gpt-oss-20b MXFP4 (tg64)")
    ax2.plot(x_k, extract(r_q14, False), marker="s", lw=2.2, color="#0D9488", label="Qwen3-14B Q4_K_M (tg64)")
    ax2.set_title("Engine Ceiling: Decode Throughput vs. KV Depth", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("KV Depth (k tokens)", fontsize=8.5, fontweight="bold"); ax2.set_ylabel("tok/s", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x_k); ax2.set_xticklabels([f"{int(v)}k" for v in x_k], fontsize=8); ax2.legend(fontsize=8); ax2.grid(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p1 = os.path.join(FIG_DIR, "hw_fig1_rates.png")
    fig.savefig(p1, dpi=300, facecolor="white"); plt.close(fig)
    paths["rates"] = p1

    # --- FIG 4: 5 Agent Memory Systems Horizontal Hardware Comparison ---
    fig, axes = plt.subplots(1, 4, figsize=(11.9, 2.50), dpi=300)
    sys_lbl = ["rag-pg", "m0-pg", "m0-qd", "m0-loc", "graphiti"]
    bar_cols = ["#64748B", "#1D4ED8", "#0D9488", "#DC2626", "#7C3AED"]
    x = np.arange(5)

    # Panel A: GPU Busy / Util %
    v_gpu = [24.0, 85.6, 82.0, 70.8, 88.1]
    axes[0].bar(x, v_gpu, color=bar_cols, width=0.6)
    for i, v in enumerate(v_gpu):
        axes[0].text(i, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[0].set_title("GPU Util / Busy (%)\n(NVML / nsys)", fontsize=8.3, fontweight="bold")
    axes[0].set_ylim(0, 108)

    # Panel B: Peak Memory-Engine / Harness CPU%
    v_cpu = [515, 557, 546, 1200, 851]
    axes[1].bar(x, v_cpu, color=bar_cols, width=0.6)
    for i, v in enumerate(v_cpu):
        axes[1].text(i, v + 35, f"{v}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[1].set_title("Mem Engine Peak CPU\n(100% = 1 core)", fontsize=8.3, fontweight="bold")
    axes[1].set_ylim(0, 1450)

    # Panel C: Memory DB / Store Process Peak RSS (MB)
    v_rss = [232, 785, 314, 2252, 2944]
    axes[2].bar(x, v_rss, color=bar_cols, width=0.6)
    for i, v in enumerate(v_rss):
        lbl = f"{v/1000:.1f}G" if v >= 1000 else f"{v}M"
        axes[2].text(i, v + 85, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[2].set_title("DB / Store Peak RSS\n(Host DRAM, MB)", fontsize=8.3, fontweight="bold")
    axes[2].set_ylim(0, 3550)

    # Panel D: 100k Storage Cold Read (MB)
    v_sto = [58.5, 507.9, 22.4, 0.0, 0.0]
    axes[3].bar(x, v_sto, color=bar_cols, width=0.6)
    txts_sto = ["59M", "508M", "22M", "RAM", "N/A"]
    for i, (v, t) in enumerate(zip(v_sto, txts_sto)):
        axes[3].text(i, v + 18, t, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[3].set_title("100k Cold Read\n(Storage, MB)", fontsize=8.3, fontweight="bold")
    axes[3].set_ylim(0, 610)

    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(sys_lbl, fontsize=6.9, rotation=12)
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.tight_layout()
    p4 = os.path.join(FIG_DIR, "hw_fig4_sys_compare.png")
    fig.savefig(p4, dpi=300, facecolor="white"); plt.close(fig)
    paths["sys_cmp"] = p4

    # --- FIG 2: Deep ncu Counters (Cache Hit Rates + Achieved Occupancy) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), dpi=300)
    k_lbl = ["Dec\nMXFP4", "Dec\nQ8_0", "Dec 8k\nFlashAttn", "Pref\nMXFP4", "Pref\nQ8_0", "Pref\nFlashAttn"]
    l1 = [93.7, 87.1, 10.9, 69.5, 38.5, 4.9]
    l2 = [8.6, 9.8, 86.7, 80.7, 56.6, 89.8]
    x = np.arange(len(k_lbl))
    ax1.bar(x - 0.18, l1, 0.35, label="L1/TEX Hit %", color="#1D4ED8")
    ax1.bar(x + 0.18, l2, 0.35, label="L2 Hit % (48 MB)", color="#0D9488")
    ax1.set_xticks(x); ax1.set_xticklabels(k_lbl, fontsize=7.8); ax1.set_ylim(0, 108)
    ax1.set_ylabel("Cache Sector Hit Rate (%)", fontsize=8.5, fontweight="bold")
    ax1.set_title("Deep ncu: L1 vs. L2 Hit Rates (Decode@8k & Prefill)", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=8); ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ach = [72.4, 66.8, 23.8, 16.6, 19.0, 16.1]
    regs = [44, 56, 122, 240, 155, 200]
    ax2.bar(x, ach, 0.5, color=["#0D9488", "#0D9488", "#D97706", "#DC2626", "#DC2626", "#DC2626"])
    for i, (a, rg) in enumerate(zip(ach, regs)):
        ax2.text(i, a + 2.5, f"{a:.1f}%\n({rg}r)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(k_lbl, fontsize=7.8); ax2.set_ylim(0, 92)
    ax2.set_ylabel("Achieved Warp Occupancy (%)", fontsize=8.5, fontweight="bold")
    ax2.set_title("Achieved Occupancy & Registers/Thread (Root Cause of 16.7% Cap)", fontsize=9.2, fontweight="bold")
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p2 = os.path.join(FIG_DIR, "hw_fig2_ncu_deep.png")
    fig.savefig(p2, dpi=300, facecolor="white"); plt.close(fig)
    paths["ncu"] = p2

    # --- FIG 3: Power & SM Frequency Throttling (Now Including Graphiti!) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.30), dpi=300)
    runs = ["rag-pg\n(LoCoMo)", "mem0-loc\n(LoCoMo)", "mem0-pg\n(LME)", "graphiti\n(LME 60t)", "q14b\nmem0-pg"]
    pwr_mean = [45.0, 64.2, 69.3, 70.2, 68.9]
    pwr_max = [77.0, 77.4, 76.9, 77.6, 75.3]
    x = np.arange(len(runs))
    ax1.bar(x - 0.18, pwr_mean, 0.34, label="Mean Power (W)", color="#1D4ED8")
    ax1.bar(x + 0.18, pwr_max, 0.34, label="Peak Power (W)", color="#DC2626")
    ax1.axhline(72.0, color="#0F172A", linestyle="--", lw=1.3, label="L4 TDP Limit (72 W)")
    ax1.set_xticks(x); ax1.set_xticklabels(runs, fontsize=7.6); ax1.set_ylim(0, 88)
    ax1.set_ylabel("GPU Board Power (W)", fontsize=8.5, fontweight="bold")
    ax1.set_title("NVML Power Draw Across Agent Memory Systems", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="lower right"); ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    sm_runs = ["mem0-loc\n(LoCoMo)", "mem0-pg\n(LME)", "graphiti\n(LME 60t)", "q14b\nmem0-pg"]
    sm_mean = [1513, 1455, 1412, 1376]
    sm_min = [945, 900, 915, 1140]
    x2 = np.arange(len(sm_runs))
    ax2.bar(x2 - 0.18, sm_mean, 0.34, label="Mean SM Clock (MHz)", color="#0D9488")
    ax2.bar(x2 + 0.18, sm_min, 0.34, label="Min SM Clock (MHz)", color="#D97706")
    ax2.axhline(2040, color="#DC2626", linestyle="--", lw=1.3, label="Peak Boost (2,040 MHz)")
    ax2.set_xticks(x2); ax2.set_xticklabels(sm_runs, fontsize=7.8); ax2.set_ylim(0, 2300)
    ax2.set_ylabel("SM Frequency (MHz)", fontsize=8.5, fontweight="bold")
    ax2.set_title("SM Frequency Throttling Under Sustained Load", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=7.3, loc="lower right"); ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p3 = os.path.join(FIG_DIR, "hw_fig3_power_clock.png")
    fig.savefig(p3, dpi=300, facecolor="white"); plt.close(fig)
    paths["power"] = p3

    return paths


def set_bg(slide, color=C_BG):
    fill = slide.background.fill; fill.solid(); fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, subtitle: str, source: str, page_num: int, total_pages: int = 15):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_BLUE; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.18), Inches(11.5), Inches(0.26))
    p = tb.text_frame.paragraphs[0]; p.text = kicker.upper(); p.font.size = Pt(9.5); p.font.bold = True; p.font.color.rgb = C_BLUE

    tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.44), Inches(12.1), Inches(0.46))
    p2 = tb2.text_frame.paragraphs[0]; p2.text = title; p2.font.size = Pt(21.5); p2.font.bold = True; p2.font.color.rgb = C_NAVY

    if subtitle:
        tb3 = slide.shapes.add_textbox(Inches(0.6), Inches(0.92), Inches(12.1), Inches(0.34))
        tf = tb3.text_frame; tf.word_wrap = True
        p3 = tf.paragraphs[0]; p3.text = subtitle; p3.font.size = Pt(10.8); p3.font.color.rgb = C_MUTED

    fl = slide.shapes.add_textbox(Inches(0.6), Inches(7.10), Inches(11.2), Inches(0.28))
    pfl = fl.text_frame.paragraphs[0]; pfl.text = f"Data Source: {source}"; pfl.font.size = Pt(8.8); pfl.font.color.rgb = C_MUTED

    fr = slide.shapes.add_textbox(Inches(12.0), Inches(7.10), Inches(0.85), Inches(0.28))
    pfr = fr.text_frame.paragraphs[0]; pfr.text = f"{page_num} / {total_pages}"; pfr.alignment = PP_ALIGN.RIGHT
    pfr.font.size = Pt(9.5); pfr.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, title: str, lines: list[str], accent=C_BLUE, title_size=11.0, body_size=9.4):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid(); sh.fill.fore_color.rgb = C_WHITE; sh.line.color.rgb = C_BORDER; sh.line.width = Pt(1); sh.adjustments[0] = 0.04

    st_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.07), Inches(0.07), Inches(height - 0.14))
    st_bar.fill.solid(); st_bar.fill.fore_color.rgb = accent; st_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.17), Inches(top + 0.08), Inches(width - 0.26), Inches(height - 0.14))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(title_size); p.font.bold = True
    p.font.color.rgb = accent if accent in (C_RED, C_TEAL) else C_NAVY; p.space_after = Pt(2.5)
    for ln in lines:
        pl = tf.add_paragraph(); pl.text = ln; pl.font.size = Pt(body_size); pl.font.color.rgb = C_SLATE; pl.space_after = Pt(2.0)


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], col_widths=None, font_size=9.2, hi_rows=None, left_cols=None):
    hi_rows = set(hi_rows or [])
    left_cols = set(left_cols if left_cols is not None else [0])
    tbl = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)).table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j); cell.fill.solid(); cell.fill.fore_color.rgb = C_NAVY; cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.text = h; p.font.size = Pt(font_size); p.font.bold = True; p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.RIGHT
    for i, row in enumerate(rows):
        is_hi = i in hi_rows
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j); cell.fill.solid()
            cell.fill.fore_color.rgb = C_BLUE_LT if is_hi else (C_WHITE if i % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]; p.text = val; p.font.size = Pt(font_size)
            p.font.bold = is_hi or (j == 0); p.font.color.rgb = C_NAVY if (is_hi or j == 0) else C_SLATE
            p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.RIGHT


def build_deck(figs: dict[str, str], out_paths: list[str]) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================== SLIDE 1: TITLE ====================
    s = prs.slides.add_slide(blank); set_bg(s, C_NAVY)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_BLUE; bar.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.8), Inches(0.85), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "FULL-MACHINE HARDWARE PROFILING REPORT  ·  5 AGENT MEMORY SYSTEMS × 5 HARDWARE SUBSYSTEMS"
    p.font.size = Pt(11.5); p.font.bold = True; p.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(1.42), Inches(11.8), Inches(1.8))
    tf = tb2.text_frame; tf.word_wrap = True
    p2 = tf.paragraphs[0]; p2.text = "Hardware Profiling of Agent Memory Systems\n(rag-pg, mem0-{pg,qdrant,local}, graphiti)"
    p2.font.size = Pt(34); p2.font.bold = True; p2.font.color.rgb = C_WHITE

    tb3 = s.shapes.add_textbox(Inches(0.8), Inches(3.45), Inches(11.5), Inches(0.95))
    tf3 = tb3.text_frame; tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "Empirical Telemetry Across CPU, GPU, Host DRAM, Storage, and Communication on NVIDIA L4 — Separating Hardware Baselines (S2–S3) from 5-System Agent Memory Hardware Profiles (S4–S13)"
    p3.font.size = Pt(14.5); p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    cards = [
        ("5 Agent Mem Systems", "rag-pg · mem0-{pg,qd,loc}\ngraphiti (Neo4j Graph DB)"),
        ("GPU & Microarch", "NVIDIA L4 (24 GB, 72 W)\nnsys · deep ncu · NVML 4 Hz"),
        ("CPU & Host DRAM", "12c Xeon · 53 GB (62.6 GB/s)\nRSS · Page Faults · Ctx Sw"),
        ("Storage & Comm", "PCIe Gen3 x16 (9–11 GB/s)\nLoopback 6 GB/s · 1k–100k"),
    ]
    for idx, (k, v) in enumerate(cards):
        x = 0.8 + idx * 3.0
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.05), Inches(2.75), Inches(1.35))
        box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        box.line.color.rgb = RGBColor(0x33, 0x41, 0x55)
        tbm = s.shapes.add_textbox(Inches(x + 0.16), Inches(5.2), Inches(2.45), Inches(1.05))
        tfm = tbm.text_frame; tfm.word_wrap = True
        pm1 = tfm.paragraphs[0]; pm1.text = k; pm1.font.size = Pt(10.5); pm1.font.bold = True; pm1.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)
        pm2 = tfm.add_paragraph(); pm2.text = v; pm2.font.size = Pt(11); pm2.font.color.rgb = C_WHITE; pm2.space_before = Pt(4)

    # ==================== SLIDE 2: PLATFORM & BANDWIDTH HIERARCHY (BASELINE RULER) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "01 · Hardware Baseline Reference (Platform Ruler)", "Measured 5-Subsystem Hardware Ceilings on Colab NVIDIA L4 VM",
               "Platform ceilings (STREAM, fio, PCIe DMA, TCP) establish the physical ruler used to evaluate all 5 Agent Memory Systems in S4–S13.",
               "results/colab/L4/preflight/*, hw_full_prof/hw_full_prof.json, hw_full_prof/nsys_kv_stats.txt", 2)

    s.shapes.add_picture(figs["bw"], Inches(0.65), Inches(1.38), width=Inches(12.0))

    add_table(s, 0.6, 4.92, 12.1, 2.0,
              ["Subsystem", "Hardware Spec (inventory.json)", "Measured Ceiling / Baseline", "Profiling Tools Used"],
              [
                  ["GPU", "NVIDIA L4 (sm_89, 58 SM, 23,034 MiB GDDR6, 72 W)", "300 GB/s peak (85.1% = 255 GB/s); 2,040 MHz boost", "nsys, ncu (deep), NVML 4 Hz, llama-bench"],
                  ["CPU", "12 vCPU Intel Xeon @ 2.20 GHz", "User/Sys split, vol/nonvol CS; perf PMU unavailable", "psutil 4 Hz, /proc/<pid>/{stat,status}"],
                  ["Host DRAM", "53.0 GB RAM (0 MB swap)", "STREAM 1t: 12.8 GB/s; 4t: 48.4 GB/s; 12t: 62.6 GB/s", "STREAM C/OpenMP, RSS, minflt/majflt"],
                  ["Storage", "Colab Cloud Disk (overlayfs)", "fio seq rd 4.8 GB/s; 4k rand rd 59k; fsync 412 IOPS", "fio, /proc/<pid>/io, scale.json (1k–100k)"],
                  ["Communication", "PCIe Gen3 x16 + Linux loopback (lo)", "PCIe DMA 9.0–10.9 GB/s; TCP bulk 6.01 GB/s (22 µs)", "nsys CUDA API/MemOps, NVML PCIe, /proc/net/dev"],
              ], col_widths=[1.45, 3.65, 3.9, 3.1], font_size=9.2, hi_rows=[0, 4], left_cols=[0, 1, 2, 3])

    # ==================== SLIDE 3: LLM ENGINE BASELINE & VRAM ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "02 · Hardware Baseline Reference (LLM Engine Ruler)", "Solo LLM Engine Throughput (llama-bench) & CUDA0 VRAM Allocation",
               "Solo engine reference (no memory framework): defines GPU throughput & VRAM footprint of the two LLM backends shared by Agent Mem systems.",
               "results/colab/L4/rates_{gptoss20b,q14b}/llama_bench.json, */llm.load.json", 3)

    s.shapes.add_picture(figs["rates"], Inches(0.65), Inches(1.40), width=Inches(12.0))

    add_table(s, 0.6, 5.10, 12.1, 1.8,
              ["LLM Backend (-c 32768 -fa on)", "Offloaded", "Weights (CUDA0)", "KV (CUDA0)", "Compute (CUDA0)", "Peak NVML VRAM", "tg64 (0 → 16k)", "pp512 (0 → 16k)"],
              [
                  ["gpt-oss-20b MXFP4 (MoE, SWA half)", "25 / 25", "10,949 MiB", "786 MiB", "123 MiB", "16,548 MiB", "83.4 → 72.7 tok/s", "3,647 → 2,874 tok/s"],
                  ["Qwen3-14B Q4_K_M (Dense, f16 KV)", "41 / 41", "8,162 MiB", "5,120 MiB", "174 MiB", "18,150 MiB", "27.7 → 21.4 tok/s", "1,637 → 937 tok/s"],
              ], col_widths=[3.1, 1.1, 1.3, 1.25, 1.3, 1.45, 1.3, 1.3], font_size=9.5, hi_rows=[1])

    # ==================== SLIDE 4: 5 AGENT MEMORY SYSTEMS TOPOLOGY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "03 · Agent Memory Systems Under Test (Hardware Architecture)", "Physical Process Topology & Hardware Paths of 5 Agent Memory Systems",
               "All 5 systems run on the same NVIDIA L4 host with identical LLM/embedding engines; their storage engines span RDBMS, Rust vector DB, in-proc, and JVM Graph DB.",
               "bench/run_matrix.py, results/colab/L4/{l1_*,lme_*,l5_scale_*,kprof_*}/", 4)

    add_table(s, 0.6, 1.42, 12.1, 3.45,
              ["Agent Mem System", "Memory Store & Process Topology", "Active Hardware Path per Turn", "Workloads Profiled in Repo"],
              [
                  ["rag-pg", "External PostgreSQL + pgvector (localhost TCP)", "harness -> proxy -> llm/embed (GPU) + Postgres (IPC + Disk)", "LoCoMo (100t), LME (240t), nsys, 1k–100k scale"],
                  ["mem0-pg", "Mem0 + External PostgreSQL + pgvector (-np 2)", "2-slot concurrent GPU (llm) + heavy Postgres WAL writes & cold reads", "LoCoMo, LME, Qwen3-14B, nsys, Graph 2×2, 1k–100k"],
                  ["mem0-qdrant", "Mem0 + External Rust Qdrant daemon (-np 2)", "2-slot concurrent GPU (llm) + Qdrant daemon (lower disk write/read)", "LoCoMo, LME (240t), nsys (T10–12), 1k–100k"],
                  ["mem0-local", "Mem0 + In-Process Embedded Qdrant/SQLite (-np 2)", "2-slot concurrent GPU (llm) + all vector/index ops on host CPU/DRAM", "LoCoMo, LME (240t), nsys (T10–12), 1k–50k"],
                  ["graphiti", "Graphiti + External Neo4j JVM Graph DB (sync)", "Highest sustained GPU util (88%) + Neo4j JVM bursts (8.5 cores, 2.9 GB RSS)", "LoCoMo (20t, 100t), LME (60t) — 4 Hz hw.jsonl"],
              ], col_widths=[1.45, 3.55, 3.8, 3.3], font_size=9.1, hi_rows=[1, 3, 4], left_cols=[0, 1, 2, 3])

    add_card(s, 0.6, 5.08, 5.9, 1.85, "Shared vs. System-Specific Hardware Footprint", [
        "• Shared across all 5 systems: llama-server (GPU GDDR6 + 1 CPU core + ~10 GB host RSS) and embed-server.",
        "• Divergent across systems: (1) GPU utilization & 72 W throttling, (2) host CPU spikes (mem0-local 12c vs graphiti Neo4j 8.5c), (3) DB RSS (Neo4j 2.9 GB vs PG 785 MB), (4) 100k cold reads.",
    ], accent=C_BLUE, title_size=10.8, body_size=9.2)

    add_card(s, 6.8, 5.08, 5.9, 1.85, "How to Read Slides 5–13", [
        "• Slide 5 gives the cross-system 5 × 5 hardware comparison matrix directly comparing all 5 Agent Memory Systems.",
        "• Slides 6–13 drill into each of the 5 hardware subsystems, tagging exact run labels and explicitly noting where graphiti was not run (nsys, 100k scale).",
    ], accent=C_TEAL, title_size=10.8, body_size=9.2)

    # ==================== SLIDE 5: 5-SYSTEM x 5-SUBSYSTEM COMPARISON MATRIX ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "04 · Core Cross-System Finding (5 Agent Memory Systems × 5 Subsystems)", "Different Agent Memory Architectures Shift Bottlenecks Across Hardware",
               "Direct horizontal comparison of rag-pg, mem0-pg, mem0-qdrant, mem0-local, and graphiti (Neo4j) across all 5 physical subsystems.",
               "results/colab/L4/{l1_*,lme_*,kprof_*,l5_scale_*,hw_full_prof}/", 5)

    s.shapes.add_picture(figs["sys_cmp"], Inches(0.65), Inches(1.36), width=Inches(12.0))

    add_table(s, 0.6, 3.92, 12.1, 3.05,
              ["Subsystem", "rag-pg (Simple RAG)", "mem0-pg (Ext PG)", "mem0-qdrant (Rust)", "mem0-local (Embed)", "graphiti (Neo4j JVM)"],
              [
                  ["1. GPU", "24% util, 45 W; 3.0s nsys", "85.6%, 69.3 W -> 1,455 MHz", "16.3s nsys (82% busy)", "70.8%, 64.2 W -> 1,513 MHz", "88.1%, 70.2 W -> 1,412 MHz"],
                  ["2. CPU (12c)", "Sys 7.9%, harn 0.5%", "Sys 12.1%, pg 3%, llm 102%", "Sys 11.9%, qd 1%, llm 103%", "harn 71% (1,200% = 12c!)", "neo4j 4.9% (851% = 8.5c!)"],
                  ["3. Host DRAM", "pg 232M; 19.7k minflt", "pg 785M (3.4×); 121k flt", "qdrant 84–314 MB RSS", "487k minflt (25× rag-pg!)", "neo4j 2,944 MB (3.8× PG!)"],
                  ["4. Storage", "100k rd 58.5M (27 ms)", "229M wr; 100k rd 508M", "119M wr; 100k rd 22.4M", "197M wr; 50k hot 2.48 s", "neo4j 22.5M wr (60t); no 100k"],
                  ["5. Comm", "lo 0.035 MB / 17.7 pkt", "lo 0.463 MB (13.2×)", "Light loopback RPC", "In-proc (no DB socket)", "PCIe 11.1/6.1 GB/s; no lo"],
              ], col_widths=[1.35, 2.0, 2.2, 2.1, 2.2, 2.25], font_size=8.4, hi_rows=[0, 1, 2, 3], left_cols=[0, 1, 2, 3, 4, 5])

    # ==================== SLIDE 6: GPU KERNELS (NSYS) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "05 · GPU — CUDA Kernel Profile Across Agent Memory Systems (nsys)", "Kernel Time & Launch Breakdown: rag-pg vs. mem0-{local,pg,qdrant}",
               "nsys CUDA trace on Turns 10–12 (~14–20 s window); mem0-* drives 4–6× more GPU kernel time & launches than rag-pg (graphiti not traced in nsys).",
               "results/colab/L4/kprof_gptoss20b_*/kernel_profile.{json,md}", 6)

    add_table(s, 0.6, 1.45, 12.1, 2.0,
              ["Agent Mem System (nsys T10–12)", "Kernel Time / Window", "Launches", "MXFP4 MoE %", "Q8_0 Dense %", "FlashAttn %", "Other %"],
              [
                  ["kprof_gptoss20b_rag-pg", "3.0 s / 13.6 s (22%)", "120,559", "54.1%", "33.1%", "2.9%", "9.9%"],
                  ["kprof_gptoss20b_mem0-local", "13.9 s / 17.7 s (79%)", "640,505", "46.4%", "36.2%", "8.2%", "9.2%"],
                  ["kprof_gptoss20b_mem0-pg", "11.6 s / 16.3 s (71%)", "531,205", "46.5%", "36.5%", "7.8%", "9.2%"],
                  ["kprof_gptoss20b_mem0-qdrant", "16.3 s / 19.9 s (82%)", "770,625", "45.5%", "36.9%", "8.5%", "9.1%"],
              ], col_widths=[3.1, 1.85, 1.4, 1.45, 1.45, 1.35, 1.5], font_size=9.8, hi_rows=[0, 1])

    add_table(s, 0.6, 3.72, 7.6, 3.15,
              ["Top CUDA Kernels (mem0-local)", "Function", "Total Time", "Launches", "Mean"],
              [
                  ["mul_mat_vec_q<MXFP4>", "MoE expert matvec (decode)", "4,305 ms", "38,706", "111 µs"],
                  ["mul_mat_vec_q<Q8_0> (fused)", "Attention proj (decode)", "2,368 ms", "77,376", "31 µs"],
                  ["mul_mat_vec_q<Q8_0> (non-fused)", "200k-vocab lm_head", "1,964 ms", "815", "2,410 µs"],
                  ["mul_mat_vec_q_moe<MXFP4>", "Batch-2 concurrent MoE", "961 ms", "4,504", "213 µs"],
                  ["flash_attn_ext_f16", "FlashAttn (8k mem0 ctx)", "858 ms", "21,456", "40 µs"],
                  ["mul_mat_q<MXFP4>", "MoE prefill GEMM", "533 ms", "414", "1,288 µs"],
              ], col_widths=[2.55, 2.05, 1.0, 0.95, 1.05], font_size=9.5, hi_rows=[2])

    add_card(s, 8.45, 3.72, 4.25, 3.15, "Agent Mem -> GPU Kernel Binding", [
        "• rag-pg leaves GPU idle 78% of the window (120k launches, 2.9% FlashAttn).",
        "• All 3 mem0-* backends keep GPU busy 71–82% (531k–771k launches) and nearly triple FlashAttn share (7.8–8.5%) due to ~8k memory context + 2-slot concurrency.",
        "• Non-fused Q8_0 lm_head (200k vocab) alone takes 14.1% of GPU time (2.41 ms/call).",
    ], accent=C_BLUE, title_size=11.2, body_size=9.5)

    # ==================== SLIDE 7: GPU MICROARCHITECTURE (DEEP NCU) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "06 · GPU — Microarchitecture Root Cause (Deep ncu)", "Why mem0-* & graphiti Saturate GDDR6 (85%) & Cap Prefill Occ at 16.7%",
               "Deep ncu counters (SpeedOfLight + Occupancy + MemoryWorkloadAnalysis) at 8k decode depth & 1k prefill explain S5–S6 GPU saturation.",
               "results/colab/L4/kprof_ncu/{tg,pp}.csv, hw_full_prof/ncu_deep_{tg8k,pp}.csv", 7)

    s.shapes.add_picture(figs["ncu"], Inches(0.65), Inches(1.38), width=Inches(12.0))

    add_table(s, 0.6, 5.02, 12.1, 1.92,
              ["Phase · Kernel (llama-bench@8k/1k)", "DRAM / SM / Tensor %", "L1 Hit %", "L2 Hit % (48 MB)", "Regs / Thr", "SMEM / Blk", "Achieved / Theo Occ %", "Hardware Limiter"],
              [
                  ["Dec@8k · mul_mat_vec_q<MXFP4>", "85.1 / 63.3 / 0%", "93.7%", "8.6%", "44", "1.8 KB", "72.4% / 83.3%", "GDDR6 BW (streaming weights)"],
                  ["Dec@8k · mul_mat_vec_q<Q8_0>", "67.6 / 28.9 / 0%", "87.1%", "9.8%", "56", "1.8 KB", "66.8% / 75.0%", "GDDR6 BW (streaming weights)"],
                  ["Dec@8k · flash_attn_ext_vec", "— / 20.5 / —", "10.9%", "86.7%", "122", "5.4 KB", "23.8% / 33.3%", "Registers (4 blk/SM); 8k KV fits L2"],
                  ["Pref · mul_mat_q<MXFP4>", "25.5 / 55.5 / 28.3%", "69.5%", "80.7%", "240", "49.4 KB", "16.6% / 16.7%", "Regs (240) + SMEM (49 KB) = 1 blk/SM"],
                  ["Pref · flash_attn_ext_f16", "16.3 / 38.2 / 38.2%", "4.9%", "89.8%", "200", "18.6 KB", "16.1% / 16.7%", "Registers (200) -> 2 blk/SM cap"],
              ], col_widths=[2.45, 1.55, 0.85, 1.15, 0.9, 0.95, 1.45, 2.8], font_size=8.7, hi_rows=[0, 3])

    # ==================== SLIDE 8: GPU CUDA GRAPH 2x2 & CONCURRENCY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "07 · GPU — Launch Overhead & 2-Slot Concurrency Under mem0-*", "CUDA Graph 2×2 Ablation (mem0-pg) & Multi-Slot GPU Contention (-np 2)",
               "Top: 2×2 solo ablation on mem0-pg isolating GGML_CUDA_DISABLE_GRAPHS=1. Bottom: hardware contention when mem0-* overlaps 2 GPU slots.",
               "results/colab/L4/ablate_stall_gptoss20b_mem0-pg_*/, {l1_*,lme_*,q14b_*}/breakdown_multi.json", 8)

    add_table(s, 0.6, 1.45, 12.1, 2.15,
              ["mem0-pg 2×2 Ablation (gpt-oss-20b)", "CUDA Graph", "JSON Flag", "0.6k Ctx (ms/tok)", "8.5k Ctx (ms/tok)", "Server ms/tok", "llama CPU%", "NVML GPU%"],
              [
                  ["graph1_json1_t20 (default)", "ON", "ON", "11.96", "13.72", "13.92", "98.5%", "80.4%"],
                  ["graph1_json0_t20", "ON", "OFF", "11.94", "13.69", "13.95", "99.4%", "79.9%"],
                  ["graph0_json1_t20 (nsys setting)", "OFF", "ON", "12.61 (+5.5%)", "14.25 (+3.9%)", "14.53", "99.4%", "79.6%"],
                  ["graph0_json0_t20", "OFF", "OFF", "12.62 (+5.7%)", "14.32 (+4.6%)", "14.53", "99.3%", "80.6%"],
              ], col_widths=[3.2, 1.1, 1.0, 1.45, 1.45, 1.25, 1.3, 1.35], font_size=9.5, hi_rows=[0, 2])

    add_table(s, 0.6, 3.85, 12.1, 2.9,
              ["Agent Mem 2-Slot Overlap (-np 2)", "System / Model", "Solo (ms/tok)", "Co-Batched", "Delta", "Measured Hardware Effect"],
              [
                  ["2× Decode overlap (LoCoMo 0.6k+8.5k)", "mem0-* / gpt-oss-20b", "12.1–12.2", "14.2–14.7", "+17–20%", "Overlap kernel busy: 85–90%"],
                  ["2× Decode overlap (LME 1.1k+9.1k)", "mem0-* / gpt-oss-20b", "12.7–12.8", "18.2–19.0", "+42–50%", "NVML mem_bw_util 84.9% (100% peak)"],
                  ["2× Decode overlap (LoCoMo dense)", "mem0-pg / Qwen3-14B", "36.8", "39.9", "+8.4%", "NVML mem_bw_util 80.0% (100% peak)"],
                  ["Decode + 8.7k Prefill overlap (dense)", "mem0-pg / Qwen3-14B", "39.9", "98.8", "+148% (2.5×)", "Decode steps wait on batched prefill"],
                  ["Unified KV overflow (-c 9216 -np 2)", "mem0-pg / Qwen3-14B", "—", "Truncated", "56–70% calls", "Streams abort mid-gen (finish: null)"],
              ], col_widths=[3.05, 1.65, 1.25, 1.25, 1.3, 3.6], font_size=9.3, hi_rows=[1, 3, 4])

    # ==================== SLIDE 9: GPU POWER & SM FREQUENCY (WITH GRAPHITI) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "08 · GPU — Power & TDP Throttling Across Agent Memory Systems", "graphiti (70.2 W) & mem0-* Hit 72 W TDP Cap (–31% SM Clock) vs. rag-pg (45 W)",
               "4 Hz NVML telemetry (hw.jsonl): graphiti sustains the highest GPU load (88.1%, 70.2 W), throttling SM clock to 1,412 MHz.",
               "results/colab/L4/{l1_*, lme_*, q14b_*}/hw.jsonl", 9)

    s.shapes.add_picture(figs["power"], Inches(0.65), Inches(1.36), width=Inches(12.0))

    add_table(s, 0.6, 4.84, 12.1, 2.15,
              ["Agent Mem Run (hw.jsonl, 4 Hz NVML)", "GPU Util %", "MemBW % (Peak)", "VRAM Peak", "Power Mean / Max", "SM Clock Mean / Min", "PCIe TX / RX Peak"],
              [
                  ["l1_gptoss20b_rag-pg_async", "24.0%", "—", "16,548 MB", "45.0 / 77.0 W", "—", "—"],
                  ["l1_gptoss20b_mem0-local_async", "70.8%", "69.8% (99%)", "16,548 MB", "64.2 / 77.4 W", "1,513 / 945 MHz", "11.8 / 9.2 GB/s"],
                  ["lme_gptoss20b_mem0-pg_i366", "85.6%", "84.9% (100%)", "16,564 MB", "69.3 / 76.9 W", "1,455 / 900 MHz", "12.8 / 9.2 GB/s"],
                  ["l1_gptoss20b_graphiti_sync_t100", "85.5%", "83.4% (99%)", "14,764 MB", "70.1 / 78.3 W", "1,443 / 945 MHz", "4.68 / 3.16 GB/s"],
                  ["lme_gptoss20b_graphiti_i0_t60", "88.1%", "82.7% (100%)", "14,766 MB", "70.2 / 77.6 W", "1,412 / 915 MHz", "11.1 / 6.10 GB/s"],
                  ["q14b_mem0-pg_base_t50", "90.3%", "80.0% (100%)", "18,150 MB", "68.9 / 75.3 W", "1,376 / 1,140 MHz", "14.8 / 13.5 GB/s"],
              ], col_widths=[2.95, 1.0, 1.45, 1.25, 1.65, 1.85, 1.95], font_size=8.9, hi_rows=[2, 4, 5])

    # ==================== SLIDE 10: CPU SUBSYSTEM (WITH GRAPHITI) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "09 · CPU Subsystem Across 5 Agent Memory Systems", "mem0-local Spikes 12 Cores (1,200%) & graphiti Neo4j Spikes 8.5 Cores (851%)",
               "4 Hz psutil telemetry across all 5 Agent Memory Systems + 10-turn /proc/<pid>/{stat,status} user/sys & context-switch profile.",
               "results/colab/L4/{l1_*,lme_*,q14b_*}/hw.jsonl, hw_full_prof/hw_full_prof.json", 10)

    add_table(s, 0.6, 1.42, 12.1, 2.75,
              ["Agent Mem Run (100% = 1 core)", "Sys Total (Max)", "llm_server (Max)", "embed", "DB Daemon (Max)", "proxy", "harness (Max)"],
              [
                  ["lme · rag-pg (i366, 240t)", "7.9% (52.0%)", "62.7% (329%)", "1.3%", "pg 0.1%", "0.3%", "0.5% (515%)"],
                  ["lme · mem0-pg (i366, 240t)", "12.1% (47.6%)", "102.0% (336%)", "2.8%", "pg 3.0%", "1.2%", "3.7% (557%)"],
                  ["lme · mem0-qdrant (i366, 240t)", "11.9% (47.0%)", "103.0% (332%)", "2.8%", "qd 1.0%", "1.2%", "3.0% (546%)"],
                  ["lme · mem0-local (i366, 240t)", "17.2% (100%)", "100.3% (333%)", "2.6%", "in-proc", "1.0%", "71.1% (1,200%)"],
                  ["l1 · graphiti (sync, 100t)", "12.6% (71.8%)", "111.2% (382%)", "0.5%", "neo4j 4.9% (851%)", "1.0%", "2.4% (546%)"],
                  ["lme · graphiti (i0, 60t)", "12.7% (72.0%)", "113.3% (380%)", "0.5%", "neo4j 4.1% (840%)", "0.7%", "2.1% (553%)"],
              ], col_widths=[2.6, 1.55, 1.65, 0.9, 2.2, 0.9, 2.3], font_size=9.0, hi_rows=[3, 4, 5])

    add_table(s, 0.6, 4.35, 7.3, 2.48,
              ["10-Turn mem0-pg (/proc/pid)", "User (s)", "Sys (s)", "Vol CS", "Nonvol CS", "Threads"],
              [
                  ["llm_server", "19.43 s", "0.18 s", "1,073", "40", "29"],
                  ["harness (Python/spaCy)", "2.74 s", "0.15 s", "405", "29", "21"],
                  ["embed_server", "0.31 s", "0.03 s", "96", "0", "18"],
                  ["proxy (aiohttp)", "0.20 s", "0.03 s", "1,010", "0", "1"],
                  ["postgres", "0.05 s", "0.01 s", "511", "4", "10"],
              ], col_widths=[2.35, 1.05, 0.95, 1.0, 1.05, 0.9], font_size=9.3, hi_rows=[0, 1])

    add_card(s, 8.15, 4.35, 4.55, 2.48, "Agent Mem -> CPU Hardware Binding", [
        "• rag-pg, mem0-pg, mem0-qdrant keep host CPU <12%.",
        "• mem0-local saturates all 12 cores (1,200% peak); graphiti's Neo4j JVM averages 4–5% but bursts to 840–851% (8.5 cores).",
        "• >99% user-space (19.43 s usr / 0.18 s sys); perf PMU unavailable in Colab (IPC/LLC-miss need bare-metal).",
    ], accent=C_AMBER, title_size=10.8, body_size=9.2)

    # ==================== SLIDE 11: HOST MEMORY (DRAM, WITH GRAPHITI) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "10 · Host Memory (DRAM) Across 5 Agent Memory Systems", "Neo4j Takes 2.94 GB RSS (3.8× PG) & mem0-local Triggers 487k Page Faults",
               "Host DRAM bandwidth ruler (62.6 GB/s STREAM) paired with per-process RSS & page faults across all 5 Agent Memory Systems.",
               "results/colab/L4/hw_full_prof/hw_full_prof.json, {l1_*,lme_*,q14b_*}/{hw.jsonl,spans.jsonl}", 11)

    add_table(s, 0.6, 1.44, 5.5, 1.85,
              ["Host DRAM STREAM (537 MB)", "Copy (GB/s)", "Triad (GB/s)"],
              [
                  ["1 thread (single core)", "12.59", "12.83"],
                  ["4 threads", "44.45", "48.36"],
                  ["12 threads (full VM)", "57.28", "62.59"],
              ], col_widths=[2.7, 1.4, 1.4], font_size=9.8, hi_rows=[2])

    add_card(s, 6.35, 1.44, 6.35, 1.85, "Agent Mem -> Host DRAM Binding", [
        "• Active RAM stays 14.0–17.3 GB / 53.0 GB (0 MB swap; 24–39 GB page cache); llm_server dominates RSS (9.1–11.1 GB).",
        "• DB backend drives huge DRAM divergence: graphiti's Neo4j JVM holds 2,736–2,944 MB RSS (3.8× mem0-pg's 785 MB, 12.7× rag-pg's 232 MB), while mem0-local generates 487k minor page faults (25× rag-pg).",
    ], accent=C_TEAL, title_size=11.0, body_size=9.3)

    add_table(s, 0.6, 3.52, 12.1, 3.35,
              ["Agent Mem Run (hw.jsonl & spans.jsonl)", "Sys RAM", "Cache", "llm RSS", "embed RSS", "DB Daemon RSS", "harness RSS", "Min / Maj Flt"],
              [
                  ["l1 · mem0-local (100t)", "14.5 GB", "27.0 GB", "9,503 MB", "1,351 MB", "in-proc", "357 MB", "68k / 0"],
                  ["lme · rag-pg (i366, 240t)", "16.6 GB", "25.0 GB", "11,094 MB", "1,416 MB", "pg 232 MB", "2,304 MB", "19,726 / 1"],
                  ["lme · mem0-pg (i366, 240t)", "16.7 GB", "25.4 GB", "10,033 MB", "1,417 MB", "pg 785 MB", "2,322 MB", "120,522 / 0"],
                  ["lme · mem0-local (i366, 240t)", "17.3 GB", "25.1 GB", "10,492 MB", "1,417 MB", "in-proc", "2,252 MB", "486,806 / 0"],
                  ["l1 · graphiti (sync, 100t)", "15.5 GB", "23.9 GB", "10,724 MB", "741 MB", "neo4j 2,736 MB", "228 MB", "43,829 / 0"],
                  ["lme · graphiti (i0, 60t)", "16.3 GB", "31.3 GB", "11,034 MB", "764 MB", "neo4j 2,944 MB", "2,283 MB", "56,084 / 0"],
                  ["q14b · mem0-pg (50t)", "14.3 GB", "38.7 GB", "9,167 MB", "1,349 MB", "pg 410 MB", "343 MB", "69,790 / 74"],
              ], col_widths=[2.45, 1.05, 1.05, 1.25, 1.15, 1.85, 1.3, 2.0], font_size=8.9, hi_rows=[2, 3, 5])

    # ==================== SLIDE 12: COMMUNICATION (PCIE + LOOPBACK TCP) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "11 · Communication — PCIe KV Transfer & Agent Mem Loopback IPC", "PCIe DMA (9–11 GB/s) vs. cudaHostRegister Stall + rag-pg vs. mem0-pg IPC",
               "Left: GPU<->DRAM PCIe trace for Agent KV state offload/restore. Right: live loopback IPC comparing rag-pg vs. mem0-pg (graphiti PCIe: 11.1/6.1 GB/s).",
               "results/colab/L4/hw_full_prof/{nsys_kv_stats.txt,hw_full_prof.json}, kv_q14b_ram8192/kv_tier.json", 12)

    add_table(s, 0.6, 1.45, 6.2, 2.75,
              ["nsys PCIe Trace (KV Offload/Restore)", "Calls", "Total Time", "Total Size / Avg", "Eff. Rate"],
              [
                  ["[CUDA memcpy H2D]", "1,323", "220.6 ms", "1,990 MB (med 16 KB)", "9.02 GB/s"],
                  ["[CUDA memcpy D2H]", "1,051", "122.2 ms", "1,336 MB (med 131 KB)", "10.93 GB/s"],
                  ["cudaHostRegister", "11", "339.1 ms", "avg 30.8 ms / call", "pinning stall"],
                  ["cudaHostUnregister", "11", "23.2 ms", "avg 2.1 ms / call", "unpin stall"],
                  ["E2E KV RAM Restore (14B)", "—", "1,272 ms", "2,013 MB (12k tok)", "1.58 GB/s"],
              ], col_widths=[2.15, 0.7, 1.0, 1.45, 0.9], font_size=9.0, hi_rows=[0, 2, 4])

    add_table(s, 7.05, 1.45, 5.65, 2.75,
              ["Loopback TCP / Agent Mem IPC", "p50 / p95 RTT", "Throughput / Volume"],
              [
                  ["TCP Ping-Pong (1 KB)", "22.1 / 29.6 µs", "0.05 GB/s"],
                  ["TCP Ping-Pong (64 KB)", "37.2 / 49.1 µs", "1.76 GB/s"],
                  ["TCP Ping-Pong (1 MB)", "217.7 / 561.6 µs", "4.82 GB/s"],
                  ["TCP Bulk Stream (256 MB)", "—", "6.01 GB/s"],
                  ["Live rag-pg (lo / turn)", "17.7 pkts/turn", "0.035 MB/turn"],
                  ["Live mem0-pg (lo / turn)", "310.3 pkts/turn", "0.463 MB/turn (13.2×)"],
              ], col_widths=[2.2, 1.55, 1.9], font_size=9.1, hi_rows=[3, 5])

    add_card(s, 0.6, 4.45, 6.2, 2.4, "PCIe Finding for Agent KV State Tiering", [
        "• On PCIe Gen3 x16 (15.75 GB/s peak), actual GPU DMA moves H2D at 9.02 GB/s and D2H at 10.93 GB/s.",
        "• End-to-end KV restore drops to 1.58 GB/s because cudaHostRegister alone burns 339.1 ms (30.8 ms/call) + 1,323 fragmented small transfers (median 16 KB) + CPU copy/serialization.",
    ], accent=C_RED, title_size=11.2, body_size=9.6)

    add_card(s, 7.05, 4.45, 5.65, 2.4, "Agent Mem Inter-Process Communication (Loopback)", [
        "• mem0-pg generates 13.2× more loopback traffic per turn than rag-pg (0.463 MB / 310 pkts vs. 0.035 MB / 18 pkts).",
        "• Against a 6.01 GB/s (22 µs RTT) loopback ceiling, single-node IPC bandwidth is NOT saturated.",
    ], accent=C_BLUE, title_size=11.2, body_size=9.6)

    # ==================== SLIDE 13: STORAGE SUBSYSTEM (WITH GRAPHITI) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "12 · Storage Subsystem Across 5 Agent Memory Systems (1k–100k)", "Disk Writes (LME) & 100k Cold-Read Footprint Across All 5 Backends",
               "1k→100k scaling (rag-pg, mem0-{pg,qdrant,local}) + per-process live disk writes including graphiti Neo4j (60t/100t) + fio ceiling.",
               "results/colab/L4/preflight/fio_*.json, lme_*/hw.jsonl, l5_scale_*/scale.json", 13)

    add_table(s, 0.6, 1.45, 12.1, 3.05,
              ["Agent Mem System · Scale", "Populate", "Hot p50 / p95 (ms)", "DB Driver p50", "Cold First / p50 (ms)", "Cold Read (MB)", "Reopen", "Table / Store Size"],
              [
                  ["rag-pg · 100,000", "617.7 s", "10.4 / 11.6", "1.7 ms", "27.0 / 14.0", "58.5 MB", "0.04 s", "1,396.6 MB"],
                  ["mem0-pg · 1,000", "26.3 s", "64.6 / 89.8", "18.2 ms", "122.7 / 64.5", "16.4 MB", "0.06 s", "14.9 MB"],
                  ["mem0-pg · 50,000", "1,060.7 s", "63.8 / 242.2", "17.2 ms", "751.4 / 237.2", "263.8 MB", "0.06 s", "717.2 MB"],
                  ["mem0-pg · 100,000", "1,315.4 s", "80.6 / 451.3", "30.5 ms", "1,374.2 / 428.8", "507.9 MB", "0.06 s", "1,434.4 MB"],
                  ["mem0-qdrant · 100,000", "636.0 s", "128.1 / 161.6", "74.2 ms", "432.3 / 130.6", "22.4 MB", "0.18 s", "100,080 pts"],
                  ["mem0-local · 50,000", "600.9 s", "2,478.6 / 3,360.9", "2,427.2 ms", "3,530.8 / 2,509.7", "—", "7.61 s (25k)", "in-proc RAM"],
              ], col_widths=[2.1, 1.1, 1.6, 1.2, 1.75, 1.25, 1.25, 1.85], font_size=9.1, hi_rows=[0, 3, 5])

    add_card(s, 0.6, 4.74, 5.9, 2.15, "Per-System Disk Writes (hw.jsonl)", [
        "• mem0-pg (240t LME): postgres writes 229.3 MB (WAL + heap); harness 31.7 MB.",
        "• mem0-local (240t LME): harness writes 197.0 MB (embedded Qdrant + SQLite).",
        "• mem0-qdrant (240t LME): qdrant writes 118.8 MB (2× less than Postgres WAL).",
        "• graphiti (Neo4j): 20.3 MB (100t LoCoMo) / 22.5 MB (60t LME); 100k scale not run.",
        "• fio disk baseline: seq read 4.8 GB/s; 4k rand 59k IOPS; fsync 412 IOPS (2.4 ms).",
    ], accent=C_BLUE, title_size=10.8, body_size=9.1)

    add_card(s, 6.8, 4.74, 5.9, 2.15, "100k Cold Read & OverlayFS Measurement Caveat", [
        "• At 100k (~1.4 GB PG table), mem0-pg cold restart reads 507.9 MB (8.7× rag-pg's 58.5 MB, 22.7× mem0-qdrant's 22.4 MB), pushing first cold query to 1,374 ms.",
        "• Colab runs on overlayfs where /proc/sys/vm/drop_caches is read-only (preflight/cache_check.json reports 0 MB block-dev cold reads). Bare-metal NVMe cold-cache I/O remains a lab-machine test.",
    ], accent=C_AMBER, title_size=10.8, body_size=9.3)

    # ==================== SLIDE 14: 5-SUBSYSTEM SUMMARY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "13 · Full-Machine Summary", "Empirical Hardware Observations Across All 5 Agent Memory Systems",
               "Strictly observed hardware measurements on NVIDIA L4 VM across rag-pg, mem0-{pg,qdrant,local}, and graphiti (Neo4j).",
               "Consolidated from Slides 2–13 (results/colab/L4/)", 14)

    add_table(s, 0.6, 1.48, 12.1, 5.25,
              ["Subsystem", "Measured Agent Mem -> Hardware Phenomenon", "Verified Numbers", "Platform / Measurement Boundary"],
              [
                  ["1. GPU", "rag-pg uses 24% GPU (45 W); mem0-* (85.6%) and graphiti (88.1%, 70.2 W) saturate GDDR6 BW, hit 72 W TDP (-31–33% SM clock), and cap prefill occ at 16.7% (240 regs + 49 KB SMEM).", "rag 24% vs mem0 85.6% vs graphiti 88.1%; 70.2 W / 1,412 MHz; 16.6% occ", "ncu ran on llama-bench; graphiti not traced in nsys"],
                  ["2. CPU", "rag-pg, mem0-pg, mem0-qdrant stay <12% of 12-core Xeon; mem0-local spikes harness to 1,200% (12 cores); graphiti Neo4j JVM bursts to 840–851% (8.5 cores).", "rag 7.9% / pg 12.1% vs local 1,200% vs neo4j 851%; >99% usr", "perf PMU unavailable in Colab (no IPC / LLC miss)"],
                  ["3. Host DRAM", "62.6 GB/s 12t (12.8 GB/s 1t); 0 MB swap; graphiti Neo4j holds 2,944 MB RSS (3.8× PG); mem0-local generates 487k minor page faults (25× rag-pg).", "Neo4j 2.94 GB vs PG 785 MB vs rag 232 MB; local 487k minflt", "Single-socket VM; no NUMA/CXL topology"],
                  ["4. Communication", "mem0-pg sends 13.2× more loopback IPC than rag-pg (still light vs 6.01 GB/s). For KV tiering, PCIe DMA is 9–11 GB/s, but cudaHostRegister (339 ms) + 16 KB chunks cut E2E to 1.58 GB/s.", "DMA 9.0–10.9 vs E2E 1.58 GB/s; lo 0.46 vs 0.035 MB/turn", "Single-node loopback only; graphiti lo not captured"],
                  ["5. Storage", "At 100k, mem0-pg cold restart reads 508 MB (1,374 ms) vs rag-pg 58.5 MB (27 ms) vs qdrant 22.4 MB; LME PG writes 229 MB vs Qdrant 119 MB vs Neo4j 22.5 MB (60t); mem0-local stalls at 50k (2.48 s).", "fio 4.8 GB/s / 412 fsync; 508 MB vs 58.5 MB; local@50k 2.48 s", "Colab overlayfs blocks drop_caches; graphiti 100k not run"],
              ], col_widths=[1.45, 4.55, 3.15, 2.95], font_size=8.9, hi_rows=[0, 2, 3], left_cols=[0, 1, 2, 3])

    # ==================== SLIDE 15: REPO DATA PROVENANCE ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "14 · Repository Data Provenance (Advisor Q&A Lookup)", "Where Every Agent Memory & Hardware Number Lives in envymoon/Agent_Mem_Sys",
               "Branch: claude/gifted-maxwell-td8cnz. Copy-paste verification commands in docs/DATA_INDEX_FOR_QA.md.",
               "docs/DATA_INDEX_FOR_QA.md", 15)

    add_table(s, 0.6, 1.45, 12.1, 5.4,
              ["Slide / Subsystem", "Exact Repository File Path", "Key Fields / Verification Command"],
              [
                  ["Platform & Disk (S2, S13)", "results/colab/L4/preflight/{inventory,fio_*,cache_check}.json", "gpu, pcie_gen, power_limit_w, IOPS, data_fs"],
                  ["LLM Engine Ruler (S3)", "results/colab/L4/rates_{gptoss20b,q14b}/llama_bench.json, */llm.load.json", "n_depth, avg_ts, buffers_mib (CUDA0)"],
                  ["GPU nsys 4-Sys (S5–S6)", "results/colab/L4/kprof_gptoss20b_{rag-pg,mem0-*}/kernel_profile.{md,json}", "kernel_total_s, n_kernels, top_kernels, memcpy"],
                  ["GPU Deep ncu (S7)", "results/colab/L4/kprof_ncu/{tg,pp}.csv & hw_full_prof/ncu_deep_{tg8k,pp}.csv", "DRAM/SM/Tensor%, L1/L2 hit%, regs, smem_b, occ%"],
                  ["mem0-pg Graph 2×2 (S8)", "results/colab/L4/ablate_stall_gptoss20b_mem0-pg_*/", "python3 analysis/ablation_report.py results/colab/L4"],
                  ["5-Sys Power/CPU/RAM (S5, S9–11)", "results/colab/L4/{l1_*,lme_*,q14b_*}/{hw.jsonl,spans.jsonl}", "gpu[0].*, sys.*, procs.{llm,pg,qd,neo4j,harn}.*, minflt"],
                  ["graphiti Neo4j Runs (S5, S9–11, S13)", "results/colab/L4/{l1_gptoss20b_graphiti_sync_t100,lme_gptoss20b_graphiti_i0_t60}/", "hw.jsonl (neo4j cpu/rss/io, gpu 70.2W/1412MHz), spans.jsonl"],
                  ["DRAM BW & IPC (S10–12)", "results/colab/L4/hw_full_prof/hw_full_prof.json", "dram_bw, loopback_net, perf_probe, live_cpu_comm"],
                  ["PCIe DMA Trace (S12)", "results/colab/L4/hw_full_prof/nsys_kv_stats.txt", "cudaHostRegister, cudaMemcpyAsync, H2D/D2H MB & ms"],
                  ["4-Sys 1k–100k Disk (S5, S13)", "results/colab/L4/l5_scale_{rag-pg,mem0-*}/scale.json", "python3 analysis/hierarchy_report.py results/colab/L4"],
              ], col_widths=[2.55, 4.95, 4.6], font_size=9.0, hi_rows=[5, 6, 7, 8], left_cols=[0, 1, 2])

    for p_out in out_paths:
        os.makedirs(os.path.dirname(os.path.abspath(p_out)), exist_ok=True)
        prs.save(p_out)
        print("Saved 15-Slide 5-System x 5-Subsystem Hardware PPTX ->", p_out)


if __name__ == "__main__":
    figs = build_hw_charts()
    build_deck(figs, [
        os.path.join(ROOT, "docs", "Agent_Mem_Sys_Hardware_Profiling.pptx"),
        "/home/antigravity/Agent_Mem_Sys_Hardware_Profiling.pptx",
    ])
