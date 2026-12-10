"""Generate full-machine 5-subsystem (CPU, GPU, Host Memory, Storage, Communication)
15-slide 16:9 PowerPoint (.pptx) deck + 300-DPI hardware charts from results/colab/L4/.

Structure:
- S1: Title (4 Agent Memory Systems x 5 Hardware Subsystems)
- S2-S3: Platform & LLM Engine Hardware Ceiling Baselines (Reference Rulers)
- S4-S5: Core Agent Memory System Hardware Architecture & 4-System x 5-Subsystem Comparison Matrix
- S6-S13: Per-Subsystem Deep Dive (GPU nsys, GPU deep ncu, GPU CUDA Graph & -np 2, GPU Power/Clock, CPU, Host DRAM, Communication PCIe/TCP, Storage 1k-100k)
- S14-S15: 5-Subsystem Summary & Repository Data Provenance Lookup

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

    # --- FIG 4 (NEW): 4 Agent Memory Systems Horizontal Hardware Footprint Comparison ---
    fig, axes = plt.subplots(1, 4, figsize=(11.8, 2.55), dpi=300)
    sys_lbl = ["rag-pg", "mem0-pg", "mem0-qd", "mem0-loc"]
    bar_cols = ["#64748B", "#1D4ED8", "#0D9488", "#DC2626"]
    x = np.arange(4)

    # Panel A: GPU Kernel Time in nsys Window (s)
    v_gpu = [3.0, 11.6, 16.3, 13.9]
    axes[0].bar(x, v_gpu, color=bar_cols, width=0.58)
    for i, v in enumerate(v_gpu):
        axes[0].text(i, v + 0.5, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_title("GPU Kernel Time\n(nsys T10-12, s)", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, 20)

    # Panel B: Harness Peak CPU% (LME, 1200% = 12 cores)
    v_cpu = [515, 557, 546, 1200]
    axes[1].bar(x, v_cpu, color=bar_cols, width=0.58)
    for i, v in enumerate(v_cpu):
        axes[1].text(i, v + 35, f"{v}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].set_title("Harness Peak CPU\n(LME, 100%=1 core)", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, 1450)

    # Panel C: Harness Minor Page Faults (k, LME)
    v_flt = [19.7, 120.5, 95.0, 486.8]  # note: qdrant not in spans minflt -> show 3 or use N/A
    # Better: use exact verified LME values; for mem0-qdrant use Disk Write MB or plot 3 + annotate
    axes[2].clear()
    # Panel C: LME Harness Minor Page Faults (exact verified: rag-pg 19.7k, mem0-pg 120.5k, mem0-local 486.8k)
    v_flt_exact = [19.7, 120.5, 0.0, 486.8]
    axes[2].bar(x, v_flt_exact, color=bar_cols, width=0.58)
    for i, v in enumerate(v_flt_exact):
        txt = f"{v:.1f}k" if v > 0 else "N/A"
        axes[2].text(i, v + 14, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[2].set_title("Host DRAM Faults\n(LME minflt, k)", fontsize=8.5, fontweight="bold")
    axes[2].set_ylim(0, 580)

    # Panel D: 100k Storage Cold Read (MB)
    v_sto = [58.5, 507.9, 22.4, 0.0]
    axes[3].bar(x, v_sto, color=bar_cols, width=0.58)
    for i, v in enumerate(v_sto):
        txt = f"{v:.0f}M" if v > 0 else "in-RAM"
        axes[3].text(i, v + 15, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[3].set_title("Storage Cold Read\n(100k Scale, MB)", fontsize=8.5, fontweight="bold")
    axes[3].set_ylim(0, 600)

    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(sys_lbl, fontsize=7.5)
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

    # --- FIG 3: Power & SM Frequency Throttling ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.35), dpi=300)
    runs = ["rag-pg\n(LoCoMo)", "mem0-local\n(LoCoMo)", "mem0-pg\n(LME i366)", "q14b\nmem0-pg"]
    pwr_mean = [45.0, 64.2, 69.3, 68.9]; pwr_max = [77.0, 77.4, 76.9, 75.3]
    x = np.arange(len(runs))
    ax1.bar(x - 0.18, pwr_mean, 0.34, label="Mean Power (W)", color="#1D4ED8")
    ax1.bar(x + 0.18, pwr_max, 0.34, label="Peak Power (W)", color="#DC2626")
    ax1.axhline(72.0, color="#0F172A", linestyle="--", lw=1.3, label="L4 TDP Limit (72 W)")
    ax1.set_xticks(x); ax1.set_xticklabels(runs, fontsize=8); ax1.set_ylim(0, 88)
    ax1.set_ylabel("GPU Board Power (W)", fontsize=8.5, fontweight="bold")
    ax1.set_title("NVML Power Draw Across Agent Memory Systems", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=7.5, loc="lower right"); ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    sm_runs = ["mem0-local\n(LoCoMo)", "mem0-pg\n(LME i366)", "q14b\nmem0-pg"]
    sm_mean = [1513, 1455, 1376]; sm_min = [945, 900, 1140]
    x2 = np.arange(len(sm_runs))
    ax2.bar(x2 - 0.18, sm_mean, 0.34, label="Mean SM Clock (MHz)", color="#0D9488")
    ax2.bar(x2 + 0.18, sm_min, 0.34, label="Min SM Clock (MHz)", color="#D97706")
    ax2.axhline(2040, color="#DC2626", linestyle="--", lw=1.3, label="Peak Boost (2,040 MHz)")
    ax2.set_xticks(x2); ax2.set_xticklabels(sm_runs, fontsize=8.2); ax2.set_ylim(0, 2300)
    ax2.set_ylabel("SM Frequency (MHz)", fontsize=8.5, fontweight="bold")
    ax2.set_title("SM Frequency Throttling Under mem0-* Sustained Load", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=7.5, loc="lower right"); ax2.grid(axis="y")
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
    p2 = tb2.text_frame.paragraphs[0]; p2.text = title; p2.font.size = Pt(22.0); p2.font.bold = True; p2.font.color.rgb = C_NAVY

    if subtitle:
        tb3 = slide.shapes.add_textbox(Inches(0.6), Inches(0.92), Inches(12.1), Inches(0.34))
        tf = tb3.text_frame; tf.word_wrap = True
        p3 = tf.paragraphs[0]; p3.text = subtitle; p3.font.size = Pt(11.0); p3.font.color.rgb = C_MUTED

    fl = slide.shapes.add_textbox(Inches(0.6), Inches(7.10), Inches(11.2), Inches(0.28))
    pfl = fl.text_frame.paragraphs[0]; pfl.text = f"Data Source: {source}"; pfl.font.size = Pt(8.8); pfl.font.color.rgb = C_MUTED

    fr = slide.shapes.add_textbox(Inches(12.0), Inches(7.10), Inches(0.85), Inches(0.28))
    pfr = fr.text_frame.paragraphs[0]; pfr.text = f"{page_num} / {total_pages}"; pfr.alignment = PP_ALIGN.RIGHT
    pfr.font.size = Pt(9.5); pfr.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, title: str, lines: list[str], accent=C_BLUE, title_size=11.2, body_size=9.6):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid(); sh.fill.fore_color.rgb = C_WHITE; sh.line.color.rgb = C_BORDER; sh.line.width = Pt(1); sh.adjustments[0] = 0.04

    st_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.07), Inches(0.07), Inches(height - 0.14))
    st_bar.fill.solid(); st_bar.fill.fore_color.rgb = accent; st_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.17), Inches(top + 0.08), Inches(width - 0.26), Inches(height - 0.14))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(title_size); p.font.bold = True
    p.font.color.rgb = accent if accent in (C_RED, C_TEAL) else C_NAVY; p.space_after = Pt(3)
    for ln in lines:
        pl = tf.add_paragraph(); pl.text = ln; pl.font.size = Pt(body_size); pl.font.color.rgb = C_SLATE; pl.space_after = Pt(2.3)


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], col_widths=None, font_size=9.5, hi_rows=None, left_cols=None):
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
    p = tb.text_frame.paragraphs[0]; p.text = "FULL-MACHINE HARDWARE PROFILING REPORT  ·  4 AGENT MEMORY SYSTEMS × 5 HARDWARE SUBSYSTEMS"
    p.font.size = Pt(11.5); p.font.bold = True; p.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(1.42), Inches(11.8), Inches(1.8))
    tf = tb2.text_frame; tf.word_wrap = True
    p2 = tf.paragraphs[0]; p2.text = "Hardware Profiling of Agent Memory Systems\n(rag-pg, mem0-pg, mem0-qdrant, mem0-local)"
    p2.font.size = Pt(34); p2.font.bold = True; p2.font.color.rgb = C_WHITE

    tb3 = s.shapes.add_textbox(Inches(0.8), Inches(3.45), Inches(11.5), Inches(0.95))
    tf3 = tb3.text_frame; tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "Empirical Telemetry Across CPU, GPU, Host DRAM, Storage, and Communication on NVIDIA L4 — Separating Hardware Baselines (S2–S3) from Cross-System Agent Memory Hardware Profiles (S4–S13)"
    p3.font.size = Pt(14.5); p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    cards = [
        ("4 Agent Mem Systems", "rag-pg · mem0-pg\nmem0-qdrant · mem0-local"),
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
               "Platform ceilings (STREAM, fio, PCIe DMA, TCP) establish the physical ruler used to evaluate all 4 Agent Memory Systems in S4–S13.",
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

    # ==================== SLIDE 4 (NEW): 4 AGENT MEMORY SYSTEMS TOPOLOGY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "03 · Agent Memory Systems Under Test (Hardware Architecture)", "Physical Process Topology & Hardware Paths of 4 Agent Memory Systems",
               "All 4 systems run on the same NVIDIA L4 host with identical LLM/embedding engines; their storage & execution architectures hit different hardware.",
               "bench/run_matrix.py, results/colab/L4/{l1_*,lme_*,l5_scale_*,kprof_*}/", 4)

    add_table(s, 0.6, 1.45, 12.1, 3.05,
              ["Agent Mem System", "Memory Store & Process Topology", "Active Hardware Path per Turn", "Workloads Profiled in Repo"],
              [
                  ["rag-pg", "External PostgreSQL + pgvector (client-server over localhost TCP)", "harness -> proxy -> llm/embed (GPU) + Postgres (IPC + Disk)", "LoCoMo (l1_*, 100t), LME (lme_*, 240t), nsys, 1k–100k scale"],
                  ["mem0-pg", "Mem0 + External PostgreSQL + pgvector (async write + retrieval, -np 2)", "2-slot concurrent GPU (llm) + heavy Postgres WAL writes & cold reads", "LoCoMo, LME, Qwen3-14B, nsys, CUDA Graph 2×2, 1k–100k scale"],
                  ["mem0-qdrant", "Mem0 + External Rust Qdrant daemon (gRPC/HTTP over loopback)", "2-slot concurrent GPU (llm) + Qdrant daemon (lower disk write/read)", "LoCoMo, LME (240t), nsys (T10–12), 1k–100k scale"],
                  ["mem0-local", "Mem0 + In-Process Embedded Qdrant/SQLite inside Python harness", "2-slot concurrent GPU (llm) + all vector/index ops on host CPU/DRAM", "LoCoMo, LME (240t), nsys (T10–12), 1k–50k scale"],
              ], col_widths=[1.55, 3.55, 3.6, 3.4], font_size=9.4, hi_rows=[1, 3], left_cols=[0, 1, 2, 3])

    add_card(s, 0.6, 4.75, 5.9, 2.1, "Shared vs. System-Specific Hardware Footprint", [
        "• Shared across all 4 systems: llama-server (GPU GDDR6 + 1 CPU core + ~10 GB host RSS) and embed-server (~1.4 GB host RSS).",
        "• Divergent across systems: (1) GPU concurrency & context depth (-np 2 sustained load), (2) host CPU & page-fault pressure (embedded vs. daemon), (3) disk WAL/index I/O & 100k cold read, (4) loopback IPC traffic.",
    ], accent=C_BLUE, title_size=11, body_size=9.5)

    add_card(s, 6.8, 4.75, 5.9, 2.1, "How to Read Slides 5–13", [
        "• Slide 5 gives the cross-system 4 × 5 hardware comparison matrix directly comparing rag-pg, mem0-pg, mem0-qdrant, and mem0-local.",
        "• Slides 6–13 drill into each of the 5 hardware subsystems, explicitly tagging which Agent Memory System produced each measurement and using S2–S3 / ncu / PCIe traces to explain the hardware root causes.",
    ], accent=C_TEAL, title_size=11, body_size=9.5)

    # ==================== SLIDE 5 (NEW): 4-SYSTEM x 5-SUBSYSTEM COMPARISON MATRIX ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "04 · Core Cross-System Finding (4 Agent Memory Systems × 5 Subsystems)", "Different Agent Memory Architectures Shift Bottlenecks Across Hardware",
               "Direct horizontal comparison of rag-pg, mem0-pg, mem0-qdrant, and mem0-local across all 5 measured physical subsystems.",
               "results/colab/L4/{l1_*,lme_*,kprof_*,l5_scale_*,hw_full_prof}/", 5)

    s.shapes.add_picture(figs["sys_cmp"], Inches(0.65), Inches(1.36), width=Inches(12.0))

    add_table(s, 0.6, 3.98, 12.1, 2.95,
              ["Subsystem", "rag-pg (Simple RAG)", "mem0-pg (External PG)", "mem0-qdrant (Rust DB)", "mem0-local (Embedded)"],
              [
                  ["1. GPU (NVML / nsys)", "24% util, 45 W; 3.0s kernel (120k)", "85.6% util, 69.3 W -> 1,455 MHz; 11.6s", "16.3s kernel (771k); 8.5% FlashAttn", "70.8% util, 64.2 W -> 1,513 MHz; 13.9s"],
                  ["2. CPU (12c Xeon)", "Sys 7.9%, harness 0.5%", "Sys 12.1%, pg 3.0%, llm 102%", "Sys 11.9%, qd 1.0%, llm 103%", "Sys 17.2%, harness 71% (1,200% = 12c!)"],
                  ["3. Host DRAM", "pg 232 MB; 19.7k minflt", "pg 785 MB (3.4×); 120.5k minflt", "qdrant 84–314 MB RSS", "486.8k minflt (25× rag-pg!)"],
                  ["4. Storage (LME/100k)", "100k cold rd 58.5 MB (27 ms)", "229 MB write; 100k rd 508 MB (1.37 s)", "119 MB write; 100k rd 22.4 MB (432 ms)", "197 MB write; 50k hot p50 = 2.48 s"],
                  ["5. Comm (lo / turn)", "0.035 MB / 17.7 pkts", "0.463 MB / 310.3 pkts (13.2×)", "Lightweight loopback RPC", "In-process (no DB socket)"],
              ], col_widths=[1.8, 2.3, 2.75, 2.55, 2.7], font_size=8.9, hi_rows=[0, 1, 3], left_cols=[0, 1, 2, 3, 4])

    # ==================== SLIDE 6: GPU KERNELS (NSYS ACROSS 4 SYSTEMS) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "05 · GPU — CUDA Kernel Profile Across 4 Agent Memory Systems (nsys)", "Kernel Time & Launch Breakdown: rag-pg vs. mem0-{local,pg,qdrant}",
               "nsys CUDA trace on Turns 10–12 (~14–20 s window); mem0-* drives 4–6× more GPU kernel time & launches than rag-pg.",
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
    ], accent=C_BLUE, title_size=11.2, body_size=9.6)

    # ==================== SLIDE 7: GPU MICROARCHITECTURE (DEEP NCU) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "06 · GPU — Microarchitecture Root Cause (Deep ncu)", "Why mem0-* Saturates GDDR6 (85%) & Caps Prefill Occupancy at 16.7%",
               "Deep ncu counters (SpeedOfLight + Occupancy + MemoryWorkloadAnalysis) at mem0's 8k decode depth & 1k prefill explain S5–S6 GPU behavior.",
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

    # ==================== SLIDE 9: GPU POWER & SM FREQUENCY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "08 · GPU — Power & TDP Throttling Across Agent Memory Systems", "rag-pg Runs Unthrottled (45 W) vs. mem0-* Hits 72 W TDP Cap (–33% SM Clock)",
               "4 Hz NVML telemetry (hw.jsonl): mem0-* workloads sustain 64–69.3 W, triggering 26–33% SM frequency throttling below 2,040 MHz boost.",
               "results/colab/L4/{l1_*, lme_*, q14b_*}/hw.jsonl", 9)

    s.shapes.add_picture(figs["power"], Inches(0.65), Inches(1.38), width=Inches(12.0))

    add_table(s, 0.6, 4.95, 12.1, 1.95,
              ["Agent Mem Run (hw.jsonl, 4 Hz NVML)", "GPU Util %", "MemBW % (Peak)", "VRAM Peak", "Power Mean / Max", "SM Clock Mean / Min", "PCIe TX / RX Peak"],
              [
                  ["l1_gptoss20b_rag-pg_async", "24.0%", "—", "16,548 MB", "45.0 / 77.0 W", "—", "—"],
                  ["l1_gptoss20b_mem0-local_async", "70.8%", "69.8% (99%)", "16,548 MB", "64.2 / 77.4 W", "1,513 / 945 MHz", "11.8 / 9.2 GB/s"],
                  ["lme_gptoss20b_mem0-pg_i366", "85.6%", "84.9% (100%)", "16,564 MB", "69.3 / 76.9 W", "1,455 / 900 MHz", "12.8 / 9.2 GB/s"],
                  ["q14b_mem0-pg_base_t50", "90.3%", "80.0% (100%)", "18,150 MB", "68.9 / 75.3 W", "1,376 / 1,140 MHz", "14.8 / 13.5 GB/s"],
              ], col_widths=[2.85, 1.05, 1.5, 1.25, 1.65, 1.85, 1.95], font_size=9.4, hi_rows=[2, 3])

    # ==================== SLIDE 10: CPU SUBSYSTEM ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "09 · CPU Subsystem Across 4 Agent Memory Systems", "External DB Systems Use <12% Host CPU vs. mem0-local Spikes All 12 Cores",
               "4 Hz psutil telemetry across all 4 Agent Memory Systems + 10-turn /proc/<pid>/{stat,status} user/sys & context-switch profile.",
               "results/colab/L4/{l1_*,lme_*,q14b_*}/hw.jsonl, hw_full_prof/hw_full_prof.json", 10)

    add_table(s, 0.6, 1.45, 12.1, 2.55,
              ["Agent Mem Run (100% = 1 core)", "Sys Total % (Max)", "llm_server % (Max)", "embed_srv %", "postgres %", "qdrant %", "proxy %", "harness % (Max)"],
              [
                  ["l1 · mem0-pg (100t)", "10.6% (46.7%)", "88.8% (258%)", "1.1%", "0.6%", "0.1%", "0.9%", "2.7% (555%)"],
                  ["lme · rag-pg (i366, 240t)", "7.9% (52.0%)", "62.7% (329%)", "1.3%", "0.1%", "0.1%", "0.3%", "0.5% (515%)"],
                  ["lme · mem0-pg (i366, 240t)", "12.1% (47.6%)", "102.0% (336%)", "2.8%", "3.0%", "0.1%", "1.2%", "3.7% (557%)"],
                  ["lme · mem0-qdrant (i366, 240t)", "11.9% (47.0%)", "103.0% (332%)", "2.8%", "0.0%", "1.0%", "1.2%", "3.0% (546%)"],
                  ["lme · mem0-local (i366, 240t)", "17.2% (100.0%)", "100.3% (333%)", "2.6%", "0.0%", "0.1%", "1.0%", "71.1% (1200%)"],
              ], col_widths=[2.75, 1.5, 1.6, 1.1, 1.05, 1.0, 1.0, 2.1], font_size=9.2, hi_rows=[4])

    add_table(s, 0.6, 4.25, 7.3, 2.55,
              ["10-Turn mem0-pg (/proc/pid)", "User (s)", "Sys (s)", "Vol CS", "Nonvol CS", "Threads"],
              [
                  ["llm_server", "19.43 s", "0.18 s", "1,073", "40", "29"],
                  ["harness (Python/spaCy)", "2.74 s", "0.15 s", "405", "29", "21"],
                  ["embed_server", "0.31 s", "0.03 s", "96", "0", "18"],
                  ["proxy (aiohttp)", "0.20 s", "0.03 s", "1,010", "0", "1"],
                  ["postgres", "0.05 s", "0.01 s", "511", "4", "10"],
              ], col_widths=[2.35, 1.05, 0.95, 1.0, 1.05, 0.9], font_size=9.5, hi_rows=[0, 1])

    add_card(s, 8.15, 4.25, 4.55, 2.55, "Agent Mem -> CPU Hardware Binding", [
        "• External DB architectures (rag-pg, mem0-pg, mem0-qdrant) leave 88–92% of the 12-core Xeon idle.",
        "• Embedded mem0-local shifts vector indexing into Python, saturating all 12 cores (1,200% peak).",
        "• >99% user-space (19.43 s usr / 0.18 s sys); perf PMU unavailable in Colab (IPC/LLC-miss need bare-metal).",
    ], accent=C_AMBER, title_size=11, body_size=9.4)

    # ==================== SLIDE 11: HOST MEMORY (DRAM) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "10 · Host Memory (DRAM) Across 4 Agent Memory Systems", "STREAM DRAM Ceiling (62.6 GB/s), Per-System RSS & 25× Page-Fault Gap",
               "Host DRAM bandwidth ruler (537 MB arrays > LLC) paired with per-process RSS & page faults across rag-pg, mem0-pg, and mem0-local.",
               "results/colab/L4/hw_full_prof/hw_full_prof.json, {l1_*,lme_*,q14b_*}/{hw.jsonl,spans.jsonl}", 11)

    add_table(s, 0.6, 1.48, 5.5, 1.95,
              ["Host DRAM STREAM (537 MB)", "Copy (GB/s)", "Triad (GB/s)"],
              [
                  ["1 thread (single core)", "12.59", "12.83"],
                  ["4 threads", "44.45", "48.36"],
                  ["12 threads (full VM)", "57.28", "62.59"],
              ], col_widths=[2.7, 1.4, 1.4], font_size=10, hi_rows=[2])

    add_card(s, 6.35, 1.48, 6.35, 1.95, "Agent Mem -> Host DRAM Binding", [
        "• Active RAM stays 14.0–17.3 GB / 53.0 GB (0 MB swap; 25–39 GB page cache); llm_server dominates RSS (9.1–11.1 GB).",
        "• Memory backend choice drives large DRAM behavioral divergence: postgres RSS jumps 3.4× in mem0-pg (785 vs 232 MB), and mem0-local triggers 486.8k minor page faults (25× rag-pg).",
    ], accent=C_TEAL, title_size=11.2, body_size=9.5)

    add_table(s, 0.6, 3.70, 12.1, 3.1,
              ["Agent Mem Run (hw.jsonl & spans.jsonl)", "Sys RAM Used", "Page Cache", "llm_srv RSS", "embed RSS", "postgres RSS", "qdrant RSS", "harness RSS", "Harness Min / Maj Flt"],
              [
                  ["l1 · mem0-local (100t)", "14.5 GB", "27.0 GB", "9,503 MB", "1,351 MB", "184 MB", "83 MB", "357 MB", "68k / 0"],
                  ["l1 · mem0-pg (100t)", "14.4 GB", "26.9 GB", "9,558 MB", "1,352 MB", "428 MB", "83 MB", "345 MB", "68,449 / 0"],
                  ["lme · rag-pg (i366)", "16.6 GB", "25.0 GB", "11,094 MB", "1,416 MB", "232 MB", "83 MB", "2,304 MB", "19,726 / 1"],
                  ["lme · mem0-pg (i366)", "16.7 GB", "25.4 GB", "10,033 MB", "1,417 MB", "785 MB", "84 MB", "2,322 MB", "120,522 / 0"],
                  ["lme · mem0-local (i366)", "17.3 GB", "25.1 GB", "10,492 MB", "1,417 MB", "183 MB", "83 MB", "2,252 MB", "486,806 / 0"],
                  ["q14b · mem0-pg (50t)", "14.3 GB", "38.7 GB", "9,167 MB", "1,349 MB", "410 MB", "83 MB", "343 MB", "69,790 / 74"],
              ], col_widths=[2.35, 1.1, 1.1, 1.15, 1.1, 1.15, 1.0, 1.25, 1.9], font_size=9.1, hi_rows=[3, 4])

    # ==================== SLIDE 12: COMMUNICATION (PCIE + LOOPBACK TCP) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "11 · Communication — PCIe KV Transfer & Agent Mem Loopback IPC", "PCIe DMA (9–11 GB/s) vs. cudaHostRegister Stall + rag-pg vs. mem0-pg IPC",
               "Left: GPU<->DRAM PCIe trace for Agent KV state offload/restore. Right: live loopback IPC traffic comparing rag-pg vs. mem0-pg.",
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
        "• Even so, against a 6.01 GB/s (22 µs RTT) loopback ceiling, single-node IPC bandwidth is NOT saturated.",
    ], accent=C_BLUE, title_size=11.2, body_size=9.6)

    # ==================== SLIDE 13: STORAGE SUBSYSTEM ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "12 · Storage Subsystem Across 4 Agent Memory Systems (1k–100k)", "Disk Writes (LME) & 100k Cold-Read Footprint: rag-pg vs. mem0 Backends",
               "Direct storage comparison of all 4 Agent Memory Systems from 1k to 100k entries + live LME process writes + fio ceiling.",
               "results/colab/L4/preflight/fio_*.json, lme_*/hw.jsonl, l5_scale_*/scale.json", 13)

    add_table(s, 0.6, 1.45, 12.1, 3.1,
              ["Agent Mem System · Scale", "Populate", "Hot p50 / p95 (ms)", "DB Driver p50", "Cold First / p50 (ms)", "Cold Read (MB)", "Reopen", "Table / Store Size"],
              [
                  ["rag-pg · 100,000", "617.7 s", "10.4 / 11.6", "1.7 ms", "27.0 / 14.0", "58.5 MB", "0.04 s", "1,396.6 MB"],
                  ["mem0-pg · 1,000", "26.3 s", "64.6 / 89.8", "18.2 ms", "122.7 / 64.5", "16.4 MB", "0.06 s", "14.9 MB"],
                  ["mem0-pg · 50,000", "1,060.7 s", "63.8 / 242.2", "17.2 ms", "751.4 / 237.2", "263.8 MB", "0.06 s", "717.2 MB"],
                  ["mem0-pg · 100,000", "1,315.4 s", "80.6 / 451.3", "30.5 ms", "1,374.2 / 428.8", "507.9 MB", "0.06 s", "1,434.4 MB"],
                  ["mem0-qdrant · 100,000", "636.0 s", "128.1 / 161.6", "74.2 ms", "432.3 / 130.6", "22.4 MB", "0.18 s", "100,080 pts"],
                  ["mem0-local · 50,000", "600.9 s", "2,478.6 / 3,360.9", "2,427.2 ms", "3,530.8 / 2,509.7", "—", "7.61 s (25k)", "in-proc RAM"],
              ], col_widths=[2.1, 1.1, 1.6, 1.2, 1.75, 1.25, 1.25, 1.85], font_size=9.2, hi_rows=[0, 3, 5])

    add_card(s, 0.6, 4.80, 5.9, 2.05, "Per-System Disk Writes (LME i366, 240 turns, hw.jsonl)", [
        "• mem0-pg: postgres writes 229.3 MB (WAL + heap); harness 31.7 MB.",
        "• mem0-local: harness writes 197.0 MB (embedded Qdrant + SQLite).",
        "• mem0-qdrant: qdrant writes 118.8 MB (2× less than Postgres WAL).",
        "• fio disk baseline: seq read 4.8 GB/s; 4k rand read 59k IOPS; 4k write+fsync 412 IOPS (2.4 ms).",
    ], accent=C_BLUE, title_size=11, body_size=9.5)

    add_card(s, 6.8, 4.80, 5.9, 2.05, "100k Cold Read & OverlayFS Measurement Caveat", [
        "• At 100k (~1.4 GB PG table), mem0-pg cold restart reads 507.9 MB (8.7× rag-pg's 58.5 MB, 22.7× mem0-qdrant's 22.4 MB), pushing first cold query to 1,374 ms.",
        "• Colab runs on overlayfs where /proc/sys/vm/drop_caches is read-only (preflight/cache_check.json reports 0 MB block-dev cold reads). Bare-metal NVMe cold-cache I/O remains a lab-machine test.",
    ], accent=C_AMBER, title_size=11, body_size=9.4)

    # ==================== SLIDE 14: 5-SUBSYSTEM SUMMARY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "13 · Full-Machine Summary", "Empirical Hardware Observations Bound to Agent Memory Systems",
               "Strictly observed hardware measurements on NVIDIA L4 VM across all 4 Agent Memory Systems, with explicit Colab container boundaries.",
               "Consolidated from Slides 2–13 (results/colab/L4/)", 14)

    add_table(s, 0.6, 1.48, 12.1, 5.25,
              ["Subsystem", "Measured Agent Mem -> Hardware Phenomenon", "Verified Numbers", "Platform / Measurement Boundary"],
              [
                  ["1. GPU", "rag-pg uses 24% GPU (45 W); mem0-* saturates GDDR6 BW (85%, Tensor 0%), hits 72 W TDP (-33% SM clock), and caps prefill occ at 16.7% (240 regs + 49 KB SMEM).", "rag 24% vs mem0 85.6%; 69 W / 1,455 MHz; 16.6% occ; Graph OFF +4.5%", "ncu ran on llama-bench (tg@8k & pp@1k)"],
                  ["2. CPU", "External DB systems (rag-pg, mem0-pg, mem0-qdrant) use <12% of 12-core Xeon; embedded mem0-local spikes harness to 1,200% (all 12 cores). >99% user-space.", "rag 7.9% / pg 12.1% vs local 71% (12c peak); 19.4s usr / 0.18s sys", "perf PMU unavailable in Colab (no IPC / LLC miss)"],
                  ["3. Host DRAM", "62.6 GB/s 12t (12.8 GB/s 1t); 0 MB swap; mem0-pg inflates PG RSS 3.4× (785 MB); mem0-local generates 487k minor page faults (25× rag-pg).", "12.8–62.6 GB/s; 14–17 GB RAM; PG 785 MB; local 487k minflt", "Single-socket VM; no NUMA/CXL topology"],
                  ["4. Communication", "mem0-pg sends 13.2× more loopback IPC than rag-pg (still light vs 6.01 GB/s). For KV tiering, PCIe DMA is 9–11 GB/s, but cudaHostRegister (339 ms) + 16 KB chunks cut E2E to 1.58 GB/s.", "DMA 9.0–10.9 vs E2E 1.58 GB/s; lo 0.46 vs 0.035 MB/turn", "Single-node loopback only (no RDMA/NIC)"],
                  ["5. Storage", "At 100k, mem0-pg cold restart reads 508 MB (1,374 ms) vs rag-pg 58.5 MB (27 ms) vs qdrant 22.4 MB; LME PG writes 229 MB vs Qdrant 119 MB; mem0-local stalls at 50k (2.48 s).", "fio 4.8 GB/s / 412 fsync; 508 MB vs 58.5 MB; local@50k 2.48 s", "Colab overlayfs blocks drop_caches (needs real NVMe)"],
              ], col_widths=[1.45, 4.55, 3.15, 2.95], font_size=9.0, hi_rows=[0, 3], left_cols=[0, 1, 2, 3])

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
                  ["4-Sys GPU nsys (S5–S6)", "results/colab/L4/kprof_gptoss20b_{rag-pg,mem0-*}/kernel_profile.{md,json}", "kernel_total_s, n_kernels, top_kernels, memcpy"],
                  ["GPU Deep ncu (S7)", "results/colab/L4/kprof_ncu/{tg,pp}.csv & hw_full_prof/ncu_deep_{tg8k,pp}.csv", "DRAM/SM/Tensor%, L1/L2 hit%, regs, smem_b, occ%"],
                  ["mem0-pg Graph 2×2 (S8)", "results/colab/L4/ablate_stall_gptoss20b_mem0-pg_*/", "python3 analysis/ablation_report.py results/colab/L4"],
                  ["4-Sys Power/CPU/RAM (S5, S9–11)", "results/colab/L4/{l1_*,lme_*,q14b_*}/{hw.jsonl,spans.jsonl}", "gpu[0].*, sys.*, procs.*, io.procs.*, minflt/majflt"],
                  ["DRAM BW & IPC (S10–12)", "results/colab/L4/hw_full_prof/hw_full_prof.json", "dram_bw, loopback_net, perf_probe, live_cpu_comm"],
                  ["PCIe DMA Trace (S12)", "results/colab/L4/hw_full_prof/nsys_kv_stats.txt", "cudaHostRegister, cudaMemcpyAsync, H2D/D2H MB & ms"],
                  ["KV Transfer Bench (S12)", "results/colab/L4/kv_{q14b,gptoss20b}_ram{8192,0}/kv_tier.json", "rows[].median.{kv_bytes,ram_hit_ms,save_ms}"],
                  ["4-Sys 1k–100k Disk (S5, S13)", "results/colab/L4/l5_scale_{rag-pg,mem0-*}/scale.json", "python3 analysis/hierarchy_report.py results/colab/L4"],
              ], col_widths=[2.45, 4.95, 4.7], font_size=9.1, hi_rows=[2, 5, 6, 7], left_cols=[0, 1, 2])

    for p_out in out_paths:
        os.makedirs(os.path.dirname(os.path.abspath(p_out)), exist_ok=True)
        prs.save(p_out)
        print("Saved 15-Slide 4-System x 5-Subsystem Hardware PPTX ->", p_out)


if __name__ == "__main__":
    figs = build_hw_charts()
    build_deck(figs, [
        os.path.join(ROOT, "docs", "Agent_Mem_Sys_Hardware_Profiling.pptx"),
        "/home/antigravity/Agent_Mem_Sys_Hardware_Profiling.pptx",
    ])
