"""Generate full-machine 5-subsystem (CPU, GPU, Host Memory, Storage, Communication)
13-slide 16:9 PowerPoint (.pptx) deck + 300-DPI hardware charts from results/colab/L4/.

Strictly empirical hardware data & observations; every slide carries an explicit Data Source footer.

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
    ax.set_title("Measured 5-Subsystem Bandwidth Hierarchy on Colab NVIDIA L4 VM", fontsize=10, fontweight="bold")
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
    ax1.set_title("Prefill Throughput vs. KV Depth (llama-bench)", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("KV Depth (k tokens)", fontsize=8.5, fontweight="bold"); ax1.set_ylabel("tok/s", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x_k); ax1.set_xticklabels([f"{int(v)}k" for v in x_k], fontsize=8); ax1.legend(fontsize=8); ax1.grid(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ax2.plot(x_k, extract(r_gpt, False), marker="o", lw=2.2, color="#1D4ED8", label="gpt-oss-20b MXFP4 (tg64)")
    ax2.plot(x_k, extract(r_q14, False), marker="s", lw=2.2, color="#0D9488", label="Qwen3-14B Q4_K_M (tg64)")
    ax2.set_title("Decode Throughput vs. KV Depth (llama-bench)", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("KV Depth (k tokens)", fontsize=8.5, fontweight="bold"); ax2.set_ylabel("tok/s", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x_k); ax2.set_xticklabels([f"{int(v)}k" for v in x_k], fontsize=8); ax2.legend(fontsize=8); ax2.grid(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p1 = os.path.join(FIG_DIR, "hw_fig1_rates.png")
    fig.savefig(p1, dpi=300, facecolor="white"); plt.close(fig)
    paths["rates"] = p1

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
    ax1.set_title("NVML Power Draw vs. 72 W TDP Cap", fontsize=9.5, fontweight="bold")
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
    ax2.set_title("SM Frequency Throttling Under 72 W Power Limit", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=7.5, loc="lower right"); ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p3 = os.path.join(FIG_DIR, "hw_fig3_power_clock.png")
    fig.savefig(p3, dpi=300, facecolor="white"); plt.close(fig)
    paths["power"] = p3

    return paths


def set_bg(slide, color=C_BG):
    fill = slide.background.fill; fill.solid(); fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, subtitle: str, source: str, page_num: int, total_pages: int = 13):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_BLUE; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.18), Inches(11.5), Inches(0.26))
    p = tb.text_frame.paragraphs[0]; p.text = kicker.upper(); p.font.size = Pt(9.5); p.font.bold = True; p.font.color.rgb = C_BLUE

    tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.44), Inches(12.1), Inches(0.46))
    p2 = tb2.text_frame.paragraphs[0]; p2.text = title; p2.font.size = Pt(22.5); p2.font.bold = True; p2.font.color.rgb = C_NAVY

    if subtitle:
        tb3 = slide.shapes.add_textbox(Inches(0.6), Inches(0.92), Inches(12.1), Inches(0.34))
        tf = tb3.text_frame; tf.word_wrap = True
        p3 = tf.paragraphs[0]; p3.text = subtitle; p3.font.size = Pt(11.2); p3.font.color.rgb = C_MUTED

    fl = slide.shapes.add_textbox(Inches(0.6), Inches(7.10), Inches(11.2), Inches(0.28))
    pfl = fl.text_frame.paragraphs[0]; pfl.text = f"Data Source: {source}"; pfl.font.size = Pt(8.8); pfl.font.color.rgb = C_MUTED

    fr = slide.shapes.add_textbox(Inches(12.0), Inches(7.10), Inches(0.85), Inches(0.28))
    pfr = fr.text_frame.paragraphs[0]; pfr.text = f"{page_num} / {total_pages}"; pfr.alignment = PP_ALIGN.RIGHT
    pfr.font.size = Pt(9.5); pfr.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, title: str, lines: list[str], accent=C_BLUE, title_size=11.5, body_size=9.8):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid(); sh.fill.fore_color.rgb = C_WHITE; sh.line.color.rgb = C_BORDER; sh.line.width = Pt(1); sh.adjustments[0] = 0.04

    st_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.07), Inches(0.07), Inches(height - 0.14))
    st_bar.fill.solid(); st_bar.fill.fore_color.rgb = accent; st_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.17), Inches(top + 0.08), Inches(width - 0.26), Inches(height - 0.14))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(title_size); p.font.bold = True
    p.font.color.rgb = accent if accent in (C_RED, C_TEAL) else C_NAVY; p.space_after = Pt(3)
    for ln in lines:
        pl = tf.add_paragraph(); pl.text = ln; pl.font.size = Pt(body_size); pl.font.color.rgb = C_SLATE; pl.space_after = Pt(2.5)


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], col_widths=None, font_size=9.8, hi_rows=None):
    hi_rows = set(hi_rows or [])
    tbl = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)).table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j); cell.fill.solid(); cell.fill.fore_color.rgb = C_NAVY; cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.text = h; p.font.size = Pt(font_size); p.font.bold = True; p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
    for i, row in enumerate(rows):
        is_hi = i in hi_rows
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j); cell.fill.solid()
            cell.fill.fore_color.rgb = C_BLUE_LT if is_hi else (C_WHITE if i % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]; p.text = val; p.font.size = Pt(font_size)
            p.font.bold = is_hi or (j == 0); p.font.color.rgb = C_NAVY if (is_hi or j == 0) else C_SLATE
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT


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
    p = tb.text_frame.paragraphs[0]; p.text = "FULL-MACHINE HARDWARE PROFILING REPORT  ·  EMPIRICAL TELEMETRY ONLY"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(1.45), Inches(11.8), Inches(1.8))
    tf = tb2.text_frame; tf.word_wrap = True
    p2 = tf.paragraphs[0]; p2.text = "5-Subsystem Hardware Profiling of\nAgent Memory Workloads on NVIDIA L4"
    p2.font.size = Pt(36); p2.font.bold = True; p2.font.color.rgb = C_WHITE

    tb3 = s.shapes.add_textbox(Inches(0.8), Inches(3.45), Inches(11.4), Inches(0.9))
    tf3 = tb3.text_frame; tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "Measured Telemetry Across CPU, GPU, Host DRAM, Storage, and Communication (PCIe Gen3 x16 + Loopback TCP) — With Full Repository Data Provenance"
    p3.font.size = Pt(15); p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    cards = [
        ("GPU", "NVIDIA L4 (58 SM, 24 GB)\n300 GB/s · 72 W · nsys/ncu"),
        ("CPU", "12-core Xeon 2.2 GHz\nUser/Sys · Ctx Switch · RSS"),
        ("Host Memory", "53 GB DRAM · 62.6 GB/s\nRSS · Page Cache · Faults"),
        ("Storage & Comm", "PCIe Gen3 x16 (9–11 GB/s)\nLoopback 6 GB/s · fio 4.8 GB/s"),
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

    # ==================== SLIDE 2: PLATFORM & BANDWIDTH HIERARCHY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "01 · Hardware Platform & Bandwidth Hierarchy", "Measured 5-Subsystem Specifications & Sustained Bandwidths",
               "All hardware limits verified directly via preflight/inventory.json, STREAM, fio, nsys, ncu, and loopback TCP benchmarks.",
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
              ], col_widths=[1.45, 3.65, 3.9, 3.1], font_size=9.2, hi_rows=[0, 4])

    # ==================== SLIDE 3: GPU THROUGHPUT & VRAM ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "02 · GPU — Baseline & VRAM Allocation", "Measured GPU Throughput (llama-bench) & Exact CUDA0 Buffers",
               "Prefill/decode rates across KV depth 0–16k and per-buffer VRAM allocation from llm.load.json.",
               "results/colab/L4/rates_{gptoss20b,q14b}/llama_bench.json, */llm.load.json", 3)

    s.shapes.add_picture(figs["rates"], Inches(0.65), Inches(1.40), width=Inches(12.0))

    add_table(s, 0.6, 5.10, 12.1, 1.8,
              ["Model (-c 32768 -fa on)", "Offloaded", "Weights (CUDA0)", "KV (CUDA0)", "Compute (CUDA0)", "Peak NVML VRAM", "tg64 (0 → 16k)", "pp512 (0 → 16k)"],
              [
                  ["gpt-oss-20b MXFP4 (MoE, SWA half)", "25 / 25", "10,949 MiB", "786 MiB", "123 MiB", "16,548 MiB", "83.4 → 72.7 tok/s", "3,647 → 2,874 tok/s"],
                  ["Qwen3-14B Q4_K_M (Dense, f16 KV)", "41 / 41", "8,162 MiB", "5,120 MiB", "174 MiB", "18,150 MiB", "27.7 → 21.4 tok/s", "1,637 → 937 tok/s"],
              ], col_widths=[3.1, 1.1, 1.3, 1.25, 1.3, 1.45, 1.3, 1.3], font_size=9.5, hi_rows=[1])

    # ==================== SLIDE 4: GPU KERNELS (NSYS) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "03 · GPU — CUDA Kernel Breakdown (nsys)", "Kernel Time Distribution & Top Kernels (Turns 10–12)",
               "nsys CUDA trace (~14–20 s window); 98.5–99.9% of kernel time aligned to active calls.",
               "results/colab/L4/kprof_gptoss20b_*/kernel_profile.{json,md}", 4)

    add_table(s, 0.6, 1.45, 12.1, 2.0,
              ["nsys Run (Turns 10–12)", "Kernel Time / Window", "Launches", "MXFP4 MoE %", "Q8_0 Dense %", "FlashAttn %", "Other %"],
              [
                  ["kprof_gptoss20b_rag-pg", "3.0 s / 13.6 s", "120,559", "54.1%", "33.1%", "2.9%", "9.9%"],
                  ["kprof_gptoss20b_mem0-local", "13.9 s / 17.7 s", "640,505", "46.4%", "36.2%", "8.2%", "9.2%"],
                  ["kprof_gptoss20b_mem0-pg", "11.6 s / 16.3 s", "531,205", "46.5%", "36.5%", "7.8%", "9.2%"],
                  ["kprof_gptoss20b_mem0-qdrant", "16.3 s / 19.9 s", "770,625", "45.5%", "36.9%", "8.5%", "9.1%"],
              ], col_widths=[3.1, 1.8, 1.45, 1.45, 1.45, 1.35, 1.5], font_size=10, hi_rows=[1])

    add_table(s, 0.6, 3.72, 7.6, 3.15,
              ["Top CUDA Kernels (mem0-local)", "Function", "Total Time", "Launches", "Mean"],
              [
                  ["mul_mat_vec_q<MXFP4>", "MoE expert matvec (decode)", "4,305 ms", "38,706", "111 µs"],
                  ["mul_mat_vec_q<Q8_0> (fused)", "Attention proj (decode)", "2,368 ms", "77,376", "31 µs"],
                  ["mul_mat_vec_q<Q8_0> (non-fused)", "200k-vocab lm_head", "1,964 ms", "815", "2,410 µs"],
                  ["mul_mat_vec_q_moe<MXFP4>", "Batch-2 concurrent MoE", "961 ms", "4,504", "213 µs"],
                  ["flash_attn_ext_f16", "FlashAttn (8k ctx)", "858 ms", "21,456", "40 µs"],
                  ["mul_mat_q<MXFP4>", "MoE prefill GEMM", "533 ms", "414", "1,288 µs"],
              ], col_widths=[2.55, 2.05, 1.0, 0.95, 1.05], font_size=9.6, hi_rows=[2])

    add_card(s, 8.45, 3.72, 4.25, 3.15, "Measured nsys Observations", [
        "• Matvec kernels (MXFP4 + Q8_0) account for 82–87% of total GPU kernel time.",
        "• Non-fused Q8_0 output head (~200k vocab) takes 2.41 ms/launch (14.1% of all GPU kernel time).",
        "• FlashAttention is 8.2% at 8k context (2.9% at 1k).",
        "• D2H logits copy: ~0.6 MB/tok, 88 ms total over 17.7 s (0.6%).",
    ], accent=C_BLUE, title_size=11.5, body_size=9.8)

    # ==================== SLIDE 5: GPU MICROARCHITECTURE (DEEP NCU) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "04 · GPU — Deep Microarchitecture Counters (ncu)", "Cache Hit Rates & Register/SMEM Root Cause of 16.7% Prefill Cap",
               "Deep ncu (SpeedOfLight + Occupancy + MemoryWorkloadAnalysis) on decode@8k (tg8k) and prefill@1k (pp).",
               "results/colab/L4/kprof_ncu/{tg,pp}.csv, hw_full_prof/ncu_deep_{tg8k,pp}.csv", 5)

    s.shapes.add_picture(figs["ncu"], Inches(0.65), Inches(1.38), width=Inches(12.0))

    add_table(s, 0.6, 5.02, 12.1, 1.92,
              ["Phase · Kernel", "DRAM / SM / Tensor %", "L1 Hit %", "L2 Hit % (48 MB)", "Regs / Thr", "SMEM / Blk", "Achieved / Theo Occ %", "Hardware Limiter"],
              [
                  ["Dec@8k · mul_mat_vec_q<MXFP4>", "85.1 / 63.3 / 0%", "93.7%", "8.6%", "44", "1.8 KB", "72.4% / 83.3%", "GDDR6 BW (streaming weights)"],
                  ["Dec@8k · mul_mat_vec_q<Q8_0>", "67.6 / 28.9 / 0%", "87.1%", "9.8%", "56", "1.8 KB", "66.8% / 75.0%", "GDDR6 BW (streaming weights)"],
                  ["Dec@8k · flash_attn_ext_vec", "— / 20.5 / —", "10.9%", "86.7%", "122", "5.4 KB", "23.8% / 33.3%", "Registers (4 blk/SM); KV fits L2"],
                  ["Pref · mul_mat_q<MXFP4>", "25.5 / 55.5 / 28.3%", "69.5%", "80.7%", "240", "49.4 KB", "16.6% / 16.7%", "Regs (240) + SMEM (49 KB) = 1 blk/SM"],
                  ["Pref · flash_attn_ext_f16", "16.3 / 38.2 / 38.2%", "4.9%", "89.8%", "200", "18.6 KB", "16.1% / 16.7%", "Registers (200) -> 2 blk/SM cap"],
              ], col_widths=[2.45, 1.55, 0.85, 1.15, 0.9, 0.95, 1.45, 2.8], font_size=8.7, hi_rows=[0, 3])

    # ==================== SLIDE 6: GPU CUDA GRAPH 2x2 & CONCURRENCY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "05 · GPU — Launch Overhead (CUDA Graphs) & Multi-Slot Concurrency", "Measured CUDA Graph Overhead (+4.2–5.5%) & 2-Slot GPU Contention",
               "Top: 2×2 solo ablation isolating GGML_CUDA_DISABLE_GRAPHS=1. Bottom: -np 2 --kv-unified concurrent slot measurements.",
               "results/colab/L4/ablate_stall_*/, {l1_*,lme_*,q14b_*}/breakdown_multi.json", 6)

    add_table(s, 0.6, 1.45, 12.1, 2.15,
              ["2×2 Solo Ablation (gpt-oss-20b, 20t)", "CUDA Graph", "JSON Flag", "0.6k Ctx (ms/tok)", "8.5k Ctx (ms/tok)", "Server ms/tok", "llama CPU%", "NVML GPU%"],
              [
                  ["graph1_json1_t20 (default)", "ON", "ON", "11.96", "13.72", "13.92", "98.5%", "80.4%"],
                  ["graph1_json0_t20", "ON", "OFF", "11.94", "13.69", "13.95", "99.4%", "79.9%"],
                  ["graph0_json1_t20 (nsys setting)", "OFF", "ON", "12.61 (+5.5%)", "14.25 (+3.9%)", "14.53", "99.4%", "79.6%"],
                  ["graph0_json0_t20", "OFF", "OFF", "12.62 (+5.7%)", "14.32 (+4.6%)", "14.53", "99.3%", "80.6%"],
              ], col_widths=[3.2, 1.1, 1.0, 1.45, 1.45, 1.25, 1.3, 1.35], font_size=9.5, hi_rows=[0, 2])

    add_table(s, 0.6, 3.85, 12.1, 2.9,
              ["2-Slot Hardware Concurrency (-np 2)", "Model", "Solo (ms/tok)", "Co-Batched", "Delta", "Measured Hardware Effect"],
              [
                  ["2× Decode overlap (LoCoMo 0.6k+8.5k)", "gpt-oss-20b", "12.1–12.2", "14.2–14.7", "+17–20%", "Overlap kernel busy: 85–90%"],
                  ["2× Decode overlap (LME 1.1k+9.1k)", "gpt-oss-20b", "12.7–12.8", "18.2–19.0", "+42–50%", "NVML mem_bw_util 84.9% (100% peak)"],
                  ["2× Decode overlap (LoCoMo dense)", "Qwen3-14B", "36.8", "39.9", "+8.4%", "NVML mem_bw_util 80.0% (100% peak)"],
                  ["Decode + 8.7k Prefill overlap (dense)", "Qwen3-14B", "39.9", "98.8", "+148% (2.5×)", "Decode steps wait on batched prefill"],
                  ["Unified KV overflow (-c 9216 -np 2)", "Qwen3-14B", "—", "Truncated", "56–70% calls", "Streams abort mid-gen (finish: null)"],
              ], col_widths=[3.1, 1.2, 1.4, 1.4, 1.35, 3.65], font_size=9.5, hi_rows=[1, 3, 4])

    # ==================== SLIDE 7: GPU POWER & SM FREQUENCY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "06 · GPU — Power, Thermal/TDP Throttling & MemBW", "72 W Power-Cap Throttles SM Clock by 26–33% Under Sustained Load",
               "4 Hz NVML telemetry (hw.jsonl): sustained workloads hit 72 W TDP ceiling and saturate GDDR6 memory bandwidth.",
               "results/colab/L4/{l1_*, lme_*, q14b_*}/hw.jsonl", 7)

    s.shapes.add_picture(figs["power"], Inches(0.65), Inches(1.38), width=Inches(12.0))

    add_table(s, 0.6, 4.95, 12.1, 1.95,
              ["Run (hw.jsonl, 4 Hz NVML)", "GPU Util %", "MemBW % (Peak)", "VRAM Peak", "Power Mean / Max", "SM Clock Mean / Min", "PCIe TX / RX Peak"],
              [
                  ["l1_gptoss20b_rag-pg_async", "24.0%", "—", "16,548 MB", "45.0 / 77.0 W", "—", "—"],
                  ["l1_gptoss20b_mem0-local_async", "70.8%", "69.8% (99%)", "16,548 MB", "64.2 / 77.4 W", "1,513 / 945 MHz", "11.8 / 9.2 GB/s"],
                  ["lme_gptoss20b_mem0-pg_i366", "85.6%", "84.9% (100%)", "16,564 MB", "69.3 / 76.9 W", "1,455 / 900 MHz", "12.8 / 9.2 GB/s"],
                  ["q14b_mem0-pg_base_t50", "90.3%", "80.0% (100%)", "18,150 MB", "68.9 / 75.3 W", "1,376 / 1,140 MHz", "14.8 / 13.5 GB/s"],
              ], col_widths=[2.85, 1.05, 1.5, 1.25, 1.65, 1.85, 1.95], font_size=9.4, hi_rows=[2, 3])

    # ==================== SLIDE 8: CPU SUBSYSTEM ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "07 · CPU Subsystem — Cores, User/Sys Split & Context Switches", "12-Core Xeon Utilization, Thread Counts & Context-Switch Profile",
               "Combined 4 Hz psutil telemetry across full LME/LoCoMo runs + /proc/<pid>/{stat,status} 10-turn live profile.",
               "results/colab/L4/{l1_*,lme_*,q14b_*}/hw.jsonl, hw_full_prof/hw_full_prof.json", 8)

    add_table(s, 0.6, 1.45, 12.1, 2.55,
              ["Full-Run CPU% (hw.jsonl, 100% = 1 core)", "Sys Total % (Max)", "llm_server % (Max)", "embed_srv %", "postgres %", "qdrant %", "proxy %", "harness % (Max)"],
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

    add_card(s, 8.15, 4.25, 4.55, 2.55, "Measured CPU Observations & Boundary", [
        "• Overall 12-core CPU stays low (8–12% mean), except mem0-local LME where Python harness spikes to 1,200% (all 12 cores).",
        "• Execution is >99% user-space (llm_server: 19.43 s user vs. 0.18 s sys); low involuntary preemption (40 nonvol CS).",
        "• Container boundary: perf binary/PMU unavailable in Colab (perf_probe.available = false); IPC & LLC-miss require bare-metal Linux.",
    ], accent=C_AMBER, title_size=11, body_size=9.4)

    # ==================== SLIDE 9: HOST MEMORY (DRAM) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "08 · Host Memory (DRAM) — Bandwidth, RSS & Page Faults", "STREAM DRAM Ceiling (62.6 GB/s), Per-Process RSS & Page Faults",
               "Host 53 GB DRAM bandwidth (537 MB arrays > LLC) + per-process RSS & page-fault measurements across workloads.",
               "results/colab/L4/hw_full_prof/hw_full_prof.json, {l1_*,lme_*,q14b_*}/{hw.jsonl,spans.jsonl}", 9)

    add_table(s, 0.6, 1.48, 5.5, 1.95,
              ["Host DRAM STREAM (537 MB)", "Copy (GB/s)", "Triad (GB/s)"],
              [
                  ["1 thread (single core)", "12.59", "12.83"],
                  ["4 threads", "44.45", "48.36"],
                  ["12 threads (full VM)", "57.28", "62.59"],
              ], col_widths=[2.7, 1.4, 1.4], font_size=10, hi_rows=[2])

    add_card(s, 6.35, 1.48, 6.35, 1.95, "System RAM & Page-Cache Observations", [
        "• Total active RAM stays 14.0–17.3 GB out of 53.0 GB; OS page cache holds 25.0–39.1 GB; Swap = 0 MB across all runs.",
        "• Single-thread DRAM BW (12.8 GB/s) is ~4.9× lower than 12-thread aggregate (62.6 GB/s) — relevant for single-threaded host copies.",
    ], accent=C_TEAL, title_size=11.5, body_size=9.8)

    add_table(s, 0.6, 3.70, 12.1, 3.1,
              ["Run (hw.jsonl & spans.jsonl)", "Sys RAM Used", "Page Cache", "llm_srv RSS", "embed RSS", "postgres RSS", "qdrant RSS", "harness RSS", "Harness Min / Maj Flt"],
              [
                  ["l1 · mem0-local (100t)", "14.5 GB", "27.0 GB", "9,503 MB", "1,351 MB", "184 MB", "83 MB", "357 MB", "68k / 0"],
                  ["l1 · mem0-pg (100t)", "14.4 GB", "26.9 GB", "9,558 MB", "1,352 MB", "428 MB", "83 MB", "345 MB", "68,449 / 0"],
                  ["lme · rag-pg (i366)", "16.6 GB", "25.0 GB", "11,094 MB", "1,416 MB", "232 MB", "83 MB", "2,304 MB", "19,726 / 1"],
                  ["lme · mem0-pg (i366)", "16.7 GB", "25.4 GB", "10,033 MB", "1,417 MB", "785 MB", "84 MB", "2,322 MB", "120,522 / 0"],
                  ["lme · mem0-local (i366)", "17.3 GB", "25.1 GB", "10,492 MB", "1,417 MB", "183 MB", "83 MB", "2,252 MB", "486,806 / 0"],
                  ["q14b · mem0-pg (50t)", "14.3 GB", "38.7 GB", "9,167 MB", "1,349 MB", "410 MB", "83 MB", "343 MB", "69,790 / 74"],
              ], col_widths=[2.25, 1.1, 1.1, 1.2, 1.1, 1.15, 1.05, 1.25, 1.9], font_size=9.1, hi_rows=[4, 5])

    # ==================== SLIDE 10: COMMUNICATION (PCIE + LOOPBACK TCP) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "09 · Communication — PCIe Gen3 x16 & Loopback TCP/IPC", "Root Cause of 1.58 GB/s KV H2D Transfer + Loopback Socket Profile",
               "nsys CUDA API & MemOps trace on kv_tier_bench + loopback TCP RTT/bulk + live /proc/net/dev deltas.",
               "results/colab/L4/hw_full_prof/{nsys_kv_stats.txt,hw_full_prof.json}, kv_q14b_ram8192/kv_tier.json", 10)

    add_table(s, 0.6, 1.45, 6.2, 2.75,
              ["nsys PCIe Trace (kv_tier_bench)", "Calls", "Total Time", "Total Size / Avg", "Eff. Rate"],
              [
                  ["[CUDA memcpy H2D]", "1,323", "220.6 ms", "1,990 MB (med 16 KB)", "9.02 GB/s"],
                  ["[CUDA memcpy D2H]", "1,051", "122.2 ms", "1,336 MB (med 131 KB)", "10.93 GB/s"],
                  ["cudaHostRegister", "11", "339.1 ms", "avg 30.8 ms / call", "pinning stall"],
                  ["cudaHostUnregister", "11", "23.2 ms", "avg 2.1 ms / call", "unpin stall"],
                  ["E2E KV RAM Restore (14B)", "—", "1,272 ms", "2,013 MB (12k tok)", "1.58 GB/s"],
              ], col_widths=[2.1, 0.75, 1.0, 1.45, 0.9], font_size=9.1, hi_rows=[0, 2, 4])

    add_table(s, 7.05, 1.45, 5.65, 2.75,
              ["Loopback TCP / Live IPC", "p50 / p95 RTT", "Throughput / Volume"],
              [
                  ["TCP Ping-Pong (1 KB)", "22.1 / 29.6 µs", "0.05 GB/s"],
                  ["TCP Ping-Pong (64 KB)", "37.2 / 49.1 µs", "1.76 GB/s"],
                  ["TCP Ping-Pong (1 MB)", "217.7 / 561.6 µs", "4.82 GB/s"],
                  ["TCP Bulk Stream (256 MB)", "—", "6.01 GB/s"],
                  ["Live rag-pg (lo / turn)", "17.7 pkts/turn", "0.035 MB/turn"],
                  ["Live mem0-pg (lo / turn)", "310.3 pkts/turn", "0.463 MB/turn (13.2×)"],
              ], col_widths=[2.2, 1.55, 1.9], font_size=9.1, hi_rows=[3, 5])

    add_card(s, 0.6, 4.45, 6.2, 2.4, "PCIe Smoking Gun: Hardware DMA Is 9–11 GB/s, Not 1.58 GB/s", [
        "• On PCIe Gen3 x16 (15.75 GB/s peak), actual GPU DMA moves H2D at 9.02 GB/s and D2H at 10.93 GB/s.",
        "• End-to-end KV restore drops to 1.58 GB/s because cudaHostRegister alone burns 339.1 ms (30.8 ms/call) + 1,323 fragmented small transfers (median 16 KB) + CPU copy/serialization.",
    ], accent=C_RED, title_size=11.2, body_size=9.7)

    add_card(s, 7.05, 4.45, 5.65, 2.4, "Inter-Process Communication (Loopback) Observations", [
        "• Localhost TCP bulk reaches 6.01 GB/s with 22 µs 1 KB RTT.",
        "• Live traffic is light in volume (0.46 MB/turn, 310 pkts/turn on mem0-pg across harness ↔ proxy ↔ llm/embed ↔ Postgres), confirming socket bandwidth is NOT saturated on single-node.",
    ], accent=C_BLUE, title_size=11.2, body_size=9.7)

    # ==================== SLIDE 11: STORAGE SUBSYSTEM ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "10 · Storage Subsystem — Disk I/O, Process Writes & 1k–100k Scaling", "fio Baseline, Per-Process Disk Writes & 100k Cold-Read Footprint",
               "Cloud disk fio baseline + per-process /proc/<pid>/io writes on LME + 1k→100k scaling (bench/scale_disk.py).",
               "results/colab/L4/preflight/fio_*.json, lme_*/hw.jsonl, l5_scale_*/scale.json", 11)

    add_table(s, 0.6, 1.45, 12.1, 3.1,
              ["Storage Scale (1k → 100k)", "Populate", "Hot p50 / p95 (ms)", "DB Driver p50", "Cold First / p50 (ms)", "Cold Read (MB)", "Reopen", "Table / Store Size"],
              [
                  ["rag-pg · 100,000", "617.7 s", "10.4 / 11.6", "1.7 ms", "27.0 / 14.0", "58.5 MB", "0.04 s", "1,396.6 MB"],
                  ["mem0-pg · 1,000", "26.3 s", "64.6 / 89.8", "18.2 ms", "122.7 / 64.5", "16.4 MB", "0.06 s", "14.9 MB"],
                  ["mem0-pg · 50,000", "1,060.7 s", "63.8 / 242.2", "17.2 ms", "751.4 / 237.2", "263.8 MB", "0.06 s", "717.2 MB"],
                  ["mem0-pg · 100,000", "1,315.4 s", "80.6 / 451.3", "30.5 ms", "1,374.2 / 428.8", "507.9 MB", "0.06 s", "1,434.4 MB"],
                  ["mem0-qdrant · 100,000", "636.0 s", "128.1 / 161.6", "74.2 ms", "432.3 / 130.6", "22.4 MB", "0.18 s", "100,080 pts"],
                  ["mem0-local · 50,000", "600.9 s", "2,478.6 / 3,360.9", "2,427.2 ms", "3,530.8 / 2,509.7", "—", "7.61 s (25k)", "in-proc RAM"],
              ], col_widths=[2.1, 1.1, 1.6, 1.2, 1.75, 1.25, 1.25, 1.85], font_size=9.2, hi_rows=[0, 3, 5])

    add_card(s, 0.6, 4.80, 5.9, 2.05, "Per-Process Disk Writes (LME i366, 240 turns, hw.jsonl)", [
        "• mem0-pg: postgres writes 229.3 MB (WAL + heap); harness 31.7 MB.",
        "• mem0-local: harness writes 197.0 MB (embedded Qdrant + SQLite).",
        "• mem0-qdrant: qdrant writes 118.8 MB (2× less than Postgres WAL).",
        "• fio disk baseline: seq read 4.8 GB/s; 4k rand read 59k IOPS; 4k write+fsync 412 IOPS (2.4 ms).",
    ], accent=C_BLUE, title_size=11, body_size=9.5)

    add_card(s, 6.8, 4.80, 5.9, 2.05, "100k Cold Read & OverlayFS Measurement Caveat", [
        "• At 100k (~1.4 GB PG table), mem0-pg cold restart reads 507.9 MB (8.7× rag-pg's 58.5 MB), pushing first cold query to 1,374 ms.",
        "• Colab runs on overlayfs where /proc/sys/vm/drop_caches is read-only (preflight/cache_check.json reports 0 MB block-dev cold reads). True bare-metal NVMe cold-cache I/O remains a lab-machine test.",
    ], accent=C_AMBER, title_size=11, body_size=9.5)

    # ==================== SLIDE 12: 5-SUBSYSTEM SUMMARY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "11 · Full-Machine Summary", "Empirical Observations Across All 5 Hardware Subsystems",
               "Strictly observed hardware measurements on NVIDIA L4 VM, with explicit Colab container boundaries.",
               "Consolidated from Slides 2–11 (results/colab/L4/)", 12)

    add_table(s, 0.6, 1.48, 12.1, 5.25,
              ["Subsystem", "Measured Saturation / Key Hardware Phenomenon", "Verified Numbers", "Platform / Measurement Boundary"],
              [
                  ["1. GPU", "Decode saturates GDDR6 BW (Tensor 0%); 200k lm_head = 14.1% time; Prefill capped at 16.7% warp occ by 240 regs + 49 KB SMEM; 72 W TDP throttles SM 26–33%.", "85.1% DRAM; 16.6% occ; 69 W / 1,455 MHz; Graph OFF +4.5%", "ncu ran on llama-bench (tg@8k & pp@1k)"],
                  ["2. CPU", "12-core host lightly loaded (8–12%) except embedded Python Qdrant (1,200% peak); >99% user-space; low involuntary CS.", "llm 100% (1 core); mem0-local 71% (12c peak); 19.4s usr / 0.18s sys", "perf PMU unavailable in Colab (no IPC / LLC miss)"],
                  ["3. Host DRAM", "62.6 GB/s 12t (12.8 GB/s 1t); 0 MB swap; 9–11 GB llm RSS; mem0-local LME generates 487k minor page faults (25× rag-pg).", "12.8–62.6 GB/s; 14–17 GB RAM; 25–39 GB cache; 487k minflt", "Single-socket VM; no NUMA/CXL topology"],
                  ["4. Communication", "PCIe Gen3 x16 hardware DMA runs 9.0–10.9 GB/s, but KV restore is 1.58 GB/s due to cudaHostRegister (339 ms) + 16 KB fragmentation; loopback TCP 6.01 GB/s.", "DMA 9.0–10.9 vs E2E 1.58 GB/s; TCP 22 µs / 0.46 MB/turn", "Single-node loopback only (no RDMA/NIC)"],
                  ["5. Storage", "At 100k (~1.4 GB PG), mem0-pg cold restart reads 508 MB (1,374 ms first query) vs rag-pg 58.5 MB (27 ms); LME PG writes 229 MB vs Qdrant 119 MB.", "fio 4.8 GB/s / 412 fsync IOPS; 508 MB cold rd; 2.48 s local@50k", "Colab overlayfs blocks drop_caches (needs real NVMe)"],
              ], col_widths=[1.45, 4.45, 3.2, 3.0], font_size=9.2, hi_rows=[0, 3])

    # ==================== SLIDE 13: REPO DATA PROVENANCE ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "12 · Repository Data Provenance (Advisor Q&A Lookup)", "Where Every Hardware Number Lives in envymoon/Agent_Mem_Sys",
               "Branch: claude/gifted-maxwell-td8cnz. Copy-paste commands in docs/DATA_INDEX_FOR_QA.md.",
               "docs/DATA_INDEX_FOR_QA.md", 13)

    add_table(s, 0.6, 1.45, 12.1, 5.4,
              ["Slide / Subsystem", "Exact Repository File Path", "Key Fields / Verification Command"],
              [
                  ["Platform & Disk (S2, S11)", "results/colab/L4/preflight/{inventory,fio_*,cache_check}.json", "gpu, pcie_gen, power_limit_w, IOPS, data_fs"],
                  ["GPU Rates & VRAM (S3)", "results/colab/L4/rates_{gptoss20b,q14b}/llama_bench.json, */llm.load.json", "n_depth, avg_ts, buffers_mib (CUDA0)"],
                  ["GPU Kernels nsys (S4)", "results/colab/L4/kprof_gptoss20b_*/kernel_profile.{md,json}", "kernel_total_s, n_kernels, top_kernels, memcpy"],
                  ["GPU Deep ncu (S5)", "results/colab/L4/kprof_ncu/{tg,pp}.csv & hw_full_prof/ncu_deep_{tg8k,pp}.csv", "DRAM/SM/Tensor%, L1/L2 hit%, regs, smem_b, occ%"],
                  ["CUDA Graph 2×2 (S6)", "results/colab/L4/ablate_stall_gptoss20b_mem0-pg_*/", "python3 analysis/ablation_report.py results/colab/L4"],
                  ["Power/Clock/CPU/RAM (S7–9)", "results/colab/L4/{l1_*,lme_*,q14b_*}/{hw.jsonl,spans.jsonl}", "gpu[0].*, sys.*, procs.*, io.procs.*, minflt/majflt"],
                  ["DRAM BW & Loopback (S8–10)", "results/colab/L4/hw_full_prof/hw_full_prof.json", "dram_bw, loopback_net, perf_probe, live_cpu_comm"],
                  ["PCIe DMA Trace (S10)", "results/colab/L4/hw_full_prof/nsys_kv_stats.txt", "cudaHostRegister, cudaMemcpyAsync, H2D/D2H MB & ms"],
                  ["KV Transfer Bench (S10)", "results/colab/L4/kv_{q14b,gptoss20b}_ram{8192,0}/kv_tier.json", "rows[].median.{kv_bytes,ram_hit_ms,save_ms}"],
                  ["1k–100k Storage (S11)", "results/colab/L4/l5_scale_*/scale.json", "python3 analysis/hierarchy_report.py results/colab/L4"],
              ], col_widths=[2.35, 4.95, 4.8], font_size=9.2, hi_rows=[3, 6, 7])

    for p_out in out_paths:
        os.makedirs(os.path.dirname(os.path.abspath(p_out)), exist_ok=True)
        prs.save(p_out)
        print("Saved 5-Subsystem Hardware PPTX ->", p_out)


if __name__ == "__main__":
    figs = build_hw_charts()
    build_deck(figs, [
        os.path.join(ROOT, "docs", "Agent_Mem_Sys_Hardware_Profiling.pptx"),
        "/home/antigravity/Agent_Mem_Sys_Hardware_Profiling.pptx",
    ])
