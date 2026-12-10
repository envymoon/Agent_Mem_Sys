"""Generate hardware-only, strictly empirical 11-slide 16:9 PowerPoint (.pptx) deck
+ 300-DPI hardware charts from verified raw files in results/colab/L4/.

Every slide includes an explicit Data Source footer pointing to the exact repository file(s).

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

    # --- FIG 1: llama-bench Throughput vs KV Depth (gpt-oss-20b & Qwen3-14B) ---
    r_gpt = json.load(open(os.path.join(ROOT, "results/colab/L4/rates_gptoss20b/llama_bench.json")))
    r_q14 = json.load(open(os.path.join(ROOT, "results/colab/L4/rates_q14b/llama_bench.json")))
    depths = [0, 2048, 4096, 8192, 12288, 16384]
    def extract(rows, is_pp):
        m = {r["n_depth"]: r["avg_ts"] for r in rows if (r["n_prompt"] > 0) == is_pp}
        return [m[d] for d in depths]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.6), dpi=300)
    x_k = [d / 1024 for d in depths]
    ax1.plot(x_k, extract(r_gpt, True), marker="o", lw=2.2, color="#1D4ED8", label="gpt-oss-20b MXFP4 (pp512)")
    ax1.plot(x_k, extract(r_q14, True), marker="s", lw=2.2, color="#0D9488", label="Qwen3-14B Q4_K_M (pp512)")
    ax1.set_title("Prefill Throughput vs. KV Depth (llama-bench)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("KV Cache Depth (k tokens)", fontsize=8.5, fontweight="bold")
    ax1.set_ylabel("Throughput (tok/s)", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x_k); ax1.set_xticklabels([f"{int(v)}k" for v in x_k], fontsize=8)
    ax1.legend(fontsize=8, loc="upper right"); ax1.grid(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ax2.plot(x_k, extract(r_gpt, False), marker="o", lw=2.2, color="#1D4ED8", label="gpt-oss-20b MXFP4 (tg64)")
    ax2.plot(x_k, extract(r_q14, False), marker="s", lw=2.2, color="#0D9488", label="Qwen3-14B Q4_K_M (tg64)")
    ax2.set_title("Decode Throughput vs. KV Depth (llama-bench)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("KV Cache Depth (k tokens)", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Throughput (tok/s)", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x_k); ax2.set_xticklabels([f"{int(v)}k" for v in x_k], fontsize=8)
    ax2.legend(fontsize=8, loc="center right"); ax2.grid(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p1 = os.path.join(FIG_DIR, "hw_fig1_rates.png")
    fig.savefig(p1, dpi=300, facecolor="white"); plt.close(fig)
    paths["rates"] = p1

    # --- FIG 2: ncu SpeedOfLight Hardware Counters (% of L4 Peak) ---
    fig, ax = plt.subplots(figsize=(10.8, 3.6), dpi=300)
    kernels = [
        "Decode\nMXFP4 MoE", "Decode\nQ8_0 Dense", "Decode\nquantize_q8_1",
        "Prefill\nMXFP4 MoE", "Prefill\nQ8_0 Dense", "Prefill\nflash_attn_f16"
    ]
    dram = [85.1, 67.6, 1.7, 25.5, 17.0, 16.3]
    sm = [63.9, 28.8, 1.6, 55.3, 46.5, 38.2]
    tensor = [0.0, 0.0, 0.0, 28.3, 32.0, 38.2]
    warp = [83.0, 75.0, 100.0, 16.7, 16.7, 16.7]
    x = np.arange(len(kernels))
    w = 0.2
    ax.bar(x - 1.5 * w, dram, w, label="DRAM BW %", color="#DC2626")
    ax.bar(x - 0.5 * w, sm, w, label="SM Compute %", color="#1D4ED8")
    ax.bar(x + 0.5 * w, tensor, w, label="Tensor Core %", color="#0D9488")
    ax.bar(x + 1.5 * w, warp, w, label="Max Active Warp %", color="#94A3B8")
    ax.axvline(2.5, color="#334155", linestyle=":", linewidth=1.2)
    ax.set_xticks(x); ax.set_xticklabels(kernels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("% of NVIDIA L4 Hardware Peak", fontsize=9, fontweight="bold")
    ax.set_title("Nsight Compute (ncu) SpeedOfLight Counters: Decode vs. Prefill Kernels on L4", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.2, ncol=4, loc="upper center")
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p2 = os.path.join(FIG_DIR, "hw_fig2_ncu_sol.png")
    fig.savefig(p2, dpi=300, facecolor="white"); plt.close(fig)
    paths["ncu"] = p2

    # --- FIG 3: PCIe Gen3 x16 Effective Transfer Bandwidth (kv_tier.json) ---
    kv14 = json.load(open(os.path.join(ROOT, "results/colab/L4/kv_q14b_ram8192/kv_tier.json")))
    mb = [r["median"]["kv_bytes"] / 1e6 for r in kv14["rows"]]
    ram_gbps = [(r["median"]["kv_bytes"] / 1e9) / (r["median"]["ram_hit_ms"] / 1e3) for r in kv14["rows"]]
    ssd_w_gbps = [(r["median"]["kv_bytes"] / 1e9) / (r["median"]["ssd_warm_ms"] / 1e3) for r in kv14["rows"]]
    save_gbps = [(r["median"]["kv_bytes"] / 1e9) / (r["median"]["save_ms"] / 1e3) for r in kv14["rows"]]
    lens_lbl = [f"{r['L']//1024}k\n({int(round(r['median']['kv_bytes']/1e6))}MB)" for r in kv14["rows"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.6), dpi=300)
    x = np.arange(len(mb))
    w = 0.26
    ax1.bar(x - w, ram_gbps, w, label="Host RAM -> GPU (ram_hit)", color="#1D4ED8")
    ax1.bar(x, ssd_w_gbps, w, label="File -> GPU (ssd_warm)", color="#0D9488")
    ax1.bar(x + w, save_gbps, w, label="GPU -> File (slot save)", color="#D97706")
    ax1.axhline(15.75, color="#DC2626", linestyle="--", lw=1.2, label="PCIe Gen3 x16 Peak (~15.75 GB/s)")
    ax1.axhline(13.5, color="#7C3AED", linestyle=":", lw=1.2, label="NVML Observed Peak RX (13.5 GB/s)")
    ax1.set_xticks(x); ax1.set_xticklabels(lens_lbl, fontsize=7.8)
    ax1.set_ylim(0, 17.5)
    ax1.set_ylabel("Effective Throughput (GB/s)", fontsize=8.5, fontweight="bold")
    ax1.set_title("Measured KV H2D / D2Disk Transfer Rate (Qwen3-14B)", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=7.0, loc="center right")
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Right: Latency linear scaling vs MB transferred
    ram_ms = [r["median"]["ram_hit_ms"] for r in kv14["rows"]]
    ssd_c_ms = [r["median"]["ssd_cold_ms"] for r in kv14["rows"]]
    save_ms = [r["median"]["save_ms"] for r in kv14["rows"]]
    ax2.plot(mb, ram_ms, marker="o", lw=2.1, color="#1D4ED8", label="Host RAM -> GPU (ms)")
    ax2.plot(mb, ssd_c_ms, marker="s", lw=2.1, color="#0D9488", label="File Restore cold* (ms)")
    ax2.plot(mb, save_ms, marker="^", lw=2.1, color="#D97706", label="GPU -> File Save (ms)")
    ax2.set_xlabel("Transferred KV Buffer Size (MB)", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Wall Time (ms)", fontsize=8.5, fontweight="bold")
    ax2.set_title("Transfer Latency vs. Buffer Size (168 MB -> 2,013 MB)", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left"); ax2.grid(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p3 = os.path.join(FIG_DIR, "hw_fig3_pcie_transfer.png")
    fig.savefig(p3, dpi=300, facecolor="white"); plt.close(fig)
    paths["pcie"] = p3

    # --- FIG 4: NVML GPU Telemetry (Power / SM Clock / Mem BW Util) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.5), dpi=300)
    runs = ["rag-pg\n(LoCoMo)", "mem0-local\n(LoCoMo)", "mem0-pg\n(LME i366)", "q14b\nmem0-pg"]
    pwr_mean = [45.0, 64.2, 69.3, 68.9]
    pwr_max = [77.0, 77.4, 76.9, 75.3]
    x = np.arange(len(runs))
    ax1.bar(x - 0.18, pwr_mean, 0.34, label="Mean Power (W)", color="#1D4ED8")
    ax1.bar(x + 0.18, pwr_max, 0.34, label="Peak Power (W)", color="#DC2626")
    ax1.axhline(72.0, color="#0F172A", linestyle="--", lw=1.3, label="L4 TDP Limit (72 W)")
    ax1.set_xticks(x); ax1.set_xticklabels(runs, fontsize=8)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("GPU Board Power (W)", fontsize=8.5, fontweight="bold")
    ax1.set_title("NVML Power Draw vs. 72 W TDP Cap", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=7.5, loc="lower right"); ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    sm_runs = ["mem0-local\n(LoCoMo)", "mem0-pg\n(LME i366)", "q14b\nmem0-pg"]
    sm_mean = [1513, 1455, 1376]
    sm_min = [945, 900, 1140]
    x2 = np.arange(len(sm_runs))
    ax2.bar(x2 - 0.18, sm_mean, 0.34, label="Mean SM Clock (MHz)", color="#0D9488")
    ax2.bar(x2 + 0.18, sm_min, 0.34, label="Min SM Clock (MHz)", color="#D97706")
    ax2.axhline(2040, color="#DC2626", linestyle="--", lw=1.3, label="Peak Boost (2,040 MHz)")
    ax2.set_xticks(x2); ax2.set_xticklabels(sm_runs, fontsize=8.2)
    ax2.set_ylim(0, 2300)
    ax2.set_ylabel("SM Frequency (MHz)", fontsize=8.5, fontweight="bold")
    ax2.set_title("SM Frequency Throttling Under 72 W Power Limit", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=7.5, loc="lower right"); ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p4 = os.path.join(FIG_DIR, "hw_fig4_power_clock.png")
    fig.savefig(p4, dpi=300, facecolor="white"); plt.close(fig)
    paths["power"] = p4

    return paths


def set_bg(slide, color=C_BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, subtitle: str, source: str, page_num: int, total_pages: int = 11):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_BLUE; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.20), Inches(11.5), Inches(0.28))
    p = tb.text_frame.paragraphs[0]
    p.text = kicker.upper(); p.font.size = Pt(9.8); p.font.bold = True; p.font.color.rgb = C_BLUE

    tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.46), Inches(12.1), Inches(0.48))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = title; p2.font.size = Pt(23); p2.font.bold = True; p2.font.color.rgb = C_NAVY

    if subtitle:
        tb3 = slide.shapes.add_textbox(Inches(0.6), Inches(0.95), Inches(12.1), Inches(0.35))
        tf = tb3.text_frame; tf.word_wrap = True
        p3 = tf.paragraphs[0]; p3.text = subtitle; p3.font.size = Pt(11.5); p3.font.color.rgb = C_MUTED

    # Explicit Data Source Footer
    fl = slide.shapes.add_textbox(Inches(0.6), Inches(7.10), Inches(11.2), Inches(0.28))
    pfl = fl.text_frame.paragraphs[0]
    pfl.text = f"Data Source: {source}"
    pfl.font.size = Pt(9.0); pfl.font.color.rgb = C_MUTED

    fr = slide.shapes.add_textbox(Inches(12.0), Inches(7.10), Inches(0.85), Inches(0.28))
    pfr = fr.text_frame.paragraphs[0]
    pfr.text = f"{page_num} / {total_pages}"
    pfr.alignment = PP_ALIGN.RIGHT; pfr.font.size = Pt(9.5); pfr.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, title: str, lines: list[str], accent=C_BLUE, title_size=12, body_size=10.2):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid(); sh.fill.fore_color.rgb = C_WHITE
    sh.line.color.rgb = C_BORDER; sh.line.width = Pt(1); sh.adjustments[0] = 0.04

    st_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.07), Inches(0.07), Inches(height - 0.14))
    st_bar.fill.solid(); st_bar.fill.fore_color.rgb = accent; st_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.09), Inches(width - 0.28), Inches(height - 0.14))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(title_size); p.font.bold = True
    p.font.color.rgb = accent if accent in (C_RED, C_TEAL) else C_NAVY
    p.space_after = Pt(4)
    for ln in lines:
        pl = tf.add_paragraph(); pl.text = ln; pl.font.size = Pt(body_size); pl.font.color.rgb = C_SLATE; pl.space_after = Pt(3)


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], col_widths=None, font_size=10.2, hi_rows=None):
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

    tb = s.shapes.add_textbox(Inches(0.8), Inches(0.95), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    p.text = "HARDWARE PROFILING REPORT  ·  EMPIRICAL TELEMETRY & OBSERVATIONS"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(11.8), Inches(1.8))
    tf = tb2.text_frame; tf.word_wrap = True
    p2 = tf.paragraphs[0]
    p2.text = "NVIDIA L4 Hardware Profiling of\nAgent Memory System Workloads"
    p2.font.size = Pt(38); p2.font.bold = True; p2.font.color.rgb = C_WHITE

    tb3 = s.shapes.add_textbox(Inches(0.8), Inches(3.55), Inches(11.4), Inches(0.9))
    tf3 = tb3.text_frame; tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "Measured GPU Kernels (nsys), Microarchitectural Counters (ncu), Power/Clock/VRAM Telemetry (NVML), PCIe Gen3 x16 Transfer Bandwidth, and Host CPU / Storage I/O"
    p3.font.size = Pt(15.5); p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    cards = [
        ("GPU Under Test", "NVIDIA L4 (Ada, 58 SM)\n23,034 MiB GDDR6 · 300 GB/s"),
        ("Power & Interconnect", "72.0 W TDP · 2,040 MHz Boost\nPCIe Gen3 x16 (~15.75 GB/s)"),
        ("Host & Storage", "12-core Xeon 2.2 GHz · 53 GB RAM\nOverlayFS Cloud Disk (fio)"),
        ("Raw Data Branch", "envymoon/Agent_Mem_Sys\nresults/colab/L4/"),
    ]
    for idx, (k, v) in enumerate(cards):
        x = 0.8 + idx * 3.0
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.15), Inches(2.75), Inches(1.3))
        box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        box.line.color.rgb = RGBColor(0x33, 0x41, 0x55)
        tbm = s.shapes.add_textbox(Inches(x + 0.16), Inches(5.28), Inches(2.45), Inches(1.05))
        tfm = tbm.text_frame; tfm.word_wrap = True
        pm1 = tfm.paragraphs[0]; pm1.text = k; pm1.font.size = Pt(10.5); pm1.font.bold = True; pm1.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)
        pm2 = tfm.add_paragraph(); pm2.text = v; pm2.font.size = Pt(11.5); pm2.font.color.rgb = C_WHITE; pm2.space_before = Pt(4)

    # ==================== SLIDE 2: HARDWARE PLATFORM & PROFILING TOOLS ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "01 · Hardware Platform", "Measured Hardware Specifications & Telemetry Tools",
               "All hardware specs verified programmatically via preflight/inventory.json, fio, NVML, nsys, and ncu.",
               "results/colab/L4/preflight/inventory.json, fio_*.json, cache_check.json", 2)

    add_table(s, 0.6, 1.48, 6.1, 5.25,
              ["Hardware Subsystem", "Measured Specification"],
              [
                  ["GPU Architecture", "NVIDIA L4 (Ada Lovelace, sm_89, 58 SMs)"],
                  ["GPU Memory (VRAM)", "23,034 MiB GDDR6 (192-bit, ~300 GB/s, 48 MB L2)"],
                  ["GPU Power / Clock", "72.00 W TDP cap; 2,040 MHz peak SM boost"],
                  ["Host-GPU Interconnect", "PCIe Gen3 x16 (~15.75 GB/s unidirectional peak)"],
                  ["CUDA / Driver", "Driver 580.82.07; llama.cpp b12559 (CUDA sm_89)"],
                  ["Host CPU / DRAM", "12 vCPU Intel Xeon @ 2.20 GHz; 53.0 GB RAM"],
                  ["Disk Baseline (fio)", "Seq read 4.8 GB/s; 4k rand read 59k IOPS; 4k fsync 412 IOPS (2.4 ms)"],
                  ["Filesystem Caveat", "Colab overlayfs; drop_caches read-only (fadvise unverified at block dev)"],
              ], col_widths=[2.1, 4.0], font_size=10.2)

    tools = [
        ("Nsight Systems (nsys)", "CUDA kernel & memcpy timeline over turns 10–12 (~19 s window). Note: nsys 2025.3 lacked --cuda-graph-trace, so GGML_CUDA_DISABLE_GRAPHS=1 was set during capture (quantified on Slide 6)."),
        ("Nsight Compute (ncu)", "SpeedOfLight hardware counters (DRAM %, SM %, Tensor %, L2 %, Theoretical Warp Occupancy %) sampled on llama-bench decode (tg32) and prefill (pp1024), skip 300, count 80."),
        ("NVML & OS Counters (hwmon, 4 Hz)", "GPU util %, memory BW util %, VRAM MiB, board power W, SM clock MHz, PCIe TX/RX KB/s, per-process CPU% & RSS, /proc/<pid>/io."),
        ("llama-bench & llm.load.json", "Native GPU prefill/decode throughput across KV depths 0–16k, plus exact per-buffer CUDA/Host allocation in MiB."),
    ]
    for i, (t, d) in enumerate(tools):
        add_card(s, 6.95, 1.48 + i * 1.33, 5.75, 1.21, t, [d], accent=C_BLUE, title_size=11.5, body_size=9.8)

    # ==================== SLIDE 3: GPU THROUGHPUT & VRAM FOOTPRINT ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "02 · GPU Baseline & Memory Footprint", "Measured GPU Throughput (llama-bench) & VRAM Buffer Allocation",
               "Hardware execution rate vs. KV depth (0–16k) and exact CUDA/Host buffer allocation for both models on L4.",
               "results/colab/L4/rates_gptoss20b/llama_bench.json, rates_q14b/llama_bench.json, */llm.load.json", 3)

    s.shapes.add_picture(figs["rates"], Inches(0.65), Inches(1.42), width=Inches(12.0))

    add_table(s, 0.6, 5.20, 12.1, 1.75,
              ["Model (llama.cpp b12559, -c 32768 -fa on)", "Layers Offloaded", "Weights (CUDA0)", "KV Buffer (CUDA0)", "Compute (CUDA0)", "Total NVML VRAM (w/ Embed)", "tg64 (0 → 16k)", "pp512 (0 → 16k)"],
              [
                  ["gpt-oss-20b MXFP4 (MoE, 128-tok SWA half layers)", "25 / 25", "10,949 MiB", "786 MiB", "123 MiB", "16,548 MiB", "83.4 → 72.7 tok/s", "3,647 → 2,874 tok/s"],
                  ["Qwen3-14B Q4_K_M (Dense, f16 KV)", "41 / 41", "8,162 MiB", "5,120 MiB", "174 MiB", "18,150 MiB", "27.7 → 21.4 tok/s", "1,637 → 937 tok/s"],
              ], col_widths=[3.2, 1.15, 1.25, 1.3, 1.2, 1.55, 1.25, 1.2], font_size=9.5, hi_rows=[1])

    # ==================== SLIDE 4: NSYS KERNEL BREAKDOWN ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "03 · GPU Kernel Execution (nsys)", "CUDA Kernel Time Distribution & Top Kernels on L4",
               "nsys trace over turns 10–12 (~14–20 s window); 98.5–99.9% of kernel time aligned to active GPU calls.",
               "results/colab/L4/kprof_gptoss20b_*/kernel_profile.json", 4)

    add_table(s, 0.6, 1.48, 12.1, 2.05,
              ["Run (nsys Turns 10–12)", "Kernel Time / Window", "Kernel Launches", "MXFP4 MoE %", "Q8_0 Dense %", "FlashAttn %", "Other Kernels %"],
              [
                  ["kprof_gptoss20b_rag-pg", "3.0 s / 13.6 s", "120,559", "54.1%", "33.1%", "2.9%", "9.9%"],
                  ["kprof_gptoss20b_mem0-local", "13.9 s / 17.7 s", "640,505", "46.4%", "36.2%", "8.2%", "9.2%"],
                  ["kprof_gptoss20b_mem0-pg", "11.6 s / 16.3 s", "531,205", "46.5%", "36.5%", "7.8%", "9.2%"],
                  ["kprof_gptoss20b_mem0-qdrant", "16.3 s / 19.9 s", "770,625", "45.5%", "36.9%", "8.5%", "9.1%"],
              ], col_widths=[3.1, 1.8, 1.45, 1.45, 1.45, 1.35, 1.5], font_size=10.2, hi_rows=[1])

    add_table(s, 0.6, 3.78, 7.6, 3.1,
              ["Top CUDA Kernels (mem0-local)", "Function", "Total Time", "Launches", "Mean / Launch"],
              [
                  ["mul_mat_vec_q<MXFP4>", "MoE expert matvec (decode)", "4,305 ms", "38,706", "111 µs"],
                  ["mul_mat_vec_q<Q8_0> (fused)", "Attention projections (decode)", "2,368 ms", "77,376", "31 µs"],
                  ["mul_mat_vec_q<Q8_0> (non-fused)", "Output head (~200k vocab)", "1,964 ms", "815", "2,410 µs"],
                  ["mul_mat_vec_q_moe<MXFP4>", "Batch-2 concurrent MoE decode", "961 ms", "4,504", "213 µs"],
                  ["flash_attn_ext_f16", "FlashAttention (8k ctx)", "858 ms", "21,456", "40 µs"],
                  ["mul_mat_q<MXFP4>", "MoE GEMM (prefill)", "533 ms", "414", "1,288 µs"],
              ], col_widths=[2.55, 2.05, 1.0, 0.95, 1.05], font_size=9.8, hi_rows=[2])

    add_card(s, 8.45, 3.78, 4.25, 3.1, "Key Hardware Observations (nsys)", [
        "• Matrix-vector kernels (MXFP4 + Q8_0) account for 82–87% of total GPU kernel time across all runs.",
        "• The Q8_0 output head (~200k vocab) alone takes 2.41 ms per launch (1,964 ms total = 14.1% of all GPU kernel time).",
        "• FlashAttention is 8.2% of kernel time at 8k context (2.9% at 1k context).",
        "• PCIe D2H logits copy is ~0.6 MB/tok, totaling 88 ms across the entire 17.7 s capture (0.6% of kernel time).",
    ], accent=C_BLUE, title_size=11.5, body_size=10)

    # ==================== SLIDE 5: NCU SPEEDOFLIGHT HARDWARE COUNTERS ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "04 · GPU Microarchitecture (ncu)", "Nsight Compute SpeedOfLight: DRAM BW Saturation vs. Warp Occupancy Cap",
               "Hardware counter measurements (% of L4 peak) on llama-bench decode (tg32) and prefill (pp1024), ctx=0.",
               "results/colab/L4/kprof_ncu/tg.csv, results/colab/L4/kprof_ncu/pp.csv", 5)

    s.shapes.add_picture(figs["ncu"], Inches(0.65), Inches(1.40), width=Inches(12.0))

    add_table(s, 0.6, 5.15, 8.2, 1.82,
              ["Phase · Kernel (Time Share)", "DRAM %", "SM %", "Tensor %", "L2 %", "Max Warp %"],
              [
                  ["Decode · mul_mat_vec_q<MXFP4> (52.3%)", "85.1%", "63.9%", "0.0%", "33.0%", "83.0%"],
                  ["Decode · mul_mat_vec_q<Q8_0> (29.2%)", "67.6%", "28.8%", "0.0%", "27.4%", "75.0%"],
                  ["Decode · quantize_q8_1 (6.2%)", "1.7%", "1.6%", "0.0%", "1.2%", "100.0%"],
                  ["Prefill · mul_mat_q<MXFP4> (73.9%)", "25.5%", "55.3%", "28.3%", "20.3%", "16.7%"],
                  ["Prefill · mul_mat_q<Q8_0> / flash_attn", "16–17%", "38–52%", "28–38%", "24–33%", "16.7%"],
              ], col_widths=[3.4, 0.95, 0.9, 1.0, 0.9, 1.05], font_size=9.2, hi_rows=[0, 3])

    add_card(s, 9.0, 5.15, 3.7, 1.82, "Hardware Bottleneck Check", [
        "• Decode: DRAM-BW bound (85.1% peak, 0% Tensor). ~2–3 GB read/tok ÷ 300 GB/s = 7–10 ms floor vs 12–14 ms measured.",
        "• Prefill: Neither compute nor DRAM saturated; capped at 16.7% theoretical active warps/SM.",
    ], accent=C_RED, title_size=10.8, body_size=9.3)

    # ==================== SLIDE 6: CUDA GRAPH & LAUNCH OVERHEAD ABLATION ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "05 · Kernel Launch & CUDA Graph Verification", "Quantifying CUDA Graph Launch Overhead vs. Host CPU Sampling",
               "Controlled 2×2 solo-stream ablation (20 turns sync, gpt-oss-20b) isolating GGML_CUDA_DISABLE_GRAPHS=1 and response_format.",
               "results/colab/L4/ablate_stall_gptoss20b_mem0-pg_*/llm_calls.jsonl, hw.jsonl", 6)

    add_table(s, 0.6, 1.52, 12.1, 2.55,
              ["Run Directory (ablate_stall_gptoss20b_mem0-pg_*)", "CUDA Graph", "JSON Flag", "0.6k Ctx (ms/tok)", "8.5k Ctx (ms/tok)", "Server ms/tok", "llama CPU %", "NVML GPU %"],
              [
                  ["graph1_json1_t20 (default)", "ON", "ON", "11.96", "13.72", "13.92", "98.5%", "80.4%"],
                  ["graph1_json0_t20", "ON", "OFF", "11.94", "13.69", "13.95", "99.4%", "79.9%"],
                  ["graph0_json1_t20 (nsys setting)", "OFF", "ON", "12.61", "14.25", "14.53", "99.4%", "79.6%"],
                  ["graph0_json0_t20", "OFF", "OFF", "12.62", "14.32", "14.53", "99.3%", "80.6%"],
              ], col_widths=[3.7, 1.15, 1.05, 1.35, 1.35, 1.2, 1.15, 1.15], font_size=10.2, hi_rows=[0, 2])

    add_card(s, 0.6, 4.35, 3.85, 2.45, "1. CUDA Graph Effect: +4.2% to +5.5%", [
        "• Turning CUDA Graphs OFF increases per-token latency by ~0.6 ms/tok (11.95 → 12.61 ms at 0.6k ctx; 13.71 → 14.29 ms at 8.5k ctx).",
        "• Quantifies the exact launch overhead added during nsys capture.",
    ], accent=C_BLUE, title_size=11.5, body_size=10)

    add_card(s, 4.72, 4.35, 3.85, 2.45, "2. Host CPU & JSON Flag: ~0 ms/tok", [
        "• Dropping response_format changed decode latency by 0.03 ms/tok (13.72 vs. 13.69 ms/tok).",
        "• llama-server holds ~99% of 1 CPU core across all 4 conditions; NVML GPU util stays ~80%.",
    ], accent=C_TEAL, title_size=11.5, body_size=10)

    add_card(s, 8.85, 4.35, 3.85, 2.45, "3. 0.6k vs. 8.5k Context Gap: +1.7 ms/tok", [
        "• Consistent with llama-bench KV-depth scaling (83.4 → 77.2 tok/s from 0 to 8k ctx).",
        "• Confirms per-token time is governed by GDDR6 weight + KV reads, not CPU stalls.",
    ], accent=C_AMBER, title_size=11.5, body_size=10)

    # ==================== SLIDE 7: NVML POWER, SM CLOCKS, MEM BW & HOST CPU/RAM ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "06 · GPU Power, Clocks, Memory BW & Host Resources", "72 W Power-Cap Frequency Throttling & End-to-End Hardware Telemetry",
               "4 Hz NVML + psutil measurements across full workloads (hw.jsonl). GPU hits 72 W TDP cap and throttles SM clock by ~26–33%.",
               "results/colab/L4/{l1_*, lme_*, q14b_*}/hw.jsonl", 7)

    s.shapes.add_picture(figs["power"], Inches(0.65), Inches(1.40), width=Inches(12.0))

    add_table(s, 0.6, 5.05, 12.1, 1.9,
              ["Workload Run (hw.jsonl)", "NVML GPU %", "NVML MemBW %", "VRAM Peak", "Power Mean / Max", "SM Clock Mean / Min", "llama CPU %", "Harness CPU / RSS"],
              [
                  ["l1_gptoss20b_rag-pg_async", "24.0%", "—", "16,548 MB", "45.0 / 77.0 W", "—", "33.2%", "0.9% / 203 MB"],
                  ["l1_gptoss20b_mem0-local_async", "70.8%", "69.8% (99%)", "16,548 MB", "64.2 / 77.4 W", "1513 / 945 MHz", "88.6%", "2.9% / 357 MB"],
                  ["lme_gptoss20b_mem0-local_i366", "84.6%", "—", "16,564 MB", "68.9 / 77.5 W", "—", "100.3%", "71.1% / 2,252 MB"],
                  ["lme_gptoss20b_mem0-pg_i366", "85.6%", "84.9% (100%)", "16,564 MB", "69.3 / 76.9 W", "1455 / 900 MHz", "102.0%", "3.7% / 2,322 MB"],
                  ["q14b_mem0-pg_base_t50", "90.3%", "80.0% (100%)", "18,150 MB", "68.9 / 75.3 W", "1376 / 1140 MHz", "101.6%", "3.4% / 343 MB"],
              ], col_widths=[2.7, 1.05, 1.45, 1.15, 1.45, 1.55, 1.05, 1.7], font_size=9.0, hi_rows=[2, 3, 4])

    # ==================== SLIDE 8: MULTI-STREAM GPU CONCURRENCY (-np 2) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "07 · Concurrent GPU Execution (-np 2)", "Measured Hardware Contention Under Two Concurrent GPU Slots",
               "Per-token decode latency and KV-buffer behavior when 2 slots share one L4 (-np 2 --kv-unified).",
               "results/colab/L4/l1_*, lme_*, q14b_mem0-pg_{base,noprefix,tight_*}/breakdown_multi.json", 8)

    add_table(s, 0.6, 1.52, 12.1, 2.75,
              ["Hardware Concurrency Condition", "Model", "Solo Decode (ms/tok)", "Co-Batched Decode (ms/tok)", "Slowdown", "Observed GPU / KV Behavior"],
              [
                  ["2x Decode overlap (LoCoMo, ~0.6k + 8.5k ctx)", "gpt-oss-20b", "12.1 – 12.2", "14.2 – 14.7", "+17–20%", "Overlap kernel busy ratio: 85–90%"],
                  ["2x Decode overlap (LME, ~1.1k + 9.1k ctx)", "gpt-oss-20b", "12.7 – 12.8", "18.2 – 19.0", "+42–50%", "Sustained NVML mem_bw_util 84.9% (100% peak)"],
                  ["2x Decode overlap (LoCoMo, dense 14B)", "Qwen3-14B", "36.8", "39.9", "+8.4%", "Sustained NVML mem_bw_util 80.0% (100% peak)"],
                  ["Decode + 8.7k Prefill overlap (dense 14B)", "Qwen3-14B", "39.9", "98.8", "+148% (2.5×)", "Decode steps wait for batched prefill chunks"],
                  ["Unified KV overflow (-c 9216 -np 2, 14B)", "Qwen3-14B", "—", "Truncated", "56–70% calls", "llama.cpp aborts stream mid-gen on KV overflow"],
              ], col_widths=[3.2, 1.25, 1.45, 1.7, 1.2, 3.3], font_size=10, hi_rows=[1, 3, 4])

    add_card(s, 0.6, 4.55, 5.9, 2.25, "Decode-Decode Batching (Memory-BW Sharing)", [
        "• Merging two decode streams increases aggregate GPU kernel busy ratio to 85–90% (vs. single stream) by amortizing weight reads, while raising per-stream latency by +8% to +50% depending on KV depth and overlap fraction.",
    ], accent=C_BLUE, title_size=11.8, body_size=10.2)

    add_card(s, 6.8, 4.55, 5.9, 2.25, "Prefill-Decode Interference & KV Pool Boundary", [
        "• Co-executing an 8.7k-token prefill alongside decode on Qwen3-14B increases decode per-token latency 2.5× (39.9 → 98.8 ms/tok).",
        "• When combined active tokens exceed unified KV pool (-c 9216, -np 2), 56–70% of overlapping streams terminate without finish_reason.",
    ], accent=C_RED, title_size=11.8, body_size=10.2)

    # ==================== SLIDE 9: PCIE GEN3 X16 & HOST-DRAM / DISK TRANSFER ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "08 · Host-to-Device (PCIe Gen3 x16) & File I/O Bandwidth", "Measured KV Buffer Transfer Rates: GPU VRAM vs. Host DRAM vs. File",
               "Direct measurements of moving 168 MB–2,013 MB KV tensors across PCIe Gen3 x16 and disk (bench/kv_tier_bench.py).",
               "results/colab/L4/kv_q14b_ram8192/kv_tier.json, kv_gptoss20b_ram8192/kv_tier.json", 9)

    s.shapes.add_picture(figs["pcie"], Inches(0.65), Inches(1.40), width=Inches(12.0))

    add_table(s, 0.6, 5.12, 12.1, 1.82,
              ["Buffer Size (Qwen3-14B)", "VRAM Hit", "Host RAM -> GPU", "Eff. RAM BW", "File Restore (warm / cold*)", "Eff. File Read BW", "GPU -> File Save", "Eff. Save BW"],
              [
                  ["168 MB (1,024 tok)", "40.7 ms", "145.2 ms", "1.16 GB/s", "125.2 / 138.8 ms", "1.34 / 1.21 GB/s", "257 ms", "0.65 GB/s"],
                  ["671 MB (4,096 tok)", "44.4 ms", "455.6 ms", "1.47 GB/s", "361.6 / 441.5 ms", "1.86 / 1.52 GB/s", "719 ms", "0.93 GB/s"],
                  ["1,342 MB (8,192 tok)", "49.6 ms", "866.0 ms", "1.55 GB/s", "706.0 / 829.6 ms", "1.90 / 1.62 GB/s", "1,380 ms", "0.97 GB/s"],
                  ["2,013 MB (12,288 tok)", "54.9 ms", "1,272.0 ms", "1.58 GB/s", "948.7 / 1,156.8 ms", "2.12 / 1.74 GB/s", "4,937 ms", "0.41 GB/s"],
              ], col_widths=[2.05, 1.05, 1.4, 1.2, 2.05, 1.65, 1.35, 1.35], font_size=9.2, hi_rows=[2, 3])

    # ==================== SLIDE 10: STORAGE I/O & FOOTPRINT SCALING ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "09 · Storage I/O & Backend Footprint Scaling (1k → 100k)", "Measured Storage Footprint, Cold-Read Bytes & Reopen Latency",
               "Scaling sweep via bench/scale_disk.py (hot vs. post-restart fadvise cold queries) on Colab cloud disk (overlayfs).",
               "results/colab/L4/l5_scale_{rag-pg, mem0-pg, mem0-qdrant, mem0-local}/scale.json", 10)

    add_table(s, 0.6, 1.48, 12.1, 3.65,
              ["Backend · Entries (N)", "Populate Time", "Hot p50 / p95 (ms)", "DB Driver p50", "Cold First / p50 (ms)", "Cold Read (MB)", "Reopen (s)", "Table / Store Size"],
              [
                  ["rag-pg · 1,000", "7.0 s", "13.5 / 15.8", "4.6 ms", "23.8 / 13.5", "5.6 MB", "0.04 s", "14.1 MB"],
                  ["rag-pg · 100,000", "617.7 s", "10.4 / 11.6", "1.7 ms", "27.0 / 14.0", "58.5 MB", "0.04 s", "1,396.6 MB"],
                  ["mem0-pg · 1,000", "26.3 s", "64.6 / 89.8", "18.2 ms", "122.7 / 64.5", "16.4 MB", "0.06 s", "14.9 MB"],
                  ["mem0-pg · 50,000", "1,060.7 s", "63.8 / 242.2", "17.2 ms", "751.4 / 237.2", "263.8 MB", "0.06 s", "717.2 MB"],
                  ["mem0-pg · 100,000", "1,315.4 s", "80.6 / 451.3", "30.5 ms", "1,374.2 / 428.8", "507.9 MB", "0.06 s", "1,434.4 MB"],
                  ["mem0-qdrant · 100,000", "636.0 s", "128.1 / 161.6", "74.2 ms", "432.3 / 130.6", "22.4 MB", "0.18 s", "100,080 pts"],
                  ["mem0-local · 10,000", "214.1 s", "611.1 / 833.8", "564.6 ms", "1,147.9 / 642.8", "—", "3.04 s", "in-process RAM"],
                  ["mem0-local · 50,000", "600.9 s", "2,478.6 / 3,360.9", "2,427.2 ms", "3,530.8 / 2,509.7", "—", "7.61 s (25k)", "in-process RAM"],
              ], col_widths=[2.15, 1.1, 1.55, 1.15, 1.7, 1.25, 1.25, 1.95], font_size=9.3, hi_rows=[1, 4, 7])

    add_card(s, 0.6, 5.38, 12.1, 1.48, "Empirical Storage Observations & Measurement Caveat", [
        "• At 100k entries (~1.4 GB Postgres table), mem0-pg cold restart reads 507.9 MB (8.7× more than rag-pg's 58.5 MB), pushing first cold query to 1,374 ms and cold p50 to 428.8 ms.",
        "• Embedded Python Qdrant (mem0-local) scales linearly in CPU & latency (171 ms @ 1k → 2,479 ms @ 50k) and takes 7.6 s to reopen at 25k.",
        "• Caveat: Colab runs on overlayfs where /proc/sys/vm/drop_caches is read-only; posix_fadvise eviction could not be confirmed via block-device read counters (preflight/cache_check.json).",
    ], accent=C_AMBER, title_size=11, body_size=9.6)

    # ==================== SLIDE 11: REPOSITORY DATA PROVENANCE GUIDE ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "10 · Data Provenance & Q&A Lookup", "Where Every Number Lives in the Repository (envymoon/Agent_Mem_Sys)",
               "Branch: claude/gifted-maxwell-td8cnz. Full verification commands also saved in docs/DATA_INDEX_FOR_QA.md.",
               "docs/DATA_INDEX_FOR_QA.md", 11)

    add_table(s, 0.6, 1.48, 12.1, 5.35,
              ["Topic / Slide", "Exact Repository File Path", "Key Fields / How to Inspect"],
              [
                  ["HW Specs & Disk (S2)", "results/colab/L4/preflight/inventory.json & fio_*.json", "gpu, vram_mb, pcie_gen, power_limit_w, read/write IOPS"],
                  ["GPU Throughput (S3)", "results/colab/L4/rates_{gptoss20b,q14b}/llama_bench.json", "n_depth, n_prompt/n_gen, avg_ts, stddev_ts"],
                  ["VRAM Buffers (S3)", "results/colab/L4/*/llm.load.json & llm.cmd", "offloaded, buffers_mib (model/KV/compute:CUDA0)"],
                  ["CUDA Kernels (S4)", "results/colab/L4/kprof_gptoss20b_*/kernel_profile.json", "kernel_total_s, n_kernels, categories, top_kernels, memcpy"],
                  ["ncu Counters (S5)", "results/colab/L4/kprof_ncu/{tg,pp}.csv", "DRAM/SM/Tensor/L2 Throughput %, Theoretical Occupancy"],
                  ["CUDA Graph 2×2 (S6)", "results/colab/L4/ablate_stall_gptoss20b_mem0-pg_*/", "Run: python3 analysis/ablation_report.py results/colab/L4"],
                  ["Power/Clock/CPU (S7)", "results/colab/L4/{l1_*,lme_*,q14b_*}/hw.jsonl", "gpu[0].{util,mem_bw_util,mem_mb,power_w,sm_mhz,pcie_*}"],
                  ["Batch-2 Decode (S8)", "results/colab/L4/{l1_*,lme_*,q14b_*}/breakdown_multi.json", "ops['agent.generate(chat)'], llm_calls.jsonl"],
                  ["PCIe / KV Transfer (S9)", "results/colab/L4/kv_{q14b,gptoss20b}_ram{8192,0}/kv_tier.json", "rows[].median.{kv_bytes,gpu_hit_ms,ram_hit_ms,save_ms}"],
                  ["1k–100k Scale I/O (S10)", "results/colab/L4/l5_scale_*/scale.json", "Run: python3 analysis/hierarchy_report.py results/colab/L4"],
              ], col_widths=[2.25, 4.75, 5.1], font_size=9.5, hi_rows=[3, 4, 6, 8])

    for p_out in out_paths:
        os.makedirs(os.path.dirname(os.path.abspath(p_out)), exist_ok=True)
        prs.save(p_out)
        print("Saved Hardware PPTX ->", p_out)


if __name__ == "__main__":
    figs = build_hw_charts()
    build_deck(figs, [
        os.path.join(ROOT, "docs", "Agent_Mem_Sys_Hardware_Profiling.pptx"),
        "/home/antigravity/Agent_Mem_Sys_Hardware_Profiling.pptx",
    ])
