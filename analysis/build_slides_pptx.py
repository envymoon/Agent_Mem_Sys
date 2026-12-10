"""Generate publication-grade, fully editable 16:9 PowerPoint (.pptx) slides + 300-DPI charts
from all Layer-1 + Supplementary + Direction A (Semantic-to-Physical Hierarchy) profiling data.

Usage:
  python3 analysis/build_slides_pptx.py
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
FIG_DIR = os.path.join(ROOT, "docs", "fig_pptx")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean academic palette (Navy / Slate / Blue / Coral / Teal / Amber)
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
C_RED_LT = RGBColor(0xFE, 0xF2, 0xF2)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.8,
})


def build_charts() -> dict[str, str]:
    paths: dict[str, str] = {}

    # Load real Direction A JSONs
    ap_rag = json.load(open(os.path.join(ROOT, "results/colab/L4/access_rag-pg_lme5/access_pattern.json")))
    ap_mem = json.load(open(os.path.join(ROOT, "results/colab/L4/access_mem0-pg_lme1/access_pattern.json")))
    kv_gap = json.load(open(os.path.join(ROOT, "results/colab/L4/kv_gap_q14b/kv_hierarchy_gap.json")))
    sc_rag = json.load(open(os.path.join(ROOT, "results/colab/L4/l5_scale_rag-pg/scale.json")))
    sc_mpg = json.load(open(os.path.join(ROOT, "results/colab/L4/l5_scale_mem0-pg/scale.json")))
    sc_mqd = json.load(open(os.path.join(ROOT, "results/colab/L4/l5_scale_mem0-qdrant/scale.json")))
    sc_mlc = json.load(open(os.path.join(ROOT, "results/colab/L4/l5_scale_mem0-local/scale.json")))

    # --- FIG 1: Access Locality Paradox + LRU Cache Curve ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300)
    cats = ["Actual FG\nPrefix Hit", "Consec.\nExact Prefix", "Consec.\nSet Overlap", "LRU@50\nChunk KV", "LRU@250\nChunk KV", "Total\nTok Reuse"]
    rag_vals = [0.1, ap_rag["prefix_vs_set_consecutive"]["exact_prefix_token_match"] * 100,
                ap_rag["prefix_vs_set_consecutive"]["unordered_set_token_overlap"] * 100,
                ap_rag["lru_cache_curve"]["50"]["token_hit_rate"] * 100,
                ap_rag["lru_cache_curve"]["250"]["token_hit_rate"] * 100,
                ap_rag["token_reuse_rate"] * 100]
    mem_vals = [0.2, ap_mem["prefix_vs_set_consecutive"]["exact_prefix_token_match"] * 100,
                ap_mem["prefix_vs_set_consecutive"]["unordered_set_token_overlap"] * 100,
                ap_mem["lru_cache_curve"]["50"]["token_hit_rate"] * 100,
                ap_mem["lru_cache_curve"]["250"]["token_hit_rate"] * 100,
                ap_mem["token_reuse_rate"] * 100]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, rag_vals, w, label="rag-pg (1,201t, 4k tok/t)", color="#1D4ED8")
    b2 = ax1.bar(x + w / 2, mem_vals, w, label="mem0-pg (120t, 431 tok/t)", color="#0D9488")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8)
    ax1.set_ylim(0, 103)
    ax1.set_ylabel("Token Reuse / Cache Hit (%)", fontsize=9, fontweight="bold")
    ax1.set_title("Prefix Cache Collapse vs. True Chunk-Level Reuse", fontsize=10, fontweight="bold", pad=8)
    ax1.legend(fontsize=8, frameon=True, loc="upper left")
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    caps = [10, 25, 50, 100, 250, 500, 1000]
    rag_lru = [ap_rag["lru_cache_curve"][str(c)]["token_hit_rate"] * 100 for c in caps]
    mem_lru = [ap_mem["lru_cache_curve"][str(c)]["token_hit_rate"] * 100 for c in caps]
    ax2.plot(caps, rag_lru, marker="o", linewidth=2.2, color="#1D4ED8", label="rag-pg (1,201 turns, Top-10% = 55.8% hits)")
    ax2.plot(caps, mem_lru, marker="s", linewidth=2.2, color="#0D9488", label="mem0-pg (120 turns, Top-10% = 31.2% hits)")
    ax2.set_xscale("log")
    ax2.set_xticks(caps)
    ax2.set_xticklabels([str(c) for c in caps], fontsize=8)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("Chunk-Level KV Cache Capacity (# Memory Items, Log Scale)", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Token Hit Rate (%)", fontsize=9, fontweight="bold")
    ax2.set_title("LRU Chunk-KV Hit Curve (Median Reuse Dist = 2 Turns)", fontsize=10, fontweight="bold", pad=8)
    ax2.legend(fontsize=7.8, frameon=True, loc="lower right")
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p1 = os.path.join(FIG_DIR, "fig1_access_locality.png")
    fig.savefig(p1, dpi=300, facecolor="white")
    plt.close(fig)
    paths["access"] = p1

    # --- FIG 2: KV Dynamic Reordering & Mutation Collapse (rep0 unseen order) ---
    r4 = kv_gap["rows"][0]["reps"]
    r8 = kv_gap["rows"][1]["reps"]
    labels = ["Exact\nVRAM Hit", "Host RAM\nRestore", "Mutate\nPos 10 (10%)", "Mutate\nPos 6 (50%)", "Swap\n#5 ↔ #6", "Swap #1 ↔ #2\n(Same Set!)", "Mutate\nPos 1 (100%)"]
    keys = ["exact_hit", "ram_restore", "mutate_pos9", "mutate_pos5", "swap_mid", "swap_top2", "mutate_pos0"]
    v4 = [r4[k][0]["wall_ms"] for k in keys]
    v8 = [r8[k][0]["wall_ms"] for k in keys]
    fig, ax = plt.subplots(figsize=(10.5, 4.0), dpi=300)
    x = np.arange(len(labels))
    w = 0.36
    c4 = ["#0D9488", "#2563EB", "#64748B", "#D97706", "#D97706", "#DC2626", "#DC2626"]
    b1 = ax.bar(x - w / 2, v4, w, label="L = 4,096 tok (671 MB KV)", color="#93C5FD", edgecolor="#1D4ED8", linewidth=0.8)
    b2 = ax.bar(x + w / 2, v8, w, label="L = 8,192 tok (1,342 MB KV)", color=c4, edgecolor="#0F172A", linewidth=0.6)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 130, f"{h:,.0f} ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.annotate("129× collapse from\nswapping rank 1 & 2!", xy=(5 + w / 2, v8[5]), xytext=(3.55, 6100),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
                fontsize=8.5, fontweight="bold", color="#DC2626",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 7600)
    ax.set_ylabel("Prefill / Restore Wall Latency (ms)", fontsize=9, fontweight="bold")
    ax.set_title("Qwen3-14B (L4): Prefix-Cache Collapse Under Dynamic Reordering & Single-Memory Mutation", fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p2 = os.path.join(FIG_DIR, "fig2_kv_reorder_collapse.png")
    fig.savefig(p2, dpi=300, facecolor="white")
    plt.close(fig)
    paths["kv_gap"] = p2

    # --- FIG 3: Large-Scale Storage Scaling (1k -> 100k) + Multi-Bank KV Working Set ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300)
    def xy(rows, phase, metric):
        return [r["N"] for r in rows], [r["summary"][phase]["wall_ms"][metric] for r in rows]

    for rows, lbl, col, mk, ls in [
        (sc_mlc, "mem0-local (hot p50)", "#DC2626", "o", "-"),
        (sc_mpg, "mem0-pg (cold p50)", "#D97706", "s", "--"),
        (sc_mpg, "mem0-pg (hot p50)", "#D97706", "s", "-"),
        (sc_mqd, "mem0-qdrant (hot p50)", "#7C3AED", "^", "-"),
        (sc_rag, "rag-pg (hot p50)", "#0D9488", "D", "-"),
    ]:
        ph = "cold" if "cold" in lbl else "hot"
        xs, ys = xy(rows, ph, "p50")
        ax1.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0, color=col, label=lbl)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([1000, 10000, 25000, 50000, 100000])
    ax1.set_xticklabels(["1k", "10k", "25k", "50k", "100k"], fontsize=8.5)
    ax1.set_xlabel("Memories in Store (N)", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Retrieval Latency p50 (ms, Log)", fontsize=9, fontweight="bold")
    ax1.set_title("Retrieval Scaling: 1k → 100k Memories (1.4 GB PG)", fontsize=10, fontweight="bold", pad=8)
    ax1.legend(fontsize=7.6, loc="upper left", frameon=True)
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Multi-Bank Hot KV Working Set vs Hardware Tiers (Qwen3-14B, 164 KB/tok)
    banks = np.array([1, 10, 50, 100, 500, 1000])
    # Hot working set per bank = 250 hot items (78% hit rate) x 400 tok (RAG) or 50 tok (mem0) x 164 KB/tok
    gb_rag_hot = banks * 250 * 400 * 164e3 / 1e9   # 16.4 GB per bank! Wait: 250*400=100k tok -> 16.4 GB/bank!
    # More realistic: 50 hot items (60.6% hit) x 400 tok = 20k tok = 3.28 GB/bank (RAG); 250 hot facts x 45 tok = 11.25k tok = 1.85 GB/bank (mem0)
    gb_rag_50 = banks * 50 * 400 * 164e3 / 1e9     # 3.28 GB/bank
    gb_mem_250 = banks * 250 * 45 * 164e3 / 1e9    # 1.85 GB/bank
    ax2.plot(banks, gb_rag_50, marker="o", linewidth=2.2, color="#1D4ED8", label="RAG Hot KV (50 chunks/bank, 61% hit)")
    ax2.plot(banks, gb_mem_250, marker="s", linewidth=2.2, color="#0D9488", label="mem0 Hot KV (250 facts/bank, 75% hit)")
    ax2.axhline(24, color="#DC2626", linestyle="--", linewidth=1.3, label="L4 HBM/GDDR6 (24 GB)")
    ax2.axhline(80, color="#D97706", linestyle="--", linewidth=1.3, label="H100 HBM3 (80 GB)")
    ax2.axhline(512, color="#7C3AED", linestyle=":", linewidth=1.5, label="Host DRAM / CXL Pool (512 GB)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(banks)
    ax2.set_xticklabels([str(b) for b in banks], fontsize=8.5)
    ax2.set_xlabel("Concurrent Agent Memory Banks", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Hot KV Working Set (GB, Log)", fontsize=9, fontweight="bold")
    ax2.set_title("Multi-Agent Hot KV Footprint (Qwen3-14B, 164 KB/tok)", fontsize=10, fontweight="bold", pad=8)
    ax2.legend(fontsize=7.3, loc="upper left", frameon=True)
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p3 = os.path.join(FIG_DIR, "fig3_storage_scaling.png")
    fig.savefig(p3, dpi=300, facecolor="white")
    plt.close(fig)
    paths["scale"] = p3

    # --- FIG 4: Cross-Architecture Write Cost (RAG vs mem0 vs Graphiti) + KV Tier Restore ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)
    sys_names = ["rag-pg\n(0 LLM)", "mem0-pg\n(1 LLM, 91% hit)", "q14b mem0\n(no-think, 91%)", "Graphiti\n(4.1 LLM, 4.6%)", "Graphiti LME\n(8.0 LLM, 4.8%)"]
    write_s = [0.02, 4.63, 6.16, 16.04, 32.58]
    cols = ["#0D9488", "#1D4ED8", "#2563EB", "#D97706", "#DC2626"]
    bars = ax1.bar(sys_names, write_s, color=cols, width=0.58)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.7, f"{h:.2f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_ylim(0, 38)
    ax1.set_ylabel("Mean Write Latency / Turn (s)", fontsize=9, fontweight="bold")
    ax1.set_title("Write-Path Dominance Across Architectures & Models", fontsize=10, fontweight="bold", pad=8)
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    tiers = ["GPU VRAM\nHit", "PCIe Gen4\nIdeal DMA*", "SSD Warm\nRestore", "Host DRAM\n(llama.cpp)", "Full\nRecompute"]
    t_ms = [49.6, 84.0, 706.0, 866.0, 5821.3]
    t_cols = ["#0D9488", "#10B981", "#2563EB", "#D97706", "#DC2626"]
    b2 = ax2.barh(tiers, t_ms, color=t_cols, height=0.55)
    for b in b2:
        w_val = b.get_width()
        ax2.text(w_val + 90, b.get_y() + b.get_height() / 2, f"{w_val:,.0f} ms", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0, 6900)
    ax2.set_xlabel("Latency to Restore 8k-Token Prefix (1.34 GB KV, Qwen3-14B)", fontsize=8.5, fontweight="bold")
    ax2.set_title("KV Tier Restore Gap: Current 1.6 GB/s vs. 16 GB/s DMA*", fontsize=10, fontweight="bold", pad=8)
    ax2.tick_params(axis="y", labelsize=8)
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    p4 = os.path.join(FIG_DIR, "fig4_arch_and_kv_tiers.png")
    fig.savefig(p4, dpi=300, facecolor="white")
    plt.close(fig)
    paths["arch_kv"] = p4

    return paths


def set_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, subtitle: str = "", page_num: int = 0):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.22), Inches(11.5), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.text = kicker.upper()
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = C_BLUE

    tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.48), Inches(12.1), Inches(0.5))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = title
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = C_NAVY

    if subtitle:
        tb3 = slide.shapes.add_textbox(Inches(0.6), Inches(0.98), Inches(12.1), Inches(0.38))
        tf = tb3.text_frame
        tf.word_wrap = True
        p3 = tf.paragraphs[0]
        p3.text = subtitle
        p3.font.size = Pt(12)
        p3.font.color.rgb = C_MUTED

    if page_num > 0:
        ft = slide.shapes.add_textbox(Inches(12.0), Inches(7.12), Inches(0.9), Inches(0.25))
        pf = ft.text_frame.paragraphs[0]
        pf.text = f"{page_num} / 15"
        pf.alignment = PP_ALIGN.RIGHT
        pf.font.size = Pt(10)
        pf.font.color.rgb = C_MUTED

    fl = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(8.0), Inches(0.25))
    pfl = fl.text_frame.paragraphs[0]
    pfl.text = "Agent Memory Systems — Semantic-to-Physical Memory Hierarchy Profiling (NVIDIA L4)"
    pfl.font.size = Pt(9.5)
    pfl.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, title: str, body_lines: list[str], accent=C_BLUE, bg=C_WHITE, title_size=13, body_size=11):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = C_BORDER
    sh.line.width = Pt(1)
    sh.adjustments[0] = 0.04

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.07), Inches(height - 0.16))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.1), Inches(width - 0.28), Inches(height - 0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(title_size)
    p.font.bold = True
    p.font.color.rgb = accent if accent in (C_RED, C_TEAL) else C_NAVY
    p.space_after = Pt(4)
    for line in body_lines:
        pl = tf.add_paragraph()
        pl.text = line
        pl.font.size = Pt(body_size)
        pl.font.color.rgb = C_SLATE
        pl.space_after = Pt(3)


def add_kpi(slide, left, top, width, height, big: str, label: str, sub: str, color=C_BLUE):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = C_WHITE
    sh.line.color.rgb = C_BORDER
    sh.line.width = Pt(1)
    sh.adjustments[0] = 0.06

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = big
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.size = Pt(11.5)
    p2.font.bold = True
    p2.font.color.rgb = C_NAVY
    p2.space_before = Pt(2)
    p3 = tf.add_paragraph()
    p3.text = sub
    p3.font.size = Pt(9.8)
    p3.font.color.rgb = C_MUTED
    p3.space_before = Pt(2)


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], col_widths=None, font_size=10.5, hi_rows=None):
    hi_rows = set(hi_rows or [])
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
    for i, row in enumerate(rows):
        is_hi = i in hi_rows
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_BLUE_LT if is_hi else (C_WHITE if i % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(font_size)
            p.font.bold = is_hi or (j == 0)
            p.font.color.rgb = C_NAVY if (is_hi or j == 0) else C_SLATE
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
    return tbl


def build_deck(figs: dict[str, str], out_paths: list[str]) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================== SLIDE 1: TITLE ====================
    s = prs.slides.add_slide(blank)
    set_bg(s, C_NAVY)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_BLUE; bar.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.8), Inches(0.9), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    p.text = "RESEARCH PROGRESS REPORT  ·  HARDWARE & MEMORY-HIERARCHY CHARACTERIZATION"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.8), Inches(1.9))
    tf = tb2.text_frame; tf.word_wrap = True
    p2 = tf.paragraphs[0]
    p2.text = "Profiling LLM Agent Memory Systems:\nThe Semantic-to-Physical Memory Hierarchy Gap"
    p2.font.size = Pt(36); p2.font.bold = True; p2.font.color.rgb = C_WHITE

    tb3 = s.shapes.add_textbox(Inches(0.8), Inches(3.6), Inches(11.4), Inches(1.0))
    tf3 = tb3.text_frame; tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "Full-Stack Characterization of Access Locality, KV-Cache Hierarchy, Storage Scaling (1k–100k), and GPU Execution Across mem0, Graphiti, and RAG on NVIDIA L4"
    p3.font.size = Pt(16); p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    meta_items = [
        ("Models", "gpt-oss-20b (MoE MXFP4)\nQwen3-14B (Dense Q4_K_M)"),
        ("Systems", "mem0 (local/pg/Qdrant)\nGraphiti (Neo4j) · rag-pg"),
        ("Workloads & Scale", "LoCoMo & LongMemEval-S\n1,201-turn locality · 1k–100k DB"),
        ("Hardware Stack", "NVIDIA L4 (24 GB, 300 GB/s)\nSpans · Proxy · nsys · ncu"),
    ]
    for idx, (k, v) in enumerate(meta_items):
        x = 0.8 + idx * 3.0
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.15), Inches(2.75), Inches(1.3))
        box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        box.line.color.rgb = RGBColor(0x33, 0x41, 0x55)
        tbm = s.shapes.add_textbox(Inches(x + 0.16), Inches(5.28), Inches(2.45), Inches(1.05))
        tfm = tbm.text_frame; tfm.word_wrap = True
        pm1 = tfm.paragraphs[0]; pm1.text = k; pm1.font.size = Pt(10.5); pm1.font.bold = True; pm1.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)
        pm2 = tfm.add_paragraph(); pm2.text = v; pm2.font.size = Pt(11.5); pm2.font.color.rgb = C_WHITE; pm2.space_before = Pt(4)

    # ==================== SLIDE 2: MOTIVATION & CORE THESIS ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "01 · Motivation & Core Thesis", "Beyond Single-Card Contention: Why Agent Memory Needs a Hardware Hierarchy",
               "Moving from generic LLM-serving bottlenecks to the unique Semantic-to-Physical Memory Hierarchy Gap (LMCache meets Agent Memory).", 2)

    add_card(s, 0.6, 1.55, 5.9, 2.35, "What Existing Work & Single-GPU Profiling Miss", [
        "• Generic LLM decode (DRAM-BW bound) and single-card FG/BG contention are already solved in distributed serving by disaggregating write workers.",
        "• Small-scale tests (25 MB DB) hide storage/index hierarchy entirely.",
        "• Real research question: What structural access patterns and data-movement mismatches are UNIQUE to Agent Memory Systems at scale?",
    ], accent=C_AMBER)

    add_card(s, 6.8, 1.55, 5.9, 2.35, "Core Thesis: Semantic vs. Physical Hierarchy Mismatch", [
        "• Logical Agent Memory is tiered (hot active facts/observations → warm entity graphs → cold episodic logs).",
        "• Physical AI Hardware is tiered (GPU HBM → Host DRAM / CXL → NVMe SSD).",
        "• Today they are decoupled: hot memories are stored as flat text in DBs, retrieved in changing rank orders, and repeatedly re-prefilled into HBM!",
    ], accent=C_BLUE)

    add_card(s, 0.6, 4.15, 3.85, 2.65, "RQ1 · Access Locality & Reuse", [
        "• How skewed is memory retrieval across 1,200+ turns?",
        "• What % of retrieved tokens are repeatedly re-prefilled vs. hit in standard prefix cache?",
        "• How often do semantic mutations invalidate cached KV?",
    ], accent=C_TEAL)

    add_card(s, 4.72, 4.15, 3.85, 2.65, "RQ2 · KV-Cache Hierarchy Gap", [
        "• Why does standard prefix caching collapse on dynamic memory reads?",
        "• What is the exact penalty of rank-order swaps & single-chunk mutation?",
        "• How fast are VRAM / Host DRAM / SSD KV restore tiers?",
    ], accent=C_BLUE)

    add_card(s, 8.85, 4.15, 3.85, 2.65, "RQ3 · Scale & Architecture Generality", [
        "• How do pgvector, Qdrant, and embedded stores scale from 1k → 100k memories (hot vs. cold)?",
        "• How do multi-bank KV working sets map onto HBM / CXL / NVMe?",
        "• Compare RAG, mem0, Graphiti + MoE vs. Dense.",
    ], accent=C_RED)

    # ==================== SLIDE 3: EXECUTIVE SUMMARY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "02 · Executive Summary", "Headline Discoveries: Quantifying the Memory Hierarchy Gap",
               "Six quantitative findings spanning access locality, KV tiering, 1k–100k storage scaling, and GPU microarchitecture.", 3)

    add_kpi(s, 0.6, 1.5, 2.85, 1.45, "0.1% vs 88.8%", "Read-Path Reuse Paradox", "Standard prefix cache hits 0.1–1.8%, yet 75–89% of retrieved tokens are reused!", C_RED)
    add_kpi(s, 3.68, 1.5, 2.85, 1.45, "129×", "Dynamic Reorder Collapse", "Swapping rank-1 & rank-2 of the SAME 10 memories: 51 ms → 6,584 ms (Qwen3-14B)", C_RED)
    add_kpi(s, 6.76, 1.5, 2.85, 1.45, "1.6 GB/s", "Host-DRAM KV Restore", "6.7× faster than recompute, yet <10% of PCIe Gen4 BW (866 ms for 1.34 GB KV)", C_AMBER)
    add_kpi(s, 9.84, 1.5, 2.85, 1.45, "1.37 s / 508 MB", "Cold Retrieval @ 100k", "mem0-pg cold first query jumps 17× at 100k; mem0-local hits 2.48 s hot p50 @ 50k", C_BLUE)

    findings = [
        ("1. Massive Untapped Chunk-Level Locality", "Median reuse distance is just 2 turns; top 10% memories drive 55.8% of retrievals. A tiny 50-item LRU chunk-KV cache hits 60.6% (250 items: 78.3%) — vs. 0.1–1.8% for prefix caching."),
        ("2. Dynamic Ordering & Mutation Break Prefix KV", "Consecutive-turn exact prefix match is only 1.2–1.8% vs. 37–41% unordered set overlap. Swapping top-2 chunks causes 100% KV miss (129× latency jump). Additive mem0 2.2.1 has 0% mutation churn."),
        ("3. Multi-Agent Hot KV Exceeds HBM Quickly", "At 164 KB/tok (Qwen3-14B), 50 hot RAG chunks = 3.28 GB/bank: 10 concurrent agents exceed L4 (24 GB); 25 exceed H100 (80 GB) → requires tiered HBM ↔ CXL/Host DRAM ↔ NVMe KV management."),
        ("4. Write Path Dominates Across Architectures", "mem0 spends 4.5–8.5 s/turn (77% LLM busy time); Graphiti spends 16–33 s/turn (4–8 calls, 4.6% prefix hit). Even dense no-think Qwen3-14B spends 6.16 s/add (45 ms/tok)."),
        ("5. Storage Tier Resurfaces at 10^4–10^5 Scale", "At 100k memories (1.4 GB PG), mem0-pg cold p50 jumps 5.3× (429 ms, 508 MB read) and mem0-local explodes 14.5× to 2,479 ms hot p50 @ 50k. rag-pg HNSW stays flat at 10.4 ms."),
        ("6. Rigorous Self-Correction on GPU Stalls", "2×2 ablation refuted our initial CPU JSON-grammar stall hypothesis (~0 ms/tok overhead; CUDA-graph-off adds only 4.5%). Real GPU limits: decode DRAM BW (85%) & 200k lm_head (14%)."),
    ]
    for i, (t, d) in enumerate(findings):
        col = i % 2
        row = i // 2
        add_card(s, 0.6 + col * 6.2, 3.18 + row * 1.26, 5.9, 1.14, t, [d], accent=C_BLUE if col == 0 else C_TEAL, title_size=11.5, body_size=9.8)

    # ==================== SLIDE 4: METHODOLOGY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "03 · Experimental Setup & Instrumentation", "Zero-Modification Full-Stack Profiling Methodology",
               "All memory systems run unmodified; synchronized CLOCK_MONOTONIC telemetry from app spans down to CUDA kernels & hardware counters.", 4)

    add_table(s, 0.6, 1.5, 6.2, 5.2,
              ["Component", "Configuration"],
              [
                  ["GPU", "NVIDIA L4 (Ada, 58 SM, 24 GB GDDR6, 300 GB/s, 48 MB L2)"],
                  ["Primary MoE LLM", "gpt-oss-20b MXFP4 (11.3 GiB, 3.6B active, 0.8 GB KV @ 32k)"],
                  ["Dense Contrast", "Qwen3-14B Q4_K_M (9.0 GB, no-think, 5.0 GB f16 KV @ 32k)"],
                  ["Serving Stack", "llama.cpp b12559 (-c 32768 -np 2 --kv-unified --cache-ram 8192)"],
                  ["Embedder", "Qwen3-Embedding-0.6B Q8_0 (1024-d, co-located on L4)"],
                  ["Memory Systems", "rag-pg, mem0-local, mem0-pg, mem0-qdrant, Graphiti (Neo4j)"],
                  ["E2E Workloads", "LoCoMo (100 turns + 47 QA); LongMemEval-S (3 haystacks, 240t)"],
                  ["Direction A Suite", "1,201-turn locality trace; Qwen3-14B KV gap; 1k–100k DB scale"],
              ], col_widths=[1.8, 4.4], font_size=10.5)

    layers = [
        ("Layer 1 · Application & Access Spans", "Monkeypatched mem0 10-phase add(), DB drivers (psycopg, Qdrant, Neo4j), plus item-ID retrieval & mutation logs (44 µs/span)."),
        ("Layer 2 · OpenAI-Compatible Proxy", "Converts non-streaming calls to streaming upstream; measures TTFT, reasoning vs. answer decode, cache_n, and prompt_ms."),
        ("Layer 3 · System & Hardware Monitor (4 Hz)", "NVML GPU util/mem/power, per-process CPU & RSS, llama.cpp /metrics, and /proc/diskstats."),
        ("Layer 4 · CUDA Kernel Trace (nsys)", "Turns 10–12 (~19 s); FFT cross-correlation aligns kernels to proxy stages with 98.5–99.9% coverage."),
        ("Layer 5 · Hardware Counters (ncu)", "SpeedOfLight DRAM, SM, Tensor Core, L2 throughput & theoretical warp occupancy on llama-bench."),
    ]
    for i, (lt, ld) in enumerate(layers):
        add_card(s, 7.1, 1.5 + i * 1.05, 5.6, 0.94, lt, [ld], accent=C_BLUE, title_size=11, body_size=9.5)

    # ==================== SLIDE 5: DIRECTION A - ACCESS LOCALITY PARADOX ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "04 · Direction A — Access Pattern & Locality", "The Read-Path Reuse Paradox: 0.1% Prefix Hit vs. 88.8% True Token Reuse",
               "LongMemEval multi-haystack access trace (1,201 turns rag-pg; 120 turns mem0-pg) reveals extreme temporal & semantic locality missed by prefix caching.", 5)

    s.shapes.add_picture(figs["access"], Inches(0.55), Inches(1.45), width=Inches(12.2))

    add_card(s, 0.6, 5.72, 3.9, 1.25, "Extreme Temporal & Hot-Set Skew", [
        "• Median reuse distance = 2 turns (p90: 21t mem0, 86t RAG).",
        "• Top 10% memories serve 55.8% of all RAG retrievals (31.2% mem0).",
    ], accent=C_BLUE, title_size=11, body_size=9.8)
    add_card(s, 4.72, 5.72, 3.9, 1.25, "Why Standard Prefix Cache Fails", [
        "• Exact consecutive prefix match = 1.2–1.8% (actual FG hit: 0.1–1.8%).",
        "• Unordered set overlap = 37.1–41.4% (23–31× higher!).",
    ], accent=C_RED, title_size=11, body_size=9.8)
    add_card(s, 8.84, 5.72, 3.9, 1.25, "Low Mutation Churn = High KV TTL", [
        "• mem0 2.2.1 is additive (353 ADD, 0 UPDATE/DELETE → 0% hot invalidation).",
        "• Small 50-item LRU chunk-KV cache already hits 59–61% of tokens!",
    ], accent=C_TEAL, title_size=11, body_size=9.8)

    # ==================== SLIDE 6: DIRECTION A - KV REORDER & MUTATION COLLAPSE ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "05 · Direction A — Dynamic Reordering & Mutation Collapse", "Why Naive Prefix Caching Collapses (129×) on Agent Memory Reads",
               "Controlled L4 microbenchmark (Qwen3-14B, 10 retrieved memory chunks totaling 4k / 8k tokens, unseen order rep0).", 6)

    s.shapes.add_picture(figs["kv_gap"], Inches(0.75), Inches(1.42), width=Inches(11.8))

    add_card(s, 0.6, 5.68, 5.95, 1.3, "1. Order-Sensitivity Breaks LMCache / Prefix Reuse", [
        "• Swapping ONLY rank-1 and rank-2 of the identical 10 memories drops cache_n from 8,221 → 0, inflating latency 129× (51 ms → 6,584 ms).",
        "• Motivates position-independent chunk KV caching (CacheBlend / RoPE re-indexing) or canonical ID-sorted memory prompt layout!",
    ], accent=C_RED, title_size=11.5, body_size=10)
    add_card(s, 6.78, 5.68, 5.95, 1.3, "2. Semantic Mutation Blast Radius Depends on Rank", [
        "• Mutating 1 memory at rank-1 invalidates 100% of KV (6,631 ms); rank-6 invalidates 50% (3,894 ms); rank-10 only 10% (748 ms).",
        "• Placing stable/hot memories (e.g., Mental Models) at the front & volatile turns at the tail minimizes invalidation blast radius.",
    ], accent=C_BLUE, title_size=11.5, body_size=10)

    # ==================== SLIDE 7: DIRECTION A - STORAGE SCALING & MULTI-BANK KV ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "06 · Direction A — Large-Scale Storage & Multi-Agent KV Capacity", "At 10k–100k Scale: Storage Tier & Multi-Bank KV Footprint Resurface",
               "Left: Real 1k → 100k retrieval scaling on L4 VM (1.4 GB PG). Right: Projected hot KV working set across 1–1,000 concurrent agent banks.", 7)

    s.shapes.add_picture(figs["scale"], Inches(0.55), Inches(1.45), width=Inches(12.2))

    add_card(s, 0.6, 5.72, 6.0, 1.25, "Storage Tiering Lessons (1k → 100k Memories)", [
        "• mem0-local (embedded Qdrant) explodes 14.5×: 171 ms → 2,479 ms hot p50 @ 50k (p95 3.36 s).",
        "• mem0-pg cold first query hits 1,374 ms (cold p50 429 ms, 508 MB read) @ 100k vs. rag-pg HNSW flat at 10.4 ms hot / 14.0 ms cold.",
    ], accent=C_AMBER, title_size=11, body_size=9.8)
    add_card(s, 6.8, 5.72, 5.9, 1.25, "Why Multi-Agent KV Must Span HBM ↔ CXL/DRAM ↔ NVMe", [
        "• On Qwen3-14B (164 KB/tok), just 50 hot RAG chunks/bank = 3.28 GB KV.",
        "• >8 banks exceed L4 (24 GB), >25 exceed H100 (80 GB), >150 exceed 512 GB DRAM → requires hierarchical KV placement!",
    ], accent=C_BLUE, title_size=11, body_size=9.8)

    # ==================== SLIDE 8: KV MEMORY HIERARCHY MICROBENCHMARK ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "07 · Direction A — Physical KV Tier Restore Latency", "VRAM vs. Host DRAM vs. SSD vs. Recompute (Dense 14B vs. MoE 20B)",
               "Measured restore latency on L4 (bench/kv_tier_bench.py). Host-DRAM restore beats recompute by 6.7×, yet achieves <10% of PCIe Gen4 BW.", 8)

    add_table(s, 0.6, 1.5, 12.1, 3.05,
              ["Model / Prefix L", "KV Size", "Recompute", "VRAM Hit", "Host RAM (8G)", "RAM (0)", "SSD Cold / Warm*", "SSD Save"],
              [
                  ["Qwen3-14B · 1,024", "168 MB", "619 ms", "41 ms", "145 ms", "638 ms", "139 / 125 ms", "257 ms"],
                  ["Qwen3-14B · 4,096", "671 MB", "2,712 ms", "44 ms", "456 ms", "2,697 ms", "442 / 362 ms", "719 ms"],
                  ["Qwen3-14B · 8,192 (mem0)", "1,342 MB", "5,821 ms", "50 ms (117×)", "866 ms (6.7×)", "5,838 ms", "830 / 706 ms", "1,380 ms"],
                  ["Qwen3-14B · 12,288", "2,013 MB", "9,512 ms", "55 ms (173×)", "1,272 ms (7.5×)", "9,479 ms", "1,157 / 949 ms", "4,937 ms"],
                  ["gpt-oss-20b · 8,192 (MoE)", "214 MB", "2,497 ms", "22 ms (112×)", "152 ms (16.4×)", "2,565 ms", "142 / 117 ms", "—"],
              ], col_widths=[2.4, 1.1, 1.25, 1.45, 1.55, 1.15, 1.75, 1.45], font_size=10.5, hi_rows=[2])

    add_card(s, 0.6, 4.82, 5.9, 2.05, "Hardware Bottleneck: Copy Path Stuck at ~1.6 GB/s", [
        "• Moving 2.01 GB KV from Host DRAM → L4 GPU takes 1.27 s = 1.6 GB/s (<10% of PCIe Gen4 x16 ~16–25 GB/s).",
        "• Root cause: unpinned host memory / per-layer synchronous copy in llama.cpp.",
        "• Opportunity: Pinned async DMA + layer-wise pipelined prefetch can cut 8k restore from 866 ms → <100 ms!",
    ], accent=C_RED, title_size=12, body_size=10.5)

    add_card(s, 6.8, 4.82, 5.9, 2.05, "SSD Tier Tradeoff: Fast Restore, Slow Save (0.4–0.6 GB/s)", [
        "• Saving a 12k KV state to disk takes 4.94 s (~0.4 GB/s) — too slow for per-turn writes.",
        "• Ideal use: Persist read-mostly static memory-extraction prefixes & consolidated Mental Models/Observations on NVMe; stream back on session resume.",
        "• *Colab overlayfs caveat: SSD cold-read block counts unverified; true NVMe validation planned on native Linux.",
    ], accent=C_BLUE, title_size=12, body_size=10.5)

    # ==================== SLIDE 9: CROSS-ARCHITECTURE WRITE DOMINANCE ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "08 · Cross-Architecture Characterization", "Write-Path Dominance Across RAG, mem0, and Graphiti",
               "Write-path LLM work dominates all LLM-curated memory systems, but KV-cacheability bifurcates sharply (mem0 91% vs. Graphiti 4.6%).", 9)

    s.shapes.add_picture(figs["arch_kv"], Inches(0.55), Inches(1.42), width=Inches(12.2))

    add_table(s, 0.6, 5.58, 12.1, 1.4,
              ["Architecture (L4)", "Write Wall", "Write p95", "LLM Calls", "Prompt Tok", "Write Prefix Hit", "FG Read Hit", "DB Time"],
              [
                  ["rag-pg (raw chunks)", "0.02 s", "0.03 s", "0.0", "0", "—", "0.1–1.8%", "10 ms"],
                  ["mem0-pg (fact list)", "4.63 s", "9.51 s", "1.0", "8,469", "90.6%", "0.2–1.6%", "45 ms"],
                  ["Graphiti (temporal KG, LoCoMo)", "16.04 s", "61.57 s", "4.11", "8,132", "4.6%", "1.4%", "276 ms"],
                  ["Graphiti (LME 60t)", "32.58 s", "—", "8.02", "24,077", "4.8%", "0.5%", "522 ms"],
              ], col_widths=[3.1, 1.15, 1.15, 1.15, 1.25, 1.5, 1.4, 1.4], font_size=10, hi_rows=[2])

    # ==================== SLIDE 10: INSIDE MEM0.ADD (10 PHASES) ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "09 · Pipeline Anatomy", "Inside mem0.add: 97% Is One LLM Call; Backend Diverges on Entity Lookup",
               "10-phase instrumentation of _add_to_vector_store on LoCoMo (100t) and LongMemEval-S (3 haystacks, 205–242t).", 10)

    add_table(s, 0.6, 1.5, 7.6, 5.25,
              ["Phase (mean ms)", "local (LoCoMo)", "local (LME)", "pg (LME)", "qdrant (LME)"],
              [
                  ["1. context (recent msgs)", "0.2", "0.2", "0.2", "0.2"],
                  ["2. retrieve_existing", "22.2", "55.0", "46.0", "41.4"],
                  ["3. llm_extract (1 call)", "4,373", "7,677", "7,828", "7,446"],
                  ["4. embed_new", "19.0", "41.2", "41.5", "40.8"],
                  ["5. lemmatize_dedup (spaCy)", "7.3", "20.1", "18.6", "18.2"],
                  ["6. persist (vec + hist)", "17.3", "33.7", "42.8", "14.7"],
                  ["7. entity_ner", "10.7", "22.3", "22.5", "21.8"],
                  ["8. entity_embed", "22.4", "100.7", "105.0", "101.4"],
                  ["9. entity_lookup", "10.5", "446.9", "165.3", "43.2"],
                  ["10. entity_write", "26.1", "121.7", "130.8", "26.2"],
                  ["Total add()", "4,509", "8,519", "8,401", "7,754"],
              ], col_widths=[2.6, 1.3, 1.25, 1.2, 1.25], font_size=10, hi_rows=[2, 8, 10])

    add_card(s, 8.45, 1.5, 4.25, 2.5, "Why llm_extract Dominates (90–97%)", [
        "• 8.5k–9.1k prompt hits 91% prefix cache → prefill+queue is only 0.33 s.",
        "• Decode takes 3.9–6.9 s: on gpt-oss-20b, 75% is reasoning tokens (188–244 tok = 2.9–4.1 s) vs. 64–168 JSON tokens (1.0–2.8 s).",
    ], accent=C_BLUE, title_size=12, body_size=10.5)

    add_card(s, 8.45, 4.25, 4.25, 2.5, "Non-LLM Divergence on LME (10.3×)", [
        "• On LoCoMo, phases 1–2 & 4–10 total just 135 ms.",
        "• On LME (240 turns), entity_lookup diverges 10.3×: mem0-local 447 ms vs. mem0-pg 165 ms vs. mem0-qdrant 43 ms.",
        "• Matches our 1k–100k scaling finding: embedded Python Qdrant does linear scans.",
    ], accent=C_AMBER, title_size=12, body_size=10.5)

    # ==================== SLIDE 11: DENSE QWEN3-14B & PREFIX SENSITIVITY ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "10 · Dense Non-Reasoning Model (Qwen3-14B)", "No Reasoning Doesn't Fix Writes; Prefix Miss Slows Foreground 2.5×",
               "LoCoMo 50 turns, async (think=5 s), Qwen3-14B Q4_K_M (enable_thinking=false, f16 KV ~5 GB @ 32k).", 11)

    add_table(s, 0.6, 1.55, 12.1, 2.5,
              ["Configuration (L4, Async LoCoMo)", "User Wait", "Agent ms/tok", "Add Wall", "Add Prefill+Q", "Add Decode", "Out Tok", "Prefix Hit", "Lag p50/Max"],
              [
                  ["q14b · rag-pg (base)", "2.39 s", "36.8", "0.02 s", "—", "—", "—", "—", "0.02 / 0.03 s"],
                  ["q14b · mem0-pg (base)", "2.32 s", "39.9", "6.16 s", "0.73 s", "5.09 s", "110", "90.5%", "6.4 / 9.9 s"],
                  ["q14b · mem0-pg (no prefix cache)", "5.94 s", "98.8", "12.47 s", "6.73 s", "5.53 s", "124", "0.0%", "16.9 / 86.9 s"],
                  ["ref: gpt-oss-20b · mem0-pg", "1.39 s", "14.4", "4.63 s", "0.35 s", "~4.0 s", "~250", "91.0%", "4.4 / 23.4 s"],
              ], col_widths=[2.9, 1.05, 1.15, 1.05, 1.25, 1.15, 0.95, 1.1, 1.5], font_size=10, hi_rows=[2])

    add_card(s, 0.6, 4.35, 5.9, 2.4, "1. Removing Reasoning ≠ Cheap Writes", [
        "• Qwen3-14B emits <50% the tokens (110 vs. 250), but dense 14B decode costs 45 ms/tok (vs. MoE 14 ms/tok).",
        "• Result: 6.16 s/add — slower than gpt-oss-20b (4.63 s). Write cost = output_tokens × bandwidth_cost/tok.",
    ], accent=C_BLUE, title_size=12, body_size=10.5)

    add_card(s, 6.8, 4.35, 5.9, 2.4, "2. Prefix Miss Causes 2.5× Cross-Stream Stall", [
        "• Losing prefix cache inflates write prefill 9.2× (0.73 → 6.73 s) and doubles add() to 12.5 s (max lag 86.9 s).",
        "• Background 8.7k prefill stalls co-batched foreground decode 2.5× (39.9 → 98.8 ms/tok; user wait 2.32 → 5.94 s).",
        "• Note: 2 tight-ctx (9216, -np 2) runs were excluded after KV overflow truncated 56–70% of overlapping streams.",
    ], accent=C_RED, title_size=12, body_size=10.5)

    # ==================== SLIDE 12: GPU KERNELS & NCU ROOFLINE ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "11 · GPU Microarchitecture (nsys + ncu)", "Decode Saturates DRAM BW (85%); Prefill Is Occupancy-Capped (16.7%)",
               "nsys 3-turn window on mem0-local (13.9 s kernel time, 640k launches) + ncu SpeedOfLight counters on L4.", 12)

    add_table(s, 0.6, 1.5, 5.85, 3.6,
              ["Top CUDA Kernels (nsys)", "Role", "Total", "Mean"],
              [
                  ["mul_mat_vec_q<MXFP4>", "MoE decode", "4,305 ms", "111 µs"],
                  ["mul_mat_vec_q<Q8_0> (f)", "Attn proj", "2,368 ms", "31 µs"],
                  ["mul_mat_vec_q<Q8_0>", "200k lm_head", "1,964 ms", "2,410 µs"],
                  ["mul_mat_vec_q_moe", "Batch-2 MoE", "961 ms", "213 µs"],
                  ["flash_attn_ext_f16", "Attn (8k ctx)", "858 ms", "40 µs"],
                  ["mul_mat_q<MXFP4>", "MoE prefill", "533 ms", "1,288 µs"],
              ], col_widths=[2.45, 1.25, 1.1, 1.05], font_size=10, hi_rows=[2])

    add_table(s, 6.7, 1.5, 6.0, 3.6,
              ["ncu SpeedOfLight (% Peak)", "DRAM", "SM", "Tensor", "Warp"],
              [
                  ["Dec: MXFP4 (52% time)", "85.1%", "63.9%", "0%", "83%"],
                  ["Dec: Q8_0 (29% time)", "67.6%", "28.8%", "0%", "75%"],
                  ["Dec: quantize_q8_1 (6%)", "1.7%", "1.6%", "0%", "100%"],
                  ["Pref: MXFP4 (74% time)", "25.5%", "55.3%", "28.3%", "16.7%"],
                  ["Pref: Q8_0 (14% time)", "17.0%", "41–52%", "28–36%", "16.7%"],
                  ["Pref: flash_attn (3%)", "16.3%", "38.2%", "38.2%", "16.7%"],
              ], col_widths=[2.5, 0.9, 0.85, 0.9, 0.85], font_size=10, hi_rows=[0, 3])

    add_card(s, 0.6, 5.35, 12.1, 1.5, "Microarchitectural Takeaways", [
        "• Output head surprise: 200k-vocab Q8_0 lm_head costs 2.41 ms/tok (~14% of all GPU kernel time) just to emit structured JSON schemas — prime target for vocab pruning / speculative decoding.",
        "• Single-stream decode leaves Tensor Cores at 0% while reading 2–3 GB active weights/tok @ 300 GB/s (7–10 ms floor vs. 12–14 ms measured). Batching multi-turn writes unlocks idle Tensor Cores.",
    ], accent=C_BLUE, title_size=11.5, body_size=10.5)

    # ==================== SLIDE 13: ABLATION REFUTING GPU STALL ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "12 · Methodological Self-Correction (2×2 Ablation)", "Refuting the '40% CPU JSON-Grammar Stall' Hypothesis",
               "Initial nsys traces showed 48–58% GPU busy during mem0 reasoning decode. Controlled 2×2 solo sync ablation on gpt-oss-20b refuted JSON grammar as the cause.", 13)

    add_table(s, 0.6, 1.55, 12.1, 2.55,
              ["Condition (mem0-pg, 20t solo sync)", "CUDA Graph", "JSON Format", "Agent ms/tok", "Mem0 Total", "Mem0 Reas / Ans", "llama CPU%", "NVML GPU%"],
              [
                  ["graph1_json1 (production)", "ON", "ON", "11.96", "13.72", "14.51 / 14.01", "98.5%", "80.4%"],
                  ["graph1_json0", "ON", "OFF", "11.94", "13.69", "14.78 / 14.06", "99.4%", "79.9%"],
                  ["graph0_json1 (nsys setup)", "OFF", "ON", "12.61", "14.25", "15.59 / 14.65", "99.4%", "79.6%"],
                  ["graph0_json0", "OFF", "OFF", "12.62", "14.32", "15.24 / 14.61", "99.3%", "80.6%"],
              ], col_widths=[3.1, 1.2, 1.25, 1.3, 1.25, 1.65, 1.15, 1.2], font_size=10.5, hi_rows=[0, 1])

    add_card(s, 0.6, 4.4, 3.85, 2.4, "1. JSON Grammar ≈ 0% Cost", [
        "• Dropping response_format changed mem0 decode by 0.03 ms/tok (13.72 vs. 13.69 ms/tok).",
        "• CPU grammar FSM is NOT stalling GPU decode.",
    ], accent=C_RED, title_size=11.5, body_size=10.2)

    add_card(s, 4.72, 4.4, 3.85, 2.4, "2. CUDA Graph OFF = +4.5%", [
        "• Disabling CUDA graphs adds only ~0.6 ms/tok (13.7 → 14.3 ms/tok).",
        "• Cannot explain a 40% stall; likely an nsys trace attribution artifact.",
    ], accent=C_AMBER, title_size=11.5, body_size=10.2)

    add_card(s, 8.85, 4.4, 3.85, 2.4, "3. 1.7 ms/tok = KV Depth", [
        "• mem0 (8.5k ctx: 13.7 ms/tok) vs. agent (0.6k ctx: 12.0 ms/tok) matches llama-bench (83.4 → 72.7 tok/s across 0–16k ctx).",
        "• Saved us from optimizing a phantom bottleneck!",
    ], accent=C_TEAL, title_size=11.5, body_size=10.2)

    # ==================== SLIDE 14: SCOPE, HINDSIGHT STATUS & CAVEATS ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "13 · Scope Boundaries, Hindsight Status & Caveats", "Transparent Limitations & Next Profiling Target (Hindsight)",
               "Clearly delineating what is proven on L4 cloud VM vs. what requires external Postgres / native NVMe in Phase 2.", 14)

    add_card(s, 0.6, 1.55, 5.95, 2.55, "Hindsight (4-Tier Logical Memory) — Next Immediate Run", [
        "• Hindsight (arXiv:2512.12818, 83.6% LongMemEval @ 20B) explicitly implements a 4-tier logical hierarchy (Mental Models → Observations w/ staleness → World Facts → Experience Facts) + TEMPR 4-way retrieval + reflect().",
        "• On Colab, embedded pg0 refused initdb as root; pointing HINDSIGHT_API_DATABASE_URL to our existing Postgres 16 + pgvector service resolves this cleanly in ~15 min.",
    ], accent=C_BLUE, title_size=12, body_size=10.2)

    add_card(s, 6.78, 1.55, 5.95, 2.55, "Why Hindsight Completes the Direction A Story", [
        "• Unlike additive mem0 2.2.1 (0% mutation churn), Hindsight actively invalidates & re-synthesizes Observations when superseding facts arrive.",
        "• Will quantify semantic write amplification, cross-tier hit rates, and up-to-40k-token recall context reuse.",
    ], accent=C_TEAL, title_size=12, body_size=10.2)

    add_card(s, 0.6, 4.35, 12.1, 2.45, "Methodological Caveats & Boundaries", [
        "• Cloud VM OverlayFS: drop_caches is read-only; SSD cold-read latencies in kv_tier_bench and l5_scale reflect fadvise eviction on overlayfs (true NVMe cold-read/fsync validation belongs on native Linux).",
        "• Single-Card Contention vs. Distributed Serving: Async FG/BG contention (+17–45%) and queue staleness (188 s LME) apply to single-GPU edge/local deployments; distributed deployments face heterogeneous disaggregation & KV-tiering TCO instead.",
        "• Synthetic ncu & Single Runs: ncu ran on llama-bench (ctx=0); runs are n=1; QA scores (LoCoMo 47q: 51–60%) are reference-only.",
    ], accent=C_AMBER, title_size=12, body_size=10.2)

    # ==================== SLIDE 15: HARDWARE & SYSTEMS RESEARCH ROADMAP ====================
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "14 · Research Roadmap (For Advisor Discussion)", "Designing a Semantic-Aware Memory Hierarchy for LLM Agents",
               "Four concrete systems & architecture research directions grounded directly in our Direction A profiling results.", 15)

    add_card(s, 0.6, 1.55, 5.95, 2.45, "1. Position-Independent Chunk KV Tiering (HBM ↔ CXL/DRAM ↔ NVMe)", [
        "• Problem: 75–89% retrieved tokens are reused (median dist 2 turns), yet prefix caching gets 0.1–1.8% due to dynamic top-k ordering (129× swap penalty).",
        "• Design: Map hot memory chunks/observations to reusable KV pages (canonical ID ordering or CacheBlend-style RoPE recompute) managed by an LRU/LFU tier across HBM → CXL/Host DRAM → NVMe.",
    ], accent=C_BLUE, title_size=11.8, body_size=10.2)

    add_card(s, 6.78, 1.55, 5.95, 2.45, "2. High-Throughput Pinned DMA & Prefetch for KV Restore", [
        "• Problem: Current Host-DRAM → GPU KV restore runs at only 1.6 GB/s (<10% PCIe Gen4), costing 866 ms for 8k dense KV.",
        "• Design: Pinned memory pools + layer-wise async DMA overlapped with vector/graph retrieval so hot KV pages arrive in HBM before prefill begins (<100 ms target).",
    ], accent=C_RED, title_size=11.8, body_size=10.2)

    add_card(s, 0.6, 4.25, 5.95, 2.45, "3. Tier-Aware Semantic Placement & Invalidation Control", [
        "• Problem: Mutating rank-1 memory invalidates 100% of downstream prefix KV; Hindsight Observations add semantic write amplification.",
        "• Design: Place immutable/stable Mental Models & static extraction prompts in pinned front tiers; isolate volatile episodic chunks at the tail; track per-chunk KV TTL.",
    ], accent=C_TEAL, title_size=11.8, body_size=10.2)

    add_card(s, 6.78, 4.25, 5.95, 2.45, "4. Disaggregated Write Path & Hybrid Retrieval Co-Design", [
        "• Problem: Write decode dominates (4.5–33 s/turn); at 100k scale, mem0-pg cold retrieval hits 1.37 s (508 MB read).",
        "• Design: Offload write extraction to batched small non-reasoning workers (vocab-pruned lm_head); co-locate hot ANN/entity index + KV pages on CXL/high-memory nodes.",
    ], accent=C_AMBER, title_size=11.8, body_size=10.2)

    for p_out in out_paths:
        os.makedirs(os.path.dirname(os.path.abspath(p_out)), exist_ok=True)
        prs.save(p_out)
        print("Saved PPTX ->", p_out)


if __name__ == "__main__":
    figs = build_charts()
    build_deck(figs, [
        os.path.join(ROOT, "docs", "Agent_Mem_Sys_Profiling_Slides.pptx"),
        "/home/antigravity/Agent_Mem_Sys_Profiling_Slides.pptx",
    ])
