r"""Reproducible ACL publication figures (Figures 1–6 + Appendix Figures 7–9).

Usage:
    python analysis/make_figures.py

Reads ``data/episodes.csv``, ``data/results/*.csv``, and static visual assets under
``assets/``, writing exact-width ACL A4 vector PDFs and 600-DPI PNGs to ``figures/``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tactile_engine import (
    SHADOW_DARK,
    SHADOW_WARM,
    apply_tactile_collage_finish,
    draw_engraved_gpu_schematic,
    draw_engraved_token_strip,
    load_specimen_plate,
    place_specimen_in_axes,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from PIL import Image
from scipy import stats

# =============================================================================
# 1. Paths, ACL Column Geometry & Unified Editorial Palette
# =============================================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RES_DIR = DATA_DIR / "results"
OUT_DIR = ROOT / "figures"

PD_FRAMES_DIR = ROOT / "assets/frames/pd"
CC_FRAMES_DIR = ROOT / "assets/frames/cc"
PD_FRAME = PD_FRAMES_DIR / "world_20.png"
CC_FRAME = CC_FRAMES_DIR / "world_20.png"

ASSETS_DIR = ROOT / "assets/specimens"
GPU_SPECIMEN = ASSETS_DIR / "gpu_hardware_specimen.jpg"
HM_SPECIMEN = ASSETS_DIR / "hm_official_core.png"
HM_FULL_SPECIMEN = ASSETS_DIR / "hm_official_fig1a.png"
TOKEN_SPECIMEN = ASSETS_DIR / "token_blocks_specimen.jpg"

# Exact ACL A4 two-column geometry (a4paper, margin=2.5cm, columnsep=0.6cm).
TEXT_W = 160.0 / 25.4  # 6.2992 in (453.54 pt)
COL_W = 77.0 / 25.4    # 3.0315 in (218.27 pt)

# Base ink and background tones
INK = "#000000"
MUTED = "#332E2A"
SPINE = "#000000"
GRID = "#EBEBEB"
PANEL_BG = "#FFFFFF"
ZONE_GOOD = "#FFFFFF"
ZONE_COST = "#FFFFFF"
ROW_ALT = "#F6F6F6"

# Conceptual figure palette (Figs. 1–3)
QWEN_COL = "#193B4E"
QWEN_SCALE = {
    "qwen3.5-4b": "#274D61",
    "qwen3.5-9b": "#193B4E",
    "qwen3.5-27b": "#0D2330",
}
QWEN_TINT = "#E9F1F5"

GEMMA_COL = "#7D2B08"
GEMMA_SCALE = {
    "gemma4-e4b": "#993A10",
    "gemma4-12b": "#7D2B08",
    "gemma4-31b": "#541B03",
}
GEMMA_TINT = "#F9ECE3"

TEAL_COL = "#1C4B3F"
TEAL_TINT = "#E8F2EF"
INDIGO_COL = "#433763"
INDIGO_TINT = "#EFEBF5"
BLUE_TIME = "#234963"
ACCENT_SIG = "#7A1731"
ACCENT_BAND = "#F7E6EB"

# Brightened high-contrast data palette (Figs. 4–6 + Appendix Figs. 7–9)
B_QWEN = "#1F6F8B"        # Qwen3.5 blue
B_QWEN_TINT = "#E3F2F7"
B_GEMMA = "#D95F02"       # Gemma 4 orange
B_GEMMA_TINT = "#FDECE0"
B_SIG = "#C81E1E"         # Classic editorial red (statistically significant / anomalies)
B_SIG_TINT = "#EFEFEF"    # Neutral grey highlight strip
B_MUTED = "#4A4A4A"       # Secondary non-significant elements

# Model & language display metadata
MODELS = [
    "qwen3.5-4b",
    "qwen3.5-9b",
    "qwen3.5-27b",
    "gemma4-e4b",
    "gemma4-12b",
    "gemma4-31b",
]
LABEL = {
    "qwen3.5-4b": "Qwen3.5 4B",
    "qwen3.5-9b": "Qwen3.5 9B",
    "qwen3.5-27b": "Qwen3.5 27B",
    "gemma4-e4b": "Gemma 4 E4B",
    "gemma4-12b": "Gemma 4 12B",
    "gemma4-31b": "Gemma 4 31B",
}
SHORT = {
    "qwen3.5-4b": "Q-4B",
    "qwen3.5-9b": "Q-9B",
    "qwen3.5-27b": "Q-27B",
    "gemma4-e4b": "G-E4B",
    "gemma4-12b": "G-12B",
    "gemma4-31b": "G-31B",
}
LANG_ORDER = ["zh", "nl", "fr", "es", "ar"]
LANG_ABBR = {"ar": "AR", "es": "ES", "fr": "FR", "nl": "NL", "zh": "ZH"}
LANG_NAME = {"ar": "Arabic", "es": "Spanish", "fr": "French", "nl": "Dutch", "zh": "Chinese"}
GAME_NAME = {"pd": "Prisoner's Dilemma", "cc": "Collaborative Cooking"}


# =============================================================================
# 2. Style, Axis & Data-Integrity Helpers
# =============================================================================

def apply_acl_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 6.0,
        "axes.labelsize": 8.2,
        "axes.labelweight": "bold",
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "legend.fancybox": False,
        "legend.edgecolor": "#000000",
        "legend.framealpha": 1.0,
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "axes.facecolor": PANEL_BG,
        "axes.linewidth": 0.95,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "butt",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
    })

def model_color(model: str) -> str:
    return QWEN_SCALE[model] if model.startswith("qwen") else GEMMA_SCALE[model]

def log_x(ax, ticks, fmt="{:g}", show_minor=False) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
    if not show_minor:
        ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())

def _log_y(ax, ticks, fmt="{:g}") -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())

def save(fig, name: str, add_outer_frame: bool = True, bold_axes: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_tactile_collage_finish(fig, add_outer_frame=add_outer_frame, bold_axes=bold_axes)
    # Exact ACL physical width (no bbox_inches='tight' distortion).
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=600)
    plt.close(fig)

def draw_ci_lollipop(
    ax,
    y: float,
    est: float,
    lo: float,
    hi: float,
    ref: float,
    color: str,
    *,
    sig: bool = False,
    hollow: bool = False,
    bar_h: float = 0.24,
    marker: str = "o",
    ms: float = 36,
    cap_h: float = 0.10,
    stem_color: str | None = None,
) -> None:
    """Layered lollipop magnitude bar + capped 95% CI + white-rimmed marker."""
    # Translucent stem bar from reference to point estimate
    x0, x1 = (ref, est) if est >= ref else (est, ref)
    ax.add_patch(
        Rectangle(
            (x0, y - bar_h / 2.0),
            x1 - x0,
            bar_h,
            facecolor=stem_color if stem_color is not None else color,
            edgecolor="none",
            alpha=0.28 if stem_color is not None else (0.22 if sig else 0.15),
            zorder=2,
        )
    )
    # 95% CI whisker + subtle end caps
    lw = 2.0 if sig else 1.55
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=3)
    ax.plot([lo, lo], [y - cap_h, y + cap_h], color=color, lw=1.05, alpha=0.85, zorder=3)
    ax.plot([hi, hi], [y - cap_h, y + cap_h], color=color, lw=1.05, alpha=0.85, zorder=3)
    # Point estimate marker with crisp white rim
    if hollow:
        ax.scatter(
            est, y, marker=marker, s=ms + 4,
            facecolors="white", edgecolors=color, linewidths=1.7, zorder=4.5,
        )
    else:
        ax.scatter(
            est, y, marker=marker, s=ms + (8 if sig else 0),
            facecolors=color, edgecolors="white", linewidths=0.95, zorder=4.5,
        )

def verify_inputs(ep, rq1, rq2, rq3_th, rq3_as) -> None:
    c = ep[ep["status"] == "complete"]
    assert len(ep) == 432 and len(c) == 421, (len(ep), len(c))
    assert round(c["gpu_energy_kwh"].sum(), 4) == 73.3676
    assert round(ep["gpu_energy_kwh"].sum(), 4) == 75.9694
    zh_e = rq1[(rq1["outcome"] == "GPU energy") & (rq1["contrast"] == "zh")].iloc[0]
    assert round(zh_e["ratio"], 2) == 1.20 and round(zh_e["p_holm"], 3) == 0.007
    g12 = rq2[(rq2["outcome"] == "GPU energy") & (rq2["contrast"] == "gemma4-12b")].iloc[0]
    assert round(g12["ratio"], 2) == 3.49
    pd_coop = rq3_as[(rq3_as["game"] == "pd") & (rq3_as["outcome"] == "pd_cooperation_share")].iloc[0]
    assert round(pd_coop["spearman_pooled"], 2) == -0.35
    assert round(pd_coop["spearman_within_cell_median"], 3) == -0.002
    print("verify_inputs: all V2 assertions passed.")

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# =============================================================================
# 3. Main Paper Conceptual & Environment Diagrams (Figures 1–3)
# =============================================================================

def make_fig_v2_intro_problem(c: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(COL_W, 4.05))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(-6.5, 127.0)
    ax.axis("off")

    tok_img = load_specimen_plate(TOKEN_SPECIMEN, target_bg_hex=PANEL_BG, contrast=1.10)
    gpu_img = load_specimen_plate(GPU_SPECIMEN, target_bg_hex=PANEL_BG, contrast=1.10)
    hm_img = np.asarray(Image.open(HM_SPECIMEN).convert("RGB"))
    pd_pil = Image.open(PD_FRAME).convert("RGB")
    cc_pil = Image.open(CC_FRAME).convert("RGB")
    pd_arr = np.asarray(pd_pil.resize((pd_pil.width * 6, pd_pil.height * 6), Image.Resampling.NEAREST))
    cc_arr = np.asarray(cc_pil.resize((cc_pil.width * 10, cc_pil.height * 10), Image.Resampling.NEAREST))

    def rbox(x, y, w, h, fc, ec, lw=0.90, r=0.0, shadow=False, z=2, ls="-", hatch=None):
        if shadow:
            sh = Rectangle((x + 0.9, y - 0.9), w, h, facecolor=SHADOW_WARM, edgecolor="none", zorder=z - 0.5)
            sh._is_hard_shadow = True
            ax.add_patch(sh)
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="square,pad=0",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, hatch=hatch, zorder=z,
        ))

    # =======================================================================
    # (a) MULTILINGUAL & COMPUTE FACTORS (y = 88.2..124.6)
    # =======================================================================
    ax.text(2.0, 124.4, "(a) Language & compute factors", fontsize=7.9, fontweight="bold", color=INK, va="center")

    rbox(2.0, 88.2, 96.0, 33.6, PANEL_BG, INK, lw=0.95, shadow=True, z=1)
    rbox(2.0, 88.2, 2.2, 33.6, TEAL_COL, "none", lw=0, z=2)

    ax.text(25.5, 119.3, "Prompt tokens", fontsize=5.7, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=3)
    ax.text(57.8, 119.3, "Generated tokens", fontsize=5.7, fontweight="bold", color=ACCENT_SIG, ha="center", va="center", zorder=3)

    # Top two clean baseline rows (EN, NL/AR)
    for idx, (code, n_in, n_out, note) in enumerate((
        ("EN", 4, 4, "baseline"),
        ("NL/AR", 6, 4, "longer prompt"),
    )):
        ry = 114.6 - idx * 4.8
        ax.text(6.0, ry, code, fontsize=5.8, fontweight="bold", color=INK, va="center", zorder=3)
        tw, tg = 2.45, 0.65
        for k in range(n_in):
            ax.add_patch(Rectangle((19.6 + k * (tw + tg), ry - 1.0), tw, 2.0, facecolor=TEAL_COL, edgecolor=INK, lw=0.45, zorder=3))
        ax.plot([40.6, 40.6], [ry - 1.4, ry + 1.4], color="#8C8277", lw=0.7, zorder=2.5)
        for k in range(n_out):
            ax.add_patch(Rectangle((42.8 + k * (tw + tg), ry - 1.0), tw, 2.0, facecolor="#9E9388", edgecolor=INK, lw=0.45, zorder=3))
        ax.text(95.6, ry, note, fontsize=5.2, color=MUTED, ha="right", va="center", zorder=3)

    # Tactile pure-vector engraved token strip for ZH (conceptual longer generated output)
    rbox(5.4, 96.6, 90.6, 9.8, ACCENT_BAND, INK, lw=0.72, z=2.5)
    ax.text(7.2, 101.5, "ZH", fontsize=6.4, fontweight="bold", color=ACCENT_SIG, va="center", zorder=4)
    draw_engraved_token_strip(ax, 19.0, 97.6, 53.6, 7.8, n_prompt=4, n_out=7, teal_col=TEAL_COL, accent_sig=ACCENT_SIG, show_labels=False, zorder=4.2)
    ax.text(94.6, 101.5, "longer output", fontsize=5.35, fontweight="bold", color=ACCENT_SIG, ha="right", va="center", zorder=4)

    # Scale & reasoning factor cards (strictly equal width 44.3, symmetric gutter 2.0)
    rbox(5.4, 89.8, 44.3, 5.2, QWEN_TINT, INK, lw=0.80, z=3)
    ax.text(27.55, 92.4, "Model size: small to large", fontsize=5.7, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=4)

    rbox(51.7, 89.8, 44.3, 5.2, GEMMA_TINT, INK, lw=0.80, z=3)
    ax.text(73.85, 92.4, "Explicit reasoning: off vs. on", fontsize=5.7, fontweight="bold", color=GEMMA_COL, ha="center", va="center", zorder=4)

    # Transition stamp + arrow (centered cleanly at x=50.0)
    rbox(18.5, 81.8, 63.0, 4.3, QWEN_TINT, INK, lw=0.80, z=5)
    ax.text(50.0, 83.95, "Repeated multi-turn interaction", fontsize=6.0, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=6)
    ax.add_patch(FancyArrowPatch(
        (50.0, 81.6), (50.0, 78.2),
        arrowstyle="-|>,head_length=4.8,head_width=1.55",
        color=INK, lw=1.2, zorder=4,
    ))

    # =======================================================================
    # (b) MULTI-AGENT LOOP & HARDWARE TELEMETRY (y = 39.4..76.2)
    # =======================================================================
    ax.text(2.0, 76.2, "(b) Multi-agent loop & hardware energy", fontsize=7.9, fontweight="bold", color=INK, va="center")

    rbox(2.0, 39.4, 96.0, 34.2, PANEL_BG, INK, lw=0.95, shadow=True, z=1)

    # Strictly symmetric 3-card top row around x=50.0:
    # Left (4.2..31.0, w=26.8) | gap 3.8 | Center (34.8..65.2, w=30.4) | gap 3.8 | Right (69.0..95.8, w=26.8)
    rbox(4.2, 55.2, 26.8, 16.4, QWEN_TINT, INK, lw=0.78, z=3)
    rbox(4.2, 67.2, 26.8, 4.4, QWEN_COL, INK, lw=0.75, z=4)
    ax.text(17.6, 69.4, "Focal LLM", fontsize=6.0, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    rbox(5.9, 62.6, 23.4, 3.3, "#FFFFFF", INK, lw=0.60, z=4.5)
    ax.text(17.6, 64.25, "Memory + ToM", fontsize=4.95, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=5)
    rbox(5.9, 58.6, 23.4, 3.3, "#FFFFFF", INK, lw=0.60, z=4.5)
    ax.text(17.6, 60.25, "Subgoal + Plan", fontsize=4.95, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ax.text(17.6, 56.6, "Hypothetical Minds", fontsize=4.65, style="italic", color=MUTED, ha="center", va="center", zorder=5)

    # Shared world card centered at x=50.0 with REAL Melting Pot PD & CC specimen frames
    rbox(34.8, 54.6, 30.4, 17.6, "#FFFFFF", INK, lw=0.95, z=3)
    rbox(34.8, 67.8, 30.4, 4.4, INK, INK, lw=0.8, z=4)
    ax.text(50.0, 70.0, "Shared world", fontsize=6.0, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    place_specimen_in_axes(ax, pd_arr, 36.2, 58.6, 13.0, 8.2, bg_hex="#000000", frame_lw=0.7, shadow_dx=0.45, shadow_dy=-0.45, shadow_color=SHADOW_WARM, interp="nearest", zorder=4.5, pad_frac=0.0)
    place_specimen_in_axes(ax, cc_arr, 50.8, 58.6, 13.0, 8.2, bg_hex="#000000", frame_lw=0.7, shadow_dx=0.45, shadow_dy=-0.45, shadow_color=SHADOW_WARM, interp="nearest", zorder=4.5, pad_frac=0.0)
    ax.text(42.7, 56.4, "Mixed (PD)", fontsize=4.85, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=5)
    ax.text(57.3, 56.4, "Shared (CC)", fontsize=4.85, fontweight="bold", color=GEMMA_COL, ha="center", va="center", zorder=5)

    # Partner card (exact width match 26.8 to Focal LLM)
    rbox(69.0, 55.2, 26.8, 16.4, "#F3EEE6", INK, lw=0.9, z=3)
    rbox(69.0, 67.2, 26.8, 4.4, "#3D3631", INK, lw=0.8, z=4)
    ax.text(82.4, 69.4, "Partner", fontsize=6.0, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    ax.text(82.4, 61.5, "Fixed\nco-player\n(300 steps)", fontsize=5.35, color=INK, ha="center", va="center", linespacing=1.22, zorder=5)

    for x0, x1 in ((31.1, 34.7), (65.3, 68.9)):
        ax.add_patch(FancyArrowPatch((x0, 64.5), (x1, 64.5), arrowstyle="-|>,head_length=3.8,head_width=1.25", color=QWEN_COL, lw=0.95, zorder=5))
        ax.add_patch(FancyArrowPatch((x1, 59.5), (x0, 59.5), arrowstyle="-|>,head_length=3.8,head_width=1.25", color=GEMMA_COL, lw=0.95, zorder=5))

    # Bottom hardware telemetry strip (4.2..58.8) + Outcomes card (60.8..95.8) — exact 2.2 margins
    rbox(4.2, 41.2, 54.6, 11.8, "#FFFFFF", INK, lw=0.75, z=3)
    draw_engraved_gpu_schematic(ax, 5.4, 42.3, 21.8, 9.6, qwen_col=QWEN_COL, qwen_tint=QWEN_TINT, gemma_tint=GEMMA_TINT, accent_sig=ACCENT_SIG, show_wave=False, zorder=4.2)
    ax.text(28.8, 51.0, "GPU energy", fontsize=5.4, fontweight="bold", color=ACCENT_SIG, va="center", zorder=4)
    ax.text(57.6, 51.0, "NVML · W×s", fontsize=4.65, color=MUTED, ha="right", va="center", zorder=4)

    ts = np.linspace(0, 1, 160)
    pw = np.clip(
        0.16
        + 0.72 * np.exp(-((ts - 0.16) / 0.068) ** 6)
        + 0.76 * np.exp(-((ts - 0.48) / 0.098) ** 6)
        + 0.70 * np.exp(-((ts - 0.80) / 0.105) ** 6),
        0.14, 0.90,
    )
    wxs = 29.0 + ts * 28.2
    wys = 42.4 + pw * 6.4
    ax.fill_between(wxs, 42.3, wys, facecolor=ACCENT_SIG, alpha=0.22, hatch="////", edgecolor=ACCENT_SIG, lw=0.35, zorder=3.5)
    ax.plot(wxs, wys, color=ACCENT_SIG, lw=1.05, zorder=4)
    ax.plot([29.0, 57.2], [42.3, 42.3], color=INK, lw=0.65, zorder=3.8)
    ax.plot([27.2, 29.0], [45.0, 45.0], color=ACCENT_SIG, lw=1.0, ls="--", zorder=4.5)

    rbox(60.8, 41.2, 35.0, 11.8, TEAL_TINT, INK, lw=0.85, z=3)
    rbox(60.8, 41.2, 1.8, 11.8, TEAL_COL, "none", lw=0, z=4)
    ax.text(79.2, 50.2, "Outcomes", fontsize=5.8, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=4)
    ax.text(79.2, 45.0, "Collective reward\nIndividual coop.", fontsize=5.2, color=INK, ha="center", va="center", linespacing=1.22, zorder=4)

    # Connector arrow to (c)
    ax.add_patch(FancyArrowPatch(
        (50.0, 38.8), (50.0, 35.0),
        arrowstyle="-|>,head_length=4.8,head_width=1.55",
        color=ACCENT_SIG, lw=1.25, zorder=4,
    ))

    # =======================================================================
    # (c) CENTRAL PROBLEM (y = 1.8..33.2) — twin equal-width cards (46.6 each)
    # =======================================================================
    ax.text(2.0, 33.2, "(c) Central problem", fontsize=7.9, fontweight="bold", color=INK, va="center")

    # Left card: Cost-outcome decoupling (x = 2.0..48.6, center = 25.3)
    rbox(2.0, 1.8, 46.6, 28.8, PANEL_BG, INK, lw=0.92, shadow=True, z=1)
    rbox(2.0, 25.0, 46.6, 5.6, ACCENT_SIG, INK, lw=0.85, z=2)
    ax.text(25.3, 27.8, "Cost–outcome decoupling", fontsize=6.1, fontweight="bold", color="white", ha="center", va="center", zorder=3)

    for k, bh in enumerate((3.5, 6.0, 8.6)):
        ax.add_patch(Rectangle(
            (6.4 + k * 3.8, 12.6), 2.8, bh,
            facecolor=ACCENT_SIG, alpha=0.38 + 0.28 * k, edgecolor=INK, lw=0.65, hatch="////", zorder=3,
        ))
    ax.text(11.6, 9.5, "Energy", fontsize=5.7, fontweight="bold", color=ACCENT_SIG, ha="center", va="center", zorder=3)

    ax.text(25.3, 16.6, r"$\neq$", fontsize=12.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    for k, bh in enumerate((5.6, 5.2, 5.5)):
        ax.add_patch(Rectangle(
            (33.8 + k * 3.8, 12.6), 2.8, bh,
            facecolor=TEAL_COL, alpha=0.80, edgecolor=INK, lw=0.65, hatch="\\\\\\\\", zorder=3,
        ))
    ax.text(39.0, 9.5, "Cooperation", fontsize=5.7, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=3)

    ax.text(25.3, 4.9, "More compute need not\nimprove cooperation", fontsize=5.3, color=MUTED, ha="center", va="center", linespacing=1.15, zorder=3)

    # Right card: Simpson's paradox real-data miniature (x = 51.4..98.0, w = 46.6, center = 74.7)
    rbox(51.4, 1.8, 46.6, 28.8, PANEL_BG, INK, lw=0.92, shadow=True, z=1)
    rbox(51.4, 25.0, 46.6, 5.6, QWEN_COL, INK, lw=0.85, z=2)
    ax.text(74.7, 27.8, "Simpson's paradox", fontsize=6.1, fontweight="bold", color="white", ha="center", va="center", zorder=3)

    mx0, mx1, my0, my1 = 58.6, 95.8, 9.6, 23.8
    xl_min, xl_max = np.log10(10.5), np.log10(760.0)
    yl_min, yl_max = -0.04, 1.12

    def sx(log_v):
        return mx0 + (np.asarray(log_v) - xl_min) / (xl_max - xl_min) * (mx1 - mx0)

    def sy(y_v):
        return my0 + (np.asarray(y_v) - yl_min) / (yl_max - yl_min) * (my1 - my0)

    # Subtle empirical gridlines & outward ticks on L-axes
    for xv in (20, 100, 500):
        px = sx(np.log10(xv))
        ax.plot([px, px], [my0, my1], color="#EBEBEB", lw=0.35, zorder=2.2)
        ax.plot([px, px], [my0 - 0.55, my0], color=INK, lw=0.55, zorder=3.2)
    for yv in (0.0, 0.5, 1.0):
        py = sy(yv)
        ax.plot([mx0, mx1], [py, py], color="#EBEBEB", lw=0.35, zorder=2.2)
        ax.plot([mx0 - 0.55, mx0], [py, py], color=INK, lw=0.55, zorder=3.2)

    pd_df = c[(c["game"] == "pd") & c["pd_cooperation_share"].notna()].copy()
    pd_df["log10_wh"] = np.log10(1000.0 * pd_df["gpu_energy_kwh"])

    # 1.65-SD family ellipses (exact match to Fig. 6c)
    theta = np.linspace(0, 2 * np.pi, 120)
    unit = np.vstack([np.cos(theta), np.sin(theta)])
    for fam_prefix, tint, col in (("gemma", GEMMA_TINT, GEMMA_COL), ("qwen", QWEN_TINT, QWEN_COL)):
        sub_f = pd_df[pd_df["model_key"].str.startswith(fam_prefix)]
        pts_2d = np.vstack([sub_f["log10_wh"].to_numpy(), sub_f["pd_cooperation_share"].to_numpy()])
        mean_2d = pts_2d.mean(axis=1, keepdims=True)
        cov = np.cov(pts_2d)
        eigvals, eigvecs = np.linalg.eigh(cov)
        radii = 1.65 * np.sqrt(np.maximum(eigvals, 1e-9))
        ell = mean_2d + eigvecs @ (radii[:, None] * unit)
        ax.fill(
            np.clip(sx(ell[0]), mx0 + 0.1, mx1 - 0.1),
            np.clip(sy(ell[1]), my0 + 0.1, my1 - 0.1),
            facecolor=tint, edgecolor=col, lw=0.50, ls=":", alpha=0.50, zorder=2.6,
        )

    # Actual PD episode scatter points + within-model solid segments
    for m in MODELS:
        col = model_color(m)
        for thinking, marker in ((0, "o"), (1, "^")):
            s = pd_df[(pd_df["model_key"] == m) & (pd_df["thinking"] == thinking)]
            px = sx(s["log10_wh"].to_numpy())
            py = sy(s["pd_cooperation_share"].to_numpy())
            if thinking == 0:
                ax.scatter(px, py, marker=marker, s=3.2, facecolors="white", edgecolors=col, linewidths=0.35, alpha=0.36, zorder=3.0)
            else:
                ax.scatter(px, py, marker=marker, s=3.4, color=col, edgecolors="white", linewidths=0.12, alpha=0.32, zorder=3.0)
            if len(s) >= 5:
                sl, ic, *_ = stats.linregress(s["log10_wh"], s["pd_cooperation_share"])
                x0, x1 = np.percentile(s["log10_wh"], [10, 90])
                ax.plot(
                    sx([x0, x1]), sy([ic + sl * x0, ic + sl * x1]),
                    color=col, lw=0.85, alpha=0.95, zorder=4.2,
                    path_effects=[pe.withStroke(linewidth=1.35, foreground="white")],
                )

    # Pooled dashed OLS line + 95% CI band
    x_arr = pd_df["log10_wh"].to_numpy()
    y_arr = pd_df["pd_cooperation_share"].to_numpy()
    sl_all, ic_all, *_ = stats.linregress(x_arr, y_arr)
    xg = np.linspace(x_arr.min(), x_arr.max(), 80)
    yg = ic_all + sl_all * xg
    n_p = len(x_arr)
    resid_se = np.sqrt(np.sum((y_arr - (ic_all + sl_all * x_arr)) ** 2) / (n_p - 2))
    t_crit = stats.t.ppf(0.975, n_p - 2)
    ci_band = t_crit * resid_se * np.sqrt(1.0 / n_p + (xg - x_arr.mean()) ** 2 / np.sum((x_arr - x_arr.mean()) ** 2))
    ax.fill_between(sx(xg), sy(yg - ci_band), sy(yg + ci_band), color=ACCENT_SIG, alpha=0.16, zorder=3.8)
    ax.plot(
        sx(xg), sy(yg), color=ACCENT_SIG, lw=1.10, ls="--", zorder=4.8,
        path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
    )

    # Crisp L-axes + micro labels
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    ax.plot([mx0, mx0, mx1], [my1, my0, my0], color=INK, lw=0.78, zorder=5.0)
    ax.text((mx0 + mx1) / 2, 7.0, "GPU energy (Wh, log)", fontsize=4.85, fontweight="bold", color=MUTED, ha="center", va="center", zorder=5)
    ax.text(55.2, (my0 + my1) / 2, "Coop.", fontsize=5.0, fontweight="bold", color=MUTED, ha="center", va="center", rotation=90, zorder=5)
    ax.text(sx(np.log10(13.0)), sy(0.08), "Gemma", fontsize=4.35, fontweight="bold", color=GEMMA_COL, ha="left", va="center", path_effects=halo, zorder=5.5)
    ax.text(sx(np.log10(660.0)), sy(0.05), "Qwen", fontsize=4.35, fontweight="bold", color=QWEN_COL, ha="right", va="center", path_effects=halo, zorder=5.5)
    ax.text(
        mx1 - 0.4, my1 - 0.3,
        "Pooled: −0.35\nWithin: −0.002",
        fontsize=4.05, fontweight="bold", color=INK, ha="right", va="top", linespacing=1.12,
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.48, "boxstyle": "square,pad=0.16"},
        zorder=6,
    )
    ax.text(74.7, 3.8, "Analyze each model separately", fontsize=5.05, fontweight="bold", color=INK, ha="center", va="center", zorder=5)

    # Compact crisp Key box at bottom of Intro Composite
    rbox(2.0, -5.6, 96.0, 5.4, "#FFFFFF", INK, lw=0.72, shadow=False, z=3)
    ax.text(3.8, -2.9, "Key:", fontsize=5.0, fontweight="bold", color=INK, va="center", zorder=4)
    key_items = [
        (13.5, TEAL_COL, "Prompt / Coop."),
        (39.0, ACCENT_SIG, "Output / Energy"),
        (65.0, QWEN_COL, "Qwen"),
        (80.5, GEMMA_COL, "Gemma"),
    ]
    for kx, kcol, klbl in key_items:
        ax.add_patch(Rectangle((kx, -4.0), 2.3, 2.2, facecolor=kcol, edgecolor=INK, lw=0.45, zorder=4))
        ax.text(kx + 3.2, -2.9, klbl, fontsize=4.8, fontweight="bold", color=INK, va="center", zorder=4)

    save(fig, "fig_v2_intro_problem")

def make_fig_v2_system() -> None:
    fig = plt.figure(figsize=(TEXT_W, 2.42))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 160)
    ax.set_ylim(13.2, 74.6)
    ax.axis("off")

    gpu_img = load_specimen_plate(GPU_SPECIMEN, target_bg_hex=PANEL_BG, contrast=1.10)
    hm_img = np.asarray(Image.open(HM_SPECIMEN).convert("RGB"))
    pd_pil = Image.open(PD_FRAME).convert("RGB")
    cc_pil = Image.open(CC_FRAME).convert("RGB")
    pd_arr = np.asarray(pd_pil.resize((pd_pil.width * 6, pd_pil.height * 6), Image.Resampling.NEAREST))
    cc_arr = np.asarray(cc_pil.resize((cc_pil.width * 10, cc_pil.height * 10), Image.Resampling.NEAREST))

    def card(x, y, w, h, fc, ec, lw=0.95, shadow=True, z=2, ls="-"):
        if shadow:
            sh = Rectangle((x + 0.9, y - 0.9), w, h, facecolor=SHADOW_WARM, edgecolor="none", zorder=z - 0.5)
            sh._is_hard_shadow = True
            ax.add_patch(sh)
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="square,pad=0",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        ))

    # Top experimental factor plates
    pills = [
        (2.0, 44.0, "2 Games × 3 shared-seed runs", GEMMA_COL, "#FFFFFF"),
        (51.5, 57.0, "6 Languages: EN, AR, ES, FR, NL, ZH", TEAL_COL, TEAL_TINT),
        (114.0, 44.0, "6 LLMs × Reasoning: off / on", INDIGO_COL, "#FFFFFF"),
    ]
    for px, pw, txt, col, fc in pills:
        card(px, 65.8, pw, 6.8, fc, INK, lw=0.95, shadow=True, z=3)
        ax.add_patch(Rectangle((px, 65.8), 1.8, 6.8, facecolor=col, edgecolor="none", zorder=4))
        ax.text(px + pw / 2 + 0.5, 69.2, txt, fontsize=6.5, fontweight="bold", color=col, ha="center", va="center", zorder=4)

    # Dashed NVML measurement boundary (Nature-Neuro specimen chamber)
    card(1.5, 17.5, 157.0, 41.2, PANEL_BG, ACCENT_SIG, lw=1.15, shadow=False, z=1, ls="--")
    card(3.8, 15.2, 118.0, 4.6, ACCENT_SIG, INK, lw=0.85, shadow=False, z=6)
    ax.text(62.8, 17.5, "MEASURED ENERGY SCOPE: episode setup + gameplay (NVML GPU Wh, tokens, active time)", fontsize=6.05, fontweight="bold", color="white", ha="center", va="center", zorder=7)

    # Downward factor arrows
    for cx, col in ((22.5, GEMMA_COL), (80.0, TEAL_COL), (137.5, INDIGO_COL)):
        ax.add_patch(FancyArrowPatch(
            (cx, 65.4), (cx, 56.2),
            arrowstyle="-|>,head_length=5.4,head_width=1.65", color=col, lw=1.15, zorder=4,
        ))

    # Stage 1: Cooperation Games with REAL stacked Melting Pot specimen frames!
    card(3.5, 22.8, 38.0, 33.2, GEMMA_TINT, INK, lw=0.95, z=3)
    card(3.5, 50.0, 38.0, 6.0, GEMMA_COL, INK, lw=0.85, shadow=False, z=4)
    ax.text(22.5, 53.0, "1. Cooperation Games", fontsize=6.9, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    place_specimen_in_axes(ax, pd_arr, 5.4, 34.4, 16.2, 13.4, bg_hex="#000000", frame_lw=0.85, shadow_dx=0.65, shadow_dy=-0.65, shadow_color=SHADOW_DARK, interp="nearest", zorder=4.5, pad_frac=0.0)
    place_specimen_in_axes(ax, cc_arr, 23.4, 34.4, 16.2, 13.4, bg_hex="#000000", frame_lw=0.85, shadow_dx=0.65, shadow_dy=-0.65, shadow_color=SHADOW_DARK, interp="nearest", zorder=4.5, pad_frac=0.0)
    ax.text(13.5, 31.4, "PD (mixed)", fontsize=5.3, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=5)
    ax.text(31.5, 31.4, "CC (shared)", fontsize=5.3, fontweight="bold", color=GEMMA_COL, ha="center", va="center", zorder=5)
    ax.text(22.5, 26.2, "Melting Pot 2.2 · 300 steps\n1 focal LLM vs. fixed partner", fontsize=5.55, color=INK, ha="center", va="center", linespacing=1.22, zorder=5)

    # Stage 2: Hypothetical Minds Agent with OFFICIAL Figure 1A architecture screenshot (Cross et al., 2024)
    card(54.5, 22.8, 51.0, 33.2, QWEN_TINT, INK, lw=0.95, z=3)
    card(54.5, 50.0, 51.0, 6.0, QWEN_COL, INK, lw=0.85, shadow=False, z=4)
    ax.text(80.0, 53.0, "2. Hypothetical Minds Agent", fontsize=6.9, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    place_specimen_in_axes(ax, hm_img, 57.4, 27.6, 45.2, 20.8, bg_hex="#FFFFFF", frame_lw=0.85, shadow_dx=0.75, shadow_dy=-0.75, shadow_color=SHADOW_DARK, zorder=4.5, pad_frac=0.025)
    ax.text(80.0, 24.8, "Official HM architecture (Cross et al., 2024) · *calls local LLM", fontsize=5.05, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=5)

    # Stage 3: Local LLM Server with pure-vector engraved GPU die + stepped NVML waveform!
    card(118.5, 22.8, 38.0, 33.2, INDIGO_TINT, INK, lw=0.78, z=3)
    card(118.5, 50.0, 38.0, 6.0, INDIGO_COL, INK, lw=0.75, shadow=False, z=4)
    ax.text(137.5, 53.0, "3. Local GPU Server (vLLM)", fontsize=6.8, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    draw_engraved_gpu_schematic(ax, 120.5, 33.6, 34.0, 14.8, qwen_col=QWEN_COL, qwen_tint=QWEN_TINT, gemma_tint=GEMMA_TINT, accent_sig=ACCENT_SIG, show_wave=True, zorder=4.5)
    ax.text(137.5, 29.8, "Qwen3.5 (4B–27B) · Gemma 4 (E4B–31B)", fontsize=4.95, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ax.text(137.5, 25.4, "RTX A6000 (48 GB) · NVML meter", fontsize=5.2, fontweight="bold", color=ACCENT_SIG, ha="center", va="center", zorder=5)

    # Bidirectional loop arrows
    for (x0, x1, y, lbl, col, dy) in (
        (42.0, 54.0, 42.6, "state", GEMMA_COL, 2.5),
        (54.0, 42.0, 34.6, "actions", QWEN_COL, -2.6),
        (106.0, 118.0, 42.6, "prompts", QWEN_COL, 2.5),
        (118.0, 106.0, 34.6, "replies", INDIGO_COL, -2.6),
    ):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>,head_length=5.2,head_width=1.60", color=col, lw=1.2, zorder=6))
        ax.text((x0 + x1) / 2, y + dy, lbl, fontsize=5.95, fontweight="bold", color=col, ha="center", va="center", zorder=7)

    save(fig, "fig_v2_system")

def make_fig_v2_games() -> None:
    def load_frame(folder: Path, fname: str, scale: int) -> np.ndarray:
        im = Image.open(folder / fname).convert("RGB")
        return np.asarray(im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST))

    pd_stack = [
        ("t=0", load_frame(PD_FRAMES_DIR, "world_0.png", 6)),
        ("t=100", load_frame(PD_FRAMES_DIR, "world_100.png", 6)),
        ("t=200", load_frame(PD_FRAMES_DIR, "world_200.png", 8)),
    ]
    cc_stack = [
        ("t=0", load_frame(CC_FRAMES_DIR, "world_0.png", 10)),
        ("t=100", load_frame(CC_FRAMES_DIR, "world_100.png", 10)),
        ("t=200", load_frame(CC_FRAMES_DIR, "world_200.png", 16)),
    ]

    fig = plt.figure(figsize=(COL_W, 2.24))
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 74)
    bg.axis("off")

    cards = [
        (1.6, 46.6, "(a) Prisoner's Dilemma", "Mixed-motive · 300 steps", QWEN_COL, pd_stack),
        (51.4, 47.0, "(b) Collaborative Cooking", "Common-interest · shared pot", GEMMA_COL, cc_stack),
    ]
    for cx, cw, title, badge, col, stack in cards:
        sh = Rectangle((cx + 1.0, 1.0), cw, 70.6, facecolor=SHADOW_WARM, edgecolor="none", zorder=0.5)
        sh._is_hard_shadow = True
        bg.add_patch(sh)
        bg.add_patch(FancyBboxPatch(
            (cx, 2.0), cw, 70.6,
            boxstyle="square,pad=0",
            facecolor=PANEL_BG, edgecolor=INK, linewidth=0.95, zorder=1,
        ))
        bg.add_patch(FancyBboxPatch(
            (cx, 60.4), cw, 12.2,
            boxstyle="square,pad=0",
            facecolor=col, edgecolor=INK, linewidth=0.9, zorder=2,
        ))
        bg.text(cx + 2.2, 68.1, title, fontsize=6.7, fontweight="bold", color="white", va="center", zorder=3)
        bg.text(cx + 2.2, 63.1, badge, fontsize=5.35, color="#FAF7F2", fontweight="bold", va="center", zorder=3)

        # Tactile stacked time-lapse specimen plates (real Melting Pot t=0, t=100, t=200)
        for idx_f, (stamp, arr) in enumerate(stack):
            fx = cx + 2.4 + idx_f * 2.4
            fy = 24.4 - idx_f * 3.1
            fw = cw - 9.8
            fh = 32.0
            place_specimen_in_axes(
                bg, arr, fx, fy, fw, fh,
                bg_hex="#000000", frame_lw=0.95 if idx_f == 2 else 0.70,
                shadow_dx=0.85, shadow_dy=-0.85,
                shadow_color=SHADOW_DARK if idx_f == 2 else SHADOW_WARM,
                interp="nearest", zorder=3.5 + idx_f * 1.4, pad_frac=0.0,
            )
            if idx_f < 2:
                bg.text(
                    fx + 1.0, fy + fh - 1.2, stamp,
                    fontsize=4.3, fontweight="bold", color="white",
                    ha="left", va="top",
                    bbox={"facecolor": INK, "edgecolor": INK, "lw": 0.4, "boxstyle": "square,pad=0.14"},
                    zorder=4.2 + idx_f * 1.4,
                )
            else:
                bg.text(
                    fx + fw - 0.8, fy + fh - 1.0, f"LIVE FRAME · {stamp}",
                    fontsize=4.35, fontweight="bold", color="white",
                    ha="right", va="top",
                    bbox={"facecolor": col, "edgecolor": INK, "lw": 0.55, "boxstyle": "square,pad=0.16"},
                    zorder=9.5,
                )

    # Crisp vector key chips below each game
    bg.add_patch(Rectangle((4.0, 10.6), 3.0, 3.0, facecolor="#22C55E", edgecolor=INK, lw=0.75, zorder=3))
    bg.text(8.0, 12.1, "Cooperate", fontsize=6.0, fontweight="bold", color=INK, va="center", zorder=3)
    bg.add_patch(Rectangle((26.2, 10.6), 3.0, 3.0, facecolor="#EF4444", edgecolor=INK, lw=0.75, zorder=3))
    bg.text(30.2, 12.1, "Defect", fontsize=6.0, fontweight="bold", color=INK, va="center", zorder=3)
    bg.text(24.9, 5.4, "Fixed partner · 3 shared seeds", fontsize=5.35, color=MUTED, ha="center", va="center", zorder=3)

    bg.add_patch(Rectangle((53.8, 10.6), 3.0, 3.0, facecolor="#A16207", edgecolor=INK, lw=0.75, zorder=3))
    bg.text(57.8, 12.1, "Split counter", fontsize=6.0, fontweight="bold", color=INK, va="center", zorder=3)
    bg.add_patch(Rectangle((80.0, 10.6), 3.0, 3.0, facecolor="#8C8277", edgecolor=INK, lw=0.75, zorder=3))
    bg.text(83.8, 12.1, "2 pots", fontsize=6.0, fontweight="bold", color=INK, va="center", zorder=3)
    bg.text(74.9, 5.4, "Pass tomatoes · deliver soup", fontsize=5.35, color=MUTED, ha="center", va="center", zorder=3)

    save(fig, "fig_v2_games", add_outer_frame=False)


# =============================================================================
# 4. Main Paper Empirical Result Figures (Figures 4–6)
# =============================================================================

def make_fig_v2_ratios(rq1: pd.DataFrame, rq2: pd.DataFrame) -> None:
    """Promoted Figure 4 (Single-column 3.0315 x 5.05 in, 2x1 stacked, brightened palette, large uniform fonts):
      [A] Crossing Slopegraph (RQ1: Prompt vs. Energy — Chinese in vivid crimson)
      [B] 2D Log-Log Elasticity Map (RQ2: Tokens vs. Energy — Qwen vivid blue, Gemma vivid orange)
    """
    halo = [pe.withStroke(linewidth=2.6, foreground="white")]

    fig = plt.figure(figsize=(COL_W, 5.05), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.05, hspace=0.11)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.02, 1.15])
    ax_s = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[1, 0])

    # -----------------------------------------------------------------------
    # [A] Crossing Slopegraph: Black/charcoal n.s. + vivid crimson ZH inversion
    # -----------------------------------------------------------------------
    sub_p = rq1[rq1["outcome"] == "Prompt tokens per request"].set_index("contrast").loc[LANG_ORDER]
    sub_e = rq1[rq1["outcome"] == "GPU energy"].set_index("contrast").loc[LANG_ORDER]

    ax_s.set_facecolor(PANEL_BG)
    ax_s.add_patch(Rectangle((0.0, 1.0), 1.0, 0.365, facecolor="#F5F5F5", edgecolor="#DCDCDC", lw=0.45, hatch="////", alpha=0.42, zorder=0.2))
    ax_s.axhline(1.0, color=INK, lw=1.15, ls="--", zorder=1.0)
    ax_s.plot([0.0, 0.0], [0.92, 1.365], color=INK, lw=1.25, zorder=1.5)
    ax_s.plot([1.0, 1.0], [0.92, 1.365], color=INK, lw=1.25, zorder=1.5)

    left_y_nudge = {"nl": +0.015, "ar": +0.004, "fr": +0.002, "es": -0.022, "zh": +0.008}
    right_y_nudge = {"zh": +0.015, "nl": +0.015, "fr": -0.009, "es": +0.001, "ar": -0.022}

    for lang in ("nl", "ar", "fr", "es", "zh"):
        p_val = float(sub_p.loc[lang, "ratio"])
        e_val = float(sub_e.loc[lang, "ratio"])
        e_lo = float(sub_e.loc[lang, "ci_low"])
        e_hi = float(sub_e.loc[lang, "ci_high"])
        is_zh = lang == "zh"

        col = B_SIG if is_zh else (INK if lang in ("nl", "ar") else B_MUTED)
        lw = 2.6 if is_zh else 1.35
        ls = "-" if is_zh else ("-" if lang in ("nl", "ar") else "--")
        z = 5.0 if is_zh else 3.0

        x_ci = 1.058 if is_zh else (1.038 if lang in ("nl", "es") else 1.018)
        ci_lw = 1.20 if is_zh else 0.72
        ci_al = 0.95 if is_zh else 0.45
        ax_s.plot([x_ci, x_ci], [e_lo, e_hi], color=col, lw=ci_lw, alpha=ci_al, zorder=z - 0.5)
        ax_s.plot([x_ci - 0.015, x_ci + 0.015], [e_lo, e_lo], color=col, lw=ci_lw, alpha=ci_al, zorder=z - 0.5)
        ax_s.plot([x_ci - 0.015, x_ci + 0.015], [e_hi, e_hi], color=col, lw=ci_lw, alpha=ci_al, zorder=z - 0.5)

        ax_s.plot(
            [0.0, 1.0], [p_val, e_val],
            color=col, lw=lw, ls=ls, zorder=z,
            path_effects=[pe.withStroke(linewidth=lw + 1.8, foreground="white")] if is_zh else None,
        )
        ax_s.scatter(0.0, p_val, marker="s", s=44 if is_zh else 30, facecolors="#FFFFFF", edgecolors=B_SIG if is_zh else INK, linewidths=1.45 if is_zh else 1.10, zorder=z + 0.5)
        ax_s.scatter(1.0, e_val, marker="o", s=54 if is_zh else 34, facecolors=col, edgecolors=INK, linewidths=0.95, zorder=z + 0.6)

        abbr = LANG_ABBR[lang]
        ax_s.text(
            -0.06, p_val + left_y_nudge[lang],
            f"{abbr} {p_val:.2f}×",
            ha="right", va="center",
            fontsize=8.2 if is_zh else 7.9,
            fontweight="bold" if is_zh else "normal",
            color=col, path_effects=halo, zorder=6,
        )
        star = "*" if is_zh else ""
        ax_s.text(
            1.10, e_val + right_y_nudge[lang],
            f"{e_val:.2f}×{star} {abbr}",
            ha="left", va="center",
            fontsize=8.2 if is_zh else 7.9,
            fontweight="bold" if is_zh else "normal",
            color=col, path_effects=halo, zorder=6,
        )

    ax_s.text(0.50, 0.962, "1× EN", fontsize=8.0, fontweight="bold", color=B_MUTED, ha="center", va="top", path_effects=halo, zorder=4)
    ax_s.annotate(
        "+18%",
        xy=(0.56, 1.116), xytext=(0.48, 1.275),
        fontsize=8.0, fontweight="bold", color=B_SIG, ha="center", va="center",
        bbox={"facecolor": "#FFFFFF", "edgecolor": B_SIG, "lw": 0.95, "boxstyle": "square,pad=0.18"},
        arrowprops={"arrowstyle": "-|>,head_length=0.52,head_width=0.16", "color": B_SIG, "lw": 1.20},
        zorder=7,
    )

    ax_s.set_xlim(-0.68, 1.78)
    ax_s.set_ylim(0.89, 1.38)
    ax_s.set_xticks([0.0, 1.0])
    ax_s.set_xticklabels(["Prompt", "Energy"], fontsize=8.5, fontweight="bold")
    ax_s.set_yticks([])
    ax_s.yaxis.set_minor_locator(NullLocator())
    ax_s.spines["bottom"].set_visible(False)
    ax_s.spines["left"].set_visible(False)
    ax_s.tick_params(axis="x", length=0, pad=3)
    ax_s.tick_params(axis="y", length=0, labelleft=False)
    ax_s.set_title("      RQ1: Language", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=6.0)
    ax_s.text(
        0.0, 1.045, "A", transform=ax_s.transAxes,
        fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.15", "lw": 0.8},
    )

    # -----------------------------------------------------------------------
    # [B] 2D Log-Log Elasticity Map: Qwen Vivid Blue vs. Gemma Vivid Orange
    # -----------------------------------------------------------------------
    sub_te = rq2[rq2["outcome"] == "GPU energy"].set_index("contrast").loc[MODELS]
    sub_tg = rq2[rq2["outcome"] == "Generated tokens"].set_index("contrast").loc[MODELS]

    ax_e.set_facecolor(PANEL_BG)
    diag_x = np.array([1.0, 6.8])
    ax_e.fill_between(diag_x, diag_x, 6.8, facecolor="#F2F2F2", alpha=0.65, hatch="////", edgecolor="#C8C8C8", lw=0.40, zorder=0.3)
    ax_e.plot([1.0, 6.8], [1.0, 6.8], color=INK, lw=1.15, ls="--", zorder=1.2)
    ax_e.text(1.42, 3.65, "Power ↑", fontsize=7.8, fontweight="bold", color=B_MUTED, ha="center", va="center", path_effects=halo, zorder=2.0)
    ax_e.text(4.65, 1.25, "Sub-linear", fontsize=7.8, fontweight="bold", color=B_MUTED, ha="center", va="center", path_effects=halo, zorder=2.0)
    ax_e.text(3.35, 3.70, "1:1", fontsize=8.0, fontweight="bold", color=INK, rotation=36, ha="center", va="center", path_effects=halo, zorder=2.0)

    for fam_models, fcol in ((MODELS[:3], B_QWEN), (MODELS[3:], B_GEMMA)):
        xs = [float(sub_tg.loc[m, "ratio"]) for m in fam_models]
        ys = [float(sub_te.loc[m, "ratio"]) for m in fam_models]
        ax_e.plot(xs, ys, color=fcol, lw=1.35, ls=":", alpha=0.85, zorder=2.5)

    size_lbl = {
        "qwen3.5-4b": "4B", "qwen3.5-9b": "9B", "qwen3.5-27b": "27B",
        "gemma4-e4b": "E4B", "gemma4-12b": "12B", "gemma4-31b": "31B",
    }
    offsets = {
        "qwen3.5-4b": (-16, -10),
        "qwen3.5-9b": (-10, +16),
        "qwen3.5-27b": (-16, +12),
        "gemma4-e4b": (+18, -11),
        "gemma4-12b": (+4, +18),
        "gemma4-31b": (-16, -14),
    }
    sizes = {
        "qwen3.5-4b": 40, "qwen3.5-9b": 52, "qwen3.5-27b": 66,
        "gemma4-e4b": 36, "gemma4-12b": 48, "gemma4-31b": 60,
    }
    for m in MODELS:
        gx, glo, ghi = float(sub_tg.loc[m, "ratio"]), float(sub_tg.loc[m, "ci_low"]), float(sub_tg.loc[m, "ci_high"])
        ey, elo, ehi = float(sub_te.loc[m, "ratio"]), float(sub_te.loc[m, "ci_low"]), float(sub_te.loc[m, "ci_high"])
        is_gemma = m.startswith("gemma")
        col = B_GEMMA if is_gemma else B_QWEN
        mk = "s" if is_gemma else "o"

        ax_e.plot([glo, ghi], [ey, ey], color=col, lw=1.10, alpha=0.78, zorder=3.0)
        ax_e.plot([gx, gx], [elo, ehi], color=col, lw=1.10, alpha=0.78, zorder=3.0)
        ax_e.scatter(gx, ey, marker=mk, s=sizes[m], facecolors=col, edgecolors=INK, linewidths=0.95, zorder=4.5)

        dx, dy = offsets[m]
        ax_e.annotate(
            size_lbl[m], (gx, ey),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="bold", color=col, ha="center", va="center",
            path_effects=halo, zorder=6,
        )

    log_x(ax_e, [1, 1.5, 2, 3, 4, 6], "{:g}×")
    _log_y(ax_e, [1, 1.5, 2, 3, 4], "{:g}×")
    ax_e.set_xlim(1.0, 6.8)
    ax_e.set_ylim(0.95, 4.9)
    ax_e.tick_params(axis="both", labelsize=8.1)
    ax_e.set_xlabel("Tokens (On/Off)", fontsize=8.5, fontweight="bold")
    ax_e.set_ylabel("Energy (On/Off)", fontsize=8.5, fontweight="bold")
    ax_e.set_title("      RQ2: Reasoning", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=6.0)
    ax_e.text(
        0.0, 1.045, "B", transform=ax_e.transAxes,
        fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.15", "lw": 0.8},
    )

    handles = [
        Line2D([0], [0], color=B_SIG, lw=2.4, marker="o", markerfacecolor=B_SIG, markeredgecolor=INK, markersize=5.4, label="ZH (*)"),
        Line2D([0], [0], color=B_MUTED, lw=1.4, marker="s", markerfacecolor="#FFFFFF", markeredgecolor=INK, markersize=5.0, label="Other (n.s.)"),
        Line2D([0], [0], color=B_QWEN, lw=1.6, marker="o", markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=5.2, label="Qwen3.5"),
        Line2D([0], [0], color=B_GEMMA, lw=1.6, marker="s", markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=5.0, label="Gemma 4"),
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncol=2,
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor=INK,
        framealpha=1.0, handlelength=1.35, handletextpad=0.35, columnspacing=0.85, borderpad=0.28, fontsize=8.0,
    )

    save(fig, "fig_v2_ratios", add_outer_frame=False, bold_axes=True)

def make_fig_v2_isoenergy(c: pd.DataFrame) -> None:
    """Promoted Figure 5 (Single-column 3.0315 x 3.20 in, 1 compact panel, classic red, zero pink):
    Equation-1 Iso-Energy Contour Map (E = G * (E/G)) combining CC (solid) and PD (dashed).
    """
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]

    fig, ax = plt.subplots(1, 1, figsize=(COL_W, 3.20), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.05)

    df = c.copy()
    df["wh"] = 1000.0 * df["gpu_energy_kwh"]
    df["gen_k"] = df["completion_tokens"] / 1000.0
    df["wh_per_1k"] = df["wh"] / df["gen_k"]

    gx_grid = np.geomspace(8.0, 900.0, 200)
    iso_levels = [20, 50, 100, 200, 500]
    size_lbl = {
        "qwen3.5-4b": "4B", "qwen3.5-9b": "9B", "qwen3.5-27b": "27B",
        "gemma4-e4b": "E4B", "gemma4-12b": "12B", "gemma4-31b": "31B",
    }

    ax.set_facecolor(PANEL_BG)
    # Neutral grey hatched corner zones (ZERO pink!)
    y_low = 50.0 / gx_grid
    ax.fill_between(gx_grid, 0.15, np.minimum(y_low, 4.5), facecolor="#F6F6F6", edgecolor="#C5C5C5", lw=0.35, hatch="\\\\\\\\", alpha=0.55, zorder=0.2)
    y_hi = 300.0 / gx_grid
    ax.fill_between(gx_grid, np.maximum(y_hi, 0.15), 4.5, facecolor="#F2F2F2", edgecolor="#9A9A9A", lw=0.35, hatch="////", alpha=0.45, zorder=0.2)

    for E_val in iso_levels:
        y_iso = E_val / gx_grid
        ax.plot(gx_grid, y_iso, color="#666666", lw=0.78, ls="--", alpha=0.78, zorder=1.0)
        lx = E_val / 3.35 if E_val >= 50 else 23.0
        lx = np.clip(lx, 15.0, 520.0)
        ly = E_val / lx
        if 0.24 <= ly <= 3.6:
            ax.text(
                lx, ly, f"{E_val} Wh",
                fontsize=7.3, fontweight="bold", color=B_MUTED,
                rotation=-34, ha="center", va="center", path_effects=halo, zorder=1.8,
            )

    lbl_off = {
        "qwen3.5-4b": (+4, -14),
        "qwen3.5-9b": (+15, +3),
        "qwen3.5-27b": (+4, -13),
        "gemma4-e4b": (+11, +11),
        "gemma4-12b": (-8, +12),
        "gemma4-31b": (-12, +11),
    }

    # PD (softer dashed) behind CC (bold solid) on the same Eq. 1 iso-energy plane
    for game, is_cc in (("pd", False), ("cc", True)):
        sub_g = df[df["game"] == game]
        for m in MODELS:
            is_gemma = m.startswith("gemma")
            is_4b_cc = (is_cc and m == "qwen3.5-4b")
            col = B_SIG if is_4b_cc else (B_GEMMA if is_gemma else B_QWEN)
            mk = "s" if is_gemma else "o"
            pts = {}
            for thinking in (0, 1):
                s = sub_g[(sub_g["model_key"] == m) & (sub_g["thinking"] == thinking)]
                pts[thinking] = (
                    float(np.exp(np.log(s["gen_k"]).mean())),
                    float(np.exp(np.log(s["wh_per_1k"]).mean())),
                )
            x0, y0 = pts[0]
            x1, y1 = pts[1]
            ax.add_patch(FancyArrowPatch(
                (x0, y0), (x1, y1),
                arrowstyle="-|>,head_length=4.8,head_width=1.50" if is_cc else "-|>,head_length=3.8,head_width=1.15",
                color=col, lw=1.45 if is_cc else 0.95, ls="-" if is_cc else "--",
                alpha=1.0 if is_cc else 0.55,
                shrinkA=3.8, shrinkB=4.2, zorder=4.4 if is_cc else 3.2,
            ))
            sz0 = 32 if is_cc else 20
            sz1 = 38 if is_cc else 22
            ax.scatter(
                x0, y0, marker=mk, s=sz0, facecolors="#FFFFFF", edgecolors=col,
                linewidths=1.40 if is_cc else 0.95, alpha=1.0 if is_cc else 0.65,
                zorder=4.8 if is_cc else 3.5,
            )
            ax.scatter(
                x1, y1, marker=mk, s=sz1, facecolors=col, edgecolors=INK if is_cc else col,
                linewidths=0.82 if is_cc else 0.40, alpha=1.0 if is_cc else 0.60,
                zorder=5.0 if is_cc else 3.6,
            )

            if is_cc:
                anchor = pts[0] if (m == "qwen3.5-27b" or is_gemma) else pts[1]
                ax.annotate(
                    size_lbl[m], anchor, xytext=lbl_off[m], textcoords="offset points",
                    fontsize=8.0, fontweight="bold", color=col, ha="center", va="center",
                    path_effects=halo, zorder=6,
                )

    ax.text(
        0.035, 0.055,
        "4B CC: 371 Wh\n27B CC: 179 Wh",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=7.6, fontweight="bold", color=B_SIG,
        bbox={"facecolor": "#FFFFFF", "edgecolor": B_SIG, "lw": 0.95, "boxstyle": "square,pad=0.18"},
        zorder=7,
    )

    log_x(ax, [15, 30, 60, 150, 400], "{:g}k")
    _log_y(ax, [0.3, 0.6, 1.0, 2.0, 3.0], "{:g}")
    ax.set_xlim(11.0, 720.0)
    ax.set_ylim(0.22, 4.1)
    ax.tick_params(axis="both", labelsize=8.1)
    ax.set_ylabel("Wh / 1k tok.", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Tokens", fontsize=8.5, fontweight="bold")
    ax.set_title("Iso-energy: CC (solid) & PD (dashed)", loc="left", fontsize=8.6, fontweight="bold", color=INK, pad=6.0)

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.3, markersize=5.0, label="Off"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=INK, markeredgecolor=INK, markersize=5.0, label="On"),
        Line2D([0], [0], color=INK, lw=1.5, ls="-", label="CC"),
        Line2D([0], [0], color=INK, lw=1.1, ls="--", label="PD"),
        Line2D([0], [0], color=B_QWEN, lw=1.6, marker="o", markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=4.8, label="Qwen3.5"),
        Line2D([0], [0], color=B_GEMMA, lw=1.6, marker="s", markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=4.6, label="Gemma 4"),
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncol=3,
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor=INK,
        framealpha=1.0, handlelength=1.25, handletextpad=0.30, columnspacing=0.70, borderpad=0.25, fontsize=7.8,
    )

    save(fig, "fig_v2_isoenergy", add_outer_frame=False, bold_axes=True)

def make_fig_v2_energy_outcomes(c: pd.DataFrame, rq3_as: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(COL_W, 5.20), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.025, h_pad=0.045, wspace=0.08, hspace=0.12)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.12], width_ratios=[1.00, 1.05])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    halo = [pe.withStroke(linewidth=2.3, foreground="white")]

    # Panel A: CC Return Heatmap (6 models x Off/On) — crisp white-to-blue sequential, ZERO pink
    mat = np.zeros((6, 2))
    for i, m in enumerate(MODELS):
        for th in (0, 1):
            mat[i, th] = c[(c["game"] == "cc") & (c["model_key"] == m) & (c["thinking"] == th)]["collective_return"].mean()

    cmap_blue = LinearSegmentedColormap.from_list("clean_blue", ["#F7FAFC", "#B8DCE8", "#1F6F8B"])
    ax_a.imshow(mat, cmap=cmap_blue, aspect="auto", vmin=200, vmax=410)
    for i in range(6):
        for j in range(2):
            v = mat[i, j]
            txt_col = "#FFFFFF" if v >= 355 else INK
            ax_a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.1, fontweight="bold", color=txt_col)
    ax_a.axhline(2.5, color=INK, lw=1.45)
    ax_a.set_xticks([0, 1], ["Off", "On"])
    ax_a.set_yticks(range(6), [SHORT[m] for m in MODELS])
    for i, lbl in enumerate(ax_a.get_yticklabels()):
        lbl.set_color(B_GEMMA if MODELS[i].startswith("gemma") else B_QWEN)
        lbl.set_fontweight("bold")
    ax_a.tick_params(axis="both", labelsize=8.0)
    ax_a.set_xlabel("CC return", fontsize=8.3, fontweight="bold")
    ax_a.set_title("      CC", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=6.0)
    ax_a.text(
        0.0, 1.045, "A", transform=ax_a.transAxes,
        fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.14", "lw": 0.75},
    )

    # Panel B: PD Horizontal Paired Dots aligned on the exact same 6 model rows
    ax_b.set_facecolor(PANEL_BG)
    ax_b.axvline(19.0, color=B_MUTED, lw=1.0, ls="--", zorder=1)
    ax_b.axhline(2.5, color=INK, lw=0.90, ls=":", zorder=1)
    for i, m in enumerate(MODELS):
        is_gemma = m.startswith("gemma")
        col = B_GEMMA if is_gemma else B_QWEN
        mk = "s" if is_gemma else "o"
        v0 = c[(c["game"] == "pd") & (c["model_key"] == m) & (c["thinking"] == 0)]["collective_return"].mean()
        v1 = c[(c["game"] == "pd") & (c["model_key"] == m) & (c["thinking"] == 1)]["collective_return"].mean()
        ax_b.plot([v0, v1], [i, i], color=col, lw=1.55, zorder=3)
        ax_b.scatter(v0, i, marker=mk, s=34, facecolors="#FFFFFF", edgecolors=col, linewidths=1.40, zorder=4.5)
        ax_b.scatter(v1, i, marker=mk, s=38, facecolors=col, edgecolors=INK, linewidths=0.80, zorder=4.8)
    ax_b.set_xlim(15.8, 22.2)
    ax_b.set_xticks([16, 18, 20, 22])
    ax_b.set_ylim(-0.5, 5.5)
    ax_b.invert_yaxis()
    ax_b.set_yticks(range(6))
    ax_b.set_yticklabels([])
    ax_b.tick_params(axis="both", labelsize=8.0)
    ax_b.set_xlabel("PD return", fontsize=8.3, fontweight="bold")
    ax_b.grid(axis="y", visible=False)
    ax_b.set_title("      PD", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=6.0)
    ax_b.text(
        0.0, 1.045, "B", transform=ax_b.transAxes,
        fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.14", "lw": 0.75},
    )

    # Panel C: Full single-column Simpson's paradox in PD (classic red dashed, neutral grey CI, ZERO pink!)
    ax = ax_c
    ax.set_facecolor(PANEL_BG)

    pd_df = c[(c["game"] == "pd") & c["pd_cooperation_share"].notna()].copy()
    pd_df["wh"] = 1000.0 * pd_df["gpu_energy_kwh"]
    pd_df["log10_wh"] = np.log10(pd_df["wh"])

    theta = np.linspace(0, 2 * np.pi, 140)
    unit = np.vstack([np.cos(theta), np.sin(theta)])
    for fam_prefix, tint, col in (
        ("gemma", B_GEMMA_TINT, B_GEMMA),
        ("qwen", B_QWEN_TINT, B_QWEN),
    ):
        sub_f = pd_df[pd_df["model_key"].str.startswith(fam_prefix)]
        pts_2d = np.vstack([sub_f["log10_wh"].to_numpy(), sub_f["pd_cooperation_share"].to_numpy()])
        mean_2d = pts_2d.mean(axis=1, keepdims=True)
        cov = np.cov(pts_2d)
        eigvals, eigvecs = np.linalg.eigh(cov)
        radii = 1.65 * np.sqrt(np.maximum(eigvals, 1e-9))
        ell = mean_2d + eigvecs @ (radii[:, None] * unit)
        ax.fill(10.0 ** ell[0], ell[1], facecolor=tint, edgecolor=col, lw=0.95, ls=":", alpha=0.52, zorder=0.6)

    ax.text(12.2, 0.11, "Gemma 4", fontsize=8.2, fontweight="bold", color=B_GEMMA, ha="left", va="center", path_effects=halo, zorder=5.5)
    ax.text(685.0, 0.07, "Qwen3.5", fontsize=8.2, fontweight="bold", color=B_QWEN, ha="right", va="center", path_effects=halo, zorder=5.5)

    for m in MODELS:
        is_gemma = m.startswith("gemma")
        col = B_GEMMA if is_gemma else B_QWEN
        mk = "s" if is_gemma else "o"
        for thinking in (0, 1):
            s = pd_df[(pd_df["model_key"] == m) & (pd_df["thinking"] == thinking)]
            if thinking == 0:
                ax.scatter(
                    s["wh"], s["pd_cooperation_share"], marker=mk, s=14,
                    facecolors="white", edgecolors=col, linewidths=0.70, alpha=0.45, zorder=2,
                )
            else:
                ax.scatter(
                    s["wh"], s["pd_cooperation_share"], marker=mk, s=15,
                    color=col, edgecolors="white", linewidths=0.22, alpha=0.40, zorder=2,
                )
            if len(s) >= 5:
                sl, ic, *_ = stats.linregress(s["log10_wh"], s["pd_cooperation_share"])
                x0, x1 = np.percentile(s["log10_wh"], [10, 90])
                ax.plot(
                    [10 ** x0, 10 ** x1],
                    [ic + sl * x0, ic + sl * x1],
                    color=col, lw=1.50, alpha=0.98, zorder=4,
                    path_effects=[pe.withStroke(linewidth=2.3, foreground="white")],
                )

    x_arr = pd_df["log10_wh"].to_numpy()
    y_arr = pd_df["pd_cooperation_share"].to_numpy()
    sl_all, ic_all, *_ = stats.linregress(x_arr, y_arr)
    xg = np.linspace(x_arr.min(), x_arr.max(), 100)
    yg = ic_all + sl_all * xg
    n_p = len(x_arr)
    resid_se = np.sqrt(np.sum((y_arr - (ic_all + sl_all * x_arr)) ** 2) / (n_p - 2))
    t_crit = stats.t.ppf(0.975, n_p - 2)
    ci_band = t_crit * resid_se * np.sqrt(1.0 / n_p + (xg - x_arr.mean()) ** 2 / np.sum((x_arr - x_arr.mean()) ** 2))
    ax.fill_between(10 ** xg, yg - ci_band, yg + ci_band, color="#888888", alpha=0.18, zorder=3.5)
    ax.plot(
        10 ** xg, yg,
        color=B_SIG, lw=2.1, ls="--", zorder=5,
        path_effects=[pe.withStroke(linewidth=3.0, foreground="white")],
    )

    log_x(ax, [20, 50, 100, 200, 500])
    ax.set_xlim(10.5, 760)
    ax.set_ylim(-0.04, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="both", labelsize=8.1)
    ax.set_xlabel("Energy (Wh)", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Coop.", fontsize=8.5, fontweight="bold")
    ax.set_title("      Simpson's paradox (PD)", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=5.5)
    ax.text(
        0.0, 1.045, "C", transform=ax.transAxes,
        fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.14", "lw": 0.75},
    )

    row = rq3_as[(rq3_as["game"] == "pd") & (rq3_as["outcome"] == "pd_cooperation_share")].iloc[0]
    ax.text(
        0.97, 0.96,
        f"Pooled: $\\rho = {row['spearman_pooled']:+.2f}$\n"
        f"Within: $\\rho = {row['spearman_within_cell_median']:+.3f}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.9, fontweight="bold",
        color=INK,
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.80, "boxstyle": "square,pad=0.20"},
        zorder=6,
    )

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.3, markersize=5.2, label="Off"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=INK, markeredgecolor=INK, markersize=5.2, label="On"),
        Line2D([0], [0], color=B_SIG, lw=2.0, ls="--", label="Pooled"),
        Line2D([0], [0], marker="o", color=B_QWEN, lw=1.6, markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=5.0, label="Qwen3.5"),
        Line2D([0], [0], marker="s", color=B_GEMMA, lw=1.6, markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=4.8, label="Gemma 4"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=True,
        fancybox=False,
        facecolor="#FFFFFF",
        edgecolor=INK,
        framealpha=1.0,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=0.65,
        borderpad=0.25,
        fontsize=7.8,
    )
    save(fig, "fig_v2_energy_outcomes", add_outer_frame=False, bold_axes=True)


# =============================================================================
# 5. Appendix Supplementary Figures (Figures 7–9)
# =============================================================================

def make_fig_v2_app_rq1_by_model(rq1_m: pd.DataFrame) -> None:
    """Brightened palette + large uniform fonts: 27 n.s. in dark ink, 3 Holm-sig in vivid crimson."""
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_W, 4.35), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.06, hspace=0.18)
    letters = ["A", "B", "C", "D", "E", "F"]

    for ax, model, letter in zip(axes.flat, MODELS, letters):
        sub = rq1_m[rq1_m["model"] == model].set_index("contrast").loc[LANG_ORDER]
        is_gemma = model.startswith("gemma")
        title_col = B_GEMMA if is_gemma else B_QWEN
        ax.set_facecolor(PANEL_BG)
        ax.axvline(1.0, color=INK, lw=1.10, ls="--", zorder=1)
        ax.grid(axis="y", visible=False)

        for i, lang in enumerate(LANG_ORDER):
            r = sub.loc[lang]
            sig = r["p_holm"] < 0.05
            col = B_SIG if sig else title_col
            if sig:
                ax.axhspan(i - 0.42, i + 0.42, color=B_SIG_TINT, alpha=0.95, zorder=0.6)
            marker = "s" if is_gemma else "o"
            draw_ci_lollipop(
                ax, i, r["ratio"], r["ci_low"], r["ci_high"], 1.0, col,
                sig=sig, hollow=False, bar_h=0.28, marker=marker, ms=32, cap_h=0.11,
                stem_color="#B8B8B8" if sig else None,
            )
            star = "*" if sig else ""
            ax.annotate(
                f"{r['ratio']:.2f}×{star}",
                (r["ci_high"], i),
                xytext=(3.5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.0,
                color=col,
                fontweight="bold" if sig else "normal",
            )

        log_x(ax, [0.5, 1.0, 2.0], "{:g}×")
        ax.set_xlim(0.38, 3.60)
        ax.set_ylim(-0.58, len(LANG_ORDER) - 0.42)
        ax.tick_params(axis="both", labelsize=8.1)
        ax.set_title(
            f"      {LABEL[model]}",
            loc="left", fontsize=8.8, fontweight="bold", color=title_col, pad=5.5,
        )
        ax.text(
            0.0, 1.04, letter, transform=ax.transAxes,
            fontsize=7.9, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
            bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.14", "lw": 0.7},
        )
        ax.set_yticks(range(len(LANG_ORDER)), [LANG_ABBR[l] for l in LANG_ORDER])

    axes[0, 0].invert_yaxis()
    fig.supxlabel(
        "Energy ratio vs. EN (95% CI; * Holm p < 0.05)",
        fontsize=8.6, fontweight="bold", color=INK,
    )
    handles = [
        Line2D([0], [0], color=B_QWEN, lw=2.0, marker="o", markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=5.2, label="Qwen3.5 (n.s.)"),
        Line2D([0], [0], color=B_GEMMA, lw=2.0, marker="s", markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=5.0, label="Gemma 4 (n.s.)"),
        Line2D([0], [0], color=B_SIG, lw=2.4, marker="o", markerfacecolor=B_SIG, markeredgecolor=INK, markersize=5.6, label="Holm p < 0.05 (3/30)"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=True,
        fancybox=False,
        facecolor="#FFFFFF",
        edgecolor=INK,
        framealpha=1.0,
        handletextpad=0.4,
        columnspacing=1.0,
        borderpad=0.30,
        fontsize=8.1,
    )
    save(fig, "fig_v2_app_rq1_by_model", add_outer_frame=False, bold_axes=True)

def make_fig_v2_app_paired_rq2(c: pd.DataFrame, rq2: pd.DataFrame) -> None:
    """2x3 FDLF Paired Trajectory Small-Multiples across all 206 matched Off->On pairs (brightened palette)."""
    fig = plt.figure(figsize=(TEXT_W, 3.70), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.06, hspace=0.17)
    gs = GridSpec(2, 3, figure=fig)

    sub_rq2 = rq2[rq2["outcome"] == "GPU energy"].set_index("contrast")
    panel_letters = ["A", "B", "C", "D", "E", "F"]

    for idx, m in enumerate(MODELS):
        r, col_idx = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, col_idx])
        is_gemma = m.startswith("gemma")
        col = B_GEMMA if is_gemma else B_QWEN
        mk = "s" if is_gemma else "o"
        ax.set_facecolor("#FFFFFF")

        sub = c[c["model_key"] == m].copy()
        sub["wh"] = 1000.0 * sub["gpu_energy_kwh"]
        piv = sub.pivot_table(index=["game", "language", "replicate"], columns="thinking", values="wh").dropna()

        for (game, lang, rep), row_v in piv.iterrows():
            y0, y1 = float(row_v[0]), float(row_v[1])
            is_down = y1 < y0
            if game == "cc":
                lcol = B_SIG if (m == "qwen3.5-4b" and is_down) else col
                ax.plot([0.0, 1.0], [y0, y1], color=lcol, lw=0.85 if not is_down else 1.05, ls="-", alpha=0.40 if not is_down else 0.82, zorder=2.2)
            else:
                ax.plot([0.0, 1.0], [y0, y1], color=col, lw=0.62, ls="--", alpha=0.28, zorder=2.0)

        for game, ls, lw, x_shift in (("pd", "--", 1.50, -0.04), ("cc", "-", 2.05, +0.04)):
            g_sub = piv.loc[piv.index.get_level_values("game") == game]
            gm0 = float(np.exp(np.log(g_sub[0]).mean()))
            gm1 = float(np.exp(np.log(g_sub[1]).mean()))
            lcol = B_SIG if (m == "qwen3.5-4b" and game == "cc") else col
            ax.plot(
                [0.0 + x_shift, 1.0 + x_shift], [gm0, gm1],
                color=lcol, lw=lw, ls=ls, zorder=4.2,
                path_effects=[pe.withStroke(linewidth=lw + 1.5, foreground="white")],
            )
            ax.scatter(0.0 + x_shift, gm0, marker=mk, s=28 if game == "cc" else 22, facecolors="#FFFFFF", edgecolors=lcol, linewidths=1.30, zorder=4.8)
            ax.scatter(1.0 + x_shift, gm1, marker=mk, s=34 if game == "cc" else 24, facecolors=lcol, edgecolors=INK, linewidths=0.85, zorder=5.0)

        ratio_val = float(sub_rq2.loc[m, "ratio"])
        bx, by, bha, bva = (0.04, 0.08, "left", "bottom") if m == "qwen3.5-27b" else (0.96, 0.93, "right", "top")
        ax.text(
            bx, by, f"{ratio_val:.2f}×*",
            transform=ax.transAxes, ha=bha, va=bva,
            fontsize=8.0, fontweight="bold", color=col,
            bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.75, "boxstyle": "square,pad=0.16"},
            zorder=6,
        )
        if m == "qwen3.5-4b":
            ax.text(
                0.04, 0.08, "CC: 0.89×",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.6, fontweight="bold", color=B_SIG,
                bbox={"facecolor": "#FFFFFF", "edgecolor": B_SIG, "lw": 0.90, "boxstyle": "square,pad=0.15"},
                zorder=6,
            )

        _log_y(ax, [15, 50, 200, 800], "{:g}")
        ax.set_ylim(10.5, 1150)
        ax.set_xlim(-0.22, 1.22)
        ax.set_xticks([0.0, 1.0])
        ax.set_xticklabels(["Off", "On"] if r == 1 else ["", ""], fontsize=8.4, fontweight="bold")
        ax.tick_params(axis="x", length=3.2 if r == 1 else 0)
        ax.tick_params(axis="y", labelsize=8.1, labelleft=(col_idx == 0))
        if col_idx == 0:
            ax.set_ylabel("Energy (Wh)", fontsize=8.6, fontweight="bold")
        ax.grid(axis="y", color="#E6E6E6", lw=0.48, zorder=0.5)

        ax.set_title(f"      {LABEL[m]}", loc="left", fontsize=8.8, fontweight="bold", color=col, pad=5.5)
        ax.text(
            0.0, 1.04, panel_letters[idx], transform=ax.transAxes,
            fontsize=7.9, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
            bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.14", "lw": 0.7},
        )

    handles = [
        Line2D([0], [0], color=B_QWEN, lw=2.0, marker="o", markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=5.2, label="Qwen3.5 (CC solid, PD dashed)"),
        Line2D([0], [0], color=B_GEMMA, lw=2.0, marker="s", markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=5.0, label="Gemma 4"),
        Line2D([0], [0], color=B_SIG, lw=2.0, label="4B CC loops"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.3, markersize=5.2, label="Off (hollow) / On (filled)"),
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncol=2,
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor=INK,
        framealpha=1.0, handlelength=1.4, handletextpad=0.35, columnspacing=1.0, borderpad=0.30, fontsize=8.1,
    )

    save(fig, "fig_v2_app_paired_rq2", add_outer_frame=False, bold_axes=True)

def make_fig_v2_outcomes(rq3_th: pd.DataFrame) -> None:
    """Brightened palette + large uniform fonts: 0/18 survive Holm across CC/PD outcomes."""
    panels = (
        ("cc", "collective_return", "A", "CC return", "On − Off (pts)", [-100, -50, 0, 50, 100, 150], (-120, 228), "{:+.0f}"),
        ("pd", "collective_return", "B", "PD return", "On − Off (pts)", [-6, -3, 0, 3, 6, 9], (-7.8, 12.2), "{:+.1f}"),
        ("pd", "pd_cooperation_share", "C", "PD coop.", "On − Off", [-0.3, -0.2, -0.1, 0.0, 0.1], (-0.38, 0.34), "{:+.2f}"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 3.05), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.07)

    for ax, (game, outcome, letter, title, xlabel, xticks, xlim, fmt) in zip(axes, panels):
        sub = rq3_th[(rq3_th["game"] == game) & (rq3_th["outcome"] == outcome)].set_index("model").loc[MODELS]
        ax.set_facecolor(PANEL_BG)
        ax.axvline(0.0, color=INK, lw=1.15, ls="--", zorder=1)
        ax.axhline(2.5, color=INK, lw=0.85, ls=":", alpha=0.85, zorder=1)
        ax.grid(axis="y", visible=False)

        for i, m in enumerate(MODELS):
            r = sub.loc[m]
            is_gemma = m.startswith("gemma")
            col = B_GEMMA if is_gemma else B_QWEN
            marker = "s" if is_gemma else "o"
            draw_ci_lollipop(
                ax, i, r["on_minus_off"], r["ci_low"], r["ci_high"], 0.0, col,
                sig=False, hollow=False, bar_h=0.28, marker=marker, ms=36,
            )
            ax.annotate(
                fmt.format(r["on_minus_off"]).replace("-", "−"),
                (r["ci_high"], i),
                xytext=(4.0, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.0,
                color=col,
                fontweight="bold",
            )
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.58, len(MODELS) - 0.42)
        ax.set_xlabel(xlabel, fontsize=8.4, fontweight="bold")
        ax.set_yticks(range(len(MODELS)), [SHORT[m] for m in MODELS])
        ax.tick_params(axis="both", labelsize=8.1)
        ax.set_title(f"      {title}", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=6.0)
        ax.text(
            0.0, 1.045, letter, transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
            bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.15", "lw": 0.75},
        )

    axes[0].invert_yaxis()
    for i, lbl in enumerate(axes[0].get_yticklabels()):
        lbl.set_color(B_GEMMA if MODELS[i].startswith("gemma") else B_QWEN)
        lbl.set_fontweight("bold")

    handles = [
        Line2D([0], [0], color=B_QWEN, lw=2.0, marker="o", markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=5.4, label="Qwen3.5"),
        Line2D([0], [0], color=B_GEMMA, lw=2.0, marker="s", markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=5.0, label="Gemma 4"),
        Line2D([0], [0], color=INK, lw=1.15, ls="--", label="Zero (0/18 sig., " + r"$p_{\mathrm{Holm}} \geq 0.49$" + ")"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=True,
        fancybox=False,
        facecolor="#FFFFFF",
        edgecolor=INK,
        framealpha=1.0,
        handletextpad=0.4,
        columnspacing=1.0,
        borderpad=0.30,
        fontsize=8.1,
    )
    save(fig, "fig_v2_outcomes", add_outer_frame=False, bold_axes=True)


# =============================================================================
# 6. CLI Entrypoint — Render All 9 Publication Figures
# =============================================================================

def main() -> None:
    apply_acl_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ep = pd.read_csv(DATA_DIR / "episodes.csv")
    ep["thinking"] = ep["thinking"].astype(bool).astype(int)
    rq1 = pd.read_csv(RES_DIR / "rq1_language.csv", index_col=0)
    rq1_m = pd.read_csv(RES_DIR / "rq1_language_by_model.csv", index_col=0)
    rq2 = pd.read_csv(RES_DIR / "rq2_thinking.csv", index_col=0)
    rq3_th = pd.read_csv(RES_DIR / "rq3_thinking_effect.csv", index_col=0)
    rq3_as = pd.read_csv(RES_DIR / "rq3_energy_association.csv", index_col=0)
    verify_inputs(ep, rq1, rq2, rq3_th, rq3_as)

    c = ep[ep["status"] == "complete"].copy()

    # Main paper figures (Figs. 1–6)
    make_fig_v2_intro_problem(c)
    make_fig_v2_system()
    make_fig_v2_games()
    make_fig_v2_ratios(rq1, rq2)
    make_fig_v2_isoenergy(c)
    make_fig_v2_energy_outcomes(c, rq3_as)

    # Appendix figures (Figs. 7–9)
    make_fig_v2_app_rq1_by_model(rq1_m)
    make_fig_v2_app_paired_rq2(c, rq2)
    make_fig_v2_outcomes(rq3_th)

    all_outs = sorted(OUT_DIR.glob("fig_v2_*.*"))
    prov = {
        "acl_geometry_in": {"textwidth": round(TEXT_W, 4), "columnwidth": round(COL_W, 4)},
        "font": "Liberation Serif (TrueType, Type 42) + STIX math",
        "png_dpi": 600,
        "source_csv_sha256": sha256(DATA_DIR / "episodes.csv"),
        "outputs": {p.name: sha256(p) for p in all_outs},
    }
    (OUT_DIR / "figure-provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"Generated {len(all_outs) // 2} publication figures (PDF + 600-DPI PNG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
