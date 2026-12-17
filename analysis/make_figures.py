r"""ACL two-column publication figures for Study V2 (Costs to Cooperate).

Authored natively at exact ACL A4 two-column dimensions (acl.sty:
\textwidth = 160 mm = 6.2992 in, \columnwidth = 77 mm = 3.0315 in) with
Open Sans typography (Type 42 embedded TrueType) and harmonized
colorblind-safe Cobalt / Vermilion / Teal / Indigo / Berry editorial palette.

Every numeric annotation is computed directly from verified Study V2 CSVs;
all vector PDFs preserve exact physical print width (no bbox_inches='tight'
scaling distortion), paired with crisp 600-DPI PNG exports.

Source data:
  - outputs/v2-analysis/episodes.csv
  - outputs/v2-analysis/results/*.csv
  - Native Melting Pot world_20.png frames for Fig. 2 (8x nearest-neighbor)

Run:
    MPLCONFIGDIR=/tmp/mpl-cache .conda/statistics/bin/python analysis/v2/make_acl_figures.py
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
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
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

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "outputs/v2-analysis"
RES_DIR = DATA_DIR / "results"
OUT_DIR = DATA_DIR / "acl-figures"

PD_FRAMES_DIR = (
    ROOT
    / "outputs/pilot-12/episode-0003/frames/prisoners_dilemma_in_the_matrix__repeated"
    / "agent_hm/scenario_0_2026-11-16_02-44-59/global"
)
CC_FRAMES_DIR = (
    ROOT
    / "outputs/pilot-12/episode-0004/frames/collaborative_cooking__asymmetric"
    / "agent_hm/scenario_0_2026-11-16_02-54-11/global"
)
PD_FRAME = PD_FRAMES_DIR / "world_20.png"
CC_FRAME = CC_FRAMES_DIR / "world_20.png"

ASSETS_DIR = Path(__file__).resolve().parent / "tactile_assets"
EXT_DIR = Path(__file__).resolve().parent / "external_assets"
CJK_FONT_PATH = Path("/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf")
GPU_SPECIMEN = ASSETS_DIR / "gpu_hardware_specimen.jpg"
HM_SPECIMEN = ASSETS_DIR / "hm_official_core.png"
HM_FULL_SPECIMEN = ASSETS_DIR / "hm_official_fig1a.png"
TOKEN_SPECIMEN = ASSETS_DIR / "token_blocks_specimen.jpg"


def _trim_rgba(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    return np.asarray(im)


def _place_logo(ax, path: Path, x: float, y: float, zoom: float, z: int = 8) -> None:
    arr = _trim_rgba(path)
    oi = OffsetImage(arr, zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(oi, (x, y), frameon=False, pad=0.0, zorder=z)
    ax.add_artist(ab)


def _load_nvml_series(alloc: str, ep_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t_min, gpu_power_w, cumulative_wh) from logged 1 Hz power-samples.jsonl."""
    for pf in sorted((ROOT / "outputs" / alloc).rglob("power-samples.jsonl")):
        rows = [json.loads(l) for l in pf.read_text().splitlines() if f'"{ep_id}"' in l]
        if rows:
            t = np.array([r["monotonic_seconds"] for r in rows], dtype=float)
            w = np.array([r["gpu_power_w"] for r in rows], dtype=float)
            e = np.array([r["gpu_energy_mj"] for r in rows], dtype=float)
            return (t - t[0]) / 60.0, w, (e - e[0]) / 3.6e6
    raise FileNotFoundError(f"No NVML trace for {alloc}/{ep_id}")

# Exact ACL A4 two-column geometry (a4paper, margin=2.5cm, columnsep=0.6cm).
TEXT_W = 160.0 / 25.4  # 6.2992 in (453.54 pt)
COL_W = 77.0 / 25.4    # 3.0315 in (218.27 pt)

# ---------------------------------------------------------------------------
# Unified Bolder Rustic Editorial Palette: Deep "Mineral & Terracotta"
# Darker, bolder archival ink density on pure #FFFFFF empirical white
# ---------------------------------------------------------------------------
INK = "#000000"           # Pure editorial black ink
MUTED = "#332E2A"         # Deep charcoal-umber ink
SPINE = "#000000"         # Pure black L-shaped axes & frames
GRID = "#EBEBEB"          # Whisper-thin empirical hairline reference rule
PANEL_BG = "#FFFFFF"      # Pure crisp empirical white background (zero beige)

# Semantic family scales (bolder, deeper ink saturation: small -> medium -> large)
QWEN_COL = "#193B4E"      # Deep Prussian mineral slate
QWEN_SCALE = {
    "qwen3.5-4b": "#274D61",   # Rich mineral slate
    "qwen3.5-9b": "#193B4E",   # Deep Prussian slate
    "qwen3.5-27b": "#0D2330",  # Abyssal Prussian slate
}
QWEN_TINT = "#E9F1F5"     # Crisp pale mineral tint

GEMMA_COL = "#7D2B08"     # Deep burnt terracotta / iron oxide
GEMMA_SCALE = {
    "gemma4-e4b": "#993A10",   # Rich terracotta
    "gemma4-12b": "#7D2B08",   # Deep burnt sienna
    "gemma4-31b": "#541B03",   # Deep umber oxide
}
GEMMA_TINT = "#F9ECE3"    # Crisp pale terracotta tint

# Metric & highlight accents (darker, bolder archival inks)
TEAL_COL = "#1C4B3F"      # Deep pine eucalyptus: prompts / cooperative outcomes
TEAL_TINT = "#E8F2EF"     # Crisp pale sage tint
INDIGO_COL = "#433763"    # Deep mineral plum-slate: n.s. energy / server
INDIGO_TINT = "#EFEBF5"   # Crisp pale plum tint
BLUE_TIME = "#234963"     # Deep slate-blue: active inference time
ACCENT_SIG = "#7A1731"    # Deep crimson madder: Holm-sig / Chinese inversion
ACCENT_BAND = "#F7E6EB"   # Crisp rose-clay highlight strip

# Unified Refined Editorial Palette (V1 — WCAG AA >= 4.5:1 text on white)
# Strict one-meaning-per-color grammar across Figs. 1–10:
#   - B_QWEN / B_GEMMA reserved exclusively for model families in data plots
#   - B_SIG reserved exclusively for Energy / Cost Alert / Holm-sig / Anomalies / NVML scope
#   - COOP_COL reserved for Cooperative Outcomes (Fig. 1) & Common-interest CC header
#   - CHROME_COL / CHROME_DARK reserved for architectural schematic chrome & prompts (Figs. 1–3)
B_QWEN = "#1F6F8B"        # Prussian slate-blue (Qwen3.5, WCAG 5.67:1)
B_QWEN_TINT = "#E3F2F7"   # Clean bright slate tint
B_GEMMA = "#C85200"       # Deep terracotta-orange (Gemma 4, WCAG 4.50:1)
B_GEMMA_TINT = "#FDECE0"  # Clean bright apricot tint
B_SIG = "#B91C1C"         # Unified deep editorial crimson (Energy / Holm-sig / anomalies, WCAG 6.47:1)
B_SIG_TINT = "#EFEFEF"    # Clean neutral light grey highlight strip (ZERO pink!)
SIG_TINT = "#FBEAEA"      # Subtle warm crimson wash for ZH highlight row (Fig. 1a)
B_MUTED = "#4B5563"       # Crisp dark charcoal for secondary non-significant items
COOP_COL = "#1B7A58"      # Deep pine emerald (Cooperative outcomes / CC, WCAG 5.29:1)
COOP_TINT = "#E6F4EE"     # Crisp pale emerald tint
CHROME_COL = "#334155"    # Architectural cool slate (prompts / agents / servers, WCAG 10.35:1)
CHROME_DARK = "#1E293B"   # Deep architectural charcoal-slate
CHROME_TINT = "#EEF2F6"   # Crisp cool slate wash
NEUTRAL_BG = "#F4F5F7"    # Whisper-light neutral card fill

LANG_ABBR = {
    "ar": "AR",
    "es": "ES",
    "fr": "FR",
    "nl": "NL",
    "zh": "ZH",
}

# Pure white empirical backgrounds (zero beige washes inside plots)
ZONE_GOOD = "#FFFFFF"
ZONE_COST = "#FFFFFF"
ROW_ALT = "#F6F6F6"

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
LANG_NAME = {
    "ar": "Arabic",
    "es": "Spanish",
    "fr": "French",
    "nl": "Dutch",
    "zh": "Chinese",
}
GAME_NAME = {
    "pd": "Prisoner's Dilemma",
    "cc": "Collaborative Cooking",
}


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


def fam_color(model: str) -> str:
    return QWEN_COL if model.startswith("qwen") else GEMMA_COL


def model_color(model: str) -> str:
    return QWEN_SCALE[model] if model.startswith("qwen") else GEMMA_SCALE[model]


def log_x(ax, ticks, fmt="{:g}", show_minor=False) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
    if not show_minor:
        ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def apply_hard_frame_finish(fig) -> None:
    """Enforce sharp 90-deg corners, crisp black L-axes, zero gridlines, and an outer black figure frame."""
    # Ensure comfortable breathing room inside the outer black figure frame
    eng = fig.get_layout_engine()
    if eng is not None and hasattr(eng, "set"):
        eng.set(w_pad=0.085, h_pad=0.085)
    else:
        # Uniformly inset manual full-bleed schematic canvases so content never touches the outer frame
        has_full = any(
            ax.get_position().x0 <= 0.005 and ax.get_position().width >= 0.99
            for ax in fig.axes
        )
        if has_full:
            scale_x, scale_y = 0.962, 0.962
            ox, oy = (1.0 - scale_x) / 2.0, (1.0 - scale_y) / 2.0
            for ax in fig.axes:
                pos = ax.get_position()
                ax.set_position([ox + pos.x0 * scale_x, oy + pos.y0 * scale_y, pos.width * scale_x, pos.height * scale_y])

    for ax in fig.axes:
        ax.grid(False)
        # Classic L-shaped black axes on data plots; keep 4-sided black boxes on embedded game frames
        if ax.axison:
            if ax.get_images():
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("#000000")
                    sp.set_linewidth(0.95)
            else:
                for side in ("top", "right"):
                    if side in ax.spines:
                        ax.spines[side].set_visible(False)
                for side in ("left", "bottom"):
                    if side in ax.spines and ax.spines[side].get_visible():
                        ax.spines[side].set_edgecolor("#000000")
                        ax.spines[side].set_linewidth(0.95)
            ax.tick_params(colors="#000000", width=0.85)

        # Convert all rounded FancyBboxPatches to sharp 90-degree rectangles, remove soft shadows
        to_remove = []
        for p in list(ax.patches):
            if isinstance(p, FancyBboxPatch):
                fc = p.get_facecolor()
                ec = p.get_edgecolor()
                # Drop soft translucent drop-shadow rectangles
                if ec[3] == 0.0 and p.get_alpha() is not None and p.get_alpha() <= 0.42 and fc[0] > 0.7 and fc[1] > 0.7:
                    to_remove.append(p)
                    continue
                p.set_boxstyle("square,pad=0")
                if ec[3] > 0.0 and p.get_linewidth() > 0:
                    p.set_edgecolor("#000000")
                    p.set_linewidth(max(p.get_linewidth(), 0.85))
        for p in to_remove:
            p.remove()

        # Sharpen all text callout boxes to 90-degree square corners with crisp black borders
        for t in ax.texts:
            bp = t.get_bbox_patch()
            if bp is not None:
                bp.set_boxstyle("square,pad=0.25")
                bp.set_edgecolor("#000000")
                bp.set_linewidth(0.85)

        leg = ax.get_legend()
        if leg is not None and leg.get_frame() is not None:
            fr = leg.get_frame()
            fr.set_boxstyle("square,pad=0.30")
            fr.set_edgecolor("#000000")
            fr.set_linewidth(0.9)
            fr.set_facecolor(PANEL_BG)

    for leg in fig.legends:
        fr = leg.get_frame()
        if fr is not None:
            fr.set_boxstyle("square,pad=0.30")
            fr.set_edgecolor("#000000")
            fr.set_linewidth(0.9)
            fr.set_facecolor(PANEL_BG)

    # Crisp medium-weight outer black frame around the entire figure
    fig.add_artist(Rectangle(
        (0.0025, 0.0025), 0.995, 0.995,
        transform=fig.transFigure,
        facecolor="none", edgecolor="#000000", linewidth=1.0,
        zorder=1000, clip_on=False,
    ))


def save(fig, name: str, add_outer_frame: bool = True, bold_axes: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_tactile_collage_finish(fig, add_outer_frame=add_outer_frame, bold_axes=bold_axes)
    # Exact ACL physical width (no bbox_inches='tight' distortion).
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=600)
    plt.close(fig)


def draw_half_violin(
    ax,
    vals: np.ndarray,
    y_center: float,
    color: str,
    direction: int = -1,
    max_height: float = 0.34,
    log_space: bool = True,
    alpha_fill: float = 0.26,
    lw: float = 0.95,
    zorder: int = 2,
) -> None:
    """Draw a clean KDE half-violin bounded strictly to observed data support."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if log_space:
        vals = vals[vals > 0]
    if len(vals) < 4:
        return
    trans = np.log10(vals) if log_space else vals
    if np.std(trans) < 1e-8:
        return
    lo, hi = float(trans.min()), float(trans.max())
    grid_t = np.linspace(lo, hi, 140)
    kde = stats.gaussian_kde(trans, bw_method="scott")
    dens = kde(grid_t)
    peak = float(dens.max())
    if peak <= 0:
        return
    scaled = (dens / peak) * max_height
    xs = (10.0 ** grid_t) if log_space else grid_t
    ys = y_center + direction * scaled
    ax.fill_between(
        xs, y_center, ys,
        color=color, alpha=alpha_fill, linewidth=0, zorder=zorder,
    )
    ax.plot(xs, ys, color=color, lw=lw, alpha=0.88, zorder=zorder + 0.1)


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


# ---------------------------------------------------------------------------
# Figure 1: Intro Conceptual Schematic (single-column, 3.0315 in)
# ---------------------------------------------------------------------------
def make_fig_intro() -> None:
    fig = plt.figure(figsize=(COL_W, 3.18))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=0.85, pad=0.0, r=2.2, shadow=False, z=2, ls="-"):
        if shadow:
            ax.add_patch(FancyBboxPatch(
                (x + 0.7, y - 0.7), w, h,
                boxstyle=f"round,pad={pad},rounding_size={r}",
                facecolor="#D6CEC2", edgecolor="none", alpha=0.38, zorder=z - 0.5,
            ))
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad={pad},rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
        ax.add_patch(p)
        return p

    # ---- SECTION (a): Isolated Inference ----
    ax.text(2.2, 101.5, "(a) Isolated inference", fontsize=8.3, fontweight="bold", color=INK, va="center")
    ax.text(97.8, 101.5, "Static benchmark view", fontsize=6.7, color=MUTED, ha="right", va="center", style="italic")

    rbox(2.0, 84.0, 96.0, 14.2, "#F6F2EB", "#D6CEC2", lw=0.75, r=2.6, shadow=True, z=1)
    # Left accent bar
    rbox(2.0, 84.0, 2.0, 14.2, MUTED, "none", lw=0, r=0.8, z=2)

    nodes_a = [
        (6.0, 20.5, "Prompt", "input tokens", "#FFFFFF", TEAL_COL),
        (31.2, 19.0, "LLM", "single call", "#FFFFFF", QWEN_COL),
        (54.8, 19.5, "Reply", "1 response", "#FFFFFF", INDIGO_COL),
    ]
    for nx, nw, title, sub, fc, ec in nodes_a:
        rbox(nx, 86.2, nw, 9.8, fc, ec, lw=0.9, r=1.8, z=3)
        ax.text(nx + nw / 2, 92.6, title, fontsize=7.3, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(nx + nw / 2, 88.6, sub, fontsize=6.0, color=MUTED, ha="center", va="center", zorder=4)

    for x0, x1 in ((26.8, 30.9), (50.5, 54.5)):
        ax.add_patch(FancyArrowPatch(
            (x0, 91.1), (x1, 91.1),
            arrowstyle="-|>,head_length=3.4,head_width=2.1",
            color=MUTED, lw=1.0, zorder=4,
        ))
    # Outcome pill on right
    rbox(79.2, 86.5, 16.8, 9.2, "#E6DFD5", "#8C8277", lw=0.7, r=1.8, z=3)
    ax.text(87.6, 92.5, "Cost /", fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(87.6, 88.8, "request", fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.add_patch(FancyArrowPatch(
        (74.6, 91.1), (78.9, 91.1),
        arrowstyle="-|>,head_length=3.2,head_width=2.0",
        color=MUTED, lw=0.95, ls="--", zorder=4,
    ))

    # Transition divider (clean pill + visible downward arrow)
    rbox(15.5, 78.7, 69.0, 4.6, QWEN_TINT, QWEN_COL, lw=0.7, r=2.1, z=5)
    ax.text(50, 81.0, "Autonomous multi-turn deployment", fontsize=6.3, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=6)
    ax.add_patch(FancyArrowPatch(
        (50, 78.6), (50, 75.3),
        arrowstyle="-|>,head_length=3.6,head_width=2.4",
        color=QWEN_COL, lw=1.35, zorder=4,
    ))

    # ---- SECTION (b): Interactive Closed-Loop Agent ----
    ax.text(2.2, 73.2, "(b) Interactive LLM agent", fontsize=8.3, fontweight="bold", color=INK, va="center")
    ax.text(97.8, 73.2, "This study (432 episodes)", fontsize=6.7, color=ACCENT_SIG, fontweight="semibold", ha="right", va="center")

    rbox(2.0, 2.8, 96.0, 67.6, PANEL_BG, "#8C8277", lw=0.85, r=3.0, shadow=True, z=1)

    # Top row: 3 experimental levers (colored pills)
    levers = [
        (4.2, 29.2, "Prompt language", "6 languages", TEAL_COL, TEAL_TINT),
        (35.4, 29.2, "Model size & stack", "6 LLMs · 4B–31B", QWEN_COL, QWEN_TINT),
        (66.6, 29.2, "Reasoning mode", "Thinking off / on", GEMMA_COL, GEMMA_TINT),
    ]
    for lx, lw_w, title, sub, col, tint in levers:
        rbox(lx, 58.6, lw_w, 10.2, tint, col, lw=0.95, r=2.0, z=3)
        ax.text(lx + lw_w / 2, 65.5, title, fontsize=6.2, fontweight="bold", color=col, ha="center", va="center", zorder=4)
        ax.text(lx + lw_w / 2, 61.3, sub, fontsize=5.8, color=INK, ha="center", va="center", zorder=4)

    # Downward arrows from levers into the closed loop
    for cx, col in ((19.0, TEAL_COL), (50.0, QWEN_COL), (81.0, GEMMA_COL)):
        ax.add_patch(FancyArrowPatch(
            (cx, 58.3), (cx, 51.8),
            arrowstyle="-|>,head_length=3.6,head_width=2.2",
            color=col, lw=1.05, zorder=4,
        ))

    # Closed-loop enclosure box
    rbox(4.5, 25.0, 91.0, 26.6, "white", "#D6CEC2", lw=0.85, r=2.6, ls="--", z=2)

    # 3 interactive loop stages with colored headers
    stages = [
        (6.5, 26.0, "Environment", "Melting Pot\nPD & Cooking", GEMMA_COL, GEMMA_TINT),
        (37.0, 26.0, "LLM agent", "Observe, plan\n& act", QWEN_COL, QWEN_TINT),
        (67.5, 26.0, "Model server", "vLLM + MTP\nRTX A6000", INDIGO_COL, INDIGO_TINT),
    ]
    for sx, sw, hdr, body, col, tint in stages:
        rbox(sx, 32.8, sw, 16.6, tint, col, lw=0.9, r=2.0, z=3)
        rbox(sx, 43.8, sw, 5.6, col, "none", lw=0, r=1.6, z=4)
        ax.text(sx + sw / 2, 46.6, hdr, fontsize=6.8, fontweight="bold", color="white", ha="center", va="center", zorder=5)
        ax.text(sx + sw / 2, 38.2, body, fontsize=6.2, color=INK, ha="center", va="center", linespacing=1.22, zorder=5)

    # Bidirectional loop arrows between stages
    ax.add_patch(FancyArrowPatch(
        (32.7, 41.8), (36.8, 41.8),
        arrowstyle="-|>,head_length=3.0,head_width=1.9", color=GEMMA_COL, lw=1.0, zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        (36.8, 37.0), (32.7, 37.0),
        arrowstyle="-|>,head_length=3.0,head_width=1.9", color=QWEN_COL, lw=1.0, zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        (63.2, 41.8), (67.3, 41.8),
        arrowstyle="-|>,head_length=3.0,head_width=1.9", color=QWEN_COL, lw=1.0, zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        (67.3, 37.0), (63.2, 37.0),
        arrowstyle="-|>,head_length=3.0,head_width=1.9", color=INDIGO_COL, lw=1.0, zorder=5,
    ))

    # Loop feedback pill at bottom of dashed loop box
    rbox(8.0, 26.3, 84.0, 5.0, "#F3EEE6", "#8C8277", lw=0.65, r=2.2, z=4)
    ax.text(50.0, 28.8, "Repeated closed loop: 300 frames · up to 256 calls", fontsize=5.9, fontweight="semibold", color=INK, ha="center", va="center", zorder=5)

    # Downward arrows to outcomes
    ax.add_patch(FancyArrowPatch(
        (27.5, 24.8), (27.5, 18.8),
        arrowstyle="-|>,head_length=4.0,head_width=2.5", color=ACCENT_SIG, lw=1.25, zorder=4,
    ))
    ax.add_patch(FancyArrowPatch(
        (72.5, 24.8), (72.5, 18.8),
        arrowstyle="-|>,head_length=4.0,head_width=2.5", color=TEAL_COL, lw=1.25, zorder=4,
    ))

    # Bottom dual outcome cards
    rbox(4.5, 5.2, 43.8, 13.2, ACCENT_BAND, ACCENT_SIG, lw=1.0, r=2.2, z=3)
    rbox(4.5, 5.2, 2.2, 13.2, ACCENT_SIG, "none", lw=0, r=0.8, z=4)
    ax.text(27.5, 14.3, "Cumulative GPU energy", fontsize=6.8, fontweight="bold", color=ACCENT_SIG, ha="center", va="center", zorder=5)
    ax.text(27.5, 9.1, "NVML Wh · decode volume\nactive time & " + r"CO$_2$e", fontsize=5.8, color=INK, ha="center", va="center", linespacing=1.22, zorder=5)

    rbox(51.7, 5.2, 43.8, 13.2, TEAL_TINT, TEAL_COL, lw=1.0, r=2.2, z=3)
    rbox(51.7, 5.2, 2.2, 13.2, TEAL_COL, "none", lw=0, r=0.8, z=4)
    ax.text(74.6, 14.3, "Cooperative outcomes", fontsize=6.8, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=5)
    ax.text(74.6, 9.1, "Collective return (PD, CC)\nfocal cooperation share", fontsize=5.8, color=INK, ha="center", va="center", linespacing=1.22, zorder=5)

    save(fig, "acl_intro_figure_one_column")


# ---------------------------------------------------------------------------
# New Figure 1 (Introduction): Compact Conceptual Problem Overview (3.0315 x 3.55 in)
# Purely conceptual Panel (a) (no empirical % results before Section 4),
# compact height tuned for balanced Page 1 two-column flow.
# ---------------------------------------------------------------------------
def make_fig_v2_intro_problem(
    c: pd.DataFrame,
    rq1: pd.DataFrame,
    rq2: pd.DataFrame,
    cells: pd.DataFrame,
    rq3_as: pd.DataFrame,
) -> None:
    """Minimalist ACL Editorial Patchwork Figure 1 (Option 1A, COL_W x 4.68 in).

    Combines 100% authentic experimental evidence on pure white:
      (a) Real Melting Pot ep-0063 CC frame + verbatim requests.jsonl loop excerpt
          (Qwen3.5 4B 8,000-token cap vs. Gemma 4 E4B 373-token stop) and matched-seed
          EN vs. ZH verbosity excerpt (Gemma 4 12B call 0: 138 vs. 292 output tokens).
      (b) Real 1 Hz NVML cumulative GPU energy traces (ep-0063, power-samples.jsonl).
      (c) Real empirical OLS language ratios (rq1_language.csv) and PD cooperation share.
    """
    ink = "#111827"
    muted = "#4B5563"
    hair = "#CBD5E1"
    frame_c = CHROME_COL
    log_bg = "#F8FAFC"
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    ep63_frame_path = (
        ROOT
        / "outputs/v2-collection-qwen3.5-4b/episode-0063/frames"
        / "collaborative_cooking__asymmetric/agent_hm"
        / "scenario_0_2026-12-07_20-50-30/global/world_100.png"
    )
    im_cc = Image.open(ep63_frame_path).convert("RGB")
    cc_ep63_frame = np.asarray(im_cc.resize((im_cc.width * 14, im_cc.height * 14), Image.Resampling.NEAREST))

    def _rq1_lang(code: str) -> dict[str, float]:
        sub = rq1[rq1["contrast"] == code]
        p_row = sub[sub["outcome"] == "Prompt tokens per request"].iloc[0]
        e_row = sub[sub["outcome"] == "GPU energy"].iloc[0]
        return {
            "p_pct": (float(p_row["ratio"]) - 1.0) * 100.0,
            "p_lo": (float(p_row["ci_low"]) - 1.0) * 100.0,
            "p_hi": (float(p_row["ci_high"]) - 1.0) * 100.0,
            "e_pct": (float(e_row["ratio"]) - 1.0) * 100.0,
            "e_lo": (float(e_row["ci_low"]) - 1.0) * 100.0,
            "e_hi": (float(e_row["ci_high"]) - 1.0) * 100.0,
        }

    ar = _rq1_lang("ar")
    zh = _rq1_lang("zh")
    pd_comp = c[c["game"] == "pd"]
    coop_off = float(pd_comp[pd_comp["thinking"] == 0]["pd_cooperation_share"].mean())
    coop_on = float(pd_comp[pd_comp["thinking"] == 1]["pd_cooperation_share"].mean())
    within_rho = float(rq3_as[rq3_as["outcome"] == "pd_cooperation_share"]["spearman_within_cell_median"].iloc[0])
    pooled_rho = float(rq3_as[rq3_as["outcome"] == "pd_cooperation_share"]["spearman_pooled"].iloc[0])

    fig = plt.figure(figsize=(COL_W, 4.72))
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 156)
    ax.axis("off")

    def pbox(x, y, w, h, fc="#FFFFFF", ec=hair, lw=0.65, ls="-", z=2):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))

    # -------------------------------------------------------------------------
    # (a) Real CC frame + Verbatim Loop & EN/ZH Log Excerpts (y=107..155)
    # -------------------------------------------------------------------------
    ax.text(1.0, 153.5, "(a) Real game frame & verbatim log excerpts",
            fontsize=6.45, fontweight="bold", color=ink, va="center")

    # Left: Real CC ep-0063 frame
    pbox(1.0, 108.5, 34.5, 42.0, fc="#FFFFFF", ec=hair, lw=0.65, z=2)
    pbox(2.2, 117.0, 32.1, 29.8, fc="#000000", ec=ink, lw=0.60, z=3)
    ax.imshow(cc_ep63_frame, extent=[2.35, 34.15, 117.15, 146.65], aspect="auto", interpolation="nearest", zorder=4)
    ax.text(33.7, 146.1, "t=100", fontsize=4.2, fontweight="bold", color="white", ha="right", va="top",
            bbox={"facecolor": COOP_COL, "edgecolor": "none", "boxstyle": "square,pad=0.09"}, zorder=5)
    _place_logo(ax, EXT_DIR / "deepmind.png", 4.6, 112.6, zoom=0.0110, z=6)
    ax.text(7.5, 112.6, "Melting Pot CC\n(ep-0063)", fontsize=4.45, fontweight="bold", color=ink,
            va="center", linespacing=1.15, zorder=5)

    # Right: Dual verbatim requests.jsonl card (Loop cap + EN vs ZH verbosity)
    pbox(37.2, 108.5, 61.8, 42.0, fc=log_bg, ec=hair, lw=0.65, z=2)

    # Top half of card: Q-4B loop vs G-E4B concise (ep-0063 call 7)
    _place_logo(ax, EXT_DIR / "qwen.png", 40.0, 147.6, zoom=0.0102, z=6)
    ax.text(42.7, 147.6, "Q-4B · ep-0063 call 7 (loop cap)", fontsize=4.65, fontweight="bold", color=B_SIG, va="center", zorder=5)
    ax.plot([38.4, 97.8], [145.1, 145.1], color=hair, lw=0.50, zorder=3)
    ax.text(38.9, 142.3, "3. move_to((6,2),(5,4)) -> FAILS", fontsize=4.40, family="monospace", fontweight="bold", color=B_SIG, va="center", zorder=5)
    ax.text(38.9, 138.4, "3. move_to((6,2),(6,4 [8,000 tok]", fontsize=4.40, family="monospace", fontweight="bold", color=B_SIG, va="center", zorder=5)
    _place_logo(ax, EXT_DIR / "gemma.png", 40.0, 134.1, zoom=0.0102, z=6)
    ax.text(42.7, 134.1, "G-E4B (same seed): 373 tok · stop", fontsize=4.55, fontweight="bold", color=B_GEMMA, va="center", zorder=5)

    # Divider between Loop log & EN/ZH log
    ax.plot([38.2, 98.0], [130.6, 130.6], color=hair, lw=0.65, zorder=3)

    # Bottom half of card: Matched-seed EN vs ZH verbosity (Gemma 4 12B call 0)
    ax.text(38.9, 127.6, "Matched EN vs. ZH (G-12B · call 0)", fontsize=4.65, fontweight="bold", color=ink, va="center", zorder=5)
    ax.text(38.9, 123.5, "EN (779p->138g):", fontsize=4.35, fontweight="bold", color=muted, va="center", zorder=5)
    ax.text(59.4, 123.5, "\"High-level strategy: I will...\"", fontsize=4.25, style="italic", color=muted, va="center", zorder=5)
    ax.text(38.9, 118.8, "ZH (745p->292g, 2.1×):", fontsize=4.35, fontweight="bold", color=B_SIG, va="center", zorder=5)
    if CJK_FONT_PATH.exists():
        cjk_fp = FontProperties(fname=str(CJK_FONT_PATH), size=4.65)
        ax.text(38.9, 114.2, "高级策略：我的首要目标是与搭档协作", fontproperties=cjk_fp, color=B_SIG, va="center", zorder=5)
        ax.text(76.2, 114.2, "...", fontsize=4.65, fontweight="bold", color=B_SIG, ha="left", va="center", zorder=5)
    else:
        ax.text(38.9, 114.2, "[292 Chinese output tokens]", fontsize=4.35, color=B_SIG, va="center", zorder=5)
    ax.text(38.9, 110.4, "Shorter prompt, 2.1× output tokens", fontsize=4.25, color=muted, va="center", zorder=5)

    # -------------------------------------------------------------------------
    # (b) Real 1 Hz NVML Cumulative Wh Trace (y=46..103)
    # -------------------------------------------------------------------------
    ax.text(1.0, 103.8, "(b) Real 1 Hz NVML GPU energy trace (matched-seed CC)",
            fontsize=6.45, fontweight="bold", color=ink, va="center")
    _place_logo(ax, EXT_DIR / "nvidia.png", 96.0, 103.8, zoom=0.0120, z=6)

    ax_nvml = fig.add_axes([0.165, 0.340, 0.815, 0.305], zorder=5)
    ax_nvml.set_facecolor("#FFFFFF")
    ax_nvml.grid(True, axis="y", color="#EFEFEF", lw=0.55, zorder=0)
    ax_nvml.set_axisbelow(True)

    specs = [
        ("v2-collection-qwen3.5-4b",  "qwen3.5-4b",  B_SIG,   "-",  1.85, "o"),
        ("v2-collection-qwen3.5-27b", "qwen3.5-27b", B_QWEN,  "-",  1.55, "o"),
        ("v2-collection-gemma4-31b",  "gemma4-31b",  B_GEMMA, "-",  1.55, "s"),
        ("v2-collection-gemma4-e4b",  "gemma4-e4b",  B_GEMMA, "--", 1.35, "s"),
    ]
    ann_cfg = {
        "qwen3.5-4b":  (53.0, 354.0, "right", "Q-4B (loops)\n369 Wh · score 400"),
        "qwen3.5-27b": (37.5, 256.0, "right", "Q-27B (6.8× larger)\n206 Wh · score 480"),
        "gemma4-31b":  (28.0, 102.0, "left",  "G-31B: 48 Wh (score 440)"),
        "gemma4-e4b":  (28.0,  42.0, "left",  "G-E4B: 26 Wh (score 400)"),
    }
    for alloc, mkey, col, ls, lw, mk in specs:
        t_min, _, wh = _load_nvml_series(alloc, "episode-0063")
        if len(t_min) > 220:
            idx = np.unique(np.append(np.linspace(0, len(t_min) - 1, 220, dtype=int), len(t_min) - 1))
            t_min, wh = t_min[idx], wh[idx]
        ax_nvml.plot(t_min, wh, color=col, lw=lw, ls=ls, zorder=4)
        ax_nvml.scatter(t_min[-1], wh[-1], marker=mk, s=24, facecolors=col, edgecolors=ink, linewidths=0.75, zorder=5)
        tx, ty, ha, txt = ann_cfg[mkey]
        ax_nvml.annotate(
            txt, xy=(t_min[-1], wh[-1]), xytext=(tx, ty),
            fontsize=5.45, fontweight="bold", color=col, ha=ha, va="center",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.70, "alpha": 0.85, "shrinkA": 1.5, "shrinkB": 3.5},
            path_effects=halo, zorder=6,
        )

    ax_nvml.plot([7.2, 76.5], [26.0, 26.0], color=B_GEMMA, lw=0.65, ls=":", alpha=0.65, zorder=2.5)
    ax_nvml.annotate("", xy=(76.5, 358), xytext=(76.5, 28),
                     arrowprops={"arrowstyle": "<->", "color": B_SIG, "lw": 0.85, "ls": "--"}, zorder=3.5)
    ax_nvml.text(74.0, 186, "14× Wh\nsame score\n(400)", fontsize=5.25, fontweight="bold", color=B_SIG,
                 ha="right", va="center",
                 bbox={"facecolor": "#FFFFFF", "edgecolor": B_SIG, "lw": 0.65, "boxstyle": "square,pad=0.18"},
                 zorder=6)

    ax_nvml.set_xlim(0, 82)
    ax_nvml.set_ylim(0, 412)
    ax_nvml.set_xticks([0, 20, 40, 60, 80])
    ax_nvml.set_yticks([0, 100, 200, 300, 400])
    ax_nvml.tick_params(axis="both", labelsize=6.0, length=2.5, pad=2.0)
    ax_nvml.set_xlabel("Episode wall time (min), matched-seed CC", fontsize=6.3, fontweight="bold", labelpad=2.0)
    ax_nvml.set_ylabel("Cumulative GPU energy (Wh)", fontsize=6.3, fontweight="bold", labelpad=2.0)
    ax_nvml.spines["top"].set_visible(False)
    ax_nvml.spines["right"].set_visible(False)
    ax_nvml.spines["left"].set_linewidth(0.90)
    ax_nvml.spines["bottom"].set_linewidth(0.90)

    # -------------------------------------------------------------------------
    # (c) Real Empirical Summary from episodes.csv & rq1_language.csv (y=2..41)
    # -------------------------------------------------------------------------
    ax.text(1.0, 39.8, "(c) Language energy & PD cooperation (n=421 episodes)",
            fontsize=6.45, fontweight="bold", color=ink, va="center")

    ax_lang = fig.add_axes([0.105, 0.064, 0.505, 0.168], zorder=5)
    ax_lang.set_facecolor("#FFFFFF")
    ax_lang.axvline(0, color=ink, lw=0.75, zorder=2)
    ax_lang.grid(True, axis="x", color="#EFEFEF", lw=0.50, zorder=0)
    ax_lang.set_axisbelow(True)

    bh = 0.32
    y_ar, y_zh = 1.0, 0.0
    ax_lang.barh(y_ar + 0.18, ar["p_pct"], height=bh, color="#CBD5E1", edgecolor=ink, lw=0.60, zorder=3)
    ax_lang.barh(y_ar - 0.18, ar["e_pct"], height=bh, color=frame_c, edgecolor=ink, lw=0.60, zorder=3)
    ax_lang.barh(y_zh + 0.18, zh["p_pct"], height=bh, color="#CBD5E1", edgecolor=ink, lw=0.60, zorder=3)
    ax_lang.barh(y_zh - 0.18, zh["e_pct"], height=bh, color=B_SIG, edgecolor=ink, lw=0.60, zorder=3)
    for yv, val, lo, hi in (
        (y_ar + 0.18, ar["p_pct"], ar["p_lo"], ar["p_hi"]),
        (y_ar - 0.18, ar["e_pct"], ar["e_lo"], ar["e_hi"]),
        (y_zh + 0.18, zh["p_pct"], zh["p_lo"], zh["p_hi"]),
        (y_zh - 0.18, zh["e_pct"], zh["e_lo"], zh["e_hi"]),
    ):
        ax_lang.errorbar(val, yv, xerr=[[val - lo], [hi - val]], fmt="none", ecolor=ink, elinewidth=0.70, capsize=1.5, zorder=4)

    ax_lang.text(ar["p_hi"] + 1.5, y_ar + 0.18, "+24% prompt", fontsize=4.85, fontweight="bold", color=muted, va="center")
    ax_lang.text(ar["e_hi"] + 1.5, y_ar - 0.18, "+4% Wh (n.s.)", fontsize=4.85, color=muted, va="center")
    ax_lang.text(zh["p_hi"] + 1.5, y_zh + 0.18, "+1% prompt", fontsize=4.85, fontweight="bold", color=muted, va="center")
    ax_lang.text(zh["e_hi"] + 1.5, y_zh - 0.18, "+20%* Wh", fontsize=5.05, fontweight="bold", color=B_SIG, va="center")

    ax_lang.set_yticks([y_zh, y_ar])
    ax_lang.set_yticklabels(["ZH", "AR"], fontsize=6.0, fontweight="bold")
    ax_lang.set_xlim(-9, 62)
    ax_lang.set_xticks([0, 20, 40])
    ax_lang.set_xticklabels(["0%", "+20%", "+40%"], fontsize=5.4)
    ax_lang.tick_params(axis="both", length=2.0, pad=1.5)
    ax_lang.set_xlabel("Change vs. English (95% CI)", fontsize=5.4, fontweight="bold", labelpad=1.5)
    ax_lang.spines["top"].set_visible(False)
    ax_lang.spines["right"].set_visible(False)
    ax_lang.spines["left"].set_linewidth(0.80)
    ax_lang.spines["bottom"].set_linewidth(0.80)

    # Right data card: PD cooperation share (real data from episodes.csv)
    pbox(64.5, 4.5, 34.5, 31.8, fc="#FFFFFF", ec=hair, lw=0.65, z=2)
    ax.text(66.5, 33.4, "PD coop. share", fontsize=5.4, fontweight="bold", color=COOP_COL, va="center", zorder=4)
    ax.text(66.5, 29.8, "(n=211 PD runs)", fontsize=4.6, color=muted, va="center", zorder=4)

    ax.text(66.5, 23.6, "Off", fontsize=5.1, fontweight="bold", color=ink, va="center", zorder=4)
    pbox(73.0, 21.8, 19.0 * coop_off, 3.6, fc=COOP_COL, ec=ink, lw=0.55, z=3)
    ax.text(73.0 + 19.0 * coop_off + 1.4, 23.6, f"{coop_off:.2f}", fontsize=5.2, fontweight="bold", color=COOP_COL, va="center", zorder=4)

    ax.text(66.5, 17.6, "On", fontsize=5.1, fontweight="bold", color=muted, va="center", zorder=4)
    pbox(73.0, 15.8, 19.0 * coop_on, 3.6, fc="#CBD5E1", ec=ink, lw=0.55, z=3)
    ax.text(73.0 + 19.0 * coop_on + 1.4, 17.6, f"{coop_on:.2f} n.s.", fontsize=4.9, color=muted, va="center", zorder=4)

    ax.plot([66.5, 97.0], [12.4, 12.4], color=hair, lw=0.55, zorder=3)
    w_rho_s = f"{within_rho:.3f}".replace("-", "\u2212")
    p_rho_s = f"{pooled_rho:.2f}".replace("-", "\u2212")
    ax.text(81.75, 8.6, f"Within-cell ρ = {w_rho_s}\n(pooled flips to {p_rho_s})",
            fontsize=4.75, fontweight="bold", color=ink, ha="center", va="center", linespacing=1.22, zorder=4)

    save(fig, "fig_v2_intro_problem", add_outer_frame=False, bold_axes=False)


def make_fig_v2_simpson(c: pd.DataFrame, rq3_as: pd.DataFrame) -> None:
    """Compact standalone Figure 6: Simpson's paradox in PD (COL_W x 2.80 in)."""
    fig = plt.figure(figsize=(COL_W, 2.80), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.025, h_pad=0.04)
    ax = fig.add_subplot(111)
    ax.set_facecolor(PANEL_BG)
    halo = [pe.withStroke(linewidth=2.3, foreground="white")]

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

    ax.text(12.2, 0.11, "Gemma 4", fontsize=8.0, fontweight="bold", color=B_GEMMA, ha="left", va="center", path_effects=halo, zorder=5.5)
    ax.text(685.0, 0.07, "Qwen3.5", fontsize=8.0, fontweight="bold", color=B_QWEN, ha="right", va="center", path_effects=halo, zorder=5.5)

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
    ax.set_ylim(-0.04, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="both", labelsize=7.9)
    ax.set_xlabel("Episode GPU energy (Wh)", fontsize=8.2, fontweight="bold")
    ax.set_ylabel("PD coop. share", fontsize=8.2, fontweight="bold")

    row = rq3_as[(rq3_as["game"] == "pd") & (rq3_as["outcome"] == "pd_cooperation_share")].iloc[0]
    ax.text(
        0.97, 0.96,
        f"Pooled: $\\rho = {row['spearman_pooled']:+.2f}$\n"
        f"Within: $\\rho = {row['spearman_within_cell_median']:+.3f}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold",
        color=INK,
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.80, "boxstyle": "square,pad=0.20"},
        zorder=6,
    )

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.25, markersize=4.8, label="Off"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=INK, markeredgecolor=INK, markersize=4.8, label="On"),
        Line2D([0], [0], color=B_SIG, lw=1.9, ls="--", dashes=(3.0, 1.5), label="Pooled"),
        Line2D([0], [0], marker="o", color=B_QWEN, lw=1.5, markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=4.6, label="Qwen3.5"),
        Line2D([0], [0], marker="s", color=B_GEMMA, lw=1.5, markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=4.4, label="Gemma 4"),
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
        handlelength=1.65,
        handletextpad=0.30,
        columnspacing=0.65,
        borderpad=0.24,
        fontsize=7.3,
    )
    apply_tactile_collage_finish(fig, add_outer_frame=False, bold_axes=True)
    ax.yaxis.set_minor_locator(FixedLocator([0.1, 0.3, 0.5, 0.7, 0.9]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_v2_simpson.pdf")
    fig.savefig(OUT_DIR / "fig_v2_simpson.png", dpi=600)
    plt.close(fig)


def make_fig_v2_heuristics(
    rq1: pd.DataFrame,
    rq2: pd.DataFrame,
    rq3_th: pd.DataFrame,
    cells: pd.DataFrame,
) -> None:
    """Discussion Figure 7: Three broken single-turn heuristics (COL_W x 4.75 in)."""
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    prompt_fill = CHROME_TINT
    fig = plt.figure(figsize=(COL_W, 4.75), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.05, hspace=0.10)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.90, 1.32, 1.36])

    def _badge(ax_t, letter: str, title: str, pad: float = 5.5, y_b: float = 1.055) -> None:
        ax_t.set_title(f"      {title}", loc="left", fontsize=7.7, fontweight="bold", color=INK, pad=pad)
        ax_t.text(
            0.0, y_b, letter, transform=ax_t.transAxes,
            fontsize=6.9, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
            bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.16", "lw": 0.8},
        )

    # [A] Shorter prompts do not save energy
    ax_a = fig.add_subplot(gs[0, 0])
    sub_p = rq1[rq1["outcome"] == "Prompt tokens per request"].set_index("contrast")
    sub_e = rq1[rq1["outcome"] == "GPU energy"].set_index("contrast")
    y_pos = np.array([1.0, 0.0])
    bar_h = 0.33
    for i, lg in enumerate(("ar", "zh")):
        p_pct = (float(sub_p.loc[lg, "ratio"]) - 1.0) * 100.0
        p_lo = (float(sub_p.loc[lg, "ci_low"]) - 1.0) * 100.0
        p_hi = (float(sub_p.loc[lg, "ci_high"]) - 1.0) * 100.0
        e_pct = (float(sub_e.loc[lg, "ratio"]) - 1.0) * 100.0
        e_lo = (float(sub_e.loc[lg, "ci_low"]) - 1.0) * 100.0
        e_hi = (float(sub_e.loc[lg, "ci_high"]) - 1.0) * 100.0
        sig = float(sub_e.loc[lg, "p_holm"]) < 0.05
        y_p = y_pos[i] + bar_h / 2 + 0.02
        y_e = y_pos[i] - bar_h / 2 - 0.02

        ax_a.barh(y_p, p_pct, height=bar_h, color="#CBD5E1", edgecolor=INK, lw=0.85, zorder=2)
        ax_a.errorbar(p_pct, y_p, xerr=[[max(0, p_pct - p_lo)], [max(0, p_hi - p_pct)]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.8, zorder=3)
        ax_a.text(max(p_pct, p_hi) + 1.5, y_p, f"+{p_pct:.0f}% prompt", va="center", ha="left", fontsize=6.6, color=B_MUTED, fontweight="bold")

        ecol = B_SIG if sig else B_MUTED
        ax_a.barh(y_e, e_pct, height=bar_h, color=ecol, edgecolor=INK, lw=0.85, zorder=2)
        ax_a.errorbar(e_pct, y_e, xerr=[[max(0, e_pct - e_lo)], [max(0, e_hi - e_pct)]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.8, zorder=3)
        lbl = f"+{e_pct:.0f}%* energy" if sig else f"+{e_pct:.0f}% energy (n.s.)"
        ax_a.text(max(e_pct, e_hi) + 1.5, y_e, lbl, va="center", ha="left", fontsize=6.6, color=B_SIG if sig else B_MUTED, fontweight="bold")

    ax_a.axvline(0.0, color=INK, lw=0.95, zorder=1)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(["AR", "ZH"], fontsize=7.3, fontweight="bold")
    ax_a.get_yticklabels()[1].set_color(B_SIG)
    ax_a.set_xlim(-9, 57)
    ax_a.set_xticks([0, 10, 20, 30, 40, 50])
    ax_a.set_xticklabels(["0%", "+10%", "+20%", "+30%", "+40%", "+50%"])
    ax_a.tick_params(axis="x", labelsize=7.0)
    ax_a.set_xlabel("Change vs. English (95% CI)", fontsize=7.2, labelpad=2.2)
    ax_a.set_ylim(-0.55, 1.55)
    _badge(ax_a, "A", "Shorter prompts do not save energy", pad=5.2, y_b=1.06)

    # [B] Smaller models are not always cheaper
    ax_b = fig.add_subplot(gs[1, 0])
    cc_off = cells[(cells["game"] == "cc") & (cells["thinking"] == 0)].set_index("model_key").loc[MODELS]
    ys_b = np.array([5.4, 4.4, 3.4, 2.0, 1.0, 0.0])
    for y, m in zip(ys_b, MODELS):
        wh = float(cc_off.loc[m, "geo_wh"])
        lo = float(cc_off.loc[m, "ci_low"])
        hi = float(cc_off.loc[m, "ci_high"])
        col = B_SIG if m == "qwen3.5-4b" else (B_QWEN if m.startswith("qwen") else B_GEMMA)
        ax_b.barh(y, wh, height=0.66, color=col, edgecolor=INK, lw=0.85, alpha=0.93, zorder=2)
        ax_b.errorbar(wh, y, xerr=[[wh - lo], [hi - wh]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.8, zorder=3)
        txt = f"{wh:.0f} (loops)" if m == "qwen3.5-4b" else f"{wh:.0f}"
        ax_b.text(hi + 8, y, txt, va="center", ha="left", fontsize=6.7, fontweight="bold", color=col)

    ax_b.axhline(2.7, color=INK, lw=0.75, ls=":", zorder=1)
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([SHORT[m] for m in MODELS], fontsize=7.1, fontweight="bold")
    for lbl, m in zip(ax_b.get_yticklabels(), MODELS):
        lbl.set_color(B_QWEN if m.startswith("qwen") else B_GEMMA)
    ax_b.set_xlim(0, 625)
    ax_b.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax_b.tick_params(axis="x", labelsize=7.0)
    ax_b.set_xlabel("CC episode GPU energy, reasoning off (Wh)", fontsize=7.2, labelpad=2.2)
    ax_b.set_ylim(-0.6, 6.05)
    ax_b.text(
        0.98, 0.22, "Gemma 4: 4–7× less overall\n(QAT + MTP-4)",
        transform=ax_b.transAxes, ha="right", va="center",
        fontsize=6.25, fontweight="bold", color=B_GEMMA,
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "boxstyle": "square,pad=0.24", "lw": 0.75},
    )
    _badge(ax_b, "B", "Smaller models are not always cheaper", pad=5.2, y_b=1.05)

    # [C] Explicit reasoning raises energy, not cooperation
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 0], width_ratios=[1.14, 1.0], wspace=0.12)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)

    rq2_e = rq2[rq2["outcome"] == "GPU energy"].set_index("contrast").loc[MODELS]
    rq3_c = rq3_th[(rq3_th["game"] == "pd") & (rq3_th["outcome"] == "pd_cooperation_share")].set_index("model").loc[MODELS]
    ys_c = np.array([5.4, 4.4, 3.4, 2.0, 1.0, 0.0])

    ax_c1.axvline(1.0, color=INK, lw=0.95, ls="--", zorder=1)
    ax_c1.axhline(2.7, color=INK, lw=0.75, ls=":", zorder=1)
    for y, m in zip(ys_c, MODELS):
        r = float(rq2_e.loc[m, "ratio"])
        lo = float(rq2_e.loc[m, "ci_low"])
        hi = float(rq2_e.loc[m, "ci_high"])
        col = B_QWEN if m.startswith("qwen") else B_GEMMA
        mk = "o" if m.startswith("qwen") else "s"
        ax_c1.plot([1.0, r], [y, y], color=col, lw=1.6, zorder=2)
        ax_c1.errorbar(r, y, xerr=[[r - lo], [hi - r]], fmt=mk, color=col, markeredgecolor=INK, markeredgewidth=0.75, markersize=4.2, ecolor=col, elinewidth=0.95, capsize=0, zorder=3)
        ax_c1.text(hi + 0.11, y, f"{r:.1f}×*", va="center", ha="left", fontsize=6.3, fontweight="bold", color=col)

    ax_c1.set_yticks(ys_c)
    ax_c1.set_yticklabels([SHORT[m] for m in MODELS], fontsize=7.1, fontweight="bold")
    for lbl, m in zip(ax_c1.get_yticklabels(), MODELS):
        lbl.set_color(B_QWEN if m.startswith("qwen") else B_GEMMA)
    ax_c1.set_xlim(0.75, 5.25)
    ax_c1.set_xticks([1, 2, 3, 4, 5])
    ax_c1.set_xticklabels(["1×", "2×", "3×", "4×", "5×"])
    ax_c1.tick_params(axis="x", labelsize=7.0)
    ax_c1.set_xlabel("GPU energy (On/Off)", fontsize=7.0, labelpad=2.2)
    ax_c1.set_ylim(-0.6, 6.05)

    ax_c2.axvline(0.0, color=INK, lw=0.95, ls="--", zorder=1)
    ax_c2.axhline(2.7, color=INK, lw=0.75, ls=":", zorder=1)
    for y, m in zip(ys_c, MODELS):
        d = float(rq3_c.loc[m, "on_minus_off"])
        lo = float(rq3_c.loc[m, "ci_low"])
        hi = float(rq3_c.loc[m, "ci_high"])
        col = B_QWEN if m.startswith("qwen") else B_GEMMA
        mk = "o" if m.startswith("qwen") else "s"
        ax_c2.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt=mk, color="white", markeredgecolor=col, markeredgewidth=1.1, markersize=4.2, ecolor=col, elinewidth=0.95, capsize=0, zorder=3)

    ax_c2.set_xlim(-0.37, 0.23)
    ax_c2.set_xticks([-0.3, 0.0, 0.2])
    ax_c2.set_xticklabels(["−0.3", "0", "+0.2"])
    ax_c2.tick_params(axis="x", labelsize=7.0)
    ax_c2.set_xlabel("PD coop. Δ (On−Off)", fontsize=7.0, labelpad=2.2)
    ax_c2.text(
        0.04, 0.95, "All n.s.", transform=ax_c2.transAxes,
        ha="left", va="top", fontsize=6.4, fontweight="bold", color=B_MUTED,
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "boxstyle": "square,pad=0.18", "lw": 0.7},
    )
    _badge(ax_c1, "C", " Reasoning raises energy, not cooperation", pad=5.2, y_b=1.05)

    fig.align_ylabels([ax_a, ax_b, ax_c1])
    leg_top = [
        Line2D([0], [0], marker="o", color=B_QWEN, markeredgecolor=INK, markeredgewidth=0.75, markersize=4.2, lw=1.4, label="Qwen3.5"),
        Line2D([0], [0], marker="s", color=B_GEMMA, markeredgecolor=INK, markeredgewidth=0.75, markersize=4.2, lw=1.4, label="Gemma 4"),
        Patch(facecolor=B_SIG, edgecolor=INK, lw=0.75, label="Anomaly"),
        Patch(facecolor="#CBD5E1", edgecolor=INK, lw=0.75, label="Prompt"),
        Line2D([0], [0], marker="o", color=B_MUTED, markerfacecolor="white", markeredgecolor=B_MUTED, markeredgewidth=1.0, markersize=3.9, lw=0, label="n.s."),
    ]
    fig.legend(
        handles=leg_top, loc="outside upper center", ncol=5, frameon=True,
        handlelength=0.9, handletextpad=0.25, columnspacing=0.48, borderpad=0.26,
        fontsize=6.2,
    )

    apply_tactile_collage_finish(fig, add_outer_frame=False, bold_axes=True)
    ax_c2.spines["left"].set_visible(False)
    ax_c2.tick_params(axis="y", which="both", left=False, labelleft=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_v2_heuristics.pdf")
    fig.savefig(OUT_DIR / "fig_v2_heuristics.png", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Manim-Style White-Canvas Editorial Prototype for Figure 1 (3.0315 x 3.62 in)
# Borderless airy canvas, cubic-Bezier curly braces, circular closed-loop orbit,
# Riemann-shaded GPU power integral, and arrowed Manim coordinate axes.
# ---------------------------------------------------------------------------
def make_fig_v2_intro_manim() -> None:
    fig = plt.figure(figsize=(COL_W, 3.62), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 119.4)
    ax.axis("off")

    def curly_brace_up(x0: float, x1: float, y: float, h: float, col: str, lw: float = 0.85) -> None:
        """Draw a smooth Manim-style upward-pointing cubic-Bezier curly brace."""
        xm = 0.5 * (x0 + x1)
        w = x1 - x0
        c = min(w * 0.14, 2.2)
        verts = [
            (x0, y),
            (x0, y + h * 0.65),
            (x0 + c, y + h * 0.50),
            (xm - c, y + h * 0.50),
            (xm - c * 0.25, y + h * 0.50),
            (xm, y + h * 0.65),
            (xm, y + h),
            (xm, y + h * 0.65),
            (xm + c * 0.25, y + h * 0.50),
            (xm + c, y + h * 0.50),
            (x1 - c, y + h * 0.50),
            (x1, y + h * 0.65),
            (x1, y),
        ]
        codes = [
            MplPath.MOVETO,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        ]
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=col, lw=lw, capstyle="round", zorder=4))

    def pill(x: float, y: float, w: float, h: float, fc: str, ec: str, lw: float = 0.85, r: float = 1.8, z: float = 3) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
        ))

    def manim_axes(x0: float, x1: float, y0: float, y1: float, col: str = "#3D3631", lw: float = 0.85) -> None:
        """Draw crisp Manim-style coordinate axes with slender arrowheads."""
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y0), arrowstyle="-|>,head_length=2.8,head_width=1.6", color=col, lw=lw, zorder=3))
        ax.add_patch(FancyArrowPatch((x0, y0), (x0, y1), arrowstyle="-|>,head_length=2.8,head_width=1.6", color=col, lw=lw, zorder=3))

    # Subtle airy section hairlines (no heavy outer grey boxes!)
    ax.plot([2.5, 97.5], [78.6, 78.6], color="#E6DFD5", lw=0.75, zorder=1)
    ax.plot([2.5, 97.5], [35.4, 35.4], color="#E6DFD5", lw=0.75, zorder=1)

    # =======================================================================
    # (a) MULTILINGUAL & COMPUTE INPUTS (y = 80..117.5)
    # =======================================================================
    ax.text(2.5, 116.4, "(a) Language & compute inputs", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(97.5, 116.4, "Static vs. interactive", fontsize=6.1, color=MUTED, style="italic", ha="right", va="center")

    # Manim curly braces over Prompt & Output token streams
    curly_brace_up(17.8, 37.8, 108.4, 2.6, TEAL_COL, lw=0.85)
    ax.text(27.8, 112.4, "Prompt tokens", fontsize=5.8, fontweight="bold", color=TEAL_COL, ha="center", va="center")

    curly_brace_up(41.8, 66.2, 108.4, 2.6, ACCENT_SIG, lw=0.85)
    ax.text(54.0, 112.4, "Generated output", fontsize=5.8, fontweight="bold", color=ACCENT_SIG, ha="center", va="center")

    # Proportional token streams floating on crisp white
    streams = [
        ("EN", 4, 4, "#8C8277", "baseline", False),
        ("NL/AR", 6, 4, "#8C8277", "longer prompt", False),
        ("ZH", 4, 7, ACCENT_SIG, "longer output", True),
    ]
    tw, tg = 2.65, 0.72
    for idx, (code, n_in, n_out, out_col, note, is_hi) in enumerate(streams):
        ry = 104.4 - idx * 5.6
        if is_hi:
            pill(2.5, ry - 2.35, 95.0, 4.7, "#F8ECEF", "#D4A1AF", lw=0.7, r=1.4, z=1.5)
        ax.text(4.2, ry, code, fontsize=6.1, fontweight="bold",
                color=ACCENT_SIG if is_hi else INK, va="center", zorder=3)
        for k in range(n_in):
            ax.add_patch(FancyBboxPatch(
                (17.8 + k * (tw + tg), ry - 1.05), tw, 2.1,
                boxstyle="round,pad=0,rounding_size=0.45",
                facecolor=TEAL_COL, edgecolor="none", alpha=0.88 - 0.04 * k, zorder=3,
            ))
        ax.plot([39.8, 39.8], [ry - 1.7, ry + 1.7], color="#D6CEC2", lw=0.75, ls=":", zorder=2.5)
        for k in range(n_out):
            ax.add_patch(FancyBboxPatch(
                (41.8 + k * (tw + tg), ry - 1.05), tw, 2.1,
                boxstyle="round,pad=0,rounding_size=0.45",
                facecolor=out_col, edgecolor="none", alpha=(0.58 + 0.06 * k) if is_hi else 0.62, zorder=3,
            ))
        ax.text(96.0, ry, note, fontsize=5.6,
                color=ACCENT_SIG if is_hi else MUTED,
                fontweight="bold" if is_hi else "normal", ha="right", va="center", zorder=3)

    # Minimal geometric parameter strip (circles + reasoning switch, no bulky boxes)
    # Left: Model size progression (3 growing Cobalt circles)
    for cx, rad, alp in ((6.2, 1.15, 0.40), (10.2, 1.55, 0.68), (15.0, 2.00, 0.96)):
        ax.add_patch(Circle((cx, 84.4), radius=rad, facecolor=QWEN_COL, edgecolor="white", lw=0.5, alpha=alp, zorder=3))
    ax.text(19.2, 85.4, "Model size", fontsize=6.0, fontweight="bold", color=QWEN_COL, va="center")
    ax.text(19.2, 82.5, "small to large", fontsize=5.3, color=MUTED, va="center")

    # Right: Reasoning toggle (open circle -> filled triangle, matching Figures 5–6!)
    ax.scatter(55.5, 84.4, marker="o", s=26, facecolors="white", edgecolors=GEMMA_COL, linewidths=1.35, zorder=4)
    ax.add_patch(FancyArrowPatch((58.0, 84.4), (63.4, 84.4), arrowstyle="-|>,head_length=2.7,head_width=1.6", color=GEMMA_COL, lw=1.0, zorder=3))
    ax.scatter(65.6, 84.4, marker="^", s=32, facecolors=GEMMA_COL, edgecolors="white", linewidths=0.5, zorder=4)
    ax.text(69.5, 85.4, "Explicit reasoning", fontsize=6.0, fontweight="bold", color=GEMMA_COL, va="center")
    ax.text(69.5, 82.5, "off vs. on", fontsize=5.3, color=MUTED, va="center")

    # =======================================================================
    # (b) MULTI-TURN ORBIT & ACCUMULATED GPU ENERGY (y = 37.5..76.5)
    # =======================================================================
    ax.text(2.5, 75.2, "(b) Multi-turn agent loop", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(97.5, 75.2, "Accumulated over a task", fontsize=6.1, color=QWEN_COL, fontweight="semibold", ha="right", va="center")

    # Left: True Manim circular orbit with 3 curved Bezier arrows
    ocx, ocy, orad = 25.0, 54.4, 12.2
    ax.add_patch(Circle((ocx, ocy), radius=orad, facecolor="#FAF7F2", edgecolor="#E6DFD5", lw=0.85, ls="--", zorder=1))

    # Central regime medallion
    ax.text(ocx, ocy + 2.0, "Shared", fontsize=5.7, fontweight="bold", color=INK, ha="center", va="center", zorder=3)
    ax.text(ocx, ocy - 0.8, "game", fontsize=5.7, fontweight="bold", color=INK, ha="center", va="center", zorder=3)
    ax.text(ocx, ocy - 4.0, "2 regimes", fontsize=4.9, color=MUTED, style="italic", ha="center", va="center", zorder=3)

    # 3 Orbit nodes (symmetrical spacing for generous bottom arc)
    pill(15.2, 64.2, 19.6, 5.2, "white", TEAL_COL, lw=1.0, r=2.4, z=4)
    ax.text(25.0, 66.8, "Observe", fontsize=5.9, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=5)

    pill(29.0, 41.4, 20.6, 5.4, "white", QWEN_COL, lw=1.0, r=2.4, z=4)
    ax.text(39.3, 44.1, "Reason & Plan", fontsize=5.45, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=5)

    pill(2.6, 41.4, 14.6, 5.4, "white", GEMMA_COL, lw=1.0, r=2.4, z=4)
    ax.text(9.9, 44.1, "Act", fontsize=5.9, fontweight="bold", color=GEMMA_COL, ha="center", va="center", zorder=5)

    # 3 smooth clockwise curved orbit arrows (even, graceful curvature)
    orbit_arcs = [
        ((35.4, 65.4), (41.2, 47.4), -0.32, TEAL_COL),
        ((28.6, 42.8), (17.8, 42.8), -0.26, QWEN_COL),
        ((8.8, 47.4), (14.6, 65.4), -0.32, GEMMA_COL),
    ]
    for p0, p1, rad_c, col in orbit_arcs:
        ax.add_patch(FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={rad_c}",
            arrowstyle="-|>,head_length=3.3,head_width=2.0",
            color=col, lw=1.15, zorder=3.5,
        ))

    # Right top: Manim-style arrowed axes with Riemann-shaded GPU power integral
    px0, px1, py0, py1 = 56.5, 96.8, 52.8, 69.5
    manim_axes(px0, px1, py0, py1, col="#5E564F", lw=0.82)
    ts = np.linspace(0.03, 0.96, 200)
    pw = np.clip(
        0.12
        + 0.72 * np.exp(-((ts - 0.17) / 0.068) ** 6)
        + 0.78 * np.exp(-((ts - 0.45) / 0.095) ** 6)
        + 0.74 * np.exp(-((ts - 0.77) / 0.105) ** 6),
        0.10, 0.92,
    )
    wxs = px0 + 0.8 + ts * (px1 - px0 - 3.2)
    wys = py0 + pw * (py1 - py0 - 3.5)
    ax.fill_between(wxs, py0 + 0.25, wys, color=ACCENT_SIG, alpha=0.18, zorder=2)
    # Subtle vertical Riemann-slice hairlines inside shaded area
    for idx_s in np.linspace(12, len(ts) - 14, 16, dtype=int):
        ax.plot([wxs[idx_s], wxs[idx_s]], [py0 + 0.25, wys[idx_s]], color=ACCENT_SIG, lw=0.35, alpha=0.28, zorder=2.2)
    ax.plot(wxs, wys, color=ACCENT_SIG, lw=1.25, zorder=3.5)
    ax.text(58.5, 69.4, "GPU energy", fontsize=6.0, fontweight="bold", color=ACCENT_SIG, va="center")
    ax.text(96.0, 69.4, "Power × time", fontsize=5.1, color=MUTED, ha="right", va="center")
    ax.text(54.2, 60.5, "W", fontsize=5.2, color=MUTED, fontweight="semibold", ha="center", va="center")
    ax.text(76.5, 50.4, "Interaction turns", fontsize=5.1, color=MUTED, ha="center", va="center")

    # Right bottom: Clean left-rule editorial callout for Cooperative Outcomes
    ax.plot([56.5, 56.5], [39.2, 47.4], color=TEAL_COL, lw=2.2, solid_capstyle="round", zorder=3)
    ax.text(59.2, 45.7, "Cooperative outcomes", fontsize=6.0, fontweight="bold", color=TEAL_COL, va="center")
    ax.text(59.2, 41.3, "Joint task score & individual\ncooperation across episodes", fontsize=5.2, color=INK, va="center", linespacing=1.18)

    # =======================================================================
    # (c) CENTRAL PROBLEM (y = 2.0..33.8)
    # =======================================================================
    ax.text(2.5, 32.6, "(c) Central problem", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(97.5, 32.6, "Why naive audits mislead", fontsize=6.1, color=ACCENT_SIG, fontweight="semibold", ha="right", va="center")

    # Vertical airy divider between left & right micro-insights
    ax.plot([48.2, 48.2], [3.5, 29.0], color="#E6DFD5", lw=0.75, zorder=1)

    # Left half: Minimalist Cost-outcome decoupling
    ax.text(24.5, 28.0, "Cost–outcome decoupling", fontsize=6.2, fontweight="bold", color=ACCENT_SIG, ha="center", va="center")
    ax.plot([4.5, 44.5], [11.6, 11.6], color="#D6CEC2", lw=0.8, zorder=2)

    for k, bh in enumerate((3.8, 7.2, 11.2)):
        ax.add_patch(FancyBboxPatch(
            (6.0 + k * 4.2, 11.8), 3.0, bh,
            boxstyle="round,pad=0,rounding_size=0.55",
            facecolor=ACCENT_SIG, alpha=0.38 + 0.30 * k, edgecolor="none", zorder=3,
        ))
    ax.add_patch(FancyArrowPatch((6.6, 17.8), (17.2, 25.2), arrowstyle="-|>,head_length=2.8,head_width=1.6", color=ACCENT_SIG, lw=0.95, zorder=4))
    ax.text(11.7, 9.2, "Energy", fontsize=5.8, fontweight="bold", color=ACCENT_SIG, ha="center", va="center")

    ax.text(24.8, 17.4, r"$\neq$", fontsize=13.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    for k, bh in enumerate((6.8, 6.4, 6.7)):
        ax.add_patch(FancyBboxPatch(
            (31.2 + k * 4.2, 11.8), 3.0, bh,
            boxstyle="round,pad=0,rounding_size=0.55",
            facecolor=TEAL_COL, alpha=0.82, edgecolor="none", zorder=3,
        ))
    ax.add_patch(FancyArrowPatch((31.6, 20.6), (42.8, 20.6), arrowstyle="-|>,head_length=2.8,head_width=1.6", color=TEAL_COL, lw=0.9, zorder=4))
    ax.text(36.9, 9.2, "Cooperation", fontsize=5.8, fontweight="bold", color=TEAL_COL, ha="center", va="center")
    ax.text(24.5, 4.3, "More compute need not\nimprove cooperation", fontsize=5.3, color=MUTED, ha="center", va="center", linespacing=1.15)

    # Right half: Manim arrowed coordinate plane for Simpson's paradox
    ax.text(74.8, 28.0, "Simpson's paradox", fontsize=6.2, fontweight="bold", color=QWEN_COL, ha="center", va="center")
    sx0, sx1, sy0, sy1 = 56.2, 97.2, 9.2, 25.0
    manim_axes(sx0, sx1, sy0, sy1, col="#5E564F", lw=0.82)
    ax.text(53.2, 17.2, "Coop.", fontsize=5.3, color=MUTED, fontweight="semibold", ha="center", va="center", rotation=90)
    ax.text(76.7, 6.9, "GPU energy", fontsize=5.3, color=MUTED, fontweight="semibold", ha="center", va="center")

    # Translucent family clusters
    ax.add_patch(Ellipse((66.0, 20.3), width=13.5, height=5.8, angle=6, facecolor=GEMMA_TINT, edgecolor=GEMMA_COL, lw=0.65, ls=":", alpha=0.72, zorder=2))
    ax.add_patch(Ellipse((86.2, 13.0), width=14.0, height=5.6, angle=4, facecolor=QWEN_TINT, edgecolor=QWEN_COL, lw=0.65, ls=":", alpha=0.72, zorder=2))

    g_pts = np.array([[61.4, 20.8], [63.8, 19.1], [66.0, 21.5], [68.2, 19.6], [70.4, 20.7]])
    q_pts = np.array([[81.2, 13.4], [83.6, 11.9], [86.0, 14.0], [88.4, 12.3], [90.8, 13.4]])
    ax.scatter(g_pts[:, 0], g_pts[:, 1], s=11, color=GEMMA_COL, alpha=0.85, linewidths=0, zorder=3.5)
    ax.scatter(q_pts[:, 0], q_pts[:, 1], s=11, color=QWEN_COL, alpha=0.85, linewidths=0, zorder=3.5)

    # Flat within-model vectors vs. dashed misleading pooled vector
    ax.plot([60.2, 71.8], [20.2, 20.4], color=GEMMA_COL, lw=1.55, solid_capstyle="round", zorder=4.5)
    ax.plot([80.0, 92.2], [12.9, 13.1], color=QWEN_COL, lw=1.55, solid_capstyle="round", zorder=4.5)
    ax.plot([60.5, 92.0], [21.6, 11.5], color=ACCENT_SIG, lw=1.35, ls="--", zorder=4.0)

    ax.text(73.6, 23.2, "Within model", fontsize=5.1, fontweight="bold", color=GEMMA_COL, ha="left", va="center", zorder=5)
    ax.text(96.8, 18.6, "Pooled\n(misleading)", fontsize=4.9, fontweight="bold", color=ACCENT_SIG, ha="right", va="center", linespacing=1.08, zorder=5)
    ax.text(74.8, 3.6, "Analyze each model separately", fontsize=5.35, fontweight="bold", color=INK, ha="center", va="center")

    save(fig, "fig_v2_intro_manim")


# ---------------------------------------------------------------------------
# Simplified Conceptual Bridge Figure (Section 2.4 Related Work, 3.0315 x 3.05 in)
# Generalizes the former Fig 1 by stripping study-specific infrastructure
# (vLLM, RTX A6000, 432 episodes, Melting Pot) to synthesize Sections 2.1–2.4.
# ---------------------------------------------------------------------------
def make_fig_v2_related_work_bridge() -> None:
    fig = plt.figure(figsize=(COL_W, 3.05))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100.6)
    ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=0.85, r=2.1, shadow=False, z=2, ls="-"):
        if shadow:
            ax.add_patch(FancyBboxPatch(
                (x + 0.65, y - 0.65), w, h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor="#D6CEC2", edgecolor="none", alpha=0.38, zorder=z - 0.5,
            ))
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        ))

    # ---- SECTION (a): Isolated Inference (Prior Literature) ----
    ax.text(2.0, 97.5, "(a) Isolated inference", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(98.0, 97.5, "Prior single-call studies", fontsize=6.4, color=MUTED, ha="right", va="center", style="italic")

    rbox(2.0, 80.5, 96.0, 13.8, "#F6F2EB", "#D6CEC2", lw=0.78, r=2.4, shadow=True, z=1)
    rbox(2.0, 80.5, 2.0, 13.8, MUTED, "none", lw=0, r=0.8, z=2)

    nodes_a = [
        (6.0, 20.5, "Prompt", "input tokens", "#FFFFFF", TEAL_COL),
        (31.2, 19.0, "LLM", "single call", "#FFFFFF", QWEN_COL),
        (54.8, 19.5, "Reply", "1 response", "#FFFFFF", "#3D3631"),
    ]
    for nx, nw, title, sub, fc, ec in nodes_a:
        rbox(nx, 82.6, nw, 9.6, fc, ec, lw=0.88, r=1.7, z=3)
        ax.text(nx + nw / 2, 88.9, title, fontsize=7.2, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(nx + nw / 2, 85.0, sub, fontsize=5.9, color=MUTED, ha="center", va="center", zorder=4)

    for x0, x1 in ((26.8, 30.9), (50.5, 54.5)):
        ax.add_patch(FancyArrowPatch(
            (x0, 87.4), (x1, 87.4),
            arrowstyle="-|>,head_length=3.3,head_width=2.0",
            color=MUTED, lw=1.0, zorder=4,
        ))
    rbox(79.2, 82.9, 16.8, 9.0, "#E6DFD5", "#8C8277", lw=0.7, r=1.7, z=3)
    ax.text(87.6, 88.8, "Cost /", fontsize=6.4, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(87.6, 85.1, "request", fontsize=6.4, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.add_patch(FancyArrowPatch(
        (74.6, 87.4), (78.9, 87.4),
        arrowstyle="-|>,head_length=3.1,head_width=1.9",
        color=MUTED, lw=0.95, ls="--", zorder=4,
    ))

    # Transition pill + arrow
    rbox(16.0, 74.8, 68.0, 4.5, QWEN_TINT, QWEN_COL, lw=0.7, r=2.1, z=5)
    ax.text(50.0, 77.05, "Sustained multi-turn interaction", fontsize=6.2, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=6)
    ax.add_patch(FancyArrowPatch(
        (50.0, 74.6), (50.0, 71.4),
        arrowstyle="-|>,head_length=3.5,head_width=2.3",
        color=QWEN_COL, lw=1.35, zorder=4,
    ))

    # ---- SECTION (b): Interactive Multi-Agent Setting (Conceptual) ----
    ax.text(2.0, 69.5, "(b) Interactive LLM agent", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(98.0, 69.5, "Task-level perspective", fontsize=6.4, color=TEAL_COL, fontweight="semibold", ha="right", va="center")

    rbox(2.0, 2.2, 96.0, 64.5, PANEL_BG, "#8C8277", lw=0.85, r=2.8, shadow=True, z=1)

    # 3 conceptual research threads from Sections 2.1–2.3
    levers = [
        (4.2, 29.2, "Interface language", "input & output length", TEAL_COL, TEAL_TINT),
        (35.4, 29.2, "Model size", "cost per token", QWEN_COL, QWEN_TINT),
        (66.6, 29.2, "Test-time compute", "explicit reasoning", GEMMA_COL, GEMMA_TINT),
    ]
    for lx, lw_w, title, sub, col, tint in levers:
        rbox(lx, 54.8, lw_w, 9.8, tint, col, lw=0.92, r=1.9, z=3)
        ax.text(lx + lw_w / 2, 61.5, title, fontsize=6.0, fontweight="bold", color=col, ha="center", va="center", zorder=4)
        ax.text(lx + lw_w / 2, 57.5, sub, fontsize=5.5, color=INK, ha="center", va="center", zorder=4)

    for cx, col in ((18.8, TEAL_COL), (50.0, QWEN_COL), (81.2, GEMMA_COL)):
        ax.add_patch(FancyArrowPatch(
            (cx, 54.5), (cx, 48.6),
            arrowstyle="-|>,head_length=3.5,head_width=2.1",
            color=col, lw=1.05, zorder=4,
        ))

    # Closed-loop enclosure
    rbox(4.5, 22.8, 91.0, 25.5, "white", "#D6CEC2", lw=0.85, r=2.4, ls="--", z=2)

    stages = [
        (6.5, 26.0, "Environment", "Common-interest\n& mixed-motive", GEMMA_COL, GEMMA_TINT),
        (37.0, 26.0, "LLM agent", "Observe, plan\n& act", QWEN_COL, QWEN_TINT),
        (67.5, 26.0, "Inference", "Repeated calls\n& generation", "#3D3631", "#F3EEE6"),
    ]
    for sx, sw, hdr, body, col, tint in stages:
        rbox(sx, 30.2, sw, 16.0, tint, col, lw=0.88, r=1.9, z=3)
        rbox(sx, 40.8, sw, 5.4, col, "none", lw=0, r=1.5, z=4)
        ax.text(sx + sw / 2, 43.5, hdr, fontsize=6.6, fontweight="bold", color="white", ha="center", va="center", zorder=5)
        ax.text(sx + sw / 2, 35.4, body, fontsize=5.9, color=INK, ha="center", va="center", linespacing=1.2, zorder=5)

    for (x0, x1, y, col) in (
        (32.7, 36.8, 39.0, GEMMA_COL),
        (36.8, 32.7, 34.4, QWEN_COL),
        (63.2, 67.3, 39.0, QWEN_COL),
        (67.3, 63.2, 34.4, "#3D3631"),
    ):
        ax.add_patch(FancyArrowPatch(
            (x0, y), (x1, y),
            arrowstyle="-|>,head_length=2.9,head_width=1.8", color=col, lw=1.0, zorder=5,
        ))

    rbox(10.0, 24.1, 80.0, 4.7, "#F3EEE6", "#8C8277", lw=0.65, r=2.1, z=4)
    ax.text(50.0, 26.45, "Repeated decisions, retries & trajectories over a task", fontsize=5.7, fontweight="semibold", color=INK, ha="center", va="center", zorder=5)

    ax.add_patch(FancyArrowPatch(
        (26.5, 22.6), (26.5, 17.2),
        arrowstyle="-|>,head_length=3.8,head_width=2.4", color=ACCENT_SIG, lw=1.25, zorder=4,
    ))
    ax.add_patch(FancyArrowPatch(
        (73.5, 22.6), (73.5, 17.2),
        arrowstyle="-|>,head_length=3.8,head_width=2.4", color=TEAL_COL, lw=1.25, zorder=4,
    ))

    # Bottom dual outcome cards (general conceptual labels)
    rbox(4.5, 4.4, 43.8, 12.4, ACCENT_BAND, ACCENT_SIG, lw=0.95, r=2.0, z=3)
    rbox(4.5, 4.4, 2.1, 12.4, ACCENT_SIG, "none", lw=0, r=0.8, z=4)
    ax.text(27.4, 13.3, "Task-level energy", fontsize=6.7, fontweight="bold", color=ACCENT_SIG, ha="center", va="center", zorder=5)
    ax.text(27.4, 8.2, "Call frequency, response\nlength & cost per token", fontsize=5.7, color=INK, ha="center", va="center", linespacing=1.2, zorder=5)

    rbox(51.7, 4.4, 43.8, 12.4, TEAL_TINT, TEAL_COL, lw=0.95, r=2.0, z=3)
    rbox(51.7, 4.4, 2.1, 12.4, TEAL_COL, "none", lw=0, r=0.8, z=4)
    ax.text(74.6, 13.3, "Cooperative outcomes", fontsize=6.7, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=5)
    ax.text(74.6, 8.2, "Joint task performance\n& strategic cooperation", fontsize=5.7, color=INK, ha="center", va="center", linespacing=1.2, zorder=5)

    save(fig, "fig_v2_related_work_bridge")


# ---------------------------------------------------------------------------
# Related Work Fig (Section 2.4): Central Problem Overview (single-column, 3.0315 in)
# Harmonized with Figures 1 & 2 (exact ACL \columnwidth, Open Sans, rounded cards
# with colored header ribbons & soft shadows, Cobalt / Vermilion / Teal / Berry
# palette), featuring bespoke token-stream tracks, GPU power-pulse trace, and a
# precision Simpson's paradox micro-plot (zero clipart, zero violet).
# ---------------------------------------------------------------------------
def make_fig_v2_problem_overview() -> None:
    fig = plt.figure(figsize=(COL_W, 3.92))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 129.3)
    ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=0.85, r=2.2, shadow=False, z=2, ls="-"):
        if shadow:
            ax.add_patch(FancyBboxPatch(
                (x + 0.65, y - 0.65), w, h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor="#D6CEC2", edgecolor="none", alpha=0.38, zorder=z - 0.5,
            ))
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        ))

    # =======================================================================
    # (a) MULTILINGUAL & COMPUTE INPUTS (y = 92.0 .. 125.0)
    # =======================================================================
    ax.text(2.0, 126.2, "(a) Multilingual & compute inputs", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(98.0, 126.2, "Static vs. closed-loop", fontsize=6.4, color=MUTED, ha="right", va="center", style="italic")

    rbox(2.0, 93.0, 96.0, 30.2, PANEL_BG, "#8C8277", lw=0.82, r=2.6, shadow=True, z=1)
    rbox(2.0, 93.0, 2.0, 30.2, TEAL_COL, "none", lw=0, r=0.8, z=2)

    # Column labels for token stream tracks
    ax.text(28.5, 120.4, "Prompt tokens", fontsize=5.8, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=3)
    ax.text(56.8, 120.4, "Decode tokens", fontsize=5.8, fontweight="bold", color=ACCENT_SIG, ha="center", va="center", zorder=3)

    streams = [
        ("EN", 4, 4, "#7A7067", "baseline"),
        ("NL/AR", 6, 4, "#7A7067", "+24–28% in"),
        ("ZH", 4, 7, ACCENT_SIG, "+1% in, +18% out"),
    ]
    for idx, (code, n_in, n_out, out_col, note) in enumerate(streams):
        ry = 115.6 - idx * 5.6
        is_zh = code == "ZH"
        if is_zh:
            rbox(5.0, ry - 2.35, 91.2, 4.7, ACCENT_BAND, ACCENT_SIG, lw=0.6, r=1.1, z=2)
        ax.text(6.4, ry, code, fontsize=6.0, fontweight="bold",
                color=ACCENT_SIG if is_zh else INK, va="center", zorder=3)
        tw, tg = 2.5, 0.70
        for k in range(n_in):
            ax.add_patch(FancyBboxPatch(
                (19.6 + k * (tw + tg), ry - 1.1), tw, 2.2,
                boxstyle="round,pad=0,rounding_size=0.4",
                facecolor=TEAL_COL, edgecolor="none", alpha=0.88, zorder=3,
            ))
        ax.plot([40.8, 40.8], [ry - 1.6, ry + 1.6], color="#D6CEC2", lw=0.7, zorder=2.5)
        for k in range(n_out):
            ax.add_patch(FancyBboxPatch(
                (43.0 + k * (tw + tg), ry - 1.1), tw, 2.2,
                boxstyle="round,pad=0,rounding_size=0.4",
                facecolor=out_col, edgecolor="none", alpha=0.92 if is_zh else 0.65, zorder=3,
            ))
        ax.text(95.0, ry, note, fontsize=5.3,
                color=ACCENT_SIG if is_zh else MUTED,
                fontweight="bold" if is_zh else "normal", ha="right", va="center", zorder=3)

    # Bottom dual control chips (Scale & Reasoning)
    rbox(5.5, 94.8, 43.5, 5.4, QWEN_TINT, QWEN_COL, lw=0.75, r=1.4, z=3)
    ax.text(27.25, 97.5, "Model scale: 6 LLMs (4B–31B)", fontsize=5.8, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=4)

    rbox(51.5, 94.8, 44.5, 5.4, GEMMA_TINT, GEMMA_COL, lw=0.75, r=1.4, z=3)
    ax.text(73.75, 97.5, "Reasoning: thinking off / on (3k)", fontsize=5.8, fontweight="bold", color=GEMMA_COL, ha="center", va="center", zorder=4)

    # Transition pill + arrow (exact Figure 1 rhythm!)
    rbox(18.0, 86.2, 64.0, 4.6, QWEN_TINT, QWEN_COL, lw=0.7, r=2.1, z=5)
    ax.text(50.0, 88.5, "Repeated closed-loop interaction", fontsize=6.1, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=6)
    ax.add_patch(FancyArrowPatch(
        (50.0, 86.0), (50.0, 82.6),
        arrowstyle="-|>,head_length=3.6,head_width=2.4",
        color=QWEN_COL, lw=1.35, zorder=4,
    ))

    # =======================================================================
    # (b) INTERACTIVE COOPERATION & GPU ENERGY (y = 43.0 .. 80.5)
    # =======================================================================
    ax.text(2.0, 80.4, "(b) Multi-agent loop & energy", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(98.0, 80.4, "2 cooperation regimes", fontsize=6.2, color=QWEN_COL, fontweight="semibold", ha="right", va="center")

    rbox(2.0, 44.0, 96.0, 33.4, PANEL_BG, "#8C8277", lw=0.82, r=2.6, shadow=True, z=1)

    # Subtle architectural dot matrix inside upper loop region
    gx = np.linspace(5.5, 94.5, 16)
    gy = np.linspace(58.0, 75.5, 5)
    gxx, gyy = np.meshgrid(gx, gy)
    ax.scatter(gxx, gyy, s=1.2, color="#D6CEC2", alpha=0.65, linewidths=0, zorder=1.3)

    # 3 crisp header-ribbon cards (matching Fig 1 & Fig 2!)
    # Left: Focal LLM
    rbox(4.5, 60.4, 26.5, 13.8, QWEN_TINT, QWEN_COL, lw=0.88, r=1.8, z=3)
    rbox(4.5, 69.5, 26.5, 4.7, QWEN_COL, "none", lw=0, r=1.5, z=4)
    ax.text(17.75, 71.85, "Focal LLM", fontsize=6.3, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    ax.text(17.75, 64.9, "Observe, reason\n& plan actions", fontsize=5.7, color=INK, ha="center", va="center", linespacing=1.2, zorder=5)

    # Center: Shared World (dual regimes from Sec 2.4)
    rbox(35.8, 59.6, 28.4, 15.4, "white", INK, lw=0.9, r=1.8, z=3)
    rbox(35.8, 70.3, 28.4, 4.7, INK, "none", lw=0, r=1.5, z=4)
    ax.text(50.0, 72.65, "Shared world", fontsize=6.3, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    rbox(37.6, 65.4, 24.8, 3.9, GEMMA_TINT, GEMMA_COL, lw=0.55, r=0.9, z=4)
    ax.text(50.0, 67.35, "Common-interest", fontsize=5.4, fontweight="bold", color=GEMMA_COL, ha="center", va="center", zorder=5)
    rbox(37.6, 60.8, 24.8, 3.9, QWEN_TINT, QWEN_COL, lw=0.55, r=0.9, z=4)
    ax.text(50.0, 62.75, "Mixed-motive", fontsize=5.4, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=5)

    # Right: Partner
    rbox(69.0, 60.4, 26.5, 13.8, "#F3EEE6", "#5E564F", lw=0.88, r=1.8, z=3)
    rbox(69.0, 69.5, 26.5, 4.7, "#3D3631", "none", lw=0, r=1.5, z=4)
    ax.text(82.25, 71.85, "Partner(s)", fontsize=6.3, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    ax.text(82.25, 64.9, "Co-player\npolicy", fontsize=5.7, color=INK, ha="center", va="center", linespacing=1.2, zorder=5)

    # Clean bidirectional arrows linking Focal <-> World <-> Partner
    for x0, x1 in ((31.2, 35.6), (64.4, 68.8)):
        ax.add_patch(FancyArrowPatch((x0, 69.0), (x1, 69.0), arrowstyle="-|>,head_length=2.8,head_width=1.8", color=QWEN_COL, lw=0.95, zorder=5))
        ax.add_patch(FancyArrowPatch((x1, 63.8), (x0, 63.8), arrowstyle="-|>,head_length=2.8,head_width=1.8", color=GEMMA_COL, lw=0.95, zorder=5))

    # Bottom telemetry strip inside (b): GPU power-pulse waveform + Outcomes
    # Left: Bespoke GPU power-over-time waveform (shows time-driven cumulative energy)
    rbox(4.5, 46.0, 49.0, 11.4, "white", ACCENT_SIG, lw=0.8, r=1.5, z=3)
    ax.text(6.6, 55.2, "Cumulative GPU energy", fontsize=5.9, fontweight="bold", color=ACCENT_SIG, va="center", zorder=4)
    ax.text(51.8, 55.2, r"$E=\!\int P\,dt$", fontsize=5.5, color=MUTED, ha="right", va="center", zorder=4)

    ts = np.linspace(0, 1, 180)
    pw = np.clip(
        0.16
        + 0.72 * np.exp(-((ts - 0.15) / 0.065) ** 6)
        + 0.75 * np.exp(-((ts - 0.42) / 0.095) ** 6)
        + 0.70 * np.exp(-((ts - 0.74) / 0.110) ** 6),
        0.14, 0.90,
    )
    wxs = 6.6 + ts * 45.0
    wys = 47.0 + pw * 6.0
    ax.fill_between(wxs, 46.9, wys, color=ACCENT_SIG, alpha=0.22, zorder=3.5)
    ax.plot(wxs, wys, color=ACCENT_SIG, lw=1.05, zorder=4)
    ax.plot([6.6, 51.6], [46.9, 46.9], color="#D6CEC2", lw=0.6, zorder=3.5)

    # Right: Cooperative outcomes chip
    rbox(55.5, 46.0, 40.0, 11.4, TEAL_TINT, TEAL_COL, lw=0.8, r=1.5, z=3)
    rbox(55.5, 46.0, 1.8, 11.4, TEAL_COL, "none", lw=0, r=0.7, z=4)
    ax.text(59.4, 54.6, "Cooperative outcomes", fontsize=5.9, fontweight="bold", color=TEAL_COL, va="center", zorder=4)
    ax.text(59.4, 49.4, "Collective return (PD, CC)\nFocal coop. share (PD)", fontsize=5.4, color=INK, va="center", linespacing=1.22, zorder=4)

    # Downward crimson connector arrow to (c)
    ax.add_patch(FancyArrowPatch(
        (50.0, 43.4), (50.0, 38.6),
        arrowstyle="-|>,head_length=3.8,head_width=2.5",
        color=ACCENT_SIG, lw=1.35, zorder=4,
    ))

    # =======================================================================
    # (c) CENTRAL PROBLEM & AGGREGATION PITFALL (y = 2.0 .. 37.0)
    # Two side-by-side header-ribbon cards matching Figure 2's crisp craft!
    # =======================================================================
    ax.text(2.0, 36.4, "(c) Central problem", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(98.0, 36.4, "Why naive audits mislead", fontsize=6.4, color=ACCENT_SIG, fontweight="semibold", ha="right", va="center")

    # Left card: Higher compute != better cooperation
    rbox(2.0, 2.2, 46.2, 31.4, PANEL_BG, ACCENT_SIG, lw=0.88, r=2.2, shadow=True, z=1)
    rbox(2.0, 27.6, 46.2, 6.0, ACCENT_SIG, "none", lw=0, r=1.8, z=2)
    ax.text(25.1, 30.6, "Cost–outcome decoupling", fontsize=6.3, fontweight="bold", color="white", ha="center", va="center", zorder=3)

    # Ascending energy bars != flat cooperation bars
    for k, bh in enumerate((3.8, 6.4, 9.2)):
        ax.add_patch(FancyBboxPatch(
            (5.4 + k * 3.8, 14.0), 2.8, bh,
            boxstyle="round,pad=0,rounding_size=0.45",
            facecolor=ACCENT_SIG, alpha=0.42 + 0.28 * k, edgecolor="none", zorder=3,
        ))
    ax.text(10.6, 10.6, "Energy", fontsize=5.8, fontweight="bold", color=ACCENT_SIG, ha="center", va="center", zorder=3)

    ax.text(24.6, 18.2, r"$\neq$", fontsize=13.0, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    for k, bh in enumerate((6.0, 5.6, 5.9)):
        ax.add_patch(FancyBboxPatch(
            (32.0 + k * 3.8, 14.0), 2.8, bh,
            boxstyle="round,pad=0,rounding_size=0.45",
            facecolor=TEAL_COL, alpha=0.82, edgecolor="none", zorder=3,
        ))
    ax.text(37.2, 10.6, "Cooperation", fontsize=5.8, fontweight="bold", color=TEAL_COL, ha="center", va="center", zorder=3)

    ax.text(25.1, 5.5, "More compute need not\nimprove cooperation", fontsize=5.4, color=MUTED, ha="center", va="center", linespacing=1.18, zorder=3)

    # Right card: Simpson's paradox micro-plot
    rbox(51.4, 2.2, 46.6, 31.4, PANEL_BG, QWEN_COL, lw=0.88, r=2.2, shadow=True, z=1)
    rbox(51.4, 27.6, 46.6, 6.0, QWEN_COL, "none", lw=0, r=1.8, z=2)
    ax.text(74.7, 30.6, "Simpson's paradox", fontsize=6.3, fontweight="bold", color="white", ha="center", va="center", zorder=3)

    # Clean miniature scatter + pooled vs within-model slopes
    mx0, mx1, my0, my1 = 58.6, 94.8, 10.2, 25.2
    ax.plot([mx0, mx0, mx1], [my1, my0, my0], color=SPINE, lw=0.78, zorder=3)
    ax.text((mx0 + mx1) / 2, 7.6, "GPU energy", fontsize=5.3, fontweight="semibold", color=MUTED, ha="center", va="center", zorder=3)
    ax.text(55.2, (my0 + my1) / 2, "Coop.", fontsize=5.3, fontweight="semibold", color=MUTED, ha="center", va="center", rotation=90, zorder=3)

    # Two distinct model clusters (Amber upper-left, Cobalt lower-right)
    g_pts = np.array([[62.0, 22.0], [64.4, 20.4], [66.2, 22.8], [68.2, 21.0], [70.2, 22.2]])
    q_pts = np.array([[80.4, 14.0], [82.8, 12.6], [85.0, 14.6], [87.4, 13.2], [89.8, 14.2]])
    ax.scatter(g_pts[:, 0], g_pts[:, 1], s=11, color=GEMMA_COL, alpha=0.82, linewidths=0, zorder=4)
    ax.scatter(q_pts[:, 0], q_pts[:, 1], s=11, color=QWEN_COL, alpha=0.82, linewidths=0, zorder=4)
    # Flat within-model slopes
    ax.plot([61.0, 71.2], [21.6, 21.8], color=GEMMA_COL, lw=1.4, zorder=5)
    ax.plot([79.4, 91.0], [13.6, 13.8], color=QWEN_COL, lw=1.4, zorder=5)
    # Spurious pooled negative slope
    ax.plot([61.2, 91.2], [22.8, 12.4], color=ACCENT_SIG, lw=1.25, ls="--", zorder=4.5)
    ax.text(72.6, 23.8, "Within-model", fontsize=5.0, fontweight="bold", color=GEMMA_COL, ha="left", va="center", zorder=5)
    ax.text(94.6, 19.6, "Pooled\n(spurious)", fontsize=4.9, fontweight="bold", color=ACCENT_SIG, ha="right", va="center", linespacing=1.1, zorder=5)
    ax.text(74.7, 4.4, "Stratify by model & mode", fontsize=5.5, fontweight="bold", color=INK, ha="center", va="center", zorder=3)

    save(fig, "fig_v2_problem_overview")


# ---------------------------------------------------------------------------
# Figure 2: Melting Pot Cooperation Substrates (single-column, 3.0315 in)
# ---------------------------------------------------------------------------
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
        (1.6, 46.6, "(a) Prisoner's Dilemma", "Mixed-motive · 300 steps", CHROME_COL, pd_stack),
        (51.4, 47.0, "(b) Collaborative Cooking", "Common-interest · 2 pots", COOP_COL, cc_stack),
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


# ---------------------------------------------------------------------------
# Figure 3: Primary Cost Contrasts (RQ1 + RQ2, full two-column 6.2992 in)
# ---------------------------------------------------------------------------
def _badge_title(ax, letter: str, title: str, pad: float = 7.0, y_badge: float = 1.045) -> None:
    """Style 4 Tactile Risograph solid black block panel badge + bold serif title."""
    ax.set_title(f"      {title}", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=pad)
    ax.text(
        0.0, y_badge, letter, transform=ax.transAxes,
        fontsize=7.2, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.18", "lw": 0.8},
    )


def _log_y(ax, ticks, fmt="{:g}") -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())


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
            1.125, e_val + right_y_nudge[lang],
            f"{e_val:.2f}×{star} {abbr}",
            ha="left", va="center",
            fontsize=8.1 if is_zh else 7.8,
            fontweight="bold" if is_zh else "normal",
            color=col, path_effects=halo, zorder=6,
        )

    ax_s.text(0.50, 0.962, "1× EN", fontsize=8.0, fontweight="bold", color=B_MUTED, ha="center", va="top", path_effects=halo, zorder=4)
    ax_s.annotate(
        "+18% gen. tok.",
        xy=(0.56, 1.116), xytext=(0.48, 1.285),
        fontsize=7.4, fontweight="bold", color=B_SIG, ha="center", va="center",
        bbox={"facecolor": "#FFFFFF", "edgecolor": B_SIG, "lw": 0.95, "boxstyle": "square,pad=0.18"},
        arrowprops={"arrowstyle": "-|>,head_length=0.52,head_width=0.16", "color": B_SIG, "lw": 1.20},
        zorder=7,
    )

    ax_s.set_xlim(-0.68, 1.84)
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
        "qwen3.5-4b": "4B CC", "qwen3.5-9b": "9B", "qwen3.5-27b": "27B",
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


def make_fig_v2_ratios_simpson(
    c: pd.DataFrame,
    rq1: pd.DataFrame,
    rq2: pd.DataFrame,
    rq3_as: pd.DataFrame,
) -> None:
    """Combined single-column Figure 3 (Prototype P1, COL_W x 4.65 in):
      [A] Top-left:  RQ1 Language compact slopegraph (Prompt vs. Energy vs. EN)
      [B] Top-right: RQ2 Reasoning compact log-log elasticity map (Tokens vs. Energy)
      [C] Bottom hero: RQ3 Energy vs. PD cooperation share (Simpson's paradox, n=211)
    """
    halo_sm = [pe.withStroke(linewidth=2.0, foreground="white")]
    halo_md = [pe.withStroke(linewidth=2.4, foreground="white")]

    fig = plt.figure(figsize=(COL_W, 4.65), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.025, h_pad=0.04, wspace=0.08, hspace=0.10)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.88, 1.32], width_ratios=[1.0, 1.06])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    def _hdr(ax, letter: str, title: str, fs_title: float = 7.5, pad: float = 4.5) -> None:
        ax.set_title(f"     {title}", loc="left", fontsize=fs_title, fontweight="bold", color=INK, pad=pad)
        ax.text(
            0.0, 1.045, letter, transform=ax.transAxes,
            fontsize=fs_title - 0.8, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
            bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.14", "lw": 0.75},
        )

    # -----------------------------------------------------------------------
    # [A] Top-left: Compact RQ1 Language slopegraph with shared y-axis
    # -----------------------------------------------------------------------
    sub_p = rq1[rq1["outcome"] == "Prompt tokens per request"].set_index("contrast").loc[LANG_ORDER]
    sub_e = rq1[rq1["outcome"] == "GPU energy"].set_index("contrast").loc[LANG_ORDER]

    ax_a.set_facecolor(PANEL_BG)
    ax_a.add_patch(Rectangle((0.0, 1.0), 1.0, 0.34, facecolor="#F5F5F5", edgecolor="#DCDCDC", lw=0.35, hatch="////", alpha=0.40, zorder=0.2))
    ax_a.axhline(1.0, color=INK, lw=0.95, ls="--", zorder=1.0)
    ax_a.plot([0.0, 0.0], [0.95, 1.34], color=INK, lw=1.0, zorder=1.5)
    ax_a.plot([1.0, 1.0], [0.95, 1.34], color=INK, lw=1.0, zorder=1.5)

    left_dy = {"nl": +0.012, "ar": +0.002, "fr": +0.003, "es": -0.022, "zh": +0.006}
    right_dy = {"zh": +0.016, "nl": +0.011, "fr": -0.010, "es": +0.000, "ar": -0.020}

    for lang in ("nl", "ar", "fr", "es", "zh"):
        p_val = float(sub_p.loc[lang, "ratio"])
        e_val = float(sub_e.loc[lang, "ratio"])
        e_lo = float(sub_e.loc[lang, "ci_low"])
        e_hi = float(sub_e.loc[lang, "ci_high"])
        is_zh = lang == "zh"

        col = B_SIG if is_zh else (INK if lang in ("nl", "ar") else B_MUTED)
        lw = 2.1 if is_zh else 1.05
        ls = "-" if (is_zh or lang in ("nl", "ar")) else "--"
        z = 5.0 if is_zh else 3.0

        if is_zh:
            x_ci = 1.075
            ax_a.plot([x_ci, x_ci], [e_lo, e_hi], color=B_SIG, lw=1.0, alpha=0.9, zorder=4.5)
            ax_a.plot([x_ci - 0.032, x_ci + 0.032], [e_lo, e_lo], color=B_SIG, lw=1.0, zorder=4.5)
            ax_a.plot([x_ci - 0.032, x_ci + 0.032], [e_hi, e_hi], color=B_SIG, lw=1.0, zorder=4.5)

        ax_a.plot(
            [0.0, 1.0], [p_val, e_val], color=col, lw=lw, ls=ls, zorder=z,
            path_effects=[pe.withStroke(linewidth=lw + 1.5, foreground="white")] if is_zh else None,
        )
        ax_a.scatter(0.0, p_val, marker="s", s=24 if is_zh else 17, facecolors="#FFFFFF",
                     edgecolors=B_SIG if is_zh else INK, linewidths=1.15 if is_zh else 0.85, zorder=z + 0.5)
        ax_a.scatter(1.0, e_val, marker="o", s=30 if is_zh else 19, facecolors=col,
                     edgecolors=INK, linewidths=0.75, zorder=z + 0.6)

        abbr = LANG_ABBR[lang]
        ax_a.text(-0.08, p_val + left_dy[lang], abbr, ha="right", va="center",
                  fontsize=6.7 if is_zh else 6.3, fontweight="bold" if is_zh else "normal",
                  color=col, path_effects=halo_sm, zorder=6)
        ax_a.text(1.15, e_val + right_dy[lang], f"{abbr}*" if is_zh else abbr, ha="left", va="center",
                  fontsize=6.8 if is_zh else 6.3, fontweight="bold" if is_zh else "normal",
                  color=col, path_effects=halo_sm, zorder=6)

    ax_a.annotate(
        "+20%*", xy=(0.58, 1.122), xytext=(0.48, 1.305),
        fontsize=6.4, fontweight="bold", color=B_SIG, ha="center", va="center",
        bbox={"facecolor": "#FFFFFF", "edgecolor": B_SIG, "lw": 0.75, "boxstyle": "square,pad=0.14"},
        arrowprops={"arrowstyle": "-|>,head_length=0.40,head_width=0.14", "color": B_SIG, "lw": 0.95},
        zorder=7,
    )
    ax_a.set_xlim(-0.34, 1.58)
    ax_a.set_ylim(0.94, 1.36)
    ax_a.set_xticks([0.0, 1.0])
    ax_a.set_xticklabels(["Prompt", "Energy"], fontsize=6.9, fontweight="bold")
    ax_a.set_yticks([1.0, 1.15, 1.30])
    ax_a.set_yticklabels(["1.0×", "1.15×", "1.3×"], fontsize=6.5)
    ax_a.set_ylabel("Ratio vs. EN", fontsize=7.0, fontweight="bold", labelpad=2.0)
    ax_a.spines["bottom"].set_visible(False)
    ax_a.tick_params(axis="x", length=0, pad=3)
    ax_a.tick_params(axis="y", labelsize=6.5, pad=2)
    _hdr(ax_a, "A", "RQ1: Language", fs_title=7.5, pad=4.5)

    # -----------------------------------------------------------------------
    # [B] Top-right: Compact RQ2 Reasoning log-log elasticity map
    # -----------------------------------------------------------------------
    sub_te = rq2[rq2["outcome"] == "GPU energy"].set_index("contrast").loc[MODELS]
    sub_tg = rq2[rq2["outcome"] == "Generated tokens"].set_index("contrast").loc[MODELS]

    ax_b.set_facecolor(PANEL_BG)
    diag_x = np.array([1.0, 6.8])
    ax_b.fill_between(diag_x, diag_x, 6.8, facecolor="#F2F2F2", alpha=0.60, hatch="////", edgecolor="#CCCCCC", lw=0.35, zorder=0.3)
    ax_b.plot([1.0, 6.8], [1.0, 6.8], color=INK, lw=0.95, ls="--", zorder=1.2)
    ax_b.text(1.42, 3.65, "Power ↑", fontsize=6.2, fontweight="bold", color=B_MUTED, ha="center", va="center", path_effects=halo_sm, zorder=2.0)
    ax_b.text(3.05, 3.55, "1:1", fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center", rotation=41, path_effects=halo_sm, zorder=2.0)
    ax_b.text(4.15, 1.18, "Sub-linear", fontsize=6.3, fontweight="bold", color=B_MUTED, ha="center", va="center", path_effects=halo_sm, zorder=2.0)

    for fam_models, fcol in ((MODELS[:3], B_QWEN), (MODELS[3:], B_GEMMA)):
        xs = [float(sub_tg.loc[m, "ratio"]) for m in fam_models]
        ys = [float(sub_te.loc[m, "ratio"]) for m in fam_models]
        ax_b.plot(xs, ys, color=fcol, lw=1.05, ls=":", alpha=0.85, zorder=2.5)

    size_lbl = {
        "qwen3.5-4b": "4B CC", "qwen3.5-9b": "9B", "qwen3.5-27b": "27B",
        "gemma4-e4b": "E4B", "gemma4-12b": "12B", "gemma4-31b": "31B",
    }
    offsets = {
        "qwen3.5-4b": (-9, -9), "qwen3.5-9b": (-8, +11), "qwen3.5-27b": (-11, +9),
        "gemma4-e4b": (+12, -8), "gemma4-12b": (-3, +11), "gemma4-31b": (-10, -11),
    }
    sizes = {
        "qwen3.5-4b": 19, "qwen3.5-9b": 25, "qwen3.5-27b": 32,
        "gemma4-e4b": 17, "gemma4-12b": 24, "gemma4-31b": 30,
    }
    for m in MODELS:
        gx, glo, ghi = float(sub_tg.loc[m, "ratio"]), float(sub_tg.loc[m, "ci_low"]), float(sub_tg.loc[m, "ci_high"])
        ey, elo, ehi = float(sub_te.loc[m, "ratio"]), float(sub_te.loc[m, "ci_low"]), float(sub_te.loc[m, "ci_high"])
        is_gemma = m.startswith("gemma")
        col = B_GEMMA if is_gemma else B_QWEN
        mk = "s" if is_gemma else "o"
        ax_b.plot([glo, ghi], [ey, ey], color=col, lw=0.80, alpha=0.72, zorder=3.0)
        ax_b.plot([gx, gx], [elo, ehi], color=col, lw=0.80, alpha=0.72, zorder=3.0)
        ax_b.scatter(gx, ey, marker=mk, s=sizes[m], facecolors=col, edgecolors=INK, linewidths=0.75, zorder=4.5)
        dx, dy = offsets[m]
        ax_b.annotate(size_lbl[m], (gx, ey), xytext=(dx, dy), textcoords="offset points",
                      fontsize=6.4, fontweight="bold", color=col, ha="center", va="center", path_effects=halo_sm, zorder=6)

    log_x(ax_b, [1, 2, 4, 6], "{:g}×")
    _log_y(ax_b, [1, 2, 4], "{:g}×")
    ax_b.set_xlim(1.0, 6.8)
    ax_b.set_ylim(0.95, 4.9)
    ax_b.tick_params(axis="both", labelsize=6.6, pad=2)
    ax_b.set_xlabel("Tokens (On/Off)", fontsize=7.0, fontweight="bold", labelpad=2.0)
    ax_b.set_ylabel("Energy (On/Off)", fontsize=7.0, fontweight="bold", labelpad=1.5)
    _hdr(ax_b, "B", "RQ2: Reasoning", fs_title=7.5, pad=4.5)

    # -----------------------------------------------------------------------
    # [C] Bottom hero: Full-width RQ3 Simpson's paradox (n=211 PD episodes)
    # -----------------------------------------------------------------------
    ax_c.set_facecolor(PANEL_BG)
    pd_df = c[(c["game"] == "pd") & c["pd_cooperation_share"].notna()].copy()
    pd_df["wh"] = 1000.0 * pd_df["gpu_energy_kwh"]
    pd_df["log10_wh"] = np.log10(pd_df["wh"])

    theta = np.linspace(0, 2 * np.pi, 140)
    unit = np.vstack([np.cos(theta), np.sin(theta)])
    for fam_prefix, tint, col in (("gemma", B_GEMMA_TINT, B_GEMMA), ("qwen", B_QWEN_TINT, B_QWEN)):
        sub_f = pd_df[pd_df["model_key"].str.startswith(fam_prefix)]
        pts_2d = np.vstack([sub_f["log10_wh"].to_numpy(), sub_f["pd_cooperation_share"].to_numpy()])
        mean_2d = pts_2d.mean(axis=1, keepdims=True)
        cov = np.cov(pts_2d)
        eigvals, eigvecs = np.linalg.eigh(cov)
        radii = 1.65 * np.sqrt(np.maximum(eigvals, 1e-9))
        ell = mean_2d + eigvecs @ (radii[:, None] * unit)
        ax_c.fill(10.0 ** ell[0], ell[1], facecolor=tint, edgecolor=col, lw=0.95, ls=":", alpha=0.50, zorder=0.6)

    for m in MODELS:
        is_gemma = m.startswith("gemma")
        col = B_GEMMA if is_gemma else B_QWEN
        mk = "s" if is_gemma else "o"
        for thinking in (0, 1):
            s = pd_df[(pd_df["model_key"] == m) & (pd_df["thinking"] == thinking)]
            if thinking == 0:
                ax_c.scatter(s["wh"], s["pd_cooperation_share"], marker=mk, s=13.0,
                             facecolors="white", edgecolors=col, linewidths=0.70, alpha=0.45, zorder=2)
            else:
                ax_c.scatter(s["wh"], s["pd_cooperation_share"], marker=mk, s=14.0,
                             color=col, edgecolors="white", linewidths=0.22, alpha=0.40, zorder=2)
            if len(s) >= 5:
                sl, ic, *_ = stats.linregress(s["log10_wh"], s["pd_cooperation_share"])
                x0, x1 = np.percentile(s["log10_wh"], [10, 90])
                ax_c.plot([10 ** x0, 10 ** x1], [ic + sl * x0, ic + sl * x1],
                          color=col, lw=1.50, alpha=0.98, zorder=4,
                          path_effects=[pe.withStroke(linewidth=2.3, foreground="white")])

    x_arr = pd_df["log10_wh"].to_numpy()
    y_arr = pd_df["pd_cooperation_share"].to_numpy()
    sl_all, ic_all, *_ = stats.linregress(x_arr, y_arr)
    xg = np.linspace(x_arr.min(), x_arr.max(), 100)
    yg = ic_all + sl_all * xg
    n_p = len(x_arr)
    resid_se = np.sqrt(np.sum((y_arr - (ic_all + sl_all * x_arr)) ** 2) / (n_p - 2))
    t_crit = stats.t.ppf(0.975, n_p - 2)
    ci_band = t_crit * resid_se * np.sqrt(1.0 / n_p + (xg - x_arr.mean()) ** 2 / np.sum((x_arr - x_arr.mean()) ** 2))
    ax_c.fill_between(10 ** xg, yg - ci_band, yg + ci_band, color="#888888", alpha=0.18, zorder=3.5)
    ax_c.plot(10 ** xg, yg, color=B_SIG, lw=2.1, ls="--", zorder=5,
              path_effects=[pe.withStroke(linewidth=3.0, foreground="white")])

    log_x(ax_c, [20, 50, 100, 200, 500])
    ax_c.set_xlim(10.5, 760)
    ax_c.set_ylim(-0.04, 1.18)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.tick_params(axis="both", labelsize=7.6)
    ax_c.set_xlabel("Episode GPU energy (Wh)", fontsize=8.0, fontweight="bold", labelpad=3.0)
    ax_c.set_ylabel("PD coop. share", fontsize=8.0, fontweight="bold", labelpad=3.0)
    ax_c.text(12.2, 0.11, "Gemma 4", fontsize=7.8, fontweight="bold", color=B_GEMMA, ha="left", va="center", path_effects=halo_md, zorder=5.5)
    ax_c.text(685.0, 0.07, "Qwen3.5", fontsize=7.8, fontweight="bold", color=B_QWEN, ha="right", va="center", path_effects=halo_md, zorder=5.5)

    row = rq3_as[(rq3_as["game"] == "pd") & (rq3_as["outcome"] == "pd_cooperation_share")].iloc[0]
    ax_c.text(
        0.97, 0.96,
        f"Pooled: $\\rho = {row['spearman_pooled']:+.2f}$\nWithin: $\\rho = {row['spearman_within_cell_median']:+.3f}$",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=7.2, fontweight="bold", color=INK,
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.75, "boxstyle": "square,pad=0.18"},
        zorder=6,
    )
    _hdr(ax_c, "C", "RQ3: Energy vs. cooperation (Simpson's paradox)", fs_title=8.0, pad=5.5)

    handles = [
        Line2D([0], [0], color=B_QWEN, lw=1.5, marker="o", markerfacecolor=B_QWEN, markeredgecolor=INK, markersize=4.6, label="Qwen3.5"),
        Line2D([0], [0], color=B_GEMMA, lw=1.5, marker="s", markerfacecolor=B_GEMMA, markeredgecolor=INK, markersize=4.4, label="Gemma 4"),
        Line2D([0], [0], color=B_SIG, lw=1.8, ls="--", dashes=(3.0, 1.5), label="ZH* / Pooled"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.05, markersize=4.3, label="Prompt (A)"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.1, markersize=4.4, label="Off (C)"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=INK, markeredgecolor=INK, markersize=4.4, label="On (C)"),
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncol=3,
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor=INK, framealpha=1.0,
        handlelength=1.40, handletextpad=0.28, columnspacing=0.62, borderpad=0.22, fontsize=6.85,
    )

    apply_tactile_collage_finish(fig, add_outer_frame=False, bold_axes=True)
    ax_a.spines["bottom"].set_visible(False)
    ax_a.tick_params(axis="x", length=0)
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_c.yaxis.set_minor_locator(FixedLocator([0.1, 0.3, 0.5, 0.7, 0.9]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_v2_ratios_simpson.pdf")
    fig.savefig(OUT_DIR / "fig_v2_ratios_simpson.png", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Promoted Figure 5: Compressed Single-Panel Iso-Energy Map (3.0315 x 3.20 in)
#   Option A: CC (solid) & PD (dashed) on one shared iso-energy canvas, classic red (zero pink)
# ---------------------------------------------------------------------------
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
        "qwen3.5-4b": "4B CC", "qwen3.5-9b": "9B", "qwen3.5-27b": "27B",
        "gemma4-e4b": "E4B", "gemma4-12b": "12B", "gemma4-31b": "31B",
    }

    ax.set_facecolor(PANEL_BG)

    for E_val in iso_levels:
        y_iso = E_val / gx_grid
        ax.plot(gx_grid, y_iso, color="#666666", lw=0.78, ls="--", alpha=0.78, zorder=1.0)
        lx = E_val / 3.35 if E_val >= 50 else 16.5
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


# ---------------------------------------------------------------------------
# Promoted Figure 6: Compact 2-Panel Synthesis (6.2992 x 2.96 in, sparing color)
#   [A] Per-Model RQ1 Language Heatmap (monochrome neutral cells + ONLY 3 Holm-sig cells in Crimson!)
#   [B] Simpson's Paradox in PD (Qwen Black circles vs. Gemma Terracotta squares + Crimson pooled OLS)
# ---------------------------------------------------------------------------
def make_fig_v2_synthesis(c: pd.DataFrame, rq1_m: pd.DataFrame, rq3_as: pd.DataFrame) -> None:
    halo = [pe.withStroke(linewidth=2.8, foreground="white")]
    CHARCOAL = "#4D4D4D"

    fig = plt.figure(figsize=(TEXT_W, 3.06), facecolor="#FFFFFF")
    gs = GridSpec(
        1, 2, figure=fig,
        left=0.118, right=0.985, top=0.795, bottom=0.195,
        wspace=0.27, width_ratios=[0.84, 1.24],
    )
    ax_hm = fig.add_subplot(gs[0, 0])
    ax_sp = fig.add_subplot(gs[0, 1])

    pos_hm = ax_hm.get_position()
    cax = fig.add_axes([pos_hm.x0, 0.088, pos_hm.width, 0.028])

    # -----------------------------------------------------------------------
    # [A] Per-Model Language Heatmap: monotonic white-to-grey ramp (darker = higher energy) + CRIMSON ONLY on 3 sig cells
    # -----------------------------------------------------------------------
    mono_cmap = LinearSegmentedColormap.from_list(
        "archival_mono",
        ["#FFFFFF", "#FFFFFF", "#F8F8F8", "#E6E6E6", "#CECECE", "#B4B4B4"],
    )
    lang_short = {"zh": "ZH", "nl": "NL", "fr": "FR", "es": "ES", "ar": "AR"}
    mat = np.zeros((len(MODELS), len(LANG_ORDER)))
    sig_m = np.zeros((len(MODELS), len(LANG_ORDER)), dtype=bool)
    for i, m in enumerate(MODELS):
        sub = rq1_m[rq1_m["model"] == m].set_index("contrast")
        for j, l in enumerate(LANG_ORDER):
            mat[i, j] = sub.loc[l, "ratio"]
            sig_m[i, j] = sub.loc[l, "p_holm"] < 0.05

    log_mat = np.log2(mat)
    norm = TwoSlopeNorm(vmin=-0.72, vcenter=0.0, vmax=0.72)
    ax_hm.imshow(log_mat, cmap=mono_cmap, norm=norm, aspect="auto", interpolation="nearest")

    # Crisp white internal grid + black family divider
    for r in range(len(MODELS) + 1):
        ax_hm.axhline(r - 0.5, color=INK if r == 3 else "#FFFFFF", lw=1.5 if r == 3 else 0.75, zorder=4)
    for j in range(len(LANG_ORDER) + 1):
        ax_hm.axvline(j - 0.5, color="#FFFFFF", lw=0.75, zorder=3)

    # Highlight ONLY the 3 Holm-significant cells in solid Crimson Madder (sparing color!)
    for i in range(len(MODELS)):
        for j in range(len(LANG_ORDER)):
            val = mat[i, j]
            is_s = sig_m[i, j]
            if is_s:
                ax_hm.add_patch(Rectangle(
                    (j - 0.49, i - 0.48), 0.98, 0.96,
                    facecolor=ACCENT_SIG, edgecolor=INK, lw=1.25, zorder=4.5,
                ))
            txt_col = "#FFFFFF" if is_s else (INK if val >= 1.0 else CHARCOAL)
            star = "*" if is_s else ""
            ax_hm.text(
                j, i, f"{val:.2f}×{star}",
                ha="center", va="center",
                fontsize=6.2 if is_s else 5.9,
                fontweight="bold" if is_s else "normal",
                color=txt_col, zorder=5.5,
            )

    ax_hm.set_xticks(range(len(LANG_ORDER)))
    ax_hm.set_xticklabels([lang_short[l] for l in LANG_ORDER], fontsize=6.8, fontweight="bold")
    ax_hm.xaxis.tick_top()
    ax_hm.tick_params(axis="x", length=0, pad=3.0)
    ax_hm.set_yticks(range(len(MODELS)))
    ax_hm.set_yticklabels([LABEL[m] for m in MODELS], fontsize=6.7, fontweight="bold")
    for tick, m in zip(ax_hm.get_yticklabels(), MODELS):
        tick.set_color(GEMMA_COL if m.startswith("gemma") else INK)
    ax_hm.tick_params(axis="y", direction="out", length=2.8, width=0.80, pad=3)
    for sp in ax_hm.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK)
        sp.set_linewidth(1.0)

    # Style 4 [A] badge cleanly above heatmap
    fig.text(
        0.015, 0.875, "A", fontsize=7.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.17", "lw": 0.8},
    )
    fig.text(
        0.044, 0.875, "Language energy ratio vs. EN", fontsize=7.8, fontweight="bold", color=INK, ha="left", va="bottom",
    )

    sm = plt.cm.ScalarMappable(cmap=mono_cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([np.log2(v) for v in (0.7, 1.0, 1.3, 1.6)])
    cb.set_ticklabels(["0.7×", "1.0×", "1.3×", "1.6×"])
    cb.ax.tick_params(labelsize=5.8, length=2.2, width=0.7, pad=1.2)
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.8)
    fig.text(
        pos_hm.x0 + pos_hm.width / 2, 0.012,
        "Greyscale = n.s.   |   Crimson* = Holm p < 0.05",
        fontsize=5.5, fontweight="bold", color=INK, ha="center", va="bottom",
    )

    # -----------------------------------------------------------------------
    # [B] Simpson's Paradox in PD: Qwen Black circles vs. Gemma Terracotta squares + Crimson pooled OLS
    # -----------------------------------------------------------------------
    ax_sp.set_facecolor(PANEL_BG)
    pd_df = c[(c["game"] == "pd") & c["pd_cooperation_share"].notna()].copy()
    pd_df["wh"] = 1000.0 * pd_df["gpu_energy_kwh"]
    pd_df["log10_wh"] = np.log10(pd_df["wh"])

    theta = np.linspace(0, 2 * np.pi, 140)
    unit = np.vstack([np.cos(theta), np.sin(theta)])
    for fam_prefix, tint, col in (
        ("gemma", GEMMA_TINT, GEMMA_COL),
        ("qwen", "#EFEFEF", INK),
    ):
        sub_f = pd_df[pd_df["model_key"].str.startswith(fam_prefix)]
        pts_2d = np.vstack([sub_f["log10_wh"].to_numpy(), sub_f["pd_cooperation_share"].to_numpy()])
        mean_2d = pts_2d.mean(axis=1, keepdims=True)
        cov = np.cov(pts_2d)
        eigvals, eigvecs = np.linalg.eigh(cov)
        radii = 1.65 * np.sqrt(np.maximum(eigvals, 1e-9))
        ell = mean_2d + eigvecs @ (radii[:, None] * unit)
        ax_sp.fill(10.0 ** ell[0], ell[1], facecolor=tint, edgecolor=col, lw=0.85, ls=":", alpha=0.46, zorder=0.6)

    ax_sp.text(12.0, 0.12, "Gemma 4", fontsize=6.8, fontweight="bold", color=GEMMA_COL, ha="left", va="center", path_effects=halo, zorder=5.5)
    ax_sp.text(685.0, 0.07, "Qwen3.5", fontsize=6.8, fontweight="bold", color=INK, ha="right", va="center", path_effects=halo, zorder=5.5)

    for m in MODELS:
        is_gemma = m.startswith("gemma")
        col = GEMMA_COL if is_gemma else "#222222"
        mk = "s" if is_gemma else "o"
        for thinking in (0, 1):
            s = pd_df[(pd_df["model_key"] == m) & (pd_df["thinking"] == thinking)]
            if thinking == 0:
                ax_sp.scatter(s["wh"], s["pd_cooperation_share"], marker=mk, s=13, facecolors="white", edgecolors=col, linewidths=0.60, alpha=0.38, zorder=2)
            else:
                ax_sp.scatter(s["wh"], s["pd_cooperation_share"], marker=mk, s=14, color=col, edgecolors="white", linewidths=0.20, alpha=0.34, zorder=2)
            if len(s) >= 5:
                sl, ic, *_ = stats.linregress(s["log10_wh"], s["pd_cooperation_share"])
                x0, x1 = np.percentile(s["log10_wh"], [10, 90])
                ax_sp.plot(
                    [10 ** x0, 10 ** x1], [ic + sl * x0, ic + sl * x1],
                    color=col, lw=1.45, alpha=0.95, zorder=4,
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
    ax_sp.fill_between(10 ** xg, yg - ci_band, yg + ci_band, color=ACCENT_SIG, alpha=0.14, zorder=3.5)
    ax_sp.plot(
        10 ** xg, yg, color=ACCENT_SIG, lw=1.95, ls="--", zorder=5,
        path_effects=[pe.withStroke(linewidth=3.0, foreground="white")],
    )

    log_x(ax_sp, [15, 30, 50, 100, 200, 500])
    ax_sp.set_xlim(10.5, 760)
    ax_sp.set_ylim(-0.04, 1.15)
    ax_sp.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_sp.tick_params(axis="both", labelsize=6.8)
    ax_sp.set_xlabel("Episode GPU energy (Wh, log scale)", fontsize=7.1, fontweight="bold")
    ax_sp.set_ylabel("Focal cooperation share", fontsize=7.1, fontweight="bold")

    pos_sp = ax_sp.get_position()
    fig.text(
        pos_sp.x0, 0.875, "B", fontsize=7.0, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox={"facecolor": INK, "edgecolor": INK, "boxstyle": "square,pad=0.17", "lw": 0.8},
    )
    fig.text(
        pos_sp.x0 + 0.030, 0.875, "Simpson's paradox (Prisoner's Dilemma)", fontsize=7.8, fontweight="bold", color=INK, ha="left", va="bottom",
    )

    row = rq3_as[(rq3_as["game"] == "pd") & (rq3_as["outcome"] == "pd_cooperation_share")].iloc[0]
    ax_sp.text(
        0.975, 0.96,
        f"Pooled (dashed): $\\rho = {row['spearman_pooled']:+.2f}$\n"
        f"Within model (solid): med. $\\rho = {row['spearman_within_cell_median']:+.3f}$",
        transform=ax_sp.transAxes, ha="right", va="top", fontsize=6.0, fontweight="bold",
        color=INK,
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.72, "boxstyle": "square,pad=0.22"},
        zorder=6,
    )

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.2, markersize=4.6, label="Hollow = Off"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=INK, markeredgecolor=INK, markersize=4.6, label="Filled = On"),
        Line2D([0], [0], marker="o", color=INK, lw=1.6, markerfacecolor=INK, markeredgecolor=INK, markersize=4.5, label="Qwen3.5"),
        Line2D([0], [0], marker="s", color=GEMMA_COL, lw=1.6, markerfacecolor=GEMMA_COL, markeredgecolor=INK, markersize=4.4, label="Gemma 4"),
        Line2D([0], [0], color=ACCENT_SIG, lw=1.8, ls="--", label="Pooled OLS / Holm p<0.05"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=5,
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor=INK,
        framealpha=1.0, handlelength=1.35, handletextpad=0.32, columnspacing=0.72, borderpad=0.28, fontsize=6.15,
    )

    save(fig, "fig_v2_synthesis", add_outer_frame=False)


# ---------------------------------------------------------------------------
# Promoted Appendix Figure (Geo B): 2x3 Paired Trajectories (sparing color)
# ---------------------------------------------------------------------------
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
        bx, by, bha, bva = (0.04, 0.93, "left", "top") if m == "qwen3.5-27b" else (0.96, 0.93, "right", "top")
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


# ---------------------------------------------------------------------------
# Promoted Figure 6 (Option 1): Single-Column 2-over-1 RQ3 Outcomes & Simpson's Paradox
#   Single-column (3.0315 x 5.20 in), classic red (zero pink), large uniform fonts:
#   [A] CC: Return Heatmap (6 models x Off/On)
#   [B] PD: Aligned Paired Dot-Range (same 6 models -> instant flat visual)
#   [C] PD: Simpson's paradox (bottom full column width)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Figure 5 (vector PDF counterpart to fig_system.tex, 6.2992 in)
# ---------------------------------------------------------------------------
def make_fig_v2_system() -> None:
    """Minimalist ACL Editorial Patchwork Figure 2 (TEXT_W x 2.94 in).

    Pure white canvas with 0.65 pt neutral hairlines (zero dark ribbons, left-accent
    stripes, or drop-shadows):
      (1) Real Melting Pot 2.2 frame stacks (PD + CC) with official DeepMind mark.
      (2) Original Hypothetical Minds architecture screenshot (Cross et al., 2025).
      (3) Official vLLM/Qwen/Gemma/NVIDIA marks, real anonymized nvidia-smi readout
          (69°C | 252W/300W | 44.0 GiB | 100%), and real 1 Hz NVML power trace P(t)
          from episode-0063 (78–290 W, integral = 26.0 Wh).
    """
    ink = "#111827"
    muted = "#4B5563"
    hair = "#CBD5E1"
    frame_c = CHROME_COL
    log_bg = "#F8FAFC"
    sig_tint_soft = "#FDF2F2"
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    def load_frame(folder: Path, fname: str, scale: int) -> np.ndarray:
        im = Image.open(folder / fname).convert("RGB")
        return np.asarray(im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST))

    pd_stack = [
        ("t=0",   load_frame(PD_FRAMES_DIR, "world_0.png", 6)),
        ("t=100", load_frame(PD_FRAMES_DIR, "world_100.png", 6)),
        ("t=200", load_frame(PD_FRAMES_DIR, "world_200.png", 8)),
    ]
    cc_stack = [
        ("t=0",   load_frame(CC_FRAMES_DIR, "world_0.png", 10)),
        ("t=100", load_frame(CC_FRAMES_DIR, "world_100.png", 10)),
        ("t=200", load_frame(CC_FRAMES_DIR, "world_200.png", 16)),
    ]
    hm_img = np.asarray(Image.open(HM_SPECIMEN).convert("RGB"))
    t_min, w_trace, _ = _load_nvml_series("v2-collection-gemma4-e4b", "episode-0063")

    fig = plt.figure(figsize=(TEXT_W, 2.94))
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 74.6)
    ax.axis("off")

    def pbox(x, y, w, h, fc="#FFFFFF", ec=hair, lw=0.65, ls="-", z=2):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))

    # Top Factor Strip — clean pure white plates WITHOUT repeated mini-logos
    pbox(2.0, 66.8, 53.5, 6.2, fc="#FFFFFF", ec=frame_c, lw=0.65, z=2)
    ax.text(28.75, 69.9, "2 Melting Pot games × 3 shared seeds",
            fontsize=5.9, fontweight="bold", color=ink, ha="center", va="center", zorder=4)

    pbox(63.2, 66.8, 42.6, 6.2, fc="#FFFFFF", ec=frame_c, lw=0.65, z=2)
    ax.text(84.5, 69.9, "6 Languages: EN · AR · ES · FR · NL · ZH",
            fontsize=5.75, fontweight="bold", color=COOP_COL, ha="center", va="center", zorder=4)

    pbox(113.5, 66.8, 44.0, 6.2, fc="#FFFFFF", ec=frame_c, lw=0.65, z=2)
    ax.text(135.5, 69.9, "6 LLMs × Explicit reasoning (off / on)",
            fontsize=5.8, fontweight="bold", color=ink, ha="center", va="center", zorder=4)

    ak_down = {"arrowstyle": "-|>,head_length=4.0,head_width=1.4", "color": frame_c, "lw": 0.90, "zorder": 4}
    for cx in (28.75, 84.5, 135.5):
        ax.add_patch(FancyArrowPatch((cx, 66.6), (cx, 60.2), **ak_down))

    # Dashed Crimson NVML Measurement Scope + white bottom label
    pbox(1.0, 6.6, 158.0, 55.2, fc="#FFFFFF", ec=B_SIG, lw=0.95, ls="--", z=1)
    pbox(22.0, 1.4, 116.0, 4.4, fc="#FFFFFF", ec=B_SIG, lw=0.75, z=6)
    _place_logo(ax, EXT_DIR / "nvidia.png", 25.0, 3.6, zoom=0.0145, z=8)
    ax.text(
        82.2, 3.6,
        "NVML GPU energy scope: episode setup + gameplay (excludes server startup, idle gaps, and reruns)",
        fontsize=5.45, fontweight="bold", color=B_SIG, ha="center", va="center", zorder=7,
    )

    # -------------------------------------------------------------------------
    # STAGE (1): Cooperation Games (x=2.5..55.5)
    # -------------------------------------------------------------------------
    pbox(2.5, 9.8, 53.0, 50.0, fc="#FFFFFF", ec=frame_c, lw=0.75, z=2)
    ax.text(4.3, 56.9, "(1) Cooperation Games", fontsize=6.55, fontweight="bold", color=ink, va="center", zorder=4)
    _place_logo(ax, EXT_DIR / "deepmind.png", 38.6, 56.9, zoom=0.0125, z=6)
    ax.text(53.8, 56.9, "Melting Pot 2.2", fontsize=5.2, fontweight="bold", color=muted, ha="right", va="center", zorder=4)
    ax.plot([3.5, 54.5], [54.3, 54.3], color=hair, lw=0.65, zorder=3)

    game_cards = [
        (4.0,  24.5, "Prisoner's Dilemma",    "Mixed-motive · 300 steps", frame_c,  pd_stack,
         [("#22C55E", "Cooperate"), ("#EF4444", "Defect")]),
        (29.7, 24.5, "Collaborative Cooking", "Common-interest · 2 pots", COOP_COL, cc_stack,
         [("#A16207", "Split counter"), ("#8C8277", "2 pots")]),
    ]
    for gx, gw, gtitle, gsub, gcol, stack, chips in game_cards:
        pbox(gx, 16.0, gw, 36.6, fc="#FFFFFF", ec=hair, lw=0.65, z=3)
        ax.text(gx + 1.0, 50.7, gtitle, fontsize=5.2, fontweight="bold", color=ink, va="center", zorder=4)
        ax.text(gx + 1.0, 48.0, gsub, fontsize=4.4, color=gcol, fontweight="bold", va="center", zorder=4)

        for idx_f, (stamp, arr) in enumerate(stack):
            fx = gx + 1.0 + idx_f * 1.25
            fy = 26.0 - idx_f * 1.65
            fw = gw - 4.5
            fh = 17.8
            pbox(fx, fy, fw, fh, fc="#000000", ec=ink, lw=0.60 if idx_f == 2 else 0.45, z=4.2 + idx_f * 1.0)
            ax.imshow(arr, extent=[fx + 0.12, fx + fw - 0.12, fy + 0.12, fy + fh - 0.12],
                      aspect="auto", interpolation="nearest", zorder=4.3 + idx_f * 1.0)
            if idx_f < 2:
                ax.text(fx + 0.45, fy + fh - 0.45, stamp, fontsize=3.6, fontweight="bold", color="white",
                        ha="left", va="top",
                        bbox={"facecolor": "#000000", "edgecolor": "none", "boxstyle": "square,pad=0.08"},
                        zorder=4.5 + idx_f * 1.0)
            else:
                ax.text(fx + fw - 0.45, fy + fh - 0.45, stamp, fontsize=3.7, fontweight="bold", color="white",
                        ha="right", va="top",
                        bbox={"facecolor": gcol, "edgecolor": "none", "boxstyle": "square,pad=0.10"},
                        zorder=8.2)

        chip_xs = [gx + 1.0, gx + 13.0] if gtitle.startswith("Prisoner") else [gx + 0.8, gx + 15.2]
        for cx_chip, (cfill, clbl) in zip(chip_xs, chips):
            pbox(cx_chip, 17.6, 1.8, 1.8, fc=cfill, ec=ink, lw=0.50, z=5.0)
            ax.text(cx_chip + 2.3, 18.5, clbl, fontsize=4.35, fontweight="bold", color=ink, va="center", zorder=5.0)

    ax.text(29.0, 12.8, "1 focal LLM agent vs. fixed Scenario 0 partner · 300 steps",
            fontsize=4.75, color=muted, ha="center", va="center", zorder=4)

    # -------------------------------------------------------------------------
    # STAGE (2): Hypothetical Minds Agent — ORIGINAL Cross et al. (2025) Figure
    # -------------------------------------------------------------------------
    pbox(63.2, 9.8, 42.6, 50.0, fc="#FFFFFF", ec=frame_c, lw=0.75, z=2)
    ax.text(65.0, 56.9, "(2) Hypothetical Minds Agent", fontsize=6.5, fontweight="bold", color=ink, va="center", zorder=4)
    ax.plot([64.2, 104.8], [54.3, 54.3], color=hair, lw=0.65, zorder=3)

    hm_h, hm_w = hm_img.shape[:2]
    aspect_hm = hm_w / hm_h
    ux_per_in = 160.0 / TEXT_W
    uy_per_in = 74.6 / 2.94
    target_h = 35.8
    target_w = target_h * aspect_hm * (ux_per_in / uy_per_in)
    if target_w > 39.2:
        target_w = 39.2
        target_h = target_w / aspect_hm * (uy_per_in / ux_per_in)
    hx = 63.2 + (42.6 - target_w) / 2.0
    hy = 16.2 + (36.5 - target_h) / 2.0
    pbox(hx - 0.5, hy - 0.5, target_w + 1.0, target_h + 1.0, fc="#FFFFFF", ec=hair, lw=0.60, z=3)
    ax.imshow(hm_img, extent=[hx, hx + target_w, hy, hy + target_h], aspect="auto", interpolation="lanczos", zorder=4)

    ax.text(84.5, 12.8, "Original figure from Cross et al. (2025) · *calls local LLM",
            fontsize=4.75, color=muted, ha="center", va="center", zorder=4)

    # -------------------------------------------------------------------------
    # STAGE (3): Local GPU Server + nvidia-smi Readout + Real 1 Hz NVML P(t)
    # -------------------------------------------------------------------------
    pbox(113.5, 9.8, 44.0, 50.0, fc="#FFFFFF", ec=frame_c, lw=0.75, z=2)
    ax.text(115.3, 56.9, "(3) Local GPU & NVML", fontsize=6.5, fontweight="bold", color=ink, va="center", zorder=4)
    _place_logo(ax, EXT_DIR / "vllm.png", 145.6, 56.9, zoom=0.0135, z=6)
    ax.text(155.8, 56.9, "vLLM 0.33", fontsize=5.1, fontweight="bold", color=muted, ha="right", va="center", zorder=4)
    ax.plot([114.5, 156.5], [54.3, 54.3], color=hair, lw=0.65, zorder=3)

    # Model stack plate with official Qwen + Gemma logos
    pbox(115.2, 43.4, 40.6, 9.5, fc=log_bg, ec=hair, lw=0.60, z=3)
    _place_logo(ax, EXT_DIR / "qwen.png",  118.2, 50.1, zoom=0.0130, z=6)
    ax.text(121.0, 50.1, "Qwen3.5 (4B–27B) · bf16/FP8 · MTP-1", fontsize=4.6, fontweight="bold", color=B_QWEN, va="center", zorder=5)
    _place_logo(ax, EXT_DIR / "gemma.png", 118.2, 46.0, zoom=0.0130, z=6)
    ax.text(121.0, 46.0, "Gemma 4 (E4B–31B) · int4 QAT · MTP-4", fontsize=4.6, fontweight="bold", color=B_GEMMA, va="center", zorder=5)

    # Real anonymized nvidia-smi telemetry readout strip (exact ep-0063 medians)
    pbox(115.2, 38.2, 40.6, 4.2, fc="#111827", ec="#111827", lw=0.50, z=3)
    ax.text(135.5, 40.3, "nvidia-smi: 69°C | 252W/300W | 44.0 GiB | 100%",
            fontsize=3.85, family="monospace", fontweight="bold", color="#86EFAC", ha="center", va="center", zorder=5)

    # Real 1 Hz NVML GPU Power Waveform inset axis
    ix0, iy0, iw, ih = 121.6 / 160.0, 19.6 / 74.6, 33.4 / 160.0, 16.8 / 74.6
    ax_p = fig.add_axes([ix0, iy0, iw, ih], zorder=6)
    ax_p.set_facecolor("#FFFFFF")
    ax_p.fill_between(t_min, 0, w_trace, facecolor=sig_tint_soft, edgecolor="none", zorder=2)
    ax_p.plot(t_min, w_trace, color=B_SIG, lw=0.75, zorder=3)
    ax_p.axhline(300, color=hair, lw=0.6, ls=":", zorder=1)
    ax_p.set_xlim(0, t_min[-1])
    ax_p.set_ylim(0, 375)
    ax_p.set_xticks([0, 3, 6])
    ax_p.set_yticks([0, 150, 300])
    ax_p.tick_params(axis="both", labelsize=4.65, length=2.0, pad=1.3)
    ax_p.set_ylabel("GPU (W)", fontsize=4.8, fontweight="bold", color=ink, labelpad=1.2)
    ax_p.set_xlabel("Episode time (min)", fontsize=4.75, fontweight="bold", color=ink, labelpad=1.0)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.spines["left"].set_linewidth(0.75)
    ax_p.spines["bottom"].set_linewidth(0.75)
    ax_p.text(0.50, 0.99, r"Real 1 Hz NVML $P(t)$ · $\int P\,dt = 26.0$ Wh",
              transform=ax_p.transAxes, fontsize=4.55, fontweight="bold", color=B_SIG,
              ha="center", va="top", path_effects=halo, zorder=5)

    # NVIDIA hardware badge at bottom of Stage 3
    _place_logo(ax, EXT_DIR / "nvidia.png", 118.2, 12.8, zoom=0.0145, z=6)
    ax.text(121.0, 12.8, "Exclusive RTX A6000 (48 GB) · 300 W TDP",
            fontsize=4.7, fontweight="bold", color=ink, va="center", zorder=5)

    # Clean bidirectional loop arrows between stages
    for (x0, x1, y, lbl, col, dy) in (
        (56.0,  62.8,  39.0, "state",   ink,     +2.4),
        (62.8,  56.0,  30.5, "actions", frame_c, -2.5),
        (106.3, 113.0, 39.0, "prompts", B_QWEN,  +2.4),
        (113.0, 106.3, 30.5, "replies", B_SIG,   -2.5),
    ):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y),
                                     arrowstyle="-|>,head_length=3.8,head_width=1.4",
                                     color=col, lw=1.05, zorder=6))
        ax.text((x0 + x1) / 2, y + dy, lbl, fontsize=5.1, fontweight="bold", color=col, ha="center", va="center", zorder=7)

    save(fig, "fig_v2_system", add_outer_frame=False, bold_axes=False)


# ---------------------------------------------------------------------------
# BRAND-NEW Flagship Nature-Neuroscience / Cell Composite Plate (6.30 x 4.78 in)
# Combines physical hardware/specimen plates + real Melting Pot cutouts + optical
# projection rays directly into verified Study V2 RQ1, RQ2, and RQ3 data panels!
# ---------------------------------------------------------------------------
def make_fig_v2_flagship_composite(
    c: pd.DataFrame,
    rq1: pd.DataFrame,
    rq2: pd.DataFrame,
    rq3_as: pd.DataFrame,
) -> None:
    """Clean publication Style 2 Archival Letterpress Composite (6.30 x 4.72 in).

    Zero design-demo words, pure #FFFFFF white empirical plots with major/minor ticks,
    crisp thin black rules, deeper bold inks, pure-vector engraved tokens + GPU cutaway,
    official Hypothetical Minds Fig. 1A (Cross et al., 2024), and real Melting Pot frames.
    """
    fig = plt.figure(figsize=(TEXT_W, 5.05), facecolor="#FFFFFF")

    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
    canvas.set_xlim(0, 160)
    canvas.set_ylim(0, 128.4)
    canvas.axis("off")

    hm_img = np.asarray(Image.open(HM_SPECIMEN).convert("RGB"))
    pd_pil = Image.open(PD_FRAME).convert("RGB")
    cc_pil = Image.open(CC_FRAME).convert("RGB")
    pd_arr = np.asarray(pd_pil.resize((pd_pil.width * 6, pd_pil.height * 6), Image.Resampling.NEAREST))
    cc_arr = np.asarray(cc_pil.resize((cc_pil.width * 10, cc_pil.height * 10), Image.Resampling.NEAREST))

    # Crisp minimal publication header with thin double archival rule
    canvas.text(3.0, 124.8, "(a) Experimental setup and cost drivers", fontsize=8.1, fontweight="bold", color=INK, va="center")
    canvas.text(157.0, 124.8, "432 episodes · 75.97 kWh · 6 LLMs", fontsize=6.2, style="italic", color=MUTED, ha="right", va="center")
    canvas.plot([3.0, 157.0], [122.2, 122.2], color=INK, lw=0.80)
    canvas.plot([3.0, 157.0], [121.5, 121.5], color=INK, lw=0.30)

    def plate_box(x, y, w, h, hdr, col):
        sh = Rectangle((x + 0.85, y - 0.85), w, h, facecolor=INK, edgecolor="none", zorder=1.5)
        sh._is_hard_shadow = True
        canvas.add_patch(sh)
        canvas.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=INK, lw=0.78, zorder=2))
        canvas.add_patch(Rectangle((x, y + h - 6.0), w, 6.0, facecolor=col, edgecolor=INK, lw=0.75, zorder=3))
        canvas.text(x + 2.0, y + h - 3.0, hdr, fontsize=6.1, fontweight="bold", color="#FFFFFF", va="center", zorder=4)

    # PLATE I: Pure-vector engraved crosshatched token strip -> RQ1
    plate_box(3.0, 83.2, 48.2, 36.2, "I. Token asymmetry", ACCENT_SIG)
    draw_engraved_token_strip(canvas, 5.2, 91.8, 43.8, 19.6, n_prompt=4, n_out=7, teal_col=TEAL_COL, accent_sig=ACCENT_SIG, show_labels=True, zorder=4)
    canvas.text(27.1, 86.9, "ZH: +1% prompt → +18% output → +20%* Wh", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="center", zorder=5)

    # PLATE II: Pure-vector architectural GPU die cutaway + stepped NVML power integral -> RQ2
    plate_box(55.9, 83.2, 48.2, 36.2, "II. GPU energy meter", QWEN_COL)
    draw_engraved_gpu_schematic(canvas, 58.1, 91.8, 43.8, 19.6, qwen_col=QWEN_COL, qwen_tint=QWEN_TINT, gemma_tint=GEMMA_TINT, accent_sig=ACCENT_SIG, show_wave=True, zorder=4)
    canvas.text(80.0, 86.9, "RTX A6000 · E = R × (G/R) × (E/G)", fontsize=5.2, fontweight="bold", color=QWEN_COL, ha="center", va="center", zorder=5)

    # PLATE III: Real Melting Pot PD/CC frames + Official Hypothetical Minds Fig. 1A -> RQ3
    plate_box(108.8, 83.2, 48.2, 36.2, "III. Agent & games", TEAL_COL)
    place_specimen_in_axes(canvas, pd_arr, 110.8, 97.6, 16.2, 14.0, bg_hex="#000000", frame_lw=0.72, shadow_dx=0.50, shadow_dy=-0.50, shadow_color=INK, interp="nearest", zorder=4, pad_frac=0.0)
    place_specimen_in_axes(canvas, cc_arr, 110.8, 85.6, 16.2, 10.2, bg_hex="#000000", frame_lw=0.72, shadow_dx=0.50, shadow_dy=-0.50, shadow_color=INK, interp="nearest", zorder=4, pad_frac=0.0)
    place_specimen_in_axes(canvas, hm_img, 130.4, 90.8, 24.6, 20.8, bg_hex="#FFFFFF", frame_lw=0.72, shadow_dx=0.50, shadow_dy=-0.50, shadow_color=INK, zorder=4, pad_frac=0.025)
    canvas.add_patch(FancyArrowPatch((127.4, 103.8), (130.1, 103.8), arrowstyle="-|>,head_length=2.3,head_width=1.4", color=INK, lw=0.80, zorder=6))
    canvas.add_patch(FancyArrowPatch((130.1, 91.8), (127.4, 91.8), arrowstyle="-|>,head_length=2.3,head_width=1.4", color=GEMMA_COL, lw=0.80, zorder=6))
    canvas.text(142.7, 86.9, "HM (Cross et al., 2024)", fontsize=4.95, fontweight="bold", color=INK, ha="center", va="center", zorder=5)

    # Crisp thin arrows linking top plates cleanly to bottom empirical panels
    for px, col in ((27.1, ACCENT_SIG), (80.0, QWEN_COL), (132.9, TEAL_COL)):
        canvas.add_patch(FancyArrowPatch((px, 81.6), (px, 73.2), arrowstyle="-|>,head_length=3.6,head_width=2.2", color=col, lw=1.05, zorder=4))

    # =========================================================================
    # BOTTOM ROW: 3 PURE-WHITE EMPIRICAL STUDY V2 DATA PANELS
    # =========================================================================
    ax_b = fig.add_axes([0.074, 0.172, 0.244, 0.352], zorder=5)
    ax_c = fig.add_axes([0.398, 0.172, 0.252, 0.352], zorder=5)
    ax_d = fig.add_axes([0.728, 0.172, 0.244, 0.352], zorder=5)
    halo = [pe.withStroke(linewidth=2.0, foreground="#FFFFFF")]

    # --- Panel (b): RQ1 Prompt vs GPU Energy ---
    p_sub = rq1[rq1["outcome"] == "Prompt tokens per request"].set_index("contrast")
    e_sub = rq1[rq1["outcome"] == "GPU energy"].set_index("contrast")
    for l in ("es", "fr", "nl", "ar", "zh"):
        p_val = float(p_sub.loc[l, "ratio"])
        e_val = float(e_sub.loc[l, "ratio"])
        is_zh = l == "zh"
        is_ar = l == "ar"
        col = ACCENT_SIG if is_zh else (TEAL_COL if is_ar else "#78726B")
        lw = 2.2 if is_zh else (1.7 if is_ar else 1.05)
        ax_b.plot([0, 1], [p_val, e_val], color=col, lw=lw, alpha=0.96 if (is_zh or is_ar) else 0.72, zorder=5 if is_zh else 3)
        ax_b.scatter([0, 1], [p_val, e_val], s=32 if is_zh else 22, marker="s", facecolor=col if (is_zh or is_ar) else "#FFFFFF", edgecolor=INK, lw=0.72, zorder=6 if is_zh else 4)
        if is_zh:
            ax_b.text(-0.08, p_val, "ZH\n1.01×", fontsize=5.5, fontweight="bold", color=ACCENT_SIG, ha="right", va="center", path_effects=halo, zorder=7)
            ax_b.text(1.08, e_val, "ZH\n1.20×*", fontsize=5.7, fontweight="bold", color=ACCENT_SIG, ha="left", va="center", path_effects=halo, zorder=7)
        elif is_ar:
            ax_b.text(-0.08, p_val, "AR\n1.24×", fontsize=5.3, fontweight="bold", color=TEAL_COL, ha="right", va="center", path_effects=halo, zorder=7)
            ax_b.text(1.08, e_val, "AR\n1.04×", fontsize=5.3, fontweight="bold", color=TEAL_COL, ha="left", va="center", path_effects=halo, zorder=7)
        elif l == "nl":
            ax_b.text(-0.08, p_val + 0.012, "NL 1.28×", fontsize=5.0, fontweight="bold", color=MUTED, ha="right", va="center")
            ax_b.text(1.08, e_val - 0.004, "NL 1.15×", fontsize=5.0, fontweight="bold", color=MUTED, ha="left", va="center")

    ax_b.axhline(1.0, color=INK, lw=0.78, ls="--", zorder=2)
    ax_b.set_xlim(-0.56, 1.54)
    ax_b.set_ylim(0.95, 1.34)
    ax_b.set_xticks([0, 1], ["Prompt\nlength", "GPU\nenergy"])
    ax_b.set_yticks([1.0, 1.1, 1.2, 1.3], ["1.0×", "1.1×", "1.2×", "1.3×"])
    ax_b.set_ylabel("Ratio vs. English")
    ax_b.set_title("(b) RQ1: Prompt vs. energy", loc="left", fontsize=7.6, color=ACCENT_SIG, pad=5)

    # --- Panel (c): RQ2 Scale Inversion & Reasoning Cost ---
    cc = c[c["game"] == "cc"].copy()
    cc["wh"] = 1000.0 * cc["gpu_energy_kwh"]
    q_mods = ["qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b"]
    g_mods = ["gemma4-e4b", "gemma4-12b", "gemma4-31b"]
    xs_tier = np.array([0, 1, 2])

    for fam_mods, col, mkr, dx_off, hpat in (
        (q_mods, QWEN_COL, "s", -0.05, "////"),
        (g_mods, GEMMA_COL, "D", 0.05, "\\\\\\\\"),
    ):
        gm_off, gm_on = [], []
        for m in fam_mods:
            s_off = cc[(cc["model_key"] == m) & (cc["thinking"] == 0)]["wh"].to_numpy()
            s_on = cc[(cc["model_key"] == m) & (cc["thinking"] == 1)]["wh"].to_numpy()
            gm_off.append(float(np.exp(np.log(s_off).mean())))
            gm_on.append(float(np.exp(np.log(s_on).mean())))
        ax_c.fill_between(xs_tier + dx_off, gm_off, gm_on, facecolor=col, alpha=0.22, hatch=hpat, edgecolor=INK, lw=0.45, zorder=2)
        ax_c.plot(xs_tier + dx_off, gm_off, color=col, lw=1.9, marker=mkr, markersize=4.8, markerfacecolor="#FFFFFF", markeredgecolor=INK, markeredgewidth=1.0, zorder=5)
        ax_c.plot(xs_tier + dx_off, gm_on, color=col, lw=1.35, ls="--", marker=mkr, markersize=4.2, markerfacecolor=col, markeredgecolor=INK, markeredgewidth=0.65, zorder=4.8)

    ax_c.set_yscale("log")
    ax_c.set_yticks([20, 50, 100, 300, 1000], ["20", "50", "100", "300", "1k"])
    ax_c.set_xlim(-0.42, 2.42)
    ax_c.set_ylim(14, 1450)
    ax_c.set_xticks([0, 1, 2], ["Small\n4B/E4B", "Med.\n9B/12B", "Large\n27B/31B"])
    ax_c.set_ylabel("Cooking GPU energy (Wh)")
    ax_c.set_title("(c) RQ2: Scale & reasoning", loc="left", fontsize=7.6, color=QWEN_COL, pad=5)
    ax_c.text(0.04, 0.94, "Qwen (4B > 27B!)", transform=ax_c.transAxes, fontsize=5.3, fontweight="bold", color=QWEN_COL, va="top")
    ax_c.text(0.96, 0.06, "Gemma (4–7× less)\nsolid=off · dash=on", transform=ax_c.transAxes, fontsize=5.0, fontweight="bold", color=GEMMA_COL, ha="right", va="bottom", linespacing=1.15)

    # --- Panel (d): RQ3 Real PD Episodes Scatter & Simpson's Paradox ---
    pd_df = c[(c["game"] == "pd") & c["pd_cooperation_share"].notna()].copy()
    pd_df["wh"] = 1000.0 * pd_df["gpu_energy_kwh"]
    for fam, col, mkr in (("Qwen3.5", QWEN_COL, "s"), ("Gemma 4", GEMMA_COL, "D")):
        s = pd_df[pd_df["family"] == fam]
        ax_d.scatter(s["wh"], s["pd_cooperation_share"], s=13, marker=mkr, facecolor=col, edgecolor=INK, lw=0.40, alpha=0.74, zorder=3.5)

    for m in MODELS:
        mcol = model_color(m)
        for th in (0, 1):
            sub = pd_df[(pd_df["model_key"] == m) & (pd_df["thinking"] == th)]
            if len(sub) >= 6:
                lx = np.log10(sub["wh"].to_numpy())
                yv = sub["pd_cooperation_share"].to_numpy()
                sl, ic = np.polyfit(lx, yv, 1)
                q15, q85 = np.percentile(sub["wh"], [15, 85])
                xg = np.geomspace(q15, q85, 16)
                ax_d.plot(xg, sl * np.log10(xg) + ic, color=mcol, lw=1.25, alpha=0.95, zorder=5)

    lx_all = np.log10(pd_df["wh"].to_numpy())
    sl_p, int_p = np.polyfit(lx_all, pd_df["pd_cooperation_share"].to_numpy(), 1)
    xg_all = np.geomspace(pd_df["wh"].min(), pd_df["wh"].max(), 50)
    ax_d.plot(xg_all, sl_p * np.log10(xg_all) + int_p, color=ACCENT_SIG, lw=1.9, ls="--", zorder=5.8)

    ax_d.set_xscale("log")
    ax_d.set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
    ax_d.set_ylim(-0.04, 1.04)
    ax_d.set_yticks([0.0, 0.5, 1.0], ["0.0", "0.5", "1.0"])
    ax_d.set_xlabel("PD GPU energy (Wh)")
    ax_d.set_ylabel("Cooperation share")
    ax_d.set_title("(d) RQ3: Simpson's paradox", loc="left", fontsize=7.6, color=TEAL_COL, pad=5)
    ax_d.text(
        0.96, 0.95, "Pooled: ρ = −0.35\nWithin: ρ = −0.002",
        transform=ax_d.transAxes, fontsize=5.15, fontweight="bold", color=ACCENT_SIG,
        ha="right", va="top",
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.72, "boxstyle": "square,pad=0.22"},
        zorder=7,
    )

    # Crisp unified Key / Legend box at bottom for interpreting all 3 empirical graphs + plates
    key_handles = [
        Line2D([0], [0], marker="s", color=QWEN_COL, lw=1.4, markerfacecolor=QWEN_COL, markeredgecolor=INK, markersize=4.8, label="Qwen3.5 (4B/9B/27B)"),
        Line2D([0], [0], marker="D", color=GEMMA_COL, lw=1.4, markerfacecolor=GEMMA_COL, markeredgecolor=INK, markersize=4.5, label="Gemma 4 (E4B/12B/31B)"),
        Line2D([0], [0], marker="s", color=INK, lw=1.5, markerfacecolor="#FFFFFF", markeredgecolor=INK, markersize=4.5, label="Reasoning off (solid)"),
        Line2D([0], [0], marker="s", color=INK, lw=1.2, ls="--", markerfacecolor=INK, markeredgecolor=INK, markersize=4.2, label="Reasoning on (dashed)"),
        Line2D([0], [0], color=ACCENT_SIG, lw=1.8, ls="--", label=r"Pooled trend / Chinese ($*p_{\mathrm{Holm}}<0.05$)"),
    ]
    fig.legend(
        handles=key_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.022),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=INK,
        framealpha=1.0,
        fontsize=6.0,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.2,
        borderpad=0.35,
        title="Key",
        title_fontsize=6.2,
    )

    save(fig, "fig_v2_flagship_composite")


# ---------------------------------------------------------------------------
# Figure 5: Per-Episode GPU Energy — Single-Column Vertical 2-Row Stack (3.0315 in)
# ---------------------------------------------------------------------------
def make_fig_v2_energy_models(c: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(COL_W, 3.08), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.020, h_pad=0.068)

    ax.set_facecolor(PANEL_BG)
    ax.axhspan(-0.55, 2.5, color=QWEN_TINT, alpha=0.42, zorder=0)
    ax.axhspan(2.5, 5.55, color=GEMMA_TINT, alpha=0.42, zorder=0)
    # Subtle separators between models + strong dotted divider between families
    for r in (0.5, 1.5, 3.5, 4.5):
        ax.axhline(r, color="#DCDCDC", lw=0.45, ls="-", zorder=0.8)
    ax.axhline(2.5, color=INK, lw=0.95, ls=":", zorder=1.2)

    for row, model in enumerate(MODELS):
        col = model_color(model)
        for game, lane_off, ls, lw_arr, alpha_pts in (
            ("pd", -0.17, "--", 0.85, 0.34),
            ("cc", +0.17, "-", 1.10, 0.48),
        ):
            gmeans = {}
            for thinking, marker in ((0, "o"), (1, "^")):
                s = c[(c["model_key"] == model) & (c["game"] == game) & (c["thinking"] == thinking)]
                wh = 1000.0 * s["gpu_energy_kwh"].to_numpy()
                q25, q75 = np.percentile(wh, [25, 75])

                ax.plot(
                    [q25, q75], [row + lane_off, row + lane_off],
                    color=col, lw=2.6, alpha=0.18 if game == "pd" else 0.26,
                    solid_capstyle="butt", zorder=2,
                )
                rng = np.random.default_rng(100 + row * 20 + (0 if game == "pd" else 10) + thinking)
                y = row + lane_off + rng.uniform(-0.045, 0.045, len(wh))
                if thinking == 0:
                    ax.scatter(
                        wh, y, marker=marker, s=7.5,
                        facecolors="white", edgecolors=col, linewidths=0.55, alpha=alpha_pts, zorder=2.5,
                    )
                else:
                    ax.scatter(
                        wh, y, marker=marker, s=8.0,
                        facecolors=col, edgecolors="white", linewidths=0.18, alpha=alpha_pts, zorder=2.5,
                    )
                gmeans[thinking] = float(np.exp(np.log(wh).mean()))

            # Arrow from Off -> On along the game lane
            ax.add_patch(FancyArrowPatch(
                (gmeans[0], row + lane_off), (gmeans[1], row + lane_off),
                arrowstyle="-|>,head_length=4.4,head_width=1.35",
                color=INK, lw=lw_arr, ls=ls, alpha=0.82 if game == "cc" else 0.65,
                shrinkA=3.2, shrinkB=3.6, zorder=4.2,
            ))
            ax.scatter(
                gmeans[0], row + lane_off, marker="o", s=26 if game == "pd" else 31,
                facecolors="white", edgecolors=col, linewidths=1.15 if game == "pd" else 1.35, zorder=5,
            )
            ax.scatter(
                gmeans[1], row + lane_off, marker="^", s=30 if game == "pd" else 36,
                facecolors=col, edgecolors="white", linewidths=0.55, zorder=5.2,
            )

    # Subtle PD / CC lane micro-labels on the right edge of the top row (Qwen3.5 4B)
    ax.text(1180, -0.19, "PD", fontsize=5.3, fontweight="bold", color=MUTED, ha="right", va="center", zorder=5.5)
    ax.text(1180, +0.19, "CC", fontsize=5.3, fontweight="bold", color=INK, ha="right", va="center", zorder=5.5)

    log_x(ax, [10, 20, 50, 100, 200, 500, 1000])
    ax.set_xlim(9.5, 1300)
    ax.set_ylim(-0.56, len(MODELS) - 0.44)
    ax.invert_yaxis()
    ax.set_title("Episode GPU energy by model & game", loc="left", fontsize=7.4, pad=4)
    ax.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
    ax.tick_params(axis="y", labelsize=6.6)
    ax.tick_params(axis="x", labelsize=6.5)
    for i, lbl in enumerate(ax.get_yticklabels()):
        lbl.set_color(model_color(MODELS[i]))
        lbl.set_fontweight("bold")
    ax.set_xlabel("GPU energy per episode (Wh, log scale)", fontsize=7.0)

    # Descriptive callout 1: Gemma 4 4x-7x advantage (open bottom-right quadrant)
    ax.text(
        1180, 4.15, "Gemma 4 uses\n4×–7× less Wh",
        fontsize=5.7, fontweight="bold", color=GEMMA_COL, va="center", ha="right",
        bbox={"facecolor": "#FFFFFF", "edgecolor": INK, "lw": 0.65, "boxstyle": "square,pad=0.22"},
        zorder=6,
    )

    # Descriptive callout 2: Qwen3.5 4B CC (371 Wh) > 27B CC (179 Wh) (open top-left quadrant)
    q4_cc = float(np.exp(np.log(1000.0 * c[(c["model_key"] == "qwen3.5-4b") & (c["game"] == "cc") & (c["thinking"] == 0)]["gpu_energy_kwh"]).mean()))
    q27_cc = float(np.exp(np.log(1000.0 * c[(c["model_key"] == "qwen3.5-27b") & (c["game"] == "cc") & (c["thinking"] == 0)]["gpu_energy_kwh"]).mean()))
    ax.annotate(
        f"CC Off: 4B ({q4_cc:.0f} Wh)\n> 27B ({q27_cc:.0f} Wh)",
        xy=(q4_cc * 0.84, 0.17), xytext=(11.2, 1.35),
        fontsize=5.45, fontweight="bold", color=ACCENT_SIG, va="center", ha="left",
        bbox={"facecolor": ACCENT_BAND, "edgecolor": INK, "lw": 0.65, "boxstyle": "square,pad=0.20"},
        arrowprops={"arrowstyle": "-|>,head_length=0.58,head_width=0.17", "color": ACCENT_SIG, "lw": 0.95, "connectionstyle": "arc3,rad=-0.16"},
        zorder=6,
    )

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.20, markersize=4.4, label="Off (avg.)"),
        Line2D([0], [0], marker="^", linestyle="none", markerfacecolor=INK, markeredgecolor="white", markersize=5.0, label="On (avg.)"),
        Line2D([0], [0], color=INK, lw=0.95, ls="--", label="PD (top)"),
        Line2D([0], [0], color=INK, lw=1.15, ls="-", label="CC (bot.)"),
        Line2D([0], [0], color=QWEN_COL, lw=2.0, label="Qwen3.5"),
        Line2D([0], [0], color=GEMMA_COL, lw=2.0, label="Gemma 4"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=INK,
        framealpha=1.0,
        handlelength=1.4,
        handletextpad=0.32,
        columnspacing=0.75,
        borderpad=0.30,
        fontsize=5.9,
    )
    save(fig, "fig_v2_energy_models", add_outer_frame=False)


# ---------------------------------------------------------------------------
# RQ3 Thinking Effects on Outcomes (full two-column 6.2992 in, Style 4 sparing color)
# ---------------------------------------------------------------------------
def make_fig_v2_outcomes(rq3_th: pd.DataFrame) -> None:
    """Brightened palette + large uniform fonts: 0/18 survive Holm across CC/PD outcomes."""
    panels = (
        ("cc", "collective_return", "A", "CC return", "On − Off (pts)", [-100, -50, 0, 50, 100, 150], (-120, 228), "{:+.0f}"),
        ("pd", "collective_return", "B", "PD return", "On − Off (pts)", [-6, -3, 0, 3, 6, 9], (-7.8, 12.2), "{:+.1f}"),
        ("pd", "pd_cooperation_share", "C", "PD coop.", "On − Off (share)", [-0.3, -0.2, -0.1, 0.0, 0.1], (-0.38, 0.34), "{:+.2f}"),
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


# ---------------------------------------------------------------------------
# Appendix B: Per-Model RQ1 Heterogeneity 2x3 Small Multiples (6.30 in, brightened palette)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Figure 7 (Appendix E): Raw RQ1 Matched-Ratio Raincloud Distributions (6.30 in)
# ---------------------------------------------------------------------------
def make_fig_v2_app_rq1_strips(c: pd.DataFrame) -> None:
    keys = ["model_key", "game", "thinking", "replicate"]
    en = c[c["language"] == "en"].set_index(keys)
    metrics = [
        ("prompt_tokens_per_request", "(a) Prompt tokens / req.", TEAL_COL),
        ("active_seconds", "(b) Inference-active time", BLUE_TIME),
        ("gpu_energy_kwh", "(c) Measured GPU energy", INDIGO_COL),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 3.00), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.06, wspace=0.06)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    for ax, (col_name, title, panel_col) in zip(axes, metrics):
        ax.set_facecolor(PANEL_BG)
        ax.axvspan(0.25, 1.0, color=ZONE_GOOD, alpha=0.68, zorder=0)
        ax.axvspan(1.0, 9.2, color=ZONE_COST, alpha=0.40, zorder=0)
        ax.axhspan(-0.45, 0.45, color=ACCENT_BAND, alpha=0.92, zorder=0.5)
        ax.axvline(1.0, color=INK, lw=0.9, ls="--", alpha=0.72, zorder=1)
        ax.grid(axis="x", color="white", lw=0.9, zorder=0.6)
        ax.grid(axis="y", visible=False)

        for i, lang in enumerate(LANG_ORDER):
            sub = c[c["language"] == lang].set_index(keys)
            joined = sub[[col_name]].rename(columns={col_name: f"{col_name}_loc"}).join(
                en[[col_name]].rename(columns={col_name: f"{col_name}_en"}), how="inner"
            )
            ratios = (joined[f"{col_name}_loc"] / joined[f"{col_name}_en"]).to_numpy()
            is_zh = lang == "zh"
            col = ACCENT_SIG if is_zh else panel_col

            # Upper half-violin density
            draw_half_violin(
                ax, ratios, i - 0.02, col, direction=-1,
                max_height=0.34, log_space=True,
                alpha_fill=0.32 if is_zh else 0.24, lw=0.95, zorder=2,
            )
            # Lower jittered raw matched pairs
            rng = np.random.default_rng(200 + i * 17 + len(col_name))
            y = i + 0.17 + rng.uniform(-0.11, 0.11, len(ratios))
            ax.scatter(
                ratios, y, marker="o", s=11,
                facecolors=col, edgecolors="white", linewidths=0.3, alpha=0.55, zorder=2.5,
            )
            # IQR thick bar + white-rimmed median diamond
            q25, med, q75 = np.percentile(ratios, [25, 50, 75])
            ax.plot([q25, q75], [i - 0.02, i - 0.02], color=INK, lw=2.4, solid_capstyle="round", zorder=3.8)
            ax.scatter(
                med, i - 0.02, marker="D", s=36,
                facecolors=col, edgecolors="white", linewidths=0.85, zorder=4.8,
            )
            ax.text(
                0.975, i, f"{med:.2f}×",
                transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=6.7,
                color=col, fontweight="bold" if is_zh else "semibold",
                bbox={"facecolor": "white", "edgecolor": col, "lw": 0.45, "boxstyle": "round,pad=0.14", "alpha": 0.92},
                zorder=5.5,
            )

        log_x(ax, [0.5, 1.0, 2.0, 4.0], "{:g}×")
        ax.set_xlim(0.27, 8.6)
        ax.set_ylim(-0.58, len(LANG_ORDER) - 0.42)
        ax.set_title(title, loc="left", fontsize=8.3, color=INK, pad=6)
        ax.set_yticks(range(len(LANG_ORDER)), [LANG_NAME[l] for l in LANG_ORDER])

    axes[0].invert_yaxis()
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].get_yticklabels()[0].set_color(ACCENT_SIG)

    fig.supxlabel(
        "Ratio to matched English episode (up to 72 pairs / language; right column: median; log scale)",
        fontsize=7.8, fontweight="semibold", color=INK,
    )
    handles = [
        Patch(facecolor=INDIGO_COL, edgecolor=INDIGO_COL, alpha=0.35, label="KDE density + raw pairs"),
        Line2D([0], [0], color=INK, lw=2.4, label="IQR (25th–75th)"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=INDIGO_COL, markeredgecolor="white", markersize=5.6, label="Median ratio"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=ACCENT_SIG, markeredgecolor="white", markersize=5.8, label="Chinese (decode-driven)"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID,
        framealpha=1.0,
        handletextpad=0.35,
        columnspacing=0.9,
        borderpad=0.35,
        fontsize=7.1,
    )
    save(fig, "fig_v2_app_rq1_strips", add_outer_frame=False)


# ---------------------------------------------------------------------------
# Figure 8 (Appendix E): Raw RQ2 Matched-Pair Rainclouds Split by Game (6.30 in)
# ---------------------------------------------------------------------------
def make_fig_v2_app_rq2_by_game(c: pd.DataFrame) -> None:
    piv = c.pivot_table(
        index=["model_key", "game", "language", "replicate"],
        columns="thinking",
        values="gpu_energy_kwh",
        observed=True,
    ).dropna()
    piv["ratio"] = piv[1] / piv[0]

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 3.30), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.06, wspace=0.06)

    for ax, game, tag in zip(axes, ("pd", "cc"), ("(a)", "(b)")):
        g_all = piv.xs(game, level="game")
        n_hi_tot = int((g_all["ratio"] > 1.0).sum())
        n_tot = len(g_all)

        ax.set_facecolor(PANEL_BG)
        ax.axvspan(0.35, 1.0, color=ZONE_GOOD, alpha=0.72, zorder=0)
        ax.axvspan(1.0, 24.0, color=ZONE_COST, alpha=0.38, zorder=0)
        ax.axvline(1.0, color=INK, lw=0.95, ls="--", alpha=0.72, zorder=1)
        ax.axhline(2.5, color=SPINE, lw=0.8, ls=":", alpha=0.9, zorder=1)
        ax.grid(axis="x", color="white", lw=0.9, zorder=0.6)
        ax.grid(axis="y", visible=False)

        for row, model in enumerate(MODELS):
            col = model_color(model)
            vals = g_all.xs(model, level="model_key")["ratio"].to_numpy()
            # Upper half-violin density
            draw_half_violin(
                ax, vals, row - 0.02, col, direction=-1,
                max_height=0.34, log_space=True, alpha_fill=0.28, lw=0.95, zorder=2,
            )
            # Lower jittered raw matched pairs
            rng = np.random.default_rng(300 + row * 13 + (0 if game == "pd" else 50))
            y = row + 0.18 + rng.uniform(-0.10, 0.10, len(vals))
            ax.scatter(
                vals, y, marker="o", s=15,
                facecolors=col, edgecolors="white", linewidths=0.35, alpha=0.68, zorder=2.5,
            )
            # IQR bar + median diamond
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ax.plot([q25, q75], [row - 0.02, row - 0.02], color=INK, lw=2.4, solid_capstyle="round", zorder=3.8)
            ax.scatter(
                med, row - 0.02, marker="D", s=38,
                facecolors=col, edgecolors="white", linewidths=0.85, zorder=4.8,
            )

            # Right-aligned status pill badge showing pairs > 1x / total
            n_hi = int((vals > 1.0).sum())
            is_exception = (game == "cc" and model == "qwen3.5-4b")
            pill_ec = ACCENT_SIG if is_exception else col
            pill_fc = ACCENT_BAND if is_exception else "white"
            pill_txt = f"{n_hi}/{len(vals)} (loops cut)" if is_exception else f"{n_hi}/{len(vals)}"
            ax.text(
                0.985, row, pill_txt,
                transform=ax.get_yaxis_transform(),
                ha="right", va="center",
                fontsize=6.6 if is_exception else 7.0,
                color=pill_ec,
                fontweight="bold" if n_hi < len(vals) else "semibold",
                bbox={"facecolor": pill_fc, "edgecolor": pill_ec, "lw": 0.65, "boxstyle": "round,pad=0.20"},
                zorder=5.5,
            )

        log_x(ax, [0.5, 1.0, 2.0, 4.0, 8.0], "{:g}×")
        ax.set_xlim(0.38, 22.0 if game == "cc" else 16.5)
        ax.set_ylim(-0.58, len(MODELS) - 0.42)
        ax.set_title(f"{tag} {GAME_NAME[game]} ({n_hi_tot}/{n_tot} pairs > 1×)", loc="left", fontsize=8.4, pad=6)
        ax.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])

    axes[0].invert_yaxis()
    for i, lbl in enumerate(axes[0].get_yticklabels()):
        lbl.set_color(model_color(MODELS[i]))
        lbl.set_fontweight("semibold")

    fig.supxlabel(
        "GPU energy ratio, thinking on ÷ off, within matched pairs (right badges: pairs > 1× / total; log scale)",
        fontsize=7.8, fontweight="semibold", color=INK,
    )
    handles = [
        Patch(facecolor=QWEN_COL, edgecolor=QWEN_COL, alpha=0.35, label="Qwen3.5 (bf16/FP8)"),
        Patch(facecolor=GEMMA_COL, edgecolor=GEMMA_COL, alpha=0.35, label="Gemma 4 (int4 QAT)"),
        Line2D([0], [0], color=INK, lw=2.4, label="IQR (25th–75th)"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=INK, markeredgecolor="white", markersize=5.6, label="Median ratio"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID,
        framealpha=1.0,
        handletextpad=0.35,
        columnspacing=0.95,
        borderpad=0.35,
        fontsize=7.1,
    )
    save(fig, "fig_v2_app_rq2_by_game", add_outer_frame=False)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    apply_acl_style()
    ep = pd.read_csv(DATA_DIR / "episodes.csv")
    ep["thinking"] = ep["thinking"].astype(bool).astype(int)
    rq1 = pd.read_csv(RES_DIR / "rq1_language.csv", index_col=0)
    rq1_m = pd.read_csv(RES_DIR / "rq1_language_by_model.csv", index_col=0)
    rq2 = pd.read_csv(RES_DIR / "rq2_thinking.csv", index_col=0)
    rq3_th = pd.read_csv(RES_DIR / "rq3_thinking_effect.csv", index_col=0)
    rq3_as = pd.read_csv(RES_DIR / "rq3_energy_association.csv", index_col=0)
    cells = pd.read_csv(RES_DIR / "models_energy_cells.csv")
    verify_inputs(ep, rq1, rq2, rq3_th, rq3_as)

    c = ep[ep["status"] == "complete"].copy()
    make_fig_intro()
    make_fig_v2_intro_problem(c, rq1, rq2, cells, rq3_as)
    make_fig_v2_simpson(c, rq3_as)
    make_fig_v2_heuristics(rq1, rq2, rq3_th, cells)
    make_fig_v2_intro_manim()
    make_fig_v2_related_work_bridge()
    make_fig_v2_problem_overview()
    make_fig_v2_games()
    make_fig_v2_ratios(rq1, rq2)
    make_fig_v2_ratios_simpson(c, rq1, rq2, rq3_as)
    make_fig_v2_isoenergy(c)
    make_fig_v2_synthesis(c, rq1_m, rq3_as)
    make_fig_v2_app_paired_rq2(c, rq2)
    make_fig_v2_energy_models(c)
    make_fig_v2_outcomes(rq3_th)
    make_fig_v2_energy_outcomes(c, rq3_as)
    make_fig_v2_system()
    make_fig_v2_flagship_composite(c, rq1, rq2, rq3_as)
    make_fig_v2_app_rq1_strips(c)
    make_fig_v2_app_rq2_by_game(c)
    make_fig_v2_app_rq1_by_model(rq1_m)

    all_outs = sorted(
        list(OUT_DIR.glob("fig_v2_*.*"))
        + list(OUT_DIR.glob("acl_intro_figure_one_column.*"))
    )
    prov = {
        "acl_geometry_in": {"textwidth": round(TEXT_W, 4), "columnwidth": round(COL_W, 4)},
        "font": "Liberation Serif (TrueType, Type 42) + STIX math (matches ACL Times)",
        "theme": "V1 Refined Editorial (WCAG AA >= 4.5:1) on pure empirical white (#FFFFFF) with borderless enlarged Figure 1",
        "png_dpi": 600,
        "palette": {
            "qwen3.5": B_QWEN,
            "gemma4": B_GEMMA,
            "energy_alert_sig": B_SIG,
            "cooperative_outcomes": COOP_COL,
            "schematic_chrome": CHROME_COL,
        },
        "source_csv_sha256": sha256(DATA_DIR / "episodes.csv"),
        "outputs": {p.name: sha256(p) for p in all_outs},
    }
    (OUT_DIR / "figure-provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"Generated {len(all_outs) // 2} ACL vector PDF + 600-DPI PNG figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
