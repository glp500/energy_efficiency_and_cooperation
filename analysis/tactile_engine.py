"""Style 2 Archival Print / Letterpress & Empirical White-Canvas Engine for Study V2.

Delivers crisp, pure-white empirical publication graphics with tactile printmaking character:
  - Pure #FFFFFF white canvas and plot interiors (zero beige fill, zero pixel grain)
  - Classic #000000 L-shaped data axes with outward major + subtle minor empirical tick marks
  - Whisper-light neutral major reference hairlines (#EAEAEA) for effortless value reading
  - Sharp 90-degree square corners everywhere (zero soft/blurry shadows)
  - Solid pure-black (#000000) offset ink-stamp shadows behind specimen plates & primary cards
  - Engraved vector diagonal hatching (//// & \\\\) on translucent fills, ribbons, and area blocks
  - Double-ruled archival outer black frame (1.25 pt outer + 0.40 pt inner hairline rule)
  - Reusable pure-vector architectural GPU cutaway + NVML power-integral & engraved token plates
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
from matplotlib.transforms import ScaledTranslation
from PIL import Image, ImageEnhance

PANEL_BG = "#FFFFFF"
PAPER_BG = "#FFFFFF"
INK = "#000000"
SHADOW_DARK = "#000000"
SHADOW_WARM = "#000000"
RULE_LIGHT = "#E6E6E6"


def load_specimen_plate(
    path: Path,
    target_bg_hex: str = "#FFFFFF",
    contrast: float = 1.06,
    crop_tol: int = 16,
    pad_px: int = 8,
) -> np.ndarray:
    """Load an external specimen image (e.g., official HM screenshot), auto-crop margins cleanly."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.int16)
    corners = np.vstack([
        arr[:8, :8].reshape(-1, 3),
        arr[:8, -8:].reshape(-1, 3),
        arr[-8:, :8].reshape(-1, 3),
        arr[-8:, -8:].reshape(-1, 3),
    ])
    bg_ref = np.median(corners, axis=0)
    dist = np.abs(arr - bg_ref).max(axis=2)
    ys, xs = np.where(dist > crop_tol)
    if len(xs) > 0 and len(ys) > 0:
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(arr.shape[1], int(xs.max()) + pad_px)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(arr.shape[0], int(ys.max()) + pad_px)
        im = im.crop((x0, y0, x1, y1))
    if contrast != 1.0:
        im = ImageEnhance.Contrast(im).enhance(contrast)
    out = np.asarray(im, dtype=np.float32) / 255.0
    bg_rgb = np.array(mcolors.to_rgb(target_bg_hex), dtype=np.float32)
    ref_norm = (bg_ref / 255.0).astype(np.float32)
    d = np.linalg.norm(out - ref_norm, axis=2)
    blend = np.clip((0.09 - d) / 0.06, 0.0, 1.0)[..., None]
    out = out * (1.0 - blend) + bg_rgb * blend
    return np.clip(out, 0.0, 1.0)


def place_specimen_in_axes(
    ax,
    img_arr: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    bg_hex: str = "#FFFFFF",
    frame_lw: float = 0.72,
    shadow_dx: float = 0.52,
    shadow_dy: float = -0.52,
    shadow_color: str = INK,
    interp: str = "bicubic",
    zorder: float = 6,
    pad_frac: float = 0.03,
) -> None:
    """Place an image inside schematic data coordinates with exact aspect ratio, crisp black frame,
    and solid hard-edged ink-block shadow."""
    if shadow_dx != 0 or shadow_dy != 0:
        sh = Rectangle(
            (x + shadow_dx, y + shadow_dy), w, h,
            facecolor=shadow_color, edgecolor="none", zorder=zorder - 0.5,
        )
        sh._is_hard_shadow = True
        ax.add_patch(sh)
    plate = Rectangle(
        (x, y), w, h,
        facecolor=bg_hex, edgecolor=INK, linewidth=frame_lw, zorder=zorder,
    )
    ax.add_patch(plate)

    fig = ax.figure
    pos = ax.get_position()
    xl, yl = ax.get_xlim(), ax.get_ylim()
    px_per_x = (pos.width * fig.get_figwidth()) / max(abs(xl[1] - xl[0]), 1e-9)
    px_per_y = (pos.height * fig.get_figheight()) / max(abs(yl[1] - yl[0]), 1e-9)

    inner_w_in = w * (1.0 - 2.0 * pad_frac) * px_per_x
    inner_h_in = h * (1.0 - 2.0 * pad_frac) * px_per_y
    img_h, img_w = img_arr.shape[:2]
    img_ar = img_w / max(img_h, 1)
    box_ar = inner_w_in / max(inner_h_in, 1e-9)

    if img_ar >= box_ar:
        draw_w_in = inner_w_in
        draw_h_in = inner_w_in / img_ar
    else:
        draw_h_in = inner_h_in
        draw_w_in = inner_h_in * img_ar

    dw = draw_w_in / px_per_x
    dh = draw_h_in / px_per_y
    ix0 = x + 0.5 * (w - dw)
    iy0 = y + 0.5 * (h - dh)
    ax.imshow(
        img_arr,
        extent=[ix0, ix0 + dw, iy0, iy0 + dh],
        aspect="auto",
        interpolation=interp,
        zorder=zorder + 0.2,
    )
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def draw_engraved_gpu_schematic(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    qwen_col: str = "#193B4E",
    qwen_tint: str = "#E6EFF4",
    gemma_tint: str = "#F7E6DA",
    accent_sig: str = "#7A1731",
    show_wave: bool = True,
    zorder: float = 4.0,
) -> None:
    """Draw a crisp thin-lined vector cutaway of the RTX A6000 die + optional NVML power trace."""
    sh = Rectangle((x + 0.50, y - 0.50), w, h, facecolor=INK, edgecolor="none", zorder=zorder - 0.5)
    sh._is_hard_shadow = True
    ax.add_patch(sh)
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=INK, lw=0.72, zorder=zorder))

    if show_wave:
        bw = w * 0.45
        bx = x + w * 0.045
    else:
        bw = w * 0.84
        bx = x + w * 0.08
    by = y + h * 0.14
    bh = h * 0.72

    ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=qwen_tint, edgecolor=INK, lw=0.75, zorder=zorder + 0.5))
    ax.add_patch(Rectangle((bx + bw * 0.07, by + bh * 0.12), bw * 0.27, bh * 0.76, facecolor=gemma_tint, edgecolor=INK, lw=0.55, hatch="||||", zorder=zorder + 1.0))
    die_w = bw * 0.36
    die_h = bh * 0.56
    die_x = bx + bw * 0.42
    die_y = by + (bh - die_h) * 0.5
    ax.add_patch(Rectangle((die_x, die_y), die_w, die_h, facecolor=qwen_col, edgecolor=INK, lw=0.70, hatch="xxxx", zorder=zorder + 1.0))
    ax.add_patch(Rectangle((die_x + die_w * 0.27, die_y + die_h * 0.27), die_w * 0.46, die_h * 0.46, facecolor="#FFFFFF", edgecolor=INK, lw=0.55, zorder=zorder + 1.5))
    for k in range(5):
        ax.add_patch(Rectangle((bx + bw * (0.18 + k * 0.12), by - bh * 0.08), bw * 0.07, bh * 0.08, facecolor="#7D2B08", edgecolor=INK, lw=0.40, zorder=zorder + 0.8))

    if show_wave:
        wx0 = bx + bw + w * 0.06
        wx1 = x + w * 0.96
        wy0 = y + h * 0.16
        wy_span = h * 0.58
        ax.plot([bx + bw, wx0 - w * 0.015], [by + bh * 0.5, by + bh * 0.5], color=accent_sig, lw=0.80, ls="--", zorder=zorder + 1.2)
        ts = np.linspace(0.0, 1.0, 120)
        pw = np.clip(
            0.15
            + 0.72 * np.exp(-((ts - 0.18) / 0.08) ** 6)
            + 0.75 * np.exp(-((ts - 0.50) / 0.10) ** 6)
            + 0.68 * np.exp(-((ts - 0.82) / 0.085) ** 6),
            0.14, 0.90,
        )
        wxs = wx0 + ts * (wx1 - wx0)
        wys = wy0 + pw * wy_span
        ax.fill_between(wxs, wy0, wys, facecolor=accent_sig, alpha=0.26, hatch="////", edgecolor=INK, lw=0.35, zorder=zorder + 0.8)
        ax.plot(wxs, wys, color=accent_sig, lw=0.95, zorder=zorder + 1.4)
        ax.plot([wx0, wx1], [wy0, wy0], color=INK, lw=0.68, zorder=zorder + 1.2)
        ax.text(0.5 * (wx0 + wx1), y + h * 0.86, r"$\int P(t)\,dt = \mathrm{Wh}$", fontsize=4.85, fontweight="bold", color=accent_sig, ha="center", va="center", zorder=zorder + 1.5)


def draw_engraved_token_strip(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    n_prompt: int = 4,
    n_out: int = 7,
    teal_col: str = "#1C4B3F",
    accent_sig: str = "#7A1731",
    show_labels: bool = True,
    zorder: float = 4.0,
) -> None:
    """Draw a crisp thin-lined vector engraved letterpress token-asymmetry tray."""
    sh = Rectangle((x + 0.50, y - 0.50), w, h, facecolor=INK, edgecolor="none", zorder=zorder - 0.5)
    sh._is_hard_shadow = True
    ax.add_patch(sh)
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=INK, lw=0.72, zorder=zorder))

    split_x = x + w * 0.365
    ax.plot([split_x, split_x], [y + h * 0.10, y + h * 0.90], color=INK, lw=0.65, ls="--", zorder=zorder + 0.8)

    bh = h * (0.36 if show_labels else 0.56)
    by = y + (h * 0.44 if show_labels else h * 0.22)
    pw_avail = (split_x - x) - w * 0.075
    step_p = pw_avail / n_prompt
    tw_p = step_p * 0.78
    for k in range(n_prompt):
        bx = x + w * 0.04 + k * step_p
        ax.add_patch(Rectangle((bx + w * 0.006, by - h * 0.020), tw_p, bh, facecolor=INK, edgecolor="none", zorder=zorder + 0.6))
        ax.add_patch(Rectangle((bx, by), tw_p, bh, facecolor=teal_col, edgecolor=INK, lw=0.55, hatch="////", zorder=zorder + 1.0))

    ow_avail = (x + w - split_x) - w * 0.075
    step_o = ow_avail / n_out
    tw_o = step_o * 0.80
    for k in range(n_out):
        bx = split_x + w * 0.038 + k * step_o
        ax.add_patch(Rectangle((bx + w * 0.006, by - h * 0.020), tw_o, bh, facecolor=INK, edgecolor="none", zorder=zorder + 0.6))
        ax.add_patch(Rectangle((bx, by), tw_o, bh, facecolor=accent_sig, edgecolor=INK, lw=0.55, hatch="\\\\\\\\", zorder=zorder + 1.0))

    if show_labels:
        ax.text(0.5 * (x + split_x), y + h * 0.20, "Prompt", fontsize=5.1, fontweight="bold", color=teal_col, ha="center", va="center", zorder=zorder + 1.2)
        ax.text(0.5 * (split_x + x + w), y + h * 0.20, "Generated", fontsize=5.1, fontweight="bold", color=accent_sig, ha="center", va="center", zorder=zorder + 1.2)


def add_hard_shadow_to_patch(fig, ax, patch, dx_pt: float = 1.45, dy_pt: float = -1.45, color: str = INK) -> None:
    """Attach a crisp 90-degree solid black ink-stamp offset shadow behind a major card patch."""
    if not isinstance(patch, (FancyBboxPatch, Rectangle)):
        return
    trans = patch.get_transform() + ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
    sh = Rectangle(
        (patch.get_x(), patch.get_y()), patch.get_width(), patch.get_height(),
        transform=trans, facecolor=color, edgecolor="none",
        zorder=max(patch.get_zorder() - 0.15, 0.1), clip_on=patch.get_clip_on(),
    )
    sh._is_hard_shadow = True
    ax.add_patch(sh)


def apply_tactile_collage_finish(fig, grain_strength: float = 0.0, add_outer_frame: bool = True, bold_axes: bool = False) -> None:
    """Apply Style 2 Archival Letterpress & Pure-White Empirical finish across any figure.

    Enforces:
      - Pure #FFFFFF white canvas and pure #FFFFFF white plot interiors (zero beige, zero grain)
      - Classic #000000 L-shaped data axes with outward major + subtle minor empirical ticks
      - Light neutral major reference hairlines (#ECECEC) on empirical data axes
      - Sharp 90-degree corners, solid black offset ink-stamp shadows, engraved crosshatching
      - Double-ruled archival outer black frame (1.25 pt outer + 0.40 pt inner hairline rule)
    """
    fig.patch.set_facecolor("#FFFFFF")

    # 1. Breathing room inside outer black frame (or ultra-tight full-bleed when borderless!)
    eng = fig.get_layout_engine()
    if eng is not None and hasattr(eng, "set"):
        if add_outer_frame:
            eng.set(w_pad=0.095, h_pad=0.125)
        else:
            eng.set(w_pad=0.020, h_pad=0.068)
    else:
        has_full = any(
            ax.get_position().x0 <= 0.005 and ax.get_position().width >= 0.99
            for ax in fig.axes
        )
        if has_full and add_outer_frame:
            scale_x, scale_y = 0.956, 0.956
            ox, oy = (1.0 - scale_x) / 2.0, (1.0 - scale_y) / 2.0
            for ax in fig.axes:
                if getattr(ax, "_skip_inset", False):
                    continue
                pos = ax.get_position()
                ax.set_position([ox + pos.x0 * scale_x, oy + pos.y0 * scale_y, pos.width * scale_x, pos.height * scale_y])

    # 2. Style every axes panel cleanly: pure white background + empirical ticks + subtle hairlines
    for ax in list(fig.axes):
        is_specimen = getattr(ax, "_is_specimen_plate", False)
        has_img = bool(ax.get_images())

        if ax.axison:
            ax.set_facecolor("#FFFFFF")
            if has_img or is_specimen:
                ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(INK)
                    sp.set_linewidth(0.78)
            else:
                for side in ("top", "right"):
                    if side in ax.spines:
                        ax.spines[side].set_visible(False)
                spine_lw = 1.15 if bold_axes else 0.82
                maj_w = 1.05 if bold_axes else 0.78
                maj_len = 4.4 if bold_axes else 3.6
                min_w = 0.65 if bold_axes else 0.48
                min_len = 2.3 if bold_axes else 1.9
                for side in ("left", "bottom"):
                    if side in ax.spines and ax.spines[side].get_visible():
                        ax.spines[side].set_edgecolor(INK)
                        ax.spines[side].set_linewidth(spine_lw)

                # Razor-crisp empirical outward major & minor ticks (only on visible spines)
                if ax.spines["bottom"].get_visible():
                    ax.tick_params(axis="x", which="major", direction="out", colors=INK, width=maj_w, length=maj_len, pad=3.2 if bold_axes else 2.5)
                    ax.tick_params(axis="x", which="minor", direction="out", colors=INK, width=min_w, length=min_len)
                else:
                    ax.tick_params(axis="x", which="both", length=0)
                if ax.spines["left"].get_visible():
                    ax.tick_params(axis="y", which="major", direction="out", colors=INK, width=maj_w, length=maj_len, pad=3.2 if bold_axes else 2.5)
                    ax.tick_params(axis="y", which="minor", direction="out", colors=INK, width=min_w, length=min_len)
                else:
                    ax.tick_params(axis="y", which="both", length=0)

                # Add clean minor ticks ONLY on continuous numeric axes (never between categorical rows!)
                for axis_name, axis_obj, scale in (("x", ax.xaxis, ax.get_xscale()), ("y", ax.yaxis, ax.get_yscale())):
                    ticks = axis_obj.get_majorticklocs()
                    labels = [t.get_text() for t in axis_obj.get_majorticklabels()]
                    has_words = any(
                        sum(ch.isalpha() for ch in lbl) >= 2 and not lbl.endswith(("Wh", "k", "SD"))
                        for lbl in labels if lbl
                    )
                    # Categorical axes in our figures use integer indices 0..N with spacing 1.0
                    is_int_cat = (
                        len(ticks) >= 2
                        and np.allclose(ticks, np.round(ticks))
                        and np.allclose(np.diff(ticks), 1.0)
                        and float(ticks[0]) == 0.0
                        and float(ticks[-1]) <= 6.0
                    )
                    if scale == "log":
                        axis_obj.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
                        axis_obj.set_minor_formatter(NullFormatter())
                    elif not has_words and not is_int_cat and len(ticks) >= 3:
                        axis_obj.set_minor_locator(AutoMinorLocator(2))

                # Crisp whisper-thin neutral empirical hairlines along major ticks
                ax.set_axisbelow(True)
                ax.grid(True, which="major", color="#EBEBEB", linewidth=0.45, linestyle="-")
        else:
            ax.set_facecolor("#FFFFFF")
            ax.grid(False)

        # 3. Clean up patches: convert rounded -> square, crisp thin black outlines, sleek ink-block shadows
        to_remove = []
        hard_shadow_targets = []
        for p in list(ax.patches):
            if getattr(p, "_is_hard_shadow", False):
                continue
            if isinstance(p, FancyBboxPatch):
                fc = p.get_facecolor()
                ec = p.get_edgecolor()
                if ec[3] == 0.0 and p.get_alpha() is not None and p.get_alpha() <= 0.45 and fc[0] > 0.65 and fc[1] > 0.65:
                    to_remove.append(p)
                    continue
                p.set_boxstyle("square,pad=0")
                if abs(fc[0] - 0.98) < 0.03 and abs(fc[1] - 0.968) < 0.03 and abs(fc[2] - 0.949) < 0.03:
                    p.set_facecolor("#FFFFFF")
                if ec[3] > 0.0 and p.get_linewidth() > 0:
                    p.set_edgecolor(INK)
                    p.set_linewidth(min(max(p.get_linewidth(), 0.72), 0.85))
                    if not ax.axison and p.get_width() >= 18 and p.get_height() >= 8:
                        hard_shadow_targets.append(p)
            elif isinstance(p, Polygon):
                if ax.axison and not is_specimen and p.get_alpha() is not None and 0.12 <= p.get_alpha() <= 0.42:
                    if p.get_hatch() is None:
                        p.set_hatch("////")
                        p.set_linewidth(max(p.get_linewidth(), 0.40))

        for p in to_remove:
            p.remove()
        for p in hard_shadow_targets:
            add_hard_shadow_to_patch(fig, ax, p, dx_pt=1.45, dy_pt=-1.45, color=INK)

        # 4. Crisp thin black-framed callout boxes on pure white
        for t in ax.texts:
            bp = t.get_bbox_patch()
            if bp is not None:
                bp.set_boxstyle("square,pad=0.24")
                bp.set_edgecolor(INK)
                bp.set_linewidth(0.72)

        leg = ax.get_legend()
        if leg is not None and leg.get_frame() is not None:
            fr = leg.get_frame()
            fr.set_boxstyle("square,pad=0.0")
            fr.set_edgecolor(INK)
            fr.set_linewidth(0.75)
            fr.set_facecolor("#FFFFFF")

    for leg in fig.legends:
        fr = leg.get_frame()
        if fr is not None:
            fr.set_boxstyle("square,pad=0.0")
            fr.set_edgecolor(INK)
            fr.set_linewidth(0.75)
            fr.set_facecolor("#FFFFFF")

    # 5. Single crisp thin outer black frame (0.80 pt pure #000000; optional)
    if add_outer_frame:
        fig.add_artist(Rectangle(
            (0.0022, 0.0022), 0.9956, 0.9956,
            transform=fig.transFigure,
            facecolor="none", edgecolor=INK, linewidth=0.80,
            zorder=1000, clip_on=False,
        ))
