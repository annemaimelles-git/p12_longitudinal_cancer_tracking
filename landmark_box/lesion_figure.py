#!/usr/bin/env python
"""
One figure for one lesion, shared by show_patients.py and failure_analysis.py.

Layout, top to bottom (it follows the calculation):
  header         the lesion, and the result of the landmark estimate (error, inside the box?)
  1 baseline     axial / coronal / sagittal slices through cog_bl, with the landmarks used as numbered
                 badges (1 = nearest, orange; the others yellow; the same numbers as in the table)
  2 calculation  the formula, a table with every landmark's distance, weight and movement,
                 and the sum: lesion centre at baseline + weighted shift = estimate, and its error
  3 follow-up    slices through the true centre (cog_fu) with the box, the estimate and the landmarks
  legend         the real marker symbols

How 3D becomes 2D: each panel is ONE slice of the 3D scan. An axial slice is a z-plane (it shows x and
y), a coronal slice a y-plane (x and z), a sagittal slice an x-plane (y and z). Points that are not in
the slice (estimates, landmark centres) are projected onto it: the coordinate across the slice is dropped.
The box is drawn solid where the slice passes through it and dashed where the slice misses it.
Everything is drawn in world millimetres (all scans have identity orientation, checked).
"""
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HU = (-200, 300)
BLUE, AQUA, RED, YELLOW, ORANGE = "#257de0", "#00b894", "#ec4647", "#f2a600", "#f47230"
TEXT, MUTED, RULE, HEAD_BG = "#191919", "#666666", "#d9d9d9", "#f3f3f3"
MATH = "stix"                                   # formulas in a real math font (STIX, Times-like)

# Lexend (Google Fonts, OFL licence) if installed in ~/.fonts/lexend, otherwise matplotlib's default font
FONT_DIR = os.path.expanduser("~/.fonts/lexend")
for f in glob.glob(os.path.join(FONT_DIR, "*.ttf")):
    font_manager.fontManager.addfont(f)
_reg = os.path.join(FONT_DIR, "Lexend-Regular.ttf")
_semi = os.path.join(FONT_DIR, "Lexend-SemiBold.ttf")
FONT = font_manager.FontProperties(fname=_reg) if os.path.exists(_reg) else font_manager.FontProperties()
BOLD = font_manager.FontProperties(fname=_semi) if os.path.exists(_semi) else font_manager.FontProperties(weight="bold")
if os.path.exists(_reg):
    plt.rcParams["font.family"] = FONT.get_name()
plt.rcParams["mathtext.fontset"] = MATH                  # small symbols inside tables and labels

PLANES = {  # name: (axis across the slice, the two axes shown)
    "axial": (2, "x, y"), "coronal": (1, "x, z"), "sagittal": (0, "y, z")}


# ---------------------------------------------------------------------------
# Slices
# ---------------------------------------------------------------------------
def window(a):
    return np.clip((a.astype(float) - HU[0]) / (HU[1] - HU[0]), 0, 1)


def slice_mm(img, arr, point_mm, plane):
    """Slice through point_mm. Returns the 2D image, its extent in mm, the two world axes shown, origin."""
    o, s = np.array(img.GetOrigin()), np.array(img.GetSpacing())
    i = np.clip(np.round((point_mm - o) / s).astype(int), 0, np.array(img.GetSize()) - 1)
    ext = lambda a: (o[a] - s[a] / 2, o[a] + (arr.shape[::-1][a] - 0.5) * s[a])
    if plane == "axial":                                   # x right, y down (front of the body at the top)
        (x0, x1), (y0, y1) = ext(0), ext(1)
        return arr[i[2]], (x0, x1, y1, y0), (0, 1), "upper"
    if plane == "coronal":                                 # x right, z up
        (x0, x1), (z0, z1) = ext(0), ext(2)
        return arr[:, i[1], :], (x0, x1, z0, z1), (0, 2), "lower"
    (y0, y1), (z0, z1) = ext(1), ext(2)                    # sagittal: y right, z up
    return arr[:, :, i[0]], (y0, y1, z0, z1), (1, 2), "lower"


def plane_title(plane, at_mm, what):
    normal, shown = PLANES[plane]
    axis = "xyz"[normal]
    return f"{plane.capitalize()}  ·  {axis}-plane at {axis} = {at_mm[normal]:.0f} mm  ·  shows {shown}  ·  {what}"


def draw(ax, img, arr, at_mm, plane, mask=None, box=None, points=(), badges=(), arrows=(), zoom=None, title=""):
    """One slice with the lesion outline, the box (lo_mm, hi_mm corners), markers (p, colour, marker, size),
    numbered landmark badges (p, number, colour) and arrows (start_mm, end_mm, colour, label)."""
    sl, extent, (h, v), origin = slice_mm(img, arr, at_mm, plane)
    ax.imshow(window(sl), cmap="gray", extent=extent, origin=origin, interpolation="nearest")
    if mask is not None:
        m, *_ = slice_mm(img, mask, at_mm, plane)
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=RED, linewidths=0.9, extent=extent, origin=origin)
    if box is not None:
        lo, hi = box
        normal = 3 - h - v                                 # the axis across the slice
        hit = lo[normal] <= at_mm[normal] <= hi[normal]
        ax.add_patch(Rectangle((lo[h], lo[v]), hi[h] - lo[h], hi[v] - lo[v], fill=False,
                               edgecolor=BLUE, linewidth=1.6, linestyle="-" if hit else "--"))
    for start, end, colour, label in arrows:               # in-plane part of a 3D arrow; label = 3D length
        ax.annotate("", xy=(end[h], end[v]), xytext=(start[h], start[v]), annotation_clip=True,
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.8, mutation_scale=12,
                                    shrinkA=0, shrinkB=7))
        if np.hypot(end[h] - start[h], end[v] - start[v]) >= 20:   # label only where the arrow is readable
            ax.text((start[h] + end[h]) / 2, (start[v] + end[v]) / 2, f"{label} mm", ha="center", va="center",
                    fontproperties=BOLD, fontsize=7.5, color=TEXT, clip_on=True,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colour, lw=0.8))
    for p, number, colour in badges:                       # numbered landmark: square badge + number
        ax.plot(p[h], p[v], marker="s", markersize=13, color=colour, markeredgecolor="white",
                markeredgewidth=1.0, linestyle="none")
        ax.text(p[h], p[v], str(number), ha="center", va="center", fontproperties=BOLD, fontsize=8,
                color=TEXT, clip_on=True)
    for p, colour, marker, size in points:
        ax.plot(p[h], p[v], marker=marker, color=colour, markersize=size, markeredgewidth=1.8,
                markerfacecolor="none", linestyle="none")
    if zoom is not None:
        lo, hi = zoom
        ax.set_xlim(lo[h], hi[h])
        ax.set_ylim((hi[v], lo[v]) if origin == "upper" else (lo[v], hi[v]))
    ax.set_title(title, fontsize=9.5, color=TEXT, fontproperties=FONT)
    ax.set_xticks([]); ax.set_yticks([])


def badge_colour(i):
    return ORANGE if i == 0 else YELLOW                    # landmarks are sorted: 1 = nearest


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def table(ax, title, header, rows, col_widths, align=None, row_h=0.13, bold_rows=()):
    """A simple, light table drawn into an empty axes. Returns the column widths (fractions)."""
    ax.axis("off")
    if title:
        ax.text(0, 1.03, title, fontproperties=BOLD, fontsize=11, color=TEXT, va="bottom", transform=ax.transAxes)
    w = np.asarray(col_widths, float) / np.sum(col_widths)
    n = len(rows) + (1 if header else 0)
    t = ax.table(cellText=rows, colLabels=header, colWidths=w, loc="upper left", bbox=[0, 1.0 - row_h * n, 1, row_h * n])
    t.auto_set_font_size(False)
    first = 1 if header else 0
    for (i, j), cell in t.get_celld().items():
        is_head = header is not None and i == 0
        cell.set_edgecolor(RULE); cell.set_linewidth(0.6)
        cell.get_text().set_fontproperties(BOLD if is_head or (i - first) in bold_rows else FONT)
        cell.get_text().set_fontsize(9.5)
        cell.get_text().set_color(TEXT)
        cell.set_text_props(ha=(align[j] if align else "left"))
        cell.PAD = 0.04
        if is_head:
            cell.set_facecolor(HEAD_BG)
    return w


def fmt(v, digits=1):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def lesion_count(data, pid):
    with open(os.path.join(data, "inputsTr", f"{pid}.csv"), newline="") as f:
        return sum(1 for r in csv.DictReader(f) if r["cog_bl"].strip())   # lesions present at baseline


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def draw_lesion_figure(r, estimates, box, used, data, anatomy, path, cause=None, note=None, rules=()):
    """
    r          one row of lesions.csv / lesions_eval.csv
    estimates  list of dicts: name, centre (FU mm or None), err (3D, dx, dy, dz), colour, marker.
               The FIRST is the landmark estimate: the tables and the calculation use it.
               Others (e.g. cog_propagated) are only drawn on the follow-up slices, for reference.
    box        (lo, hi): the lesion's box corners in FU mm, or None
    used       "name:distance;..." string of the landmarks used by the first estimate (nearest first)
    rules      names of the box rules that enlarged this lesion's box (shown in the header)
    """
    inputs, targets = os.path.join(data, "inputsTr"), os.path.join(data, "targetsTr")
    pid, lid = r["patient"], int(r["lesion"])
    bl = sitk.ReadImage(os.path.join(inputs, f"{pid}_{r['bl_scan']}.nii.gz"))
    fu = sitk.ReadImage(os.path.join(inputs, f"{pid}_{r['fu_scan']}.nii.gz"))
    bl_arr, fu_arr = sitk.GetArrayFromImage(bl), sitk.GetArrayFromImage(fu)
    bl_mask = sitk.GetArrayFromImage(sitk.ReadImage(
        os.path.join(inputs, f"{pid}_{r['bl_scan'].replace('img', 'mask')}.nii.gz"))) == lid
    merged = str(r.get("merged_into", "")).strip()
    fu_label = int(float(merged)) if r["topology"] == "MERGING" and merged not in ("", "nan") else lid
    fu_mask_path = os.path.join(targets, f"{pid}_{r['fu_scan'].replace('img', 'mask')}.nii.gz")
    fu_mask = sitk.GetArrayFromImage(sitk.ReadImage(fu_mask_path)) == fu_label if os.path.exists(fu_mask_path) else None

    xyz = lambda p: r[[f"{p}_x", f"{p}_y", f"{p}_z"]].to_numpy(float)
    cog_bl, truth = xyz("cog_bl"), xyz("cog_fu")
    est = estimates[0]
    est_c = est["centre"] if est["centre"] is not None else np.full(3, np.nan)

    # the landmarks used, and the calculation of Step 2 redone with their centres
    s_bl = json.load(open(Path(anatomy) / pid / f"{r['bl_scan']}.json"))["structures"]
    s_fu = json.load(open(Path(anatomy) / pid / f"{r['fu_scan']}.json"))["structures"]
    names = [u.split(":")[0] for u in str(used).split(";") if ":" in u]
    lm_bl = [np.array(s_bl[n]["centre_mm"]) for n in names]
    lm_fu = [np.array(s_fu[n]["centre_mm"]) for n in names]
    d = np.array([np.linalg.norm(p - cog_bl) for p in lm_bl])              # distance at baseline
    w = 1.0 / np.maximum(d, 1.0)                                           # weight = 1 / distance
    share = w / w.sum() if len(w) else w
    moves = np.array([f - b for f, b in zip(lm_fu, lm_bl)])               # how each landmark moved
    shift = (share[:, None] * moves).sum(axis=0) if len(w) else np.full(3, np.nan)
    k = len(names)
    # for the follow-up arrows: where each landmark would be if it had moved exactly like the average,
    # and how far that is from where it really is (= how much it moved differently from the average)
    expected = [b + shift for b in lm_bl]
    dev_len = [float(np.linalg.norm(f - e)) for f, e in zip(lm_fu, expected)]

    def zoom(points, margin=50):
        p = np.array([q for q in points if q is not None and not np.isnan(q).any()])
        return p.min(axis=0) - margin, p.max(axis=0) + margin

    fig = plt.figure(figsize=(16, 22.5))
    header, sf_bl, sf_calc, sf_fu, sf_leg = fig.subfigures(5, 1, height_ratios=[1.35, 4.3, 2.7, 4.5, 0.8])

    def section(sf, number, title, note=None):
        sf.text(0.03, 0.97, f"{number}  {title}", fontproperties=BOLD, fontsize=13, color=TEXT, va="top")
        if note:
            sf.text(0.03, 0.935, note, fontproperties=FONT, fontsize=10, color=MUTED, va="top")

    # header -------------------------------------------------------------------------------
    header.text(0.03, 0.86, f"Patient {pid}  ·  lesion {lid} of {lesion_count(data, pid)}",
                fontproperties=BOLD, fontsize=18, color=TEXT)
    sub = (f"Lesion type: {r['lesion_type']}  ·  Change between scans: {r['topology'].lower()}  ·  "
           f"Data split: {r['split']}")
    if cause:
        sub += f"  ·  Likely cause of failure: {cause.replace('_', ' ')}"
    header.text(0.03, 0.765, sub, fontproperties=FONT, fontsize=12, color=MUTED)
    ax1, ax2 = header.add_axes([0.03, 0.04, 0.40, 0.48]), header.add_axes([0.50, 0.04, 0.47, 0.48])
    table(ax1, "Lesion", None,
          [["Organ at lesion centre (BL)", str(r["organ_at_centre"]).replace("_", " ")],
           ["Volume BL / FU", f"{fmt(r['volume_bl_ml'])} / {fmt(r.get('volume_fu_ml', np.nan))} ml"],
           ["Box size (x × y × z)", "–" if box is None else
            " × ".join(f"{s:.0f}" for s in np.asarray(box[1]) - np.asarray(box[0])) + " mm"],
           ["Box enlarged by", ", ".join(rules) if rules else "no rule (base size)"]],
          [0.45, 0.55], row_h=0.22)
    err = est["err"]
    inside = None if box is None else bool(np.all((truth >= box[0]) & (truth <= box[1])))
    table(ax2, "Result (mm)", ["Estimate", "3D error", "|x|", "|y|", "|z|", "True centre in box"],
          [[est["name"], fmt(err[0]), fmt(err[1]), fmt(err[2]), fmt(err[3]),
            "–" if inside is None else ("yes" if inside else "NO")]],
          [0.30, 0.13, 0.09, 0.09, 0.09, 0.20], align=["left"] + ["center"] * 5, row_h=0.42)

    # 1 baseline -------------------------------------------------------------------------
    section(sf_bl, 1, f"Baseline: the lesion and its {k} nearest landmarks (1 = nearest)")
    axes = sf_bl.subplots(1, 3)
    sf_bl.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.02, wspace=0.06)
    bl_badges = [(p, i + 1, badge_colour(i)) for i, p in enumerate(lm_bl)]
    for ax, plane in zip(axes, ("axial", "coronal", "sagittal")):
        draw(ax, bl, bl_arr, cog_bl, plane, mask=bl_mask, badges=bl_badges, points=[(cog_bl, RED, "x", 12)],
             zoom=zoom([cog_bl] + lm_bl), title=plane_title(plane, cog_bl, "through the lesion centre"))

    # 2 calculation ----------------------------------------------------------------------
    section(sf_calc, 2, "How the follow-up position is estimated")
    axf = sf_calc.add_axes([0.03, 0.03, 0.27, 0.82]); axf.axis("off")
    axf.text(0, 0.95, (r"$\hat{\mathbf{c}}_{\mathrm{FU}} \;=\; \mathbf{c}_{\mathrm{BL}} \;+\; "
                       r"\dfrac{\sum_{i=1}^{%d} w_i \,\left(\mathbf{L}_i^{\mathrm{FU}} - \mathbf{L}_i^{\mathrm{BL}}\right)}"
                       r"{\sum_{i=1}^{%d} w_i}$") % (k, k),
             fontsize=19, color=TEXT, va="top", math_fontfamily=MATH)
    axf.text(0, 0.60, r"$w_i \;=\; \dfrac{1}{d_i}$", fontsize=19, color=TEXT, va="top", math_fontfamily=MATH)
    symbols = [(r"$\mathbf{c}_{\mathrm{BL}}$", "lesion centre at baseline"),
               (r"$\mathbf{L}_i$", "centre of landmark i (BL or FU)"),
               (r"$d_i$", "distance from the lesion to landmark i (BL)"),
               (r"$w_i / \sum w$", "weight share: how much landmark i counts"),
               (r"$\hat{\mathbf{c}}_{\mathrm{FU}}$", "estimated lesion centre in follow-up")]
    for j, (sym, text) in enumerate(symbols):
        y = 0.36 - j * 0.085
        axf.text(0.0, y, sym, fontsize=13, color=TEXT, va="top", math_fontfamily=MATH)
        axf.text(0.17, y - 0.005, text, fontproperties=FONT, fontsize=9.5, color=MUTED, va="top")

    # landmark table: one row per landmark (numbered like the badges), then the weighted shift
    axt = sf_calc.add_axes([0.32, 0.03, 0.39, 0.82])
    rows = [["", n.replace("_", " "), f"{di:.1f}", f"{100 * s:.0f}%", *[f"{m:.1f}" for m in mv], f"{dv:.1f}"]
            for n, di, s, mv, dv in zip(names, d, share, moves, dev_len)]
    rows.append(["", "weighted shift", "", "100%", *[fmt(v) for v in shift], ""])
    row_h = 0.92 / (len(rows) + 1)
    cw = table(axt, "Landmark movement from baseline to follow-up (mm)",
               ["", "Landmark", "distance", "weight share", "move x", "move y", "move z", "off average"],
               rows, [0.05, 0.22, 0.12, 0.15, 0.11, 0.11, 0.11, 0.13], align=["center", "left"] + ["center"] * 6,
               row_h=row_h, bold_rows=(len(rows) - 1,))
    for i in range(k):                                     # the same numbered badge as on the slices
        y = 1.0 - row_h * (i + 1.5)
        axt.plot(cw[0] / 2, y, "s", transform=axt.transAxes, clip_on=False, markersize=13,
                 color=badge_colour(i), markeredgecolor="white")
        axt.text(cw[0] / 2, y, str(i + 1), transform=axt.transAxes, ha="center", va="center",
                 fontproperties=BOLD, fontsize=8, color=TEXT)

    # the sum per axis, and the error (same numbers as the Result table, so no need to look up)
    axs = sf_calc.add_axes([0.74, 0.03, 0.23, 0.82])
    table(axs, "Putting it together (mm)", ["", "x", "y", "z", "3D"],
          [["lesion at BL", *[fmt(v) for v in cog_bl], ""],
           ["+ weighted shift", *[fmt(v) for v in shift], ""],
           ["= estimate in FU", *[fmt(v) for v in est_c], ""],
           ["true centre (cog_fu)", *[fmt(v) for v in truth], ""],
           ["|error|", fmt(err[1]), fmt(err[2]), fmt(err[3]), fmt(err[0])]],
          [0.42, 0.145, 0.145, 0.145, 0.145], align=["left"] + ["center"] * 4, row_h=0.92 / 6, bold_rows=(2, 4))

    # 3 follow-up ------------------------------------------------------------------------
    section(sf_fu, 3, "Follow-up: the estimate, its box and the true centre",
            note="Arrows: how much each point moved differently from the weighted shift (table column \"off average\"; labelled where long enough).\n"
                 "Start = where it would be if it had moved exactly like the average, end = where it really is. For the lesion, that is the error.")
    axes = sf_fu.subplots(1, 3)
    sf_fu.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.02, wspace=0.06)
    fu_badges = [(p, i + 1, badge_colour(i)) for i, p in enumerate(lm_fu)]
    fu_points = [(e["centre"], e["colour"], e["marker"], 10) for e in estimates[::-1] if e["centre"] is not None]
    fu_points += [(truth, RED, "x", 12)]
    fu_arrows = [(s, f, badge_colour(i), f"{dv:.0f}") for i, (s, f, dv) in enumerate(zip(expected, lm_fu, dev_len))]
    if est["centre"] is not None:
        fu_arrows.append((est["centre"], truth, RED, f"{err[0]:.0f}"))       # the lesion: estimate -> truth
    fu_zoom = zoom([truth] + lm_fu + expected + [e["centre"] for e in estimates] +
                   ([np.asarray(box[0]), np.asarray(box[1])] if box is not None else []))
    for ax, plane in zip(axes, ("axial", "coronal", "sagittal")):
        draw(ax, fu, fu_arr, truth, plane, mask=fu_mask, badges=fu_badges, arrows=fu_arrows,
             box=box, points=fu_points, zoom=fu_zoom,
             title=plane_title(plane, truth, "through the true centre"))

    # legend -----------------------------------------------------------------------------
    handles = [Line2D([], [], marker="x", color=RED, ls="none", ms=10, mew=1.8, label="lesion centre (true)"),
               Patch(facecolor="none", edgecolor=RED, label="lesion outline"),
               Line2D([], [], marker="s", color=ORANGE, mec="white", ls="none", ms=11, label="landmark 1 (nearest)"),
               Line2D([], [], marker="s", color=YELLOW, mec="white", ls="none", ms=11,
                      label=f"landmarks 2–{k}" if k > 1 else "landmark")]
    handles += [Line2D([], [], marker=e["marker"], color=e["colour"], mfc="none", ls="none", ms=9, mew=1.8,
                       label=e["name"]) for e in estimates]
    handles += [Line2D([], [], color=BLUE, lw=1.6, label="box (slice passes through it)"),
                Line2D([], [], color=BLUE, lw=1.6, ls="--", label="box (slice misses it)"),
                Line2D([], [], color=YELLOW, lw=1.8, marker=">", ms=6, label="landmark: moved differently from average"),
                Line2D([], [], color=RED, lw=1.8, marker=">", ms=6, label="lesion: estimate to true centre (error)")]
    sf_leg.legend(handles=handles, loc="upper center", ncol=5, frameon=False, prop=FONT,
                  handletextpad=0.4, columnspacing=1.6)
    foot = "Markers not in a slice are projected onto it.  White = outside the scan.  " \
           f"Window {HU[0]} to {HU[1]} HU."
    if note:
        foot = note + "   " + foot
    sf_leg.text(0.5, 0.08, foot, ha="center", fontproperties=FONT, fontsize=9, color=MUTED)
    fig.savefig(path, dpi=110); plt.close(fig)
