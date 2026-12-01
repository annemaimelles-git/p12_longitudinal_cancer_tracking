#!/usr/bin/env python
"""
Crop a small box around one lesion in the follow-up (FU) CT and draw the box on the scan,
so that you can see whether the crop is accurate.

Flow (one patient, one lesion):
  1. Read the lesion row from <data>/inputsTr/<pid>.csv  (cog_bl, cog_propagated, cog_fu, img ids).
  2. Locate the original lesion in the baseline (BL) scan: centre of gravity of its mask label,
     cross-checked against cog_bl.
  3. Choose the centre of the FU box (see --centre).
  4. Cut a BL box and an FU box of the same size (--half-mm), clipped to the scan.
  5. Save the cropped scans + the single-lesion mask (same file names as the originals, so they
     can be given to LesionLocator_track), and a crop_info.json.
  6. Draw the boxes on axial / coronal / sagittal slices and on a 3D outline, and check whether
     the true lesion (follow-up mask in targetsTr/, evaluation only) lies inside the box.

Usage (on Rocket, inside the lesionlocator environment):
  python crop_box.py --pid 2ba100d604 --lesion 1
  python crop_box.py --pid 2ba100d604 --lesion 1 --half-mm 50 50 50 --centre same_mm

Needs: numpy, SimpleITK, matplotlib.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import SimpleITK as sitk
import matplotlib

matplotlib.use("Agg")                      # no display needed on the cluster
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

# LesionLocator tracking patch: 96 x 256 x 256 voxels at 3.0 x 0.842 x 0.842 mm  ->  x, y, z in mm
# (from the project notes; a box larger than this caused padding errors)
LL_MAX_MM = np.array([215.0, 215.0, 288.0])
HU_WINDOW = (-200.0, 300.0)                # soft-tissue window, as in the earlier patch previews
GREEN, RED, CYAN = "#2ca02c", "#d62728", "#17becf"


# ---------------------------------------------------------------------------
# Reading the dataset
# ---------------------------------------------------------------------------
def parse_xyz(text):
    """'354.6 268.4 193.9' -> array([354.6, 268.4, 193.9]) (voxel index, x y z order), or None."""
    text = (text or "").strip()
    return np.array([float(v) for v in text.split()]) if text else None


def read_row(csv_path, lesion_id):
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if int(float(row["lesion_id"])) == lesion_id:
                return row
    sys.exit(f"Lesion {lesion_id} not found in {csv_path}")


def image_id(text, default=0):
    text = (text or "").strip()
    return int(float(text)) if text else default


# ---------------------------------------------------------------------------
# The box
# ---------------------------------------------------------------------------
def box_around(image, centre_vox, half_mm):
    """Start voxel and size (voxels) of the box around centre_vox, clipped to the scan.
    Also returns whether the scan edge cut the box."""
    spacing = np.array(image.GetSpacing())
    dims = np.array(image.GetSize())
    half_vox = np.asarray(half_mm, dtype=float) / spacing
    want_start = np.round(centre_vox - half_vox).astype(int)
    want_stop = np.round(centre_vox + half_vox).astype(int) + 1
    start = np.maximum(0, want_start)
    stop = np.minimum(dims, want_stop)
    if np.any(stop <= start):
        sys.exit("The box does not overlap the scan at all: the chosen centre is outside the image.")
    clipped = bool(np.any(start != want_start) or np.any(stop != want_stop))
    return start, stop - start, clipped


def crop(image, start, size):
    """Cut a box out of the image; physical coordinates (origin) are kept consistent."""
    return sitk.RegionOfInterest(image, [int(s) for s in size], [int(s) for s in start])


def lesion_voxels(mask_array, label):
    """(x, y, z) voxel indices of all voxels with this label. mask_array is z, y, x."""
    zyx = np.argwhere(mask_array == label)
    return zyx[:, ::-1] if len(zyx) else np.zeros((0, 3), dtype=int)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def window(a):
    lo, hi = HU_WINDOW
    return np.clip((a.astype(float) - lo) / (hi - lo), 0.0, 1.0)


def plane_views(spacing):
    """Per plane: how to cut the z,y,x array, the two voxel axes shown (horizontal, vertical),
    the image origin and the aspect ratio that keeps millimetres square."""
    sx, sy, sz = spacing
    return {
        "axial":    dict(cut=lambda a, c: a[c[2], :, :],  h=0, v=1, origin="upper", aspect=sy / sx),
        "coronal":  dict(cut=lambda a, c: a[:, c[1], :],  h=0, v=2, origin="lower", aspect=sz / sx),
        "sagittal": dict(cut=lambda a, c: a[:, :, c[0]],  h=1, v=2, origin="lower", aspect=sz / sy),
    }


def draw_plane(ax, ct, lesion, view, at, box=None, box_colour=GREEN, markers=(), title=""):
    """One slice of the scan through voxel 'at' (x, y, z), with lesion outline, box and markers."""
    h, v = view["h"], view["v"]
    ax.imshow(window(view["cut"](ct, at)), cmap="gray", vmin=0, vmax=1,
              origin=view["origin"], aspect=view["aspect"], interpolation="nearest")
    if lesion is not None:
        m = view["cut"](lesion, at)
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=RED, linewidths=1.0)
    if box is not None:
        start, size = box
        ax.add_patch(Rectangle((start[h] - 0.5, start[v] - 0.5), size[h], size[v],
                               fill=False, edgecolor=box_colour, linewidth=1.8))
    for pos, colour, marker, label in markers:
        if pos is not None:
            ax.plot(pos[h], pos[v], marker=marker, color=colour, markersize=9,
                    markeredgewidth=2, linestyle="none", label=label)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def box_corners_mm(image, start, size):
    """The 8 corners of a voxel box in millimetres (physical space)."""
    corners = []
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                idx = [start[0] - 0.5 + dx * size[0],
                       start[1] - 0.5 + dy * size[1],
                       start[2] - 0.5 + dz * size[2]]
                corners.append(image.TransformContinuousIndexToPhysicalPoint(idx))
    return np.array(corners)


def draw_wireframe(ax3d, corners, colour, linewidth):
    for i in range(8):
        for bit in (1, 2, 4):
            j = i ^ bit
            if i < j:
                ax3d.plot(*zip(corners[i], corners[j]), color=colour, linewidth=linewidth)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get(
        "DATA_DIR", os.path.expanduser("~/ML_project/work_v02/data/Longitudinal_CT")),
        help="folder that contains inputsTr/ and targetsTr/")
    ap.add_argument("--pid", required=True, help="patient ID, e.g. 2ba100d604")
    ap.add_argument("--lesion", required=True, type=int, help="lesion_id from the patient CSV")
    ap.add_argument("--half-mm", nargs=3, type=float, default=[60, 60, 120], metavar=("X", "Y", "Z"),
                    help="half-size of the box in mm along x, y, z (default 60 60 120)")
    ap.add_argument("--centre", choices=["propagated", "same_mm"], default="propagated",
                    help="where to centre the FU box: 'propagated' = cog_propagated from the CSV "
                         "(the registration-based estimate); 'same_mm' = the baseline lesion's physical "
                         "position (mm) taken over unchanged, i.e. no registration")
    ap.add_argument("--centre-vox", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"),
                    help="centre the FU box on this FU voxel index instead (e.g. from your own estimate)")
    ap.add_argument("--out", default="crops_box", help="output folder")
    ap.add_argument("--no-save-crops", action="store_true", help="only draw the figure")
    args = ap.parse_args()

    pid, lid = args.pid, args.lesion
    half_mm = np.array(args.half_mm)
    inputs = os.path.join(args.data, "inputsTr")
    targets = os.path.join(args.data, "targetsTr")

    # 1. the lesion row ------------------------------------------------------
    row = read_row(os.path.join(inputs, f"{pid}.csv"), lid)
    bl_id = image_id(row["img_id_bl"])
    fu_id = image_id(row["img_id_fu"], default=bl_id)
    topology = row["topology_class"].strip()
    cog_bl = parse_xyz(row["cog_bl"])
    cog_fu = parse_xyz(row["cog_fu"])
    cog_prop = parse_xyz(row["cog_propagated"])
    if cog_bl is None:
        sys.exit("This lesion has no baseline centre (newly appearing): nothing to crop around.")

    bl = sitk.ReadImage(os.path.join(inputs, f"{pid}_BL_img_{bl_id:02d}.nii.gz"))
    bl_msk = sitk.ReadImage(os.path.join(inputs, f"{pid}_BL_mask_{bl_id:02d}.nii.gz"))
    fu = sitk.ReadImage(os.path.join(inputs, f"{pid}_FU_img_{fu_id:02d}.nii.gz"))
    bl_arr, fu_arr = sitk.GetArrayFromImage(bl), sitk.GetArrayFromImage(fu)
    bl_msk_arr = sitk.GetArrayFromImage(bl_msk)

    # 2. locate the original lesion in the baseline scan ---------------------
    bl_vox = lesion_voxels(bl_msk_arr, lid)
    if len(bl_vox) == 0:
        sys.exit(f"Label {lid} is not in the baseline mask.")
    located = bl_vox.mean(axis=0)
    located_error_vox = np.abs(located - cog_bl)
    print(f"Baseline lesion {lid}: {len(bl_vox)} voxels, centre from mask {np.round(located, 1)}, "
          f"cog_bl {np.round(cog_bl, 1)} (difference {np.round(located_error_vox, 2)} voxels)")

    # 3. centre of the FU box ------------------------------------------------
    if args.centre_vox is not None:
        fu_centre, source = np.array(args.centre_vox), "custom voxel index"
    elif args.centre == "propagated":
        if cog_prop is None:
            sys.exit("cog_propagated is empty for this lesion. Use --centre same_mm or --centre-vox.")
        fu_centre, source = cog_prop, "cog_propagated (dataset registration)"
    else:
        p_mm = bl.TransformContinuousIndexToPhysicalPoint(list(cog_bl))
        fu_centre = np.array(fu.TransformPhysicalPointToContinuousIndex(p_mm))
        source = "baseline position in mm, no registration"

    # 4. the boxes -----------------------------------------------------------
    bl_start, bl_size, bl_clipped = box_around(bl, cog_bl, half_mm)
    fu_start, fu_size, fu_clipped = box_around(fu, fu_centre, half_mm)
    fu_box_mm = fu_size * np.array(fu.GetSpacing())
    print(f"FU box: {fu_size.tolist()} voxels = {np.round(fu_box_mm, 0).tolist()} mm"
          f"{'  (cut by the scan edge)' if fu_clipped else ''}")
    if np.any(fu_box_mm > LL_MAX_MM):
        print(f"WARNING: the box is larger than LesionLocator's patch ({LL_MAX_MM.tolist()} mm in x, y, z).")

    # the true follow-up lesion, evaluation only -----------------------------
    truth_label = None
    if topology != "DISAPPEARING":
        truth_label = image_id(row["merged_into"], default=lid) if topology == "MERGING" else lid
    truth_arr, truth_vox = None, np.zeros((0, 3), dtype=int)
    fu_mask_path = os.path.join(targets, f"{pid}_FU_mask_{fu_id:02d}.nii.gz")
    if truth_label is not None and os.path.exists(fu_mask_path):
        truth_arr = sitk.GetArrayFromImage(sitk.ReadImage(fu_mask_path))
        truth_vox = lesion_voxels(truth_arr, truth_label)
    elif truth_label is not None:
        print(f"Note: {fu_mask_path} not found, the true lesion outline is not drawn.")

    stop = fu_start + fu_size
    inside_centre = None
    margin_mm = None
    fraction_inside = None
    if cog_fu is not None:
        lo = (fu_start - 0.5) * fu.GetSpacing()
        hi = (stop - 0.5) * fu.GetSpacing()
        t = cog_fu * fu.GetSpacing()
        margin_mm = float(np.min(np.minimum(t - lo, hi - t)))      # distance to the nearest box face
        inside_centre = margin_mm >= 0
    if len(truth_vox):
        inb = np.all((truth_vox >= fu_start) & (truth_vox < stop), axis=1)
        fraction_inside = float(inb.mean())

    # 5. save the crops ------------------------------------------------------
    out = os.path.join(args.out, f"{pid}_lesion{lid}")
    os.makedirs(out, exist_ok=True)
    if not args.no_save_crops:
        bl_crop = crop(bl, bl_start, bl_size)
        one = sitk.Cast(crop(bl_msk, bl_start, bl_size) == lid, sitk.sitkUInt8) * lid
        fu_crop = crop(fu, fu_start, fu_size)
        sitk.WriteImage(bl_crop, os.path.join(out, f"{pid}_BL_img_{bl_id:02d}.nii.gz"))
        sitk.WriteImage(one, os.path.join(out, f"{pid}_BL_mask_{bl_id:02d}.nii.gz"))
        sitk.WriteImage(fu_crop, os.path.join(out, f"{pid}_FU_img_{fu_id:02d}.nii.gz"))
    info = dict(patient=pid, lesion=lid, topology=topology, centre_source=source,
                half_mm=half_mm.tolist(), bl_box_start=bl_start.tolist(), bl_box_size=bl_size.tolist(),
                fu_box_start=fu_start.tolist(), fu_box_size=fu_size.tolist(),
                fu_box_mm=np.round(fu_box_mm, 1).tolist(), fu_centre_voxel=np.round(fu_centre, 2).tolist(),
                cut_by_scan_edge=fu_clipped, true_centre_inside=inside_centre,
                margin_to_nearest_face_mm=None if margin_mm is None else round(margin_mm, 1),
                fraction_of_true_lesion_inside=None if fraction_inside is None else round(fraction_inside, 3))
    with open(os.path.join(out, "crop_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # 6. the figure ----------------------------------------------------------
    fig = plt.figure(figsize=(17, 13))
    gs = GridSpec(3, 4, figure=fig, width_ratios=[1, 1, 1, 1.25], hspace=0.12, wspace=0.05)
    bl_at = np.clip(np.round(cog_bl).astype(int), 0, np.array(bl.GetSize()) - 1)
    fu_focus = cog_fu if cog_fu is not None else fu_centre
    fu_at = np.clip(np.round(fu_focus).astype(int), 0, np.array(fu.GetSize()) - 1)
    crop_at = np.clip(np.round(fu_centre).astype(int), 0, np.array(fu.GetSize()) - 1)
    bl_views, fu_views = plane_views(bl.GetSpacing()), plane_views(fu.GetSpacing())

    bl_lesion = (bl_msk_arr == lid)
    fu_lesion = (truth_arr == truth_label) if truth_arr is not None else None
    for col, name in enumerate(["axial", "coronal", "sagittal"]):
        draw_plane(fig.add_subplot(gs[0, col]), bl_arr, bl_lesion, bl_views[name], bl_at,
                   box=(bl_start, bl_size),
                   markers=[(cog_bl, CYAN, "+", "baseline centre")],
                   title=f"BASELINE {name}: lesion {lid} and its box")
        markers = [(fu_centre, CYAN, "+", "box centre"), (cog_fu, RED, "x", "true centre (cog_fu)")]
        draw_plane(fig.add_subplot(gs[1, col]), fu_arr, fu_lesion, fu_views[name], fu_at,
                   box=(fu_start, fu_size), markers=markers,
                   title=f"FOLLOW-UP {name}: box on the whole scan")

    # zoomed view of what the crop contains
    crop_arr = fu_arr[fu_start[2]:stop[2], fu_start[1]:stop[1], fu_start[0]:stop[0]]
    crop_lesion = fu_lesion[fu_start[2]:stop[2], fu_start[1]:stop[1], fu_start[0]:stop[0]] \
        if fu_lesion is not None else None
    rel_true = (cog_fu - fu_start) if cog_fu is not None else None
    rel_centre = fu_centre - fu_start
    zoom_at = np.clip(np.round(rel_true if inside_centre else rel_centre).astype(int), 0,
                      np.array(crop_arr.shape[::-1]) - 1)
    for col, name in enumerate(["axial", "coronal", "sagittal"]):
        draw_plane(fig.add_subplot(gs[2, col]), crop_arr, crop_lesion, fu_views[name], zoom_at,
                   markers=[(rel_centre, CYAN, "+", "box centre"),
                            (rel_true if inside_centre else None, RED, "x", "true centre")],
                   title=f"INSIDE THE CROP, {name}")

    # text summary
    axt = fig.add_subplot(gs[0, 3]); axt.axis("off")
    verdict = "no follow-up lesion (disappearing)" if cog_fu is None else (
        f"true centre INSIDE the box, {margin_mm:.1f} mm from the nearest face" if inside_centre
        else f"true centre OUTSIDE the box by {-margin_mm:.1f} mm")
    lines = [f"patient {pid}, lesion {lid}", f"type: {row['lesion_type']}, {topology}", "",
             f"box centre: {source}",
             f"box: {np.round(fu_box_mm, 0).astype(int).tolist()} mm (x, y, z)",
             f"     {fu_size.tolist()} voxels" + ("  (cut by scan edge)" if fu_clipped else ""), "",
             verdict]
    if fraction_inside is not None:
        lines.append(f"{fraction_inside * 100:.0f}% of the true lesion voxels are inside")
    lines += ["", f"baseline lesion centre from mask vs cog_bl:",
              f"  max difference {located_error_vox.max():.2f} voxels"]
    axt.text(0, 1, "\n".join(lines), va="top", fontsize=10, family="monospace")

    # 3D outline
    ax3 = fig.add_subplot(gs[1:, 3], projection="3d")
    scan_corners = box_corners_mm(fu, np.zeros(3), np.array(fu.GetSize()))
    draw_wireframe(ax3, scan_corners, "#999999", 0.8)
    box_corners = box_corners_mm(fu, fu_start, fu_size)
    draw_wireframe(ax3, box_corners, GREEN, 2.2)
    if len(truth_vox):
        pts = truth_vox[:: max(1, len(truth_vox) // 600)]
        mm = np.array([fu.TransformContinuousIndexToPhysicalPoint(p.astype(float).tolist()) for p in pts])
        ax3.scatter(*mm.T, s=3, color=RED, alpha=0.5, label="true follow-up lesion")
    ax3.scatter(*np.array(fu.TransformContinuousIndexToPhysicalPoint(list(fu_centre)))[:, None],
                s=60, color=CYAN, marker="+", label="box centre")
    if cog_fu is not None:
        ax3.scatter(*np.array(fu.TransformContinuousIndexToPhysicalPoint(list(cog_fu)))[:, None],
                    s=60, color=RED, marker="x", label="true centre")
    extent = scan_corners.max(axis=0) - scan_corners.min(axis=0)
    ax3.set_box_aspect(extent)
    ax3.set_xlabel("x (mm)"); ax3.set_ylabel("y (mm)"); ax3.set_zlabel("z (mm)")
    ax3.set_title("Box (green) inside the follow-up scan (grey)", fontsize=9)
    ax3.legend(loc="upper left", fontsize=8)
    ax3.view_init(elev=15, azim=-60)

    fig.suptitle(f"Crop check: {pid}, lesion {lid}   (green = box, red = true lesion, cyan + = box centre)",
                 fontsize=12)
    png = os.path.join(out, f"{pid}_lesion{lid}_crop_check.png")
    fig.savefig(png, dpi=110, bbox_inches="tight")
    print(f"\nBox verdict: {verdict}")
    if fraction_inside is not None:
        print(f"True lesion voxels inside the box: {fraction_inside * 100:.0f}%  "
              f"(a centre inside the box is not enough: the whole lesion should be inside)")
    print(f"Figure: {png}")
    print(f"Info:   {os.path.join(out, 'crop_info.json')}")


if __name__ == "__main__":
    main()
