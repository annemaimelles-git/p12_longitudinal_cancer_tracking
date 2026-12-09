#!/usr/bin/env python
"""
Step 2: landmark-based starting estimate of where each lesion is in the follow-up (FU) scan.

Idea: the body moves and deforms between the two scans, but nearby anatomy moves almost the same
way as the lesion. So:
  1. take the structures that TotalSegmentator found (usable) in BOTH the BL and the FU scan
     (matched by name: liver, vertebrae_L1, rib_left_7, ...)
  2. pick the k structures whose BL centre is closest to the lesion centre cog_bl
  3. shift = average of (FU centre - BL centre) over those k structures, weighted by 1 / distance
  4. starting estimate = cog_bl (mm) + shift

Only cog_bl and the anatomy are used to make the estimate. cog_fu is used ONLY to measure the
error, cog_propagated ONLY as a comparison line. Coordinates in the patient CSV are voxel indices
(x, y, z); they are converted to world mm with the header of their own scan (BL or FU).

Variants (all computed; Step 3 reports which one is best on the TRAIN patients):
  k3, k5, k10   the 3 / 5 / 10 nearest structures of any kind
  vert5         the 5 nearest vertebrae only
  (four "estimate fixes" were tested on 2026-11-29 and did not help: see TRIED.md)

Output: one row per lesion in <out>/lesions.csv.
  per variant v: v_x, v_y, v_z (estimate, FU mm), v_err (3D error, mm), v_dx, v_dy, v_dz
                 (absolute error per axis, mm), v_used ("name:distance_mm;..." of the structures used),
                 v_volratio (largest FU/BL volume ratio of the structures used, >= 1 either way),
                 v_spread (how much the landmarks used disagree: weighted mean distance of their
                 movements from the weighted shift, mm)
  prop_x.., prop_err, prop_dx..  cog_propagated position and error (comparison only)
  merged_into          FU label of a merged lesion (for drawing its FU mask)
  organ_at_centre      TotalSegmentator structure at the cog_bl voxel in the BL scan ("none" if background)
  organ_overlap        structure that overlaps most of the BL lesion mask ("none" if none)
  volume_bl_ml         lesion volume from the BL mask
  width_x/y/z_mm, max_width_mm   lesion extent in the BL mask per axis, and the largest of the three
  diagnostics for Step 4: n_common, nearest_mm, n_within_50mm, missing_in_fu_near (usable in BL
  within 100 mm of the lesion but not usable in FU), fu_z_min / fu_z_max (FU scan z range, mm),
  fu_bl_length_ratio

Only reads the saved TotalSegmentator output (Step 1), so it runs in minutes on a CPU and can be
re-run after every change without segmenting again.

Usage:
  python landmark_estimate.py                       # TRAIN only (default), writes results/landmark_box/lesions.csv
  python landmark_estimate.py --splits train val    # later: also the held-out VAL patients
  python landmark_estimate.py --splits test --out <results>/test   # final TEST run, in its own folder
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

VARIANTS = {                     # name: (k nearest structures, only structures whose name starts with this)
    "k3": (3, None),
    "k5": (5, None),
    "k10": (10, None),
    "vert5": (5, "vertebrae_"),
}
NEAR_MM = 100.0                  # "near the lesion" for the missing-structure check


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def parse_xyz(text):
    text = (text or "").strip()
    return np.array([float(v) for v in text.split()]) if text else None


def image_id(text, default=0):
    text = (text or "").strip()
    return int(float(text)) if text else default


def header(path, cache):
    """Scan geometry from the file header only (no voxel data is read)."""
    if path not in cache:
        r = sitk.ImageFileReader()
        r.SetFileName(path)
        r.ReadImageInformation()
        img = sitk.Image([1, 1, 1], sitk.sitkUInt8)          # tiny image that carries the geometry
        img.SetOrigin(r.GetOrigin()); img.SetSpacing(r.GetSpacing()); img.SetDirection(r.GetDirection())
        cache[path] = (img, np.array(r.GetSize()))
    return cache[path]


def to_mm(geom, vox):
    """Voxel index (x, y, z, may be fractional) -> world mm, using the scan's geometry."""
    return np.array(geom.TransformContinuousIndexToPhysicalPoint([float(v) for v in vox]))


def usable_centres(info, prefix=None):
    """{structure name: (centre_mm, volume_ml)} for usable structures (optionally one kind only)."""
    return {n: (np.array(s["centre_mm"]), s["volume_ml"]) for n, s in info["structures"].items()
            if s["usable"] and (prefix is None or n.startswith(prefix))}


# ---------------------------------------------------------------------------
# The estimate
# ---------------------------------------------------------------------------
def landmark_estimate(cog_bl_mm, bl, fu, k):
    """bl, fu: {name: (centre_mm, volume)}.
    Returns (estimate_mm, [(name, distance_mm), ...], spread_mm), or (None, [], nan) without landmarks.
    spread = how much the landmarks disagree: weighted mean distance of their movements from the shift."""
    common = sorted(set(bl) & set(fu))
    if not common:
        return None, [], np.nan
    dist = np.array([np.linalg.norm(bl[n][0] - cog_bl_mm) for n in common])
    nearest = np.argsort(dist)[:k]
    names = [common[i] for i in nearest]
    d = dist[nearest]
    moves = np.array([fu[n][0] - bl[n][0] for n in names])    # how each structure moved, mm
    w = 1.0 / np.maximum(d, 1.0)                           # 1 / distance (at least 1 mm)
    shift = (w[:, None] * moves).sum(axis=0) / w.sum()
    spread = float((w * np.linalg.norm(moves - shift, axis=1)).sum() / w.sum())
    return cog_bl_mm + shift, list(zip(names, d)), spread


def errors(est, truth):
    """3D error and absolute error per axis, mm."""
    if est is None or truth is None:
        return [np.nan] * 4
    d = np.abs(est - truth)
    return [float(np.linalg.norm(est - truth)), *map(float, d)]


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.expanduser("~/ML_project/work_v02/data/Longitudinal_CT"))
    ap.add_argument("--anatomy", default=os.path.expanduser("~/ML_project/work_v02/results/landmark_box/anatomy"))
    ap.add_argument("--out", default=os.path.expanduser("~/ML_project/work_v02/results/landmark_box"))
    ap.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val", "test"],
                    help="which patients (default: train only; test only into its own --out folder)")
    args = ap.parse_args()
    if "test" in args.splits and (len(args.splits) > 1 or Path(args.out).name != "test"):
        raise SystemExit("test patients go alone into their own folder: --splits test --out <results>/test")

    split = json.load(open(os.path.join(args.data, "data_split.json")))
    inputs = os.path.join(args.data, "inputsTr")
    cache, rows, skipped = {}, [], {}

    for split_name in args.splits:
        for pid in split[split_name]:
            assert split_name == "test" or pid not in split["test"]
            with open(os.path.join(inputs, f"{pid}.csv"), newline="") as f:
                lesions = list(csv.DictReader(f))
            bl_masks, bl_segs = {}, {}                     # read each mask / label map once per patient
            for r in lesions:
                lid = int(float(r["lesion_id"]))
                cog_bl = parse_xyz(r["cog_bl"])
                if cog_bl is None:                         # newly appearing lesion: nothing to track
                    skipped["no cog_bl (new lesion)"] = skipped.get("no cog_bl (new lesion)", 0) + 1
                    continue
                bl_id = image_id(r["img_id_bl"]); fu_id = image_id(r["img_id_fu"], default=bl_id)
                bl_scan, fu_scan = f"BL_img_{bl_id:02d}", f"FU_img_{fu_id:02d}"
                a_bl = Path(args.anatomy) / pid / f"{bl_scan}.json"
                a_fu = Path(args.anatomy) / pid / f"{fu_scan}.json"
                if not (a_bl.exists() and a_fu.exists()):
                    skipped["anatomy not segmented yet"] = skipped.get("anatomy not segmented yet", 0) + 1
                    continue
                info_bl, info_fu = json.load(open(a_bl)), json.load(open(a_fu))

                bl_geom, _ = header(os.path.join(inputs, f"{pid}_{bl_scan}.nii.gz"), cache)
                fu_geom, _ = header(os.path.join(inputs, f"{pid}_{fu_scan}.nii.gz"), cache)
                cog_bl_mm = to_mm(bl_geom, cog_bl)
                cog_fu = parse_xyz(r["cog_fu"]); cog_prop = parse_xyz(r["cog_propagated"])
                truth = to_mm(fu_geom, cog_fu) if cog_fu is not None else None       # ERROR ONLY
                prop = to_mm(fu_geom, cog_prop) if cog_prop is not None else None    # COMPARISON ONLY

                row = dict(patient=pid, lesion=lid, split=split_name, lesion_type=r["lesion_type"].strip(),
                           topology=r["topology_class"].strip(), bl_scan=bl_scan, fu_scan=fu_scan,
                           cog_bl_x=cog_bl_mm[0], cog_bl_y=cog_bl_mm[1], cog_bl_z=cog_bl_mm[2],
                           cog_fu_x=np.nan if truth is None else truth[0],
                           cog_fu_y=np.nan if truth is None else truth[1],
                           cog_fu_z=np.nan if truth is None else truth[2])

                # BL mask and label map: organ at the lesion, lesion volume and size --------
                if bl_scan not in bl_masks:                # bounding box of every lesion in one pass (fast)
                    m = sitk.GetArrayFromImage(
                        sitk.ReadImage(os.path.join(inputs, f"{pid}_BL_mask_{bl_id:02d}.nii.gz")))
                    if not np.issubdtype(m.dtype, np.integer):
                        m = np.rint(m).astype(np.int32)
                    bl_masks[bl_scan] = (m, ndimage.find_objects(m))
                    bl_segs[bl_scan] = sitk.GetArrayFromImage(
                        sitk.ReadImage(str(Path(args.anatomy) / pid / f"{bl_scan}_seg.nii.gz")))
                (mask, boxes), seg = bl_masks[bl_scan], bl_segs[bl_scan]
                names = {s["label"]: n for n, s in info_bl["structures"].items()}
                x, y, z = np.clip(np.round(cog_bl).astype(int), 0, np.array(mask.shape[::-1]) - 1)
                row["organ_at_centre"] = names.get(int(seg[z, y, x]), "none")
                box = boxes[lid - 1] if lid <= len(boxes) else None   # (z, y, x) slices around this lesion
                own = (mask[box] == lid) if box is not None else np.zeros((0,), bool)
                inside = seg[box][own] if box is not None else np.zeros((0,), int)
                inside = inside[inside > 0]
                row["organ_overlap"] = names.get(int(np.bincount(inside).argmax()), "none") if len(inside) else "none"
                row["volume_bl_ml"] = float(own.sum() * np.prod(bl_geom.GetSpacing()) / 1000.0)
                # lesion size at BASELINE (allowed: known before the follow-up): extent of the mask per axis
                ext = np.array([s.stop - s.start for s in box])[::-1] * np.array(bl_geom.GetSpacing()) \
                    if box is not None else np.full(3, np.nan)
                row["width_x_mm"], row["width_y_mm"], row["width_z_mm"] = ext
                row["max_width_mm"] = float(np.max(ext))

                # the estimates ---------------------------------------------------------
                bl_v, fu_v = usable_centres(info_bl), usable_centres(info_fu)
                for v, (k, prefix) in VARIANTS.items():
                    est, used, spread = landmark_estimate(cog_bl_mm, usable_centres(info_bl, prefix),
                                                          usable_centres(info_fu, prefix), k)
                    for axis, val in zip("xyz", est if est is not None else [np.nan] * 3):
                        row[f"{v}_{axis}"] = val
                    row.update(zip([f"{v}_err", f"{v}_dx", f"{v}_dy", f"{v}_dz"], errors(est, truth)))
                    row[f"{v}_used"] = ";".join(f"{n}:{d:.1f}" for n, d in used)
                    # segmentation check: largest FU/BL volume ratio (>= 1 either way) of the structures used
                    ratios = [max(fu_v[n][1] / bl_v[n][1], bl_v[n][1] / fu_v[n][1])
                              for n, _ in used if n in bl_v and n in fu_v]
                    row[f"{v}_volratio"] = max(ratios) if ratios else np.nan
                    row[f"{v}_spread"] = spread
                # cog_propagated: COMPARISON ONLY (position kept for the figures)
                for axis, val in zip("xyz", prop if prop is not None else [np.nan] * 3):
                    row[f"prop_{axis}"] = val
                row.update(zip(["prop_err", "prop_dx", "prop_dy", "prop_dz"], errors(prop, truth)))
                row["merged_into"] = r["merged_into"].strip()       # FU label of a merged lesion (figures)

                # diagnostics for the failure analysis (Step 4) ---------------------------
                common = set(bl_v) & set(fu_v)
                dist_common = sorted(np.linalg.norm(bl_v[n][0] - cog_bl_mm) for n in common)
                row["n_common"] = len(common)
                row["nearest_mm"] = dist_common[0] if dist_common else np.nan
                row["n_within_50mm"] = sum(d <= 50 for d in dist_common)
                row["missing_in_fu_near"] = ";".join(sorted(
                    n for n in bl_v if n not in fu_v and np.linalg.norm(bl_v[n][0] - cog_bl_mm) <= NEAR_MM))
                row["fu_z_min"], row["fu_z_max"] = info_fu["geometry"]["z_range_mm"]   # FU scan coverage
                row["fu_bl_length_ratio"] = info_fu["geometry"]["length_z_mm"] / info_bl["geometry"]["length_z_mm"]
                # CSV volumes are in mm3 (checked: CSV volume_bl == our BL mask volume)
                row["volume_fu_ml"] = float(r["volume_fu"]) / 1000.0 if r["volume_fu"].strip() else np.nan
                rows.append(row)
            print(f"{split_name} {pid}: {len(rows)} lesions so far", flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "lesions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\n{len(rows)} lesions written to {out / 'lesions.csv'}")
    for reason, n in skipped.items():
        print(f"  skipped {n}: {reason}")


if __name__ == "__main__":
    main()
