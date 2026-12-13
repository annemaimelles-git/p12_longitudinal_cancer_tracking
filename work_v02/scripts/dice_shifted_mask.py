#!/usr/bin/env python
"""
Dice for lesions without a LesionLocator mask (lung lesions, answered by SAM's point), by moving the
BASELINE mask: the lesion's baseline mask is shifted so that its centre (cog_bl) lands on the pipeline's
predicted follow-up point, resampled onto the follow-up scan's grid, and compared with the true FU mask.
This assumes the lesion keeps its shape and size between the scans.

The predicted point is the FINAL pipeline's answer, read from eval_final.py's per_lesion.csv (for lung
lesions: SAM's point, or the landmark estimate where SAM failed). The localisation results do not change;
this only adds a segmentation, hence a Dice, where the pipeline had none.

Per lesion it writes three Dice values:
  dice_shifted_to_pred   the shifted baseline mask at the pipeline's predicted point   <- the result
  dice_ll_mask           LesionLocator's own mask (from eval_final.py), for comparison
  dice_shifted_to_true   the shifted baseline mask at the TRUE centre (cog_fu)          <- ceiling, uses
                         the ground truth: a diagnostic of how much shape/size change alone costs, never a result
All lesions are scored; the summary splits lung and non-lung. Dice = 2|A and B| / (|A| + |B|), counted on the
FU grid; a mask that lands outside the FU scan scores 0. Merging lesions are compared with the lesion they
merged into, as in eval_final.py.

Usage (compute node, env lesionlocator; reads one BL mask and one FU mask per scan pair, a few minutes):
  python scripts/dice_shifted_mask.py --split val
  python scripts/dice_shifted_mask.py --split test
Outputs: results/final_<split>/dice_shifted_mask.csv and dice_shifted_mask.txt
"""
import argparse
import csv
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

W2 = os.path.expanduser("~/ML_project/work_v02")


def xyz(text):
    text = (text or "").strip()
    return np.array([float(v) for v in text.split()]) if text else None


_img = {}
def image(path, labels=False):
    """an image read once (only its header for a CT); for a label map also its voxel count per label"""
    if path not in _img:
        if labels:
            img = sitk.ReadImage(path)
            counts = np.bincount(sitk.GetArrayFromImage(img).ravel().astype(np.int64))
        else:
            r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
            img = sitk.Image([1, 1, 1], sitk.sitkUInt8)        # header only: origin, spacing, direction
            img.SetOrigin(r.GetOrigin()); img.SetSpacing(r.GetSpacing()); img.SetDirection(r.GetDirection())
            counts = None
        _img[path] = (img, counts)
    return _img[path]


def lesion_crop(bl_mask, label, margin=2):
    """the baseline lesion as a float 0/1 image, cropped to its bounding box plus a margin (keeps its geometry)"""
    arr = sitk.GetArrayViewFromImage(bl_mask)            # z, y, x
    zz, yy, xx = np.nonzero(arr == label)
    if len(zz) == 0:
        return None
    lo = [max(0, int(v.min()) - margin) for v in (xx, yy, zz)]
    hi = [min(n - 1, int(v.max()) + margin) for v, n in zip((xx, yy, zz), bl_mask.GetSize())]
    roi = sitk.RegionOfInterest(bl_mask, [h - l + 1 for l, h in zip(lo, hi)], lo)
    one = sitk.Cast(roi == label, sitk.sitkFloat32)
    one.CopyInformation(roi)
    return one


def dice_moved(crop, shift_mm, gt, counts, label):
    """Dice of the baseline lesion moved by shift_mm (physical, mm) with the true FU lesion"""
    n_true = int(counts[label]) if label < len(counts) else 0
    if n_true == 0:
        return np.nan, 0
    moved = sitk.Image(crop)
    moved.CopyInformation(crop)
    moved.SetOrigin(tuple(np.array(crop.GetOrigin()) + shift_mm))   # a pure translation in physical space
    # the FU region the moved mask can reach: its 8 corners in FU index space, plus 2 voxels
    size = np.array(crop.GetSize())
    corners = [moved.TransformContinuousIndexToPhysicalPoint([float(c) for c in np.array(b) * (size - 1)])
               for b in np.ndindex(2, 2, 2)]
    idx = np.array([gt.TransformPhysicalPointToContinuousIndex(p) for p in corners])
    lo = np.maximum(np.floor(idx.min(0)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(idx.max(0)).astype(int) + 2, np.array(gt.GetSize()) - 1)
    if np.any(hi < lo):
        return 0.0, 0                                      # lands outside the FU scan
    roi = sitk.RegionOfInterest(gt, [int(v) for v in hi - lo + 1], [int(v) for v in lo])
    a = sitk.GetArrayFromImage(sitk.Resample(moved, roi, sitk.Transform(), sitk.sitkLinear, 0.0)) >= 0.5
    b = sitk.GetArrayFromImage(roi) == label
    n_pred = int(a.sum())
    if n_pred == 0:
        return 0.0, 0
    return 2.0 * int((a & b).sum()) / (n_pred + n_true), n_pred


def summary(d, patients, n_boot=2000, seed=0):
    ok = ~np.isnan(d)
    d, patients = d[ok], patients[ok]
    if len(d) == 0:
        return {}
    rng = np.random.default_rng(seed)
    pids = np.array(sorted(set(patients)))
    idx_of = {p: np.where(patients == p)[0] for p in pids}
    boot = [d[np.concatenate([idx_of[p] for p in rng.choice(pids, len(pids), replace=True)])].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nz = d[d > 0]
    return {"n": len(d), "mean": round(d.mean(), 3), "ci": f"{lo:.3f}-{hi:.3f}", "median": round(float(np.median(d)), 3),
            "zero": int((d == 0).sum()), "mean_if_overlap": round(nz.mean(), 3) if len(nz) else np.nan}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/ML_project/work/data/Longitudinal_CT"))
    ap.add_argument("--final", help="eval_final.py's per_lesion.csv (default results/final_<split>/per_lesion.csv)")
    args = ap.parse_args()
    final = args.final or f"{W2}/results/final_{args.split}/per_lesion.csv"
    out_dir = os.path.dirname(final)
    inputs, targets = f"{args.data}/inputsTr", f"{args.data}/targetsTr"

    fin = pd.read_csv(final)
    fin["lesion"] = fin["lesion"].astype(int)
    rows = []
    for pid, group in fin.groupby("patient", sort=False):
        meta = {int(float(r["lesion_id"])): r for r in csv.DictReader(open(f"{inputs}/{pid}.csv"))}
        for _, f in group.iterrows():
            r = meta[int(f.lesion)]
            bl_scan, fu_scan = f.bl_scan, f.fu_scan
            bl_img, _ = image(f"{inputs}/{pid}_{bl_scan}.nii.gz")
            fu_img, _ = image(f"{inputs}/{pid}_{fu_scan}.nii.gz")
            bl_mask, _ = image(f"{inputs}/{pid}_{bl_scan.replace('_img_', '_mask_')}.nii.gz", labels=True)
            gt, counts = image(f"{targets}/{pid}_{fu_scan.replace('_img_', '_mask_')}.nii.gz", labels=True)
            merged = (r.get("merged_into") or "").strip()
            label = int(float(merged)) if f.topology == "MERGING" and merged else int(f.lesion)
            cog_bl = np.array(bl_img.TransformContinuousIndexToPhysicalPoint([float(v) for v in xyz(r["cog_bl"])]))
            truth = np.array(fu_img.TransformContinuousIndexToPhysicalPoint([float(v) for v in xyz(r["cog_fu"])]))
            pred = np.array([f.final_x, f.final_y, f.final_z], float)
            crop = lesion_crop(bl_mask, int(f.lesion))
            rec = {"patient": pid, "lesion": int(f.lesion), "lesion_type": f.lesion_type, "topology": f.topology,
                   "final_source": f.final_source, "dice_ll_mask": f.get("dice | LL patch crop", np.nan)}
            if crop is None or np.isnan(pred).any():
                rec.update(dice_shifted_to_pred=np.nan if crop is None else 0.0, dice_shifted_to_true=np.nan,
                           note="no baseline mask" if crop is None else "no prediction")
            else:
                rec["dice_shifted_to_pred"], rec["pred_voxels"] = dice_moved(crop, pred - cog_bl, gt, counts, label)
                rec["dice_shifted_to_true"], _ = dice_moved(crop, truth - cog_bl, gt, counts, label)
            rows.append(rec)
        _img.clear()                                         # one patient's images at a time
    d = pd.DataFrame(rows)
    d.to_csv(f"{out_dir}/dice_shifted_mask.csv", index=False)

    lines = [f"split '{args.split}': {len(d)} lesions; baseline mask moved to the pipeline's predicted point",
             "dice_shifted_to_true uses the true centre (ground truth): a ceiling, not a result\n"]
    for group, sel in [("lung", d.lesion_type == "Lung"), ("non-lung", d.lesion_type != "Lung"), ("all", d.lesion_type.notna())]:
        for what, col in [("shifted BL mask at predicted point", "dice_shifted_to_pred"),
                          ("LesionLocator mask", "dice_ll_mask"),
                          ("shifted BL mask at TRUE centre (ceiling)", "dice_shifted_to_true")]:
            s = summary(d.loc[sel, col].astype(float).values, d.loc[sel, "patient"].values)
            if s:
                lines.append(f"{group:9s} {what:42s} n={s['n']:3d} mean={s['mean']:.3f} (95% CI {s['ci']}) "
                             f"median={s['median']:.3f} zero={s['zero']:3d} mean_if_overlap={s['mean_if_overlap']}")
        lines.append("")
    for group, sel in [("unchanged only, lung", (d.lesion_type == "Lung") & (d.topology == "UNCHANGED"))]:
        s = summary(d.loc[sel, "dice_shifted_to_pred"].astype(float).values, d.loc[sel, "patient"].values)
        if s:
            lines.append(f"{group}: shifted BL mask at predicted point n={s['n']} mean={s['mean']:.3f} (95% CI {s['ci']})")
    text = "\n".join(lines)
    print(text)
    open(f"{out_dir}/dice_shifted_mask.txt", "w").write(text + "\n")
    print(f"\nwritten: {out_dir}/dice_shifted_mask.csv, {out_dir}/dice_shifted_mask.txt")


if __name__ == "__main__":
    main()