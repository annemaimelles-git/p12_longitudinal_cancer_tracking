#!/usr/bin/env python
"""
Cut LesionLocator inputs from Oskar's landmark boxes (landmark_box/output/lesions_eval.csv).

For every lesion of the chosen split(s):
  FU crop  = Oskar's box (FU world mm), cut from the FU scan                        (--mode box, default)
             or a patch-sized box (216 x 216 x 288 mm) around the landmark estimate   (--mode patch)
  BL crop  = the same box moved back by the landmark shift (landmark estimate - cog_bl), cut from the
             BL scan, so that both crops show the same anatomy
  BL mask  = only this lesion (label = lesion id), cropped exactly like the BL scan
Files keep LesionLocator's names, one folder per lesion: <out>/<pid>_L<lid>/
Cropping keeps origin and spacing, so LL's output mask can be mapped back to world mm directly.

Ground truth (cog_fu) is NOT used here. Note: the FU image (fu_scan) comes from img_id_fu in the
annotation, as in all our earlier runs.

Also writes <out>/crops.csv (one row per crop) and <out>/patients.txt (for the Slurm array).

Usage:
  python make_ll_crops.py                        # val, Oskar's boxes -> crops_ll/box/
  python make_ll_crops.py --mode patch           # val, patch-sized crops -> crops_ll/patch/
  python make_ll_crops.py --splits train val
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

HOME = os.path.expanduser("~/ML_project/work_v02")
PATCH_HALF_MM = np.array([108.0, 108.0, 144.0])   # x, y, z: LL's 96 x 256 x 256 patch at 3.0 x 0.842 x 0.842 mm
LL_PATCH_MM = 2 * PATCH_HALF_MM


def index_box(img, lo_mm, hi_mm):
    """World-mm box -> voxel index range [lo, hi) of this image, clipped to the image."""
    corners = [(x, y, z) for x in (lo_mm[0], hi_mm[0]) for y in (lo_mm[1], hi_mm[1]) for z in (lo_mm[2], hi_mm[2])]
    idx = np.array([img.TransformPhysicalPointToContinuousIndex([float(c) for c in p]) for p in corners])
    lo = np.clip(np.floor(idx.min(0)).astype(int), 0, None)
    hi = np.minimum(np.ceil(idx.max(0)).astype(int) + 1, np.array(img.GetSize()))
    return lo, hi


def cut(img, lo, hi):
    return img[int(lo[0]):int(hi[0]), int(lo[1]):int(hi[1]), int(lo[2]):int(hi[2])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", default=f"{HOME}/p12_longitudinal_cancer_tracking/landmark_box/output/lesions_eval.csv")
    ap.add_argument("--data", default=os.path.expanduser("~/ML_project/work/data/Longitudinal_CT/inputsTr"))
    ap.add_argument("--mode", choices=["box", "patch"], default="box")
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["train", "val", "test"])
    ap.add_argument("--out", default=None, help=f"default: {HOME}/crops_ll/<mode>")
    args = ap.parse_args()
    out = args.out or f"{HOME}/crops_ll/{args.mode}"
    os.makedirs(out, exist_ok=True)

    d = pd.read_csv(args.boxes)
    d = d[d.split.isin(args.splits)]
    print(f"{len(d)} lesions in {args.splits}, mode '{args.mode}'")

    rows, skipped = [], []
    for pid, g in d.groupby("patient"):
        cache = {}

        def load(name):
            if name not in cache:
                cache[name] = sitk.ReadImage(os.path.join(args.data, f"{pid}_{name}.nii.gz"))
            return cache[name]

        for r in g.itertuples():
            lid = int(r.lesion)
            est = np.array([r.landmark_x, r.landmark_y, r.landmark_z], float)
            if np.isnan(est).any():
                skipped.append((pid, lid, "no landmark estimate")); continue
            cog_bl = np.array([r.cog_bl_x, r.cog_bl_y, r.cog_bl_z], float)
            if args.mode == "box":
                fu_lo = np.array([r.box_lo_x, r.box_lo_y, r.box_lo_z], float)
                fu_hi = np.array([r.box_hi_x, r.box_hi_y, r.box_hi_z], float)
            else:
                fu_lo, fu_hi = est - PATCH_HALF_MM, est + PATCH_HALF_MM
            shift = est - cog_bl                      # how the anatomy around the lesion moved, mm
            bl_lo, bl_hi = fu_lo - shift, fu_hi - shift

            bl_id = r.bl_scan[-2:]                    # 'BL_img_00' -> '00'
            bl, msk, fu = load(r.bl_scan), load(f"BL_mask_{bl_id}"), load(r.fu_scan)
            blo, bhi = index_box(bl, bl_lo, bl_hi)
            flo, fhi = index_box(fu, fu_lo, fu_hi)
            if np.any(bhi <= blo) or np.any(fhi <= flo):
                skipped.append((pid, lid, "box outside the scan")); continue

            bl_c, fu_c, m_c = cut(bl, blo, bhi), cut(fu, flo, fhi), cut(msk, blo, bhi)
            one = sitk.Cast(m_c == lid, sitk.sitkUInt16) * lid
            n_les = int((sitk.GetArrayViewFromImage(one) > 0).sum())
            n_full = int((sitk.GetArrayViewFromImage(msk) == lid).sum())
            if n_les == 0:
                skipped.append((pid, lid, "lesion not inside the BL crop")); continue

            folder = os.path.join(out, f"{pid}_L{lid}")
            os.makedirs(folder, exist_ok=True)
            sitk.WriteImage(bl_c, os.path.join(folder, f"{pid}_{r.bl_scan}.nii.gz"))
            sitk.WriteImage(one, os.path.join(folder, f"{pid}_BL_mask_{bl_id}.nii.gz"))
            sitk.WriteImage(fu_c, os.path.join(folder, f"{pid}_{r.fu_scan}.nii.gz"))

            want_mm = fu_hi - fu_lo
            fu_mm = np.array(fu_c.GetSize()) * np.array(fu_c.GetSpacing())
            bl_mm = np.array(bl_c.GetSize()) * np.array(bl_c.GetSpacing())
            info = dict(patient=pid, lesion=lid, mode=args.mode, lesion_type=r.lesion_type,
                        bl_scan=r.bl_scan, fu_scan=r.fu_scan,
                        fu_box_mm_x=want_mm[0], fu_box_mm_y=want_mm[1], fu_box_mm_z=want_mm[2],
                        fu_crop_mm_x=fu_mm[0], fu_crop_mm_y=fu_mm[1], fu_crop_mm_z=fu_mm[2],
                        bl_crop_mm_x=bl_mm[0], bl_crop_mm_y=bl_mm[1], bl_crop_mm_z=bl_mm[2],
                        fu_cut_by_edge=bool(np.any(fu_mm < want_mm - 2 * np.array(fu.GetSpacing()))),
                        bl_cut_by_edge=bool(np.any(bl_mm < want_mm - 2 * np.array(bl.GetSpacing()))),
                        larger_than_ll_patch=bool(np.any(fu_mm > LL_PATCH_MM)),
                        lesion_voxels_in_crop=n_les, lesion_voxels_full=n_full)
            with open(os.path.join(folder, "crop_info.json"), "w") as f:
                json.dump(info, f, indent=1, default=float)
            rows.append(info)
        print(f"  {pid}: {sum(x['patient'] == pid for x in rows)} crops", flush=True)

    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(out, "crops.csv"), index=False)
    with open(os.path.join(out, "patients.txt"), "w") as f:
        f.write("\n".join(sorted(c.patient.unique())) + "\n")

    print(f"\n{len(c)} crops written to {out} ({c.patient.nunique()} patients)")
    for (pid, lid, why) in skipped:
        print(f"  skipped {pid} L{lid}: {why}")
    print("\nFU crop size (mm):")
    print(c[["fu_crop_mm_x", "fu_crop_mm_y", "fu_crop_mm_z"]].describe(percentiles=[.5, .9]).round(0).to_string())
    print(f"\nFU crop cut by the scan edge: {int(c.fu_cut_by_edge.sum())} | BL crop cut by the edge: {int(c.bl_cut_by_edge.sum())}"
          f" | larger than LL's patch: {int(c.larger_than_ll_patch.sum())}"
          f" | BL lesion only partly inside its crop: {int((c.lesion_voxels_in_crop < c.lesion_voxels_full).sum())}")


if __name__ == "__main__":
    main()
