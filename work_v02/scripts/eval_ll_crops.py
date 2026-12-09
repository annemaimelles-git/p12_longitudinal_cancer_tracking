#!/usr/bin/env python
"""
Score LesionLocator on Oskar's crops against the other options, on the same val lesions.

Setups (all errors = 3D distance to the true FU centre cog_fu, world mm):
  landmark                 Oskar's landmark estimate alone
  LL full scan             our earlier LL run on whole scans (per_lesion.csv); empty masks counted separately
  LL full + landmark       full-scan LL, landmark estimate where LL is empty
  LL crop                  LL on the crops; empty masks counted separately
  LL crop + landmark       LL on the crops, landmark estimate where LL is empty
  LL crop + landmark, reject > T mm
                           as above, and also use the landmark estimate when LL's centre is more than T mm
                           from the landmark estimate (a check that needs no ground truth)
Predicted centre = centre of mass of all voxels of LL's output mask, in the crop's own geometry -> world mm.

Breakdowns: all lesions, lung vs non-lung, baseline volume quartiles (same bins as before).
Outputs: <results>/eval.txt (also printed) and <results>/per_lesion_crops.csv

Usage: python eval_ll_crops.py [--mode box]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

HOME = os.path.expanduser("~/ML_project/work_v02")
VOL_EDGES_ML = [0.162, 0.554, 1.971]        # quartiles of baseline volume from the earlier analysis (mm3 / 1000)
REJECT_MM = (20, 30, 50)
CONS_MM = 50          # consensus threshold, chosen on TRAIN in the earlier analysis (rule_comparison.txt)
MIN_OTHERS = 2        # the check needs at least this many other lesions in the same scan pair


def consensus_deviation(e):
    """For each non-lung lesion that LL found: how far its predicted movement (LL centre - cog_bl) is from the
    median movement of the OTHER lesions of the same patient and scan pair. The other lesions' movements come
    from the routed pipeline's own predictions (SAM for lung, LL crop if found, else landmark estimate).
    No ground truth is used. NaN where the check is not possible (lung, LL empty, too few other lesions)."""
    lung = e.lesion_type.astype(str).str.strip().eq("Lung").to_numpy()
    found = (e.crop_status == "found").to_numpy()
    sam = e[["sam_x", "sam_y", "sam_z"]].to_numpy(float)
    crop = e[["crop_x", "crop_y", "crop_z"]].to_numpy(float)
    lm = e[["lm_x", "lm_y", "lm_z"]].to_numpy(float)
    final = np.where(lung[:, None], sam, np.where(found[:, None], crop, lm))
    move = final - e[["cog_bl_x", "cog_bl_y", "cog_bl_z"]].to_numpy(float)
    dev = np.full(len(e), np.nan)
    groups = e.groupby(["patient", "bl_scan", "fu_scan"]).indices
    for idx in groups.values():
        for i in idx:
            if lung[i] or not found[i]:
                continue
            others = [j for j in idx if j != i]
            if len(others) < MIN_OTHERS:
                continue
            dev[i] = float(np.linalg.norm(move[i] - np.median(move[others], axis=0)))
    return dev


def ll_centre(folder):
    """(status, centre_mm, n_voxels) of LL's output in this lesion folder."""
    files = sorted(glob.glob(os.path.join(folder, "*_lesion_*.nii.gz")))
    if not files:
        return "not run", None, 0
    img = sitk.ReadImage(files[0])
    a = sitk.GetArrayViewFromImage(img)
    zyx = np.argwhere(a > 0)
    if len(zyx) == 0:
        return "empty", None, 0
    c = zyx.mean(0)[::-1]                    # x, y, z continuous index
    return "found", np.array(img.TransformContinuousIndexToPhysicalPoint([float(v) for v in c])), len(zyx)


def metrics(err):
    err = np.asarray(err, float)
    err = err[~np.isnan(err)]
    if len(err) == 0:
        return dict(n=0)
    return {"n": len(err), "mean": err.mean(), "median": np.median(err),
            "CPM@5": 100 * (err <= 5).mean(), "CPM@10": 100 * (err <= 10).mean(),
            "CPM@20": 100 * (err <= 20).mean(), ">50mm": int((err > 50).sum())}


def table(df, title):
    rows = []
    def add(name, err, found=None):
        m = metrics(err)
        m = {"setup": name, **m}
        if found is not None:
            m["found %"] = 100 * found.mean() if len(found) else np.nan
        rows.append(m)

    add("landmark", df.err_landmark)
    add("LL full scan (found only)", df.err_full[df.full_status == "found"], df.full_status == "found")
    add("LL full + landmark", np.where(df.full_status == "found", df.err_full, df.err_landmark))
    add("LL crop (found only)", df.err_crop[df.crop_status == "found"], df.crop_status == "found")
    add("LL crop + landmark", np.where(df.crop_status == "found", df.err_crop, df.err_landmark))
    for t in REJECT_MM:
        use = (df.crop_status == "found") & (df.crop_to_landmark <= t)
        add(f"LL crop + landmark, reject > {t} mm", np.where(use, df.err_crop, df.err_landmark))
    if "err_sam" in df:
        lung = df.lesion_type.astype(str).str.strip().eq("Lung").to_numpy()
        ll_or_lm = np.where(df.crop_status == "found", df.err_crop, df.err_landmark)
        sam_box = np.where(df.sam_in_box, df.err_sam, df.err_landmark)
        add("SAM", df.err_sam)
        add("SAM if inside box, else landmark", sam_box)
        add("ROUTE: lung -> SAM, else LL crop + landmark", np.where(lung, df.err_sam, ll_or_lm))
        ok_cons = (df.crop_status == "found") & ~(df.dev_cons > CONS_MM)          # NaN deviation = check not possible -> keep LL
        add(f"ROUTE + consensus check > {CONS_MM} mm (fallback landmark)",
            np.where(lung, df.err_sam, np.where(ok_cons, df.err_crop, df.err_landmark)))
        ok_lm = (df.crop_status == "found") & (df.crop_to_landmark <= CONS_MM)
        add(f"ROUTE + landmark check > {CONS_MM} mm (fallback landmark)",
            np.where(lung, df.err_sam, np.where(ok_lm, df.err_crop, df.err_landmark)))
        add("ROUTE: lung -> SAM, else LL crop + SAM(box)",
            np.where(lung, df.err_sam, np.where(df.crop_status == "found", df.err_crop, sam_box)))
    t = pd.DataFrame(rows)
    cols = ["setup", "n", "found %", "mean", "median", "CPM@5", "CPM@10", "CPM@20", ">50mm"]
    t = t[[c for c in cols if c in t.columns]]
    return f"\n=== {title} ({len(df)} lesions) ===\n" + t.round(1).to_string(index=False, na_rep="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="box")
    ap.add_argument("--boxes", default=f"{HOME}/p12_longitudinal_cancer_tracking/landmark_box/output/lesions_eval.csv")
    ap.add_argument("--full", default=f"{HOME}/results/lesionlocator_val/evaluation/per_lesion.csv")
    ap.add_argument("--crops", default=None, help=f"default: {HOME}/crops_ll/<mode>/crops.csv")
    ap.add_argument("--results", default=None, help=f"default: {HOME}/results/ll_crops/<mode>")
    ap.add_argument("--sam", default=None, help="SAM per_lesion.csv from tools/sam_batch.py (adds SAM and routing rows; "
                                                "only lesions with a SAM result are scored)")
    args = ap.parse_args()
    crops_csv = args.crops or f"{HOME}/crops_ll/{args.mode}/crops.csv"
    res = args.results or f"{HOME}/results/ll_crops/{args.mode}"

    crops = pd.read_csv(crops_csv)
    boxes = pd.read_csv(args.boxes)
    d = crops[["patient", "lesion"]].merge(boxes, on=["patient", "lesion"], how="left")

    full = pd.read_csv(args.full)
    full = full.rename(columns={"lesion_id": "lesion"})
    full["lesion"] = full["lesion"].astype(int)
    full = full[["patient", "lesion", "pred_voxels", "err_lesionlocator_mm"]]
    d = d.merge(full, on=["patient", "lesion"], how="left")

    recs = []
    for r in d.itertuples():
        truth = np.array([r.cog_fu_x, r.cog_fu_y, r.cog_fu_z], float)
        est = np.array([r.landmark_x, r.landmark_y, r.landmark_z], float)
        status, c, nvox = ll_centre(os.path.join(res, f"{r.patient}_L{r.lesion}"))
        pv = str(r.pred_voxels).strip()
        if pv in ("", "nan", "-", "–"):
            full_status = "not run"
        else:
            full_status = "found" if int(float(pv)) > 0 else "empty"
        recs.append(dict(
            patient=r.patient, lesion=r.lesion, lesion_type=r.lesion_type, volume_bl_ml=r.volume_bl_ml,
            err_landmark=float(np.linalg.norm(est - truth)),
            full_status=full_status,
            err_full=float(r.err_lesionlocator_mm) if full_status == "found" else np.nan,
            crop_status=status, crop_voxels=nvox,
            err_crop=float(np.linalg.norm(c - truth)) if c is not None else np.nan,
            crop_to_landmark=float(np.linalg.norm(c - est)) if c is not None else np.nan,
            bl_scan=r.bl_scan, fu_scan=r.fu_scan,
            cog_bl_x=r.cog_bl_x, cog_bl_y=r.cog_bl_y, cog_bl_z=r.cog_bl_z,
            lm_x=est[0], lm_y=est[1], lm_z=est[2],
            crop_x=c[0] if c is not None else np.nan, crop_y=c[1] if c is not None else np.nan,
            crop_z=c[2] if c is not None else np.nan))
    e = pd.DataFrame(recs)
    if args.sam:
        sm = pd.read_csv(args.sam).rename(columns={"lesion_id": "lesion"})
        sm["lesion"] = sm["lesion"].astype(int)
        sm = sm[sm.err_lesionlocator_mm.notna()][["patient", "lesion", "pred_x", "pred_y", "pred_z", "err_lesionlocator_mm"]]
        e = e.merge(sm, on=["patient", "lesion"], how="inner").rename(columns={"err_lesionlocator_mm": "err_sam"})
        bx = d.set_index(["patient", "lesion"])
        key = list(zip(e.patient, e.lesion))
        lo = bx.loc[key, ["box_lo_x", "box_lo_y", "box_lo_z"]].to_numpy(float)
        hi = bx.loc[key, ["box_hi_x", "box_hi_y", "box_hi_z"]].to_numpy(float)
        pp = e[["pred_x", "pred_y", "pred_z"]].to_numpy(float)
        e["sam_in_box"] = np.all((pp >= lo) & (pp <= hi), axis=1)
        e = e.rename(columns={"pred_x": "sam_x", "pred_y": "sam_y", "pred_z": "sam_z"})
        e["dev_cons"] = consensus_deviation(e)
    e.to_csv(os.path.join(res, "per_lesion_crops.csv"), index=False)

    lines = [(f"SAM file given: scoring only the {len(e)} lesions that have a SAM result\n" if args.sam else "")
             + f"mode '{args.mode}': {len(e)} lesions | LL crop status: {e.crop_status.value_counts().to_dict()}"
             f" | LL full-scan status: {e.full_status.value_counts().to_dict()}"]
    done = e[e.crop_status != "not run"]
    if len(done) < len(e):
        lines.append(f"!! {len(e) - len(done)} lesions not run yet: they are left out below")
    lines.append(table(done, "all lesions"))
    lung = done.lesion_type.str.strip().eq("Lung")
    lines.append(table(done[lung], "lung"))
    lines.append(table(done[~lung], "non-lung"))
    q = np.searchsorted(VOL_EDGES_ML, done.volume_bl_ml.to_numpy(), side="right")
    labels = [f"< {VOL_EDGES_ML[0]*1000:.0f} mm3", f"{VOL_EDGES_ML[0]*1000:.0f}-{VOL_EDGES_ML[1]*1000:.0f} mm3",
              f"{VOL_EDGES_ML[1]*1000:.0f}-{VOL_EDGES_ML[2]*1000:.0f} mm3", f"> {VOL_EDGES_ML[2]*1000:.0f} mm3"]
    for k, lab in enumerate(labels):
        lines.append(table(done[q == k], f"baseline volume {lab}"))

    # where crops changed the outcome
    both = done[(done.full_status != "not run")]
    ct = pd.crosstab(both.full_status, both.crop_status, margins=True)
    lines.append("\n=== LL full scan (rows) vs LL crop (columns) ===\n" + ct.to_string())
    far_full = both[(both.full_status == "found") & (both.err_full > 50)]
    lines.append(f"\nFull-scan predictions > 50 mm off: {len(far_full)}; on crops these became: "
                 f"{far_full.crop_status.value_counts().to_dict()}, crop error median "
                 f"{far_full.err_crop.median():.1f} mm" if len(far_full) else "")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(res, "eval.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
