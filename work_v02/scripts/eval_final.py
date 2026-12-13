#!/usr/bin/env python
"""
FINAL evaluation of the frozen pipeline, on EVERY scorable lesion of a split, with 95% confidence
intervals from a patient-level bootstrap.

The pipeline (frozen; the same rules as the "ROUTE + consensus check > 50 mm" row of eval_ll_crops.py):
  1. Lung lesions (lesion_type == "Lung")  -> SAM's predicted point.
  2. Other lesions                          -> centre of LesionLocator's mask on the patch-sized crop
                                               (216 x 216 x 288 mm around the landmark estimate),
                                               or the landmark estimate if LesionLocator's mask is empty.
  3. Consensus check: a LesionLocator prediction is replaced by the landmark estimate if its movement
     (prediction - cog_bl) is more than 50 mm from the median movement of the OTHER lesions of the same
     patient and scan pair (their movements from steps 1-2). Needs >= 2 other lesions, otherwise kept.

eval_ll_crops.py scored only lesions that had a SAM result AND a crop. Here every lesion counts, so a few
cases that never came up there need a rule. These rules are fixed BEFORE the test run:
  a. lung lesion, SAM failed                       -> landmark estimate
  b. non-lung lesion without a crop (no landmark
     estimate, or make_ll_crops.py skipped it)     -> landmark estimate if there is one
  c. still nothing (no landmark estimate)          -> cog_bl + median movement of the patient's other lesions
                                                      in the same scan pair (needs >= 1 other lesion)
  d. still nothing                                 -> no prediction: counted as a miss in every CPM and
                                                      reported; left out of mean / median (reported as n)
Scorable lesions: topology UNCHANGED or MERGING, with cog_bl and cog_fu (as in sam_batch.py).
Ground truth (cog_fu) is used ONLY to compute errors.

Rows (every row on the identical lesion set; a row without a prediction for a lesion counts it as rule d):
  Landmark estimate | SAM | LL full scan + landmark (only with --full) | LL patch crop + landmark |
  Route (= FINAL without the consensus check, same fallbacks a-d) | Route + consensus check  = FINAL
The component rows (landmark, SAM, LL ...) have no fallbacks: a lesion they cannot predict is "no pred".

Dice: overlap of LesionLocator's FU mask with the true FU mask (targetsTr; for MERGING lesions the lesion it
merged into). Reported for LL on crops, LL on whole scans (with --full) and the FINAL pipeline on non-lung
lesions. No mask or an empty mask counts as Dice 0. SAM and the landmark estimate give points, not masks.

Usage (login node is fine; reads the true FU masks once per scan, a few minutes):
  python eval_final.py --split val      # first: check it reproduces the validation table (see README note)
  python eval_final.py --split test     # the one final run
Outputs: <out>/summary.txt and <out>/per_lesion.csv   (default out: ~/ML_project/work_v02/results/final_<split>)
"""
import argparse
import csv
import glob
import json
import os
import sys

import faulthandler
import numpy as np
import pandas as pd
import SimpleITK as sitk

faulthandler.enable()          # on a crash inside a C library, print where in this script it happened

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ll_crops import ll_centre          # same centre-of-mass computation as for the validation table

W2 = os.path.expanduser("~/ML_project/work_v02")
REPO = f"{W2}/p12_longitudinal_cancer_tracking"
CONS_MM = 50.0          # consensus threshold, chosen on TRAIN (rule_comparison.txt)
MIN_OTHERS = 2          # as in eval_ll_crops.py
SCORABLE = {"UNCHANGED", "MERGING"}
CPM = (5, 10, 20)

DEFAULTS = {   # split -> (landmarks, crops.csv, LL crop results, SAM per_lesion.csv, LL full-scan per_lesion.csv)
    "val": (f"{REPO}/landmark_box/output/lesions_eval.csv", f"{W2}/crops_ll/patch/crops.csv",
            f"{W2}/results/ll_crops/patch", os.path.expanduser("~/ML_project/sam/results_sam/val/per_lesion.csv"),
            f"{W2}/results/lesionlocator_val/evaluation/per_lesion.csv"),
    "test": (f"{REPO}/landmark_box/output/test/lesions_eval.csv", f"{W2}/crops_ll/patch_test/crops.csv",
             f"{W2}/results/ll_crops/patch_test", os.path.expanduser("~/ML_project/sam/results_sam/test/per_lesion.csv"),
             f"{W2}/results/lesionlocator_test_final/evaluation/per_lesion.csv"),
}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
_geo = {}
def to_mm(path, idx):
    """voxel index (x, y, z) -> world mm, from the scan header only"""
    if path not in _geo:
        r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
        _geo[path] = (np.array(r.GetOrigin()), np.array(r.GetSpacing()), np.array(r.GetDirection()).reshape(3, 3))
    o, s, d = _geo[path]
    return o + d @ (np.asarray(idx, float) * s)


def xyz(text):
    text = (text or "").strip()
    return np.array([float(v) for v in text.split()]) if text else None


def img_id(text, default=0):
    text = (text or "").strip()
    return int(float(text)) if text else default


def lookup(df, cols):
    """{(patient, lesion): array of cols} for rows where all cols are present"""
    out = {}
    for r in df.itertuples(index=False):
        v = np.array([getattr(r, c) for c in cols], float)
        if not np.isnan(v).any():
            out[(str(r.patient), int(r.lesion))] = v
    return out


def load_inputs(args):
    split = json.load(open(f"{args.data}/data_split.json"))
    patients = split[args.split]
    inputs = f"{args.data}/inputsTr"

    lm = pd.read_csv(args.landmarks)
    if "landmark_x" not in lm.columns:                       # landmark_estimate.py output: k5 = the landmark estimate
        lm = lm.rename(columns={f"k5_{a}": f"landmark_{a}" for a in "xyz"})
    landmark = lookup(lm, ["landmark_x", "landmark_y", "landmark_z"])

    sam = pd.read_csv(args.sam).rename(columns={"lesion_id": "lesion"})
    sam = sam[pd.to_numeric(sam.err_lesionlocator_mm, errors="coerce").notna()]   # SAM's error is stored in this column
    sam_pred = lookup(sam, ["pred_x", "pred_y", "pred_z"])

    crops = pd.read_csv(args.crops)
    has_crop = {(str(p), int(l)) for p, l in zip(crops.patient, crops.lesion)}

    full = None
    if args.full and os.path.exists(args.full):
        f = pd.read_csv(args.full).rename(columns={"lesion_id": "lesion"})
        f["lesion"] = f["lesion"].astype(int)
        f["found"] = pd.to_numeric(f.pred_voxels, errors="coerce").fillna(0) > 0
        full = {k: v for k, v in lookup(f[f.found], ["pred_x", "pred_y", "pred_z"]).items()}
        full_ran = {(str(p), int(l)) for p, l in zip(f.patient, f.lesion)}

    rows, not_run = [], []
    for pid in patients:
        for r in csv.DictReader(open(f"{inputs}/{pid}.csv")):
            if (r.get("topology_class") or "").strip().upper() not in SCORABLE:
                continue
            cog_bl, cog_fu = xyz(r.get("cog_bl")), xyz(r.get("cog_fu"))
            if cog_bl is None or cog_fu is None:
                continue
            lid = int(float(r["lesion_id"]))
            bl_id = img_id(r.get("img_id_bl")); fu_id = img_id(r.get("img_id_fu"), bl_id)
            bl_scan, fu_scan = f"BL_img_{bl_id:02d}", f"FU_img_{fu_id:02d}"
            key = (pid, lid)
            rec = dict(patient=pid, lesion=lid, lesion_type=r["lesion_type"].strip(),
                       topology=r["topology_class"].strip().upper(), bl_scan=bl_scan, fu_scan=fu_scan,
                       lung=r["lesion_type"].strip() == "Lung",
                       cog_bl=to_mm(f"{inputs}/{pid}_{bl_scan}.nii.gz", cog_bl),
                       truth=to_mm(f"{inputs}/{pid}_{fu_scan}.nii.gz", cog_fu),     # ERRORS ONLY
                       landmark=landmark.get(key), sam=sam_pred.get(key), crop=None, crop_status="no crop")
            merged = (r.get("merged_into") or "").strip()
            rec["gt_label"] = int(float(merged)) if rec["topology"] == "MERGING" and merged else lid
            rec["gt_file"] = f"{args.data}/targetsTr/{pid}_{fu_scan.replace('_img_', '_mask_')}.nii.gz"
            rec["crop_file"] = rec["full_file"] = None
            if key in has_crop:
                folder = os.path.join(args.ll_crops, f"{pid}_L{lid}")
                status, centre, _ = ll_centre(folder)
                rec["crop_status"], rec["crop"] = status, centre
                files = sorted(glob.glob(os.path.join(folder, "*_lesion_*.nii.gz")))
                rec["crop_file"] = files[0] if files else None
                if status == "not run":
                    not_run.append(key)
            if full is not None:
                rec["full"] = full.get(key)
                rec["full_status"] = "found" if key in full else ("empty" if key in full_ran else "not run")
                ff = os.path.join(os.path.dirname(os.path.dirname(args.full)), pid,
                                  f"{pid}_{fu_scan}_lesion_{lid}.nii.gz")
                rec["full_file"] = ff if os.path.exists(ff) else None
            rows.append(rec)
    return rows, not_run, full is not None


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------
def group_median_move(rows, i, pred, key_of):
    """median movement (pred - cog_bl) of the OTHER lesions in the same patient + scan pair that have a prediction"""
    moves = [pred[j] - rows[j]["cog_bl"] for j in key_of[i] if j != i and pred[j] is not None]
    return (np.median(moves, axis=0), len(moves)) if moves else (None, 0)


def run_pipeline(rows, consensus=True):
    n = len(rows)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["patient"], r["bl_scan"], r["fu_scan"]), []).append(i)
    key_of = {i: groups[(r["patient"], r["bl_scan"], r["fu_scan"])] for i, r in enumerate(rows)}

    # steps 1-2 (+ rules a, b): the prediction before the consensus check
    base, source = [None] * n, [""] * n
    for i, r in enumerate(rows):
        if r["lung"]:
            if r["sam"] is not None:       base[i], source[i] = r["sam"], "SAM"
            elif r["landmark"] is not None: base[i], source[i] = r["landmark"], "landmark (SAM failed)"
        else:
            if r["crop_status"] == "found": base[i], source[i] = r["crop"], "LL crop"
            elif r["landmark"] is not None:
                base[i], source[i] = r["landmark"], ("landmark (LL empty)" if r["crop_status"] == "empty"
                                                     else "landmark (no crop)")

    # step 3: consensus check on LL crop predictions
    final, final_source, dev = list(base), list(source), [np.nan] * n
    for i, r in enumerate(rows):
        if not consensus or source[i] != "LL crop":
            continue
        md, k = group_median_move(rows, i, base, key_of)
        if k < MIN_OTHERS:
            continue
        dev[i] = float(np.linalg.norm((base[i] - r["cog_bl"]) - md))
        if dev[i] > CONS_MM:
            final[i], final_source[i] = r["landmark"], "landmark (consensus rejected LL)"

    # rule c: no prediction yet -> cog_bl + median movement of the other lesions in the scan pair
    for i, r in enumerate(rows):
        if final[i] is None:
            md, k = group_median_move(rows, i, final, key_of)
            if k >= 1:
                final[i], final_source[i] = r["cog_bl"] + md, "cog_bl + patient median movement"
            else:
                final_source[i] = "NO PREDICTION"
    return base, source, final, final_source, dev


# ---------------------------------------------------------------------------
# Metrics and bootstrap
# ---------------------------------------------------------------------------
def errors(rows, preds):
    return np.array([np.nan if p is None else float(np.linalg.norm(p - r["truth"])) for r, p in zip(rows, preds)])


_gt = {}
def gt_mask(path):
    """the ground-truth FU mask image and the voxel count of every label in it (read once per scan)"""
    if path not in _gt:
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img)
        _gt[path] = (img, np.bincount(arr.ravel().astype(np.int64)))
    return _gt[path]


def dice(pred_file, r):
    """Dice of a predicted FU mask (crop or whole scan) with the true FU lesion.
    No mask file or an empty mask -> 0. NaN only when the true lesion is missing from targetsTr."""
    if not os.path.exists(r["gt_file"]):
        return np.nan
    gt_img, counts = gt_mask(r["gt_file"])
    n_true = int(counts[r["gt_label"]]) if r["gt_label"] < len(counts) else 0
    if n_true == 0:
        return np.nan
    if pred_file is None:
        return 0.0
    pred = sitk.ReadImage(pred_file)
    p = sitk.GetArrayFromImage(pred) > 0                 # a copy, never a view of a temporary image
    n_pred = int(p.sum())
    if n_pred == 0:
        return 0.0
    # the true mask on the prediction's grid (a crop is a sub-grid of the FU scan, so this is exact);
    # the true lesion's full size comes from the whole scan, so parts outside the crop still count
    gt_on_pred = sitk.Resample(gt_img, pred, sitk.Transform(), sitk.sitkNearestNeighbor, 0, gt_img.GetPixelID())
    t = sitk.GetArrayFromImage(gt_on_pred) == r["gt_label"]
    return 2.0 * int((p & t).sum()) / (n_pred + n_true)


def dice_summary(d, patients, n_boot, seed):
    """mean / median Dice, 95% CI of the mean (patient-level bootstrap), mean over non-empty masks"""
    ok = ~np.isnan(d)
    d, patients = d[ok], patients[ok]
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    pids = np.array(sorted(set(patients)))
    idx_of = {p: np.where(patients == p)[0] for p in pids}
    boot = [d[np.concatenate([idx_of[p] for p in rng.choice(pids, len(pids), replace=True)])].mean()
            for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nz = d[d > 0]
    return dict(n=len(d), mean=d.mean(), ci_lo=lo, ci_hi=hi, median=np.median(d),
                **{"zero (no or empty mask)": int((d == 0).sum())},
                **{"mean over non-empty masks": nz.mean() if len(nz) else np.nan})


def metrics(err):
    """missing predictions (NaN) count as misses in CPM and are left out of mean / median"""
    ok = err[~np.isnan(err)]
    m = {"n": len(err), "no pred": int(np.isnan(err).sum()),
         "mean": ok.mean() if len(ok) else np.nan, "median": np.median(ok) if len(ok) else np.nan}
    for t in CPM:
        m[f"CPM@{t}"] = 100.0 * np.sum(ok <= t) / len(err) if len(err) else np.nan
    m[">50mm"] = int(np.sum(ok > 50))
    return m


def bootstrap(errs_by_row, patients, n_boot, seed):
    """95% CI per row and metric, resampling PATIENTS (all their lesions together), the same resamples for every row"""
    rng = np.random.default_rng(seed)
    pids = np.array(sorted(set(patients)))
    idx_of = {p: np.where(patients == p)[0] for p in pids}
    keys = ["mean", "median"] + [f"CPM@{t}" for t in CPM]
    draws = {name: {k: [] for k in keys} for name in errs_by_row}
    for _ in range(n_boot):
        idx = np.concatenate([idx_of[p] for p in rng.choice(pids, size=len(pids), replace=True)])
        for name, e in errs_by_row.items():
            m = metrics(e[idx])
            for k in keys:
                draws[name][k].append(m[k])
    return {name: {k: np.nanpercentile(v, [2.5, 97.5]) for k, v in d.items()} for name, d in draws.items()}, draws


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/ML_project/work/data/Longitudinal_CT"))
    ap.add_argument("--landmarks"); ap.add_argument("--crops"); ap.add_argument("--ll-crops")
    ap.add_argument("--sam"); ap.add_argument("--full", help="LL full-scan per_lesion.csv (optional comparison row)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="score even if some LL crop jobs have not run (they then count as empty)")
    args = ap.parse_args()
    d = DEFAULTS[args.split]
    args.landmarks = args.landmarks or d[0]; args.crops = args.crops or d[1]; args.ll_crops = args.ll_crops or d[2]
    args.sam = args.sam or d[3]; args.full = args.full if args.full is not None else d[4]
    out = args.out or f"{W2}/results/final_{args.split}"
    os.makedirs(out, exist_ok=True)

    rows, not_run, have_full = load_inputs(args)
    if not_run and not args.allow_incomplete:
        sys.exit(f"{len(not_run)} lesions have a crop but no LesionLocator output yet (e.g. {not_run[:3]}). "
                 f"Finish the ll_crops job first (or pass --allow-incomplete for a preview).")
    base, source, final, final_source, dev = run_pipeline(rows)

    # comparison rows, each with the same last-resort rule (d) as everything else: missing = no prediction
    lm = [r["landmark"] for r in rows]
    crop_lm = [r["crop"] if r["crop_status"] == "found" else r["landmark"] for r in rows]
    route = run_pipeline(rows, consensus=False)[2]          # identical to FINAL except the consensus check
    table_rows = {"Landmark estimate": errors(rows, lm),
                  "SAM": errors(rows, [r["sam"] for r in rows])}
    if have_full:
        table_rows["LL full scan + landmark"] = errors(rows, [r["full"] if r["full"] is not None else r["landmark"]
                                                             for r in rows])
    table_rows["LL patch crop + landmark"] = errors(rows, crop_lm)
    table_rows["Route: lung->SAM, other->LL crop+landmark"] = errors(rows, route)
    table_rows["FINAL: route + consensus check"] = errors(rows, final)

    patients = np.array([r["patient"] for r in rows])
    ci, draws = bootstrap(table_rows, patients, args.boot, args.seed)

    lines = [f"split '{args.split}': {len(rows)} scorable lesions in {len(set(patients))} patients "
             f"({sum(r['lung'] for r in rows)} lung, {sum(not r['lung'] for r in rows)} other)",
             f"inputs: landmarks {args.landmarks}\n        crops {args.crops}\n        LL crop results {args.ll_crops}"
             f"\n        SAM {args.sam}\n        LL full scan {args.full if have_full else '(not given)'}",
             f"bootstrap: {args.boot} resamples of patients, seed {args.seed}"]
    if not_run:
        lines.append(f"!! PREVIEW: {len(not_run)} lesions not run yet, counted as empty")

    t = pd.DataFrame([{"method": k, **metrics(e)} for k, e in table_rows.items()])
    lines.append("\n=== All lesions (point estimates) ===\n" + t.round(1).to_string(index=False))

    ci_lines = []
    for name in table_rows:
        c = ci[name]
        ci_lines.append(f"{name:<45}" + "  ".join(f"{k} [{c[k][0]:.1f}, {c[k][1]:.1f}]"
                                                   for k in ["mean", "median", "CPM@10", "CPM@20"]))
    lines.append("\n=== 95% CI (patient-level bootstrap) ===\n" + "\n".join(ci_lines))

    # paired differences: FINAL minus each comparison row, on the same resamples
    fin = draws["FINAL: route + consensus check"]
    diff = []
    for name in table_rows:
        if name.startswith("FINAL"):
            continue
        for k in ("mean", "CPM@20"):
            dd = np.array(fin[k]) - np.array(draws[name][k])
            point = metrics(table_rows["FINAL: route + consensus check"])[k] - metrics(table_rows[name])[k]
            lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            diff.append(f"FINAL - {name:<42} {k:<7} {point:+7.1f}  [{lo:+.1f}, {hi:+.1f}]"
                        + ("" if lo <= 0 <= hi else "   (CI excludes 0)"))
    lines.append("\n=== FINAL minus other rows (paired bootstrap; negative mean / positive CPM = FINAL better) ===\n"
                 + "\n".join(diff))

    # breakdowns of the FINAL row
    fe = table_rows["FINAL: route + consensus check"]
    lung = np.array([r["lung"] for r in rows])
    t2 = pd.DataFrame([{"lesions": "lung", **metrics(fe[lung])}, {"lesions": "other", **metrics(fe[~lung])}])
    lines.append("\n=== FINAL by lesion group ===\n" + t2.round(1).to_string(index=False))
    src = pd.Series(final_source).value_counts()
    lines.append("\n=== Where the FINAL prediction came from ===\n" + src.to_string())
    lines.append(f"\nconsensus check possible for {int(np.sum(~np.isnan(dev)))} of "
                 f"{sum(s == 'LL crop' for s in source)} LL crop predictions; rejected "
                 f"{sum(s.startswith('landmark (consensus') for s in final_source)}")

    # Dice: only LesionLocator gives a mask. FINAL keeps LL's mask where its answer is LL's (non-lung, not
    # replaced); where the landmark estimate replaced it there is no mask (Dice 0). Lung lesions -> SAM -> no mask.
    print(f"computing Dice for {len(rows)} lesions ...", flush=True)
    d_crop = np.array([dice(r["crop_file"], r) for r in rows])
    d_final = np.array([dice(r["crop_file"], r) if final_source[i] == "LL crop" else
                        (dice(None, r) if not r["lung"] else np.nan) for i, r in enumerate(rows)])
    d_full = np.array([dice(r["full_file"], r) for r in rows]) if have_full else None
    dl = []
    for name, d, sel in [("LL patch crop, all lesions", d_crop, np.ones(len(rows), bool)),
                         ("LL patch crop, non-lung", d_crop, ~lung),
                         ("LL full scan, all lesions", d_full, np.ones(len(rows), bool)),
                         ("LL full scan, non-lung", d_full, ~lung),
                         ("FINAL, non-lung", d_final, ~lung)]:
        if d is None:
            continue
        m = dice_summary(d[sel], patients[sel], args.boot, args.seed)
        if m:
            dl.append({"masks": name, **m})
    n_missing = int(np.sum(np.isnan(d_crop)))
    lines.append("\n=== Dice with the true FU lesion (no or empty mask = 0; CI = patient-level bootstrap of the mean) ===\n"
                 + pd.DataFrame(dl).round(3).to_string(index=False)
                 + "\nFINAL: LL's mask where the final answer is LL's, else 0 (landmark answers have no mask); "
                   "lung lesions go to SAM, which gives no mask."
                 + (f"\n!! true lesion not found in targetsTr for {n_missing} lesions (left out)" if n_missing else ""))

    text = "\n".join(lines)
    print(text)
    open(os.path.join(out, "summary.txt"), "w").write(text + "\n")

    per = []
    for i, r in enumerate(rows):
        rec = {k: r[k] for k in ("patient", "lesion", "lesion_type", "topology", "bl_scan", "fu_scan", "crop_status")}
        rec.update(source_before_consensus=source[i], final_source=final_source[i], consensus_dev_mm=dev[i])
        for a, v in zip("xyz", final[i] if final[i] is not None else [np.nan] * 3):
            rec[f"final_{a}"] = v
        for name, e in table_rows.items():
            rec[f"err | {name}"] = e[i]
        rec["dice | LL patch crop"] = d_crop[i]
        rec["dice | FINAL"] = d_final[i]
        if have_full:
            rec["dice | LL full scan"] = d_full[i]
        per.append(rec)
    pd.DataFrame(per).to_csv(os.path.join(out, "per_lesion.csv"), index=False)
    print(f"\nwritten: {out}/summary.txt, {out}/per_lesion.csv")


if __name__ == "__main__":
    main()