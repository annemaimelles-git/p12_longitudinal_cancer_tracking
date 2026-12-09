#!/usr/bin/env python
"""
Step 4: which lesions does the chosen box miss, and why?

A FAILURE is a lesion whose true FU centre (cog_fu) is outside its own adaptive box from Step 3
(columns box_lo_* / box_hi_* of lesions_eval.csv), plus the 10 largest 3D errors.
By default only TRAIN lesions are analysed (val is held out for the final check).

Everything is written to <out>/failures/:
1. failures.csv          one row per failure with all lesion columns and a LIKELY CAUSE (rules below)
2. failure_groups.csv/.md failure counts per group (patient, lesion type, organ, size, landmarks
                          nearby, distance to the nearest landmark, scan coverage, segmentation check),
                          next to the number of lesions in that group, so over-represented groups show
3. <cause>_<patient>_lesion<id>.png   one figure per failure (layout: lesion_figure.py)

Likely cause = the FIRST rule that applies, in this order:
  no_estimate        no structure was found in both scans, so there is no landmark estimate
  topology_change    lesion merged / split, so its FU centre is not the same lesion's centre
  coverage_mismatch  the estimate falls outside the FU scan, or the FU scan is < 80% the length of BL
  segmentation       TotalSegmentator disagrees between scans near the lesion: a structure used has a
                     FU/BL volume ratio > 1.5 (either way), or a structure usable in BL within 100 mm
                     is missing / cut off in FU
  few_landmarks      nearest common landmark > 50 mm away, or fewer than 2 within 50 mm
  local_motion       none of the above: the lesion moved differently from the nearby anatomy
                     (soft tissue, limbs, breathing, growth)

Usage:  python failure_analysis.py [--figures N] [--split train|val]
        python failure_analysis.py --split test --out <results>/test [--figures 1]
            (test lives in its own folder, made by landmark_estimate.py and box_coverage.py --apply)
        (all figures take a while: run it as a Slurm CPU job, see segment_anatomy.sh for the pattern)
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from lesion_figure import draw_lesion_figure, BLUE, AQUA   # the same figure layout as show_patients.py

RULES = {"A": "lesion width", "B": "neighbouring lesions", "S": "landmarks disagree", "C": "no landmark nearby"}
CAUSES = ["no_estimate", "topology_change", "coverage_mismatch", "segmentation", "few_landmarks", "local_motion"]


# ---------------------------------------------------------------------------
# Failures and their likely cause
# ---------------------------------------------------------------------------
def likely_cause(r):
    if np.isnan(r["landmark_err"]):
        return "no_estimate"
    if r["topology"] in ("MERGING", "SPLITTING"):
        return "topology_change"
    if (not r["est_in_fu_scan"]) or r["fu_bl_length_ratio"] < 0.8:
        return "coverage_mismatch"
    if r["vol_ratio_max"] > 1.5 or isinstance(r["missing_in_fu_near"], str) and r["missing_in_fu_near"]:
        return "segmentation"
    if r["nearest_mm"] > 50 or r["n_within_50mm"] < 2:
        return "few_landmarks"
    return "local_motion"


def group_table(df, fail):
    """Per grouping: lesions in the group, failures in the group, failure rate."""
    groups = {
        "lesion type": df["lesion_type"],
        "organ at lesion centre": df["organ_at_centre"].where(df["organ_at_centre"] != "none", "(no organ)"),
        "lesion size (BL)": pd.cut(df["volume_bl_ml"], [0, 0.5, 2, 10, np.inf],
                                   labels=["<0.5 ml", "0.5-2 ml", "2-10 ml", ">10 ml"]).astype(str),
        "landmarks within 50 mm": pd.cut(df["n_within_50mm"], [-1, 0, 2, 5, np.inf],
                                         labels=["0", "1-2", "3-5", ">5"]).astype(str),
        "nearest landmark": pd.cut(df["nearest_mm"], [0, 20, 50, 100, np.inf],
                                   labels=["<20 mm", "20-50 mm", "50-100 mm", ">100 mm"]).astype(str),
        "FU / BL scan length": pd.cut(df["fu_bl_length_ratio"], [0, 0.8, 1.25, np.inf],
                                      labels=["FU shorter (<0.8)", "similar", "FU longer (>1.25)"]).astype(str),
        "estimate inside FU scan": df["est_in_fu_scan"].map({True: "yes", False: "no"}),
        "segmentation check": pd.Series(np.where(
            (df["vol_ratio_max"] > 1.5) | (df["missing_in_fu_near"].fillna("") != ""),
            "BL/FU disagree near lesion", "consistent"), index=df.index),
        "topology": df["topology"],
        "split": df["split"],
    }
    rows = []
    for gname, values in groups.items():
        for value in sorted(values.unique(), key=str):
            m = values == value
            n, nf = int(m.sum()), int((m & fail).sum())
            rows.append(dict(grouping=gname, group=value, lesions=n, failures=nf,
                             failure_rate_pct=100.0 * nf / n if n else np.nan,
                             share_of_failures_pct=100.0 * nf / max(fail.sum(), 1)))
    # patients: are a few patients causing most failures?
    per_patient = df[fail].groupby("patient").size().sort_values(ascending=False)
    n_lesions = df.groupby("patient").size()
    for pid, nf in per_patient.head(10).items():
        rows.append(dict(grouping="patient (top 10)", group=pid, lesions=int(n_lesions[pid]), failures=int(nf),
                         failure_rate_pct=100.0 * nf / n_lesions[pid],
                         share_of_failures_pct=100.0 * nf / max(fail.sum(), 1)))
    return pd.DataFrame(rows), per_patient


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.expanduser("~/ML_project/work_v02/data/Longitudinal_CT"))
    ap.add_argument("--anatomy", default=os.path.expanduser("~/ML_project/work_v02/results/landmark_box/anatomy"))
    ap.add_argument("--out", default=os.path.expanduser("~/ML_project/work_v02/results/landmark_box"))
    ap.add_argument("--figures", type=int, default=None, help="draw only the N largest errors (default: all)")
    ap.add_argument("--only", nargs="+", default=None, metavar="PID:LESION", help="draw only these failures")
    ap.add_argument("--split", choices=["train", "val", "test"], default="train",
                    help="which patients to analyse (default train; val is held out for the final check)")
    args = ap.parse_args()
    out = Path(args.out)

    df = pd.read_csv(out / "lesions_eval.csv")
    df = df[df.split == args.split].reset_index(drop=True)
    if len(df) == 0:
        raise SystemExit(f"No {args.split} lesions in lesions_eval.csv (for val: run Steps 2 and 3 with val first).")
    # everything goes into failures/ (val into val/failures/, so val results never overwrite train ones;
    # test has its own --out folder, so its failures/ is already separate)
    res = (out / "val" if args.split == "val" else out) / "failures"
    res.mkdir(parents=True, exist_ok=True)
    # each lesion's own (adaptive) box from Step 3: corners box_lo_* / box_hi_*, and the rules that enlarged it
    lo = df[["box_lo_x", "box_lo_y", "box_lo_z"]].to_numpy(float)
    hi = df[["box_hi_x", "box_hi_y", "box_hi_z"]].to_numpy(float)
    settings = pd.read_csv(out / "box_choice.csv").set_index("setting")["value"]
    # scan coverage and segmentation checks for the chosen landmark variant
    df["est_in_fu_scan"] = (df.landmark_z >= df.fu_z_min) & (df.landmark_z <= df.fu_z_max)
    df["vol_ratio_max"] = df["landmark_volratio"]

    outside = ~df["inside_box"].astype(bool).to_numpy()
    top10 = df["landmark_err"].fillna(np.inf).rank(ascending=False, method="first") <= 10
    fail = pd.Series(outside | top10.to_numpy(), index=df.index)
    df["outside_box"] = outside
    df["top10_error"] = top10
    df["cause"] = df.apply(likely_cause, axis=1)

    failures = df[fail].sort_values("landmark_err", ascending=False, na_position="first")
    failures.to_csv(res / "failures.csv", index=False)
    groups, per_patient = group_table(df, fail)
    groups.to_csv(res / "failure_groups.csv", index=False)

    lines = [f"# Failure groups", "",
             f"Adaptive box from Step 3 (target {float(settings['target_coverage']):.0f}% on train). "
             f"Failures: {int(outside.sum())} outside the box + top-10 errors = {int(fail.sum())} of {len(df)} lesions.", "",
             "Likely cause (first rule that applies):", ""]
    for cause in CAUSES:
        n = int((failures.cause == cause).sum())
        lines.append(f"- {cause}: {n}")
    k = min(5, len(per_patient))
    lines += ["", f"Top {k} patients hold {100 * per_patient.head(k).sum() / max(fail.sum(), 1):.0f}% of the failures "
                  f"({df.patient.nunique()} patients in total).", "",
              "| grouping | group | lesions | failures | failure rate % | share of failures % |", "|---|---|---|---|---|---|"]
    lines += [f"| {g.grouping} | {g.group} | {g.lesions} | {g.failures} | {g.failure_rate_pct:.1f} | {g.share_of_failures_pct:.1f} |"
              for g in groups.itertuples()]
    (res / "failure_groups.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12 + len(CAUSES)]))

    # one figure per failure, named <cause>_<patient>_lesion<id>.png so the folder sorts by cause
    for old in res.glob("*.png"):                           # figures of an earlier run would mislead
        old.unlink()
    todo = failures.index if args.figures is None else failures.index[:args.figures]
    if args.only:
        wanted = {(p, int(l)) for p, l in (x.split(":") for x in args.only)}
        todo = [i for i in failures.index if (df.loc[i, "patient"], int(df.loc[i, "lesion"])) in wanted]
    for i in todo:
        r = df.loc[i]
        path = res / f"{r['cause']}_{r['patient']}_lesion{int(r['lesion'])}.png"
        xyz = lambda p: None if np.isnan(r[f"{p}_x"]) else r[[f"{p}_x", f"{p}_y", f"{p}_z"]].to_numpy(float)
        estimates = [dict(name=f"landmark estimate ({r['landmark_variant']})", centre=xyz("landmark"), colour=BLUE,
                          marker="D", err=[r[f"landmark_{c}"] for c in ("err", "dx", "dy", "dz")]),
                     dict(name="cog_propagated (reference)", centre=xyz("prop"), colour=AQUA, marker="o",
                          err=[r[f"prop_{c}"] for c in ("err", "dx", "dy", "dz")])]
        try:
            box = None if np.isnan(lo[i]).any() else (lo[i], hi[i])
            rules = [f"{x} ({name})" for x, name in RULES.items() if bool(r[f"rule_{x}"])]
            draw_lesion_figure(r, estimates, box, r["landmark_used"], args.data, args.anatomy, path,
                               cause=r["cause"], rules=rules)
            print(f"figure {path.name}: error {r['landmark_err']:.1f} mm", flush=True)
        except Exception as e:                              # one bad lesion must not stop the other figures
            print(f"figure {path.name}: FAILED ({e})", flush=True)


if __name__ == "__main__":
    main()
