#!/usr/bin/env python
"""
Step 1, no GPU: compare SAM's existing predictions with Oskar's landmark boxes.

Reads SAM's per_lesion.csv from tools/sam_batch.py (its err_lesionlocator_mm / pred_* columns are SAM's,
see that script's header) and Oskar's lesions_eval.csv. Both use FU world mm.

Setups:
  SAM                      SAM's best match anywhere in the scan
  landmark                 Oskar's landmark estimate
  SAM if inside box        SAM, but the landmark estimate when SAM's point is outside Oskar's box

Usage: python sam_vs_box.py [--split val]
"""
import argparse
import os

import numpy as np
import pandas as pd

HOME = os.path.expanduser("~/ML_project")


def metrics(err):
    err = np.asarray(err, float)
    err = err[~np.isnan(err)]
    return {"n": len(err), "mean": err.mean(), "median": np.median(err), "CPM@5": 100 * (err <= 5).mean(),
            "CPM@10": 100 * (err <= 10).mean(), "CPM@20": 100 * (err <= 20).mean(), ">50mm": int((err > 50).sum())}


def table(d, title):
    rows = [{"setup": "SAM", **metrics(d.err_sam)},
            {"setup": "landmark", **metrics(d.landmark_err)},
            {"setup": "SAM if inside box, else landmark", **metrics(np.where(d.sam_in_box, d.err_sam, d.landmark_err))}]
    return f"\n=== {title} ({len(d)} lesions) ===\n" + pd.DataFrame(rows).round(1).to_string(index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sam", default=None, help=f"default: {HOME}/sam/results_sam/<split>/per_lesion.csv")
    ap.add_argument("--boxes", default=f"{HOME}/work_v02/p12_longitudinal_cancer_tracking/landmark_box/output/lesions_eval.csv")
    args = ap.parse_args()

    s = pd.read_csv(args.sam or f"{HOME}/sam/results_sam/{args.split}/per_lesion.csv")
    s = s.rename(columns={"lesion_id": "lesion"})
    s["lesion"] = s["lesion"].astype(int)
    b = pd.read_csv(args.boxes)
    b = b[b.split == args.split]
    d = s.merge(b, on=["patient", "lesion"], how="inner", suffixes=("", "_box"))
    d = d[d.err_lesionlocator_mm.notna()]
    d["err_sam"] = d.err_lesionlocator_mm.astype(float)

    # both files must describe the same true position, otherwise coordinates do not match
    gap = np.linalg.norm(d[["true_x", "true_y", "true_z"]].to_numpy(float)
                         - d[["cog_fu_x", "cog_fu_y", "cog_fu_z"]].to_numpy(float), axis=1)
    print(f"SAM rows {len(s)}, Oskar val rows {len(b)}, matched {len(d)}")
    print(f"coordinate check: true FU centre in both files differs by max {gap.max():.3f} mm (should be ~0)")
    if gap.max() > 1:
        print("!! the two files do not use the same coordinates - stop and check before reading the tables")

    p = d[["pred_x", "pred_y", "pred_z"]].to_numpy(float)
    lo = d[["box_lo_x", "box_lo_y", "box_lo_z"]].to_numpy(float)
    hi = d[["box_hi_x", "box_hi_y", "box_hi_z"]].to_numpy(float)
    d["sam_in_box"] = np.all((p >= lo) & (p <= hi), axis=1)

    out = d[~d.sam_in_box]
    print(f"\nSAM point outside Oskar's box: {len(out)} of {len(d)} lesions"
          f" | their SAM error: median {out.err_sam.median():.1f} mm, >50 mm: {int((out.err_sam > 50).sum())}")
    print(f"SAM errors > 50 mm overall: {int((d.err_sam > 50).sum())}, of which outside the box: "
          f"{int(((d.err_sam > 50) & ~d.sam_in_box).sum())}")

    print(table(d, "all lesions"))
    lung = d.lesion_type.astype(str).str.strip().eq("Lung")
    print(table(d[lung], "lung"))
    print(table(d[~lung], "non-lung"))


if __name__ == "__main__":
    main()
