#!/usr/bin/env python
"""
Figures for chosen lesions (any split present in lesions_eval.csv), with each lesion's own adaptive
box from Step 3 and the rules that enlarged it. Layout: lesion_figure.py.

cog_fu is used only to measure the error and to place the slices; cog_propagated only for comparison.

Usage:  python show_patients.py --lesions 6a9aeddfc6:6 cedebb6e87:6
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from lesion_figure import draw_lesion_figure, BLUE, AQUA   # also sets the Lexend font

RULES = {"A": "lesion width", "B": "neighbouring lesions", "S": "landmarks disagree", "C": "no landmark nearby"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.expanduser("~/ML_project/work_v02/data/Longitudinal_CT"))
    ap.add_argument("--results", default=os.path.expanduser("~/ML_project/work_v02/results/landmark_box"))
    ap.add_argument("--lesions", nargs="+", required=True, metavar="PID:LESION")
    args = ap.parse_args()
    res = Path(args.results)
    out = res / "patient_checks"
    out.mkdir(exist_ok=True)

    df = pd.read_csv(res / "lesions_eval.csv")
    for item in args.lesions:
        pid, lid = item.split(":")
        r = df[(df.patient == pid) & (df.lesion == int(lid))].iloc[0]
        xyz = lambda p: None if np.isnan(r[f"{p}_x"]) else r[[f"{p}_x", f"{p}_y", f"{p}_z"]].to_numpy(float)
        estimates = [dict(name=f"landmark estimate ({r['landmark_variant']})", centre=xyz("landmark"), colour=BLUE,
                          marker="D", err=[r[f"landmark_{c}"] for c in ("err", "dx", "dy", "dz")]),
                     dict(name="cog_propagated (reference)", centre=xyz("prop"), colour=AQUA, marker="o",
                          err=[r[f"prop_{c}"] for c in ("err", "dx", "dy", "dz")])]
        lo = r[["box_lo_x", "box_lo_y", "box_lo_z"]].to_numpy(float)
        hi = r[["box_hi_x", "box_hi_y", "box_hi_z"]].to_numpy(float)
        rules = [f"{x} ({name})" for x, name in RULES.items() if bool(r[f"rule_{x}"])]
        draw_lesion_figure(r, estimates, None if np.isnan(lo).any() else (lo, hi), r["landmark_used"], args.data,
                           res / "anatomy", out / f"patient_{pid}_lesion{lid}.png", rules=rules,
                           note="Box = the lesion's own adaptive box from Step 3.")
        print(f"figure: patient_{pid}_lesion{lid}.png")


if __name__ == "__main__":
    main()
