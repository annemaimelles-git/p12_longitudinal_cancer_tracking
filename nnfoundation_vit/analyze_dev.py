import os
import numpy as np, pandas as pd
R = pd.read_csv(os.path.expanduser("~/nnfoundation/results/dev_train/per_lesion.csv"))
def e(m):
    return np.linalg.norm(R[[f"{m}_{k}" for k in "xyz"]].values - R[[f"true_{k}" for k in "xyz"]].values, axis=1)
R["err_header"], R["err_cons"], R["err_soft"] = e("header"), e("consensus"), e("soft")
g = R.groupby("pid").agg(n=("lesion", "size"), agree=("agree", "mean"), header=("err_header", "median"),
                         cons=("err_cons", "median"), soft=("err_soft", "median"))
print(g.sort_values("agree").round(1).to_string())
good = R[R.agree >= 0.5]
print(f"\nagree>=0.5: {len(good)} lesions from {good.pid.nunique()} patients")
print(good[["err_header", "err_cons", "err_soft"]].describe(percentiles=[.5, .75, .9]).round(1))
print("share of ALL lesions with header error > 93 mm on any axis:",
      round(float((np.abs(R[[f'header_{k}' for k in 'xyz']].values - R[[f'true_{k}' for k in 'xyz']].values) > 93).any(1).mean()) * 100, 1), "%")
