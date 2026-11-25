"""How far is the baseline lesion position (physical mm) from the true follow-up position?
Decides whether a 192 mm crop centred on cog_bl contains the truth without any registration."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("DATA_DIR", os.path.expanduser("~/Longitudinal_CT"))
import extract_patches_v3 as ep

pids = [l.split()[0] for l in open(sys.argv[1]) if l.strip()][: int(sys.argv[2])]
d, dp = [], []
for pid in pids:
    try:
        df, affine = ep.lesion_list(pid)
    except Exception as e:
        print("skip", pid, e); continue
    for _, r in df.iterrows():
        bl = ep.read_header(ep.ct_path(pid, "BL", r["img_id_bl"]))
        fu = ep.read_header(ep.ct_path(pid, "FU", r["img_id_fu"]))
        p_bl = ep.vox_to_mm(bl, ep.parse_xyz(r["cog_bl"]))
        p_true = ep.vox_to_mm(fu, ep.parse_xyz(r["cog_fu"]))
        d.append(p_true - p_bl)
        pi, _ = ep.initial_estimate_mm(r, fu, affine)
        dp.append(np.nan if pi is None else np.linalg.norm(pi - p_true))
d = np.array(d); dp = np.array(dp)
dist = np.linalg.norm(d, axis=1)
print(f"{len(d)} lesions from {len(pids)} patients")
print("|true - cog_bl| in physical mm, percentiles 50/75/90/95/99:", np.percentile(dist, [50, 75, 90, 95, 99]).round(1))
print("per-axis |dx|,|dy|,|dz| median:", np.median(np.abs(d), axis=0).round(1))
print("share with truth inside +-93 mm of cog_bl (192 crop), all axes:", round(float((np.abs(d) <= 93).all(1).mean()) * 100, 1), "%")
print("initial-estimate error (cog_propagated), median / mean:", round(float(np.nanmedian(dp)), 1), "/", round(float(np.nanmean(dp)), 1))
