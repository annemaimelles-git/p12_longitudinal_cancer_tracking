"""Is (true FU position - BL position) roughly constant within a patient? Diagnostic only (uses labels)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("DATA_DIR", os.path.expanduser("~/Longitudinal_CT"))
import extract_patches_v3 as ep

pids = [l.split()[0] for l in open(sys.argv[1]) if l.strip()][: int(sys.argv[2])]
res, n_pat = [], 0
for pid in pids:
    try:
        df, _ = ep.lesion_list(pid)
    except Exception as e:
        print("skip", pid, e); continue
    d = []
    for _, r in df.iterrows():
        bl = ep.read_header(ep.ct_path(pid, "BL", r["img_id_bl"]))
        fu = ep.read_header(ep.ct_path(pid, "FU", r["img_id_fu"]))
        d.append(ep.vox_to_mm(fu, ep.parse_xyz(r["cog_fu"])) - ep.vox_to_mm(bl, ep.parse_xyz(r["cog_bl"])))
    d = np.array(d)
    if len(d) >= 4:                       # patients with several lesions only
        res.append(d - np.median(d, axis=0)); n_pat += 1
res = np.vstack(res)
print(f"{len(res)} lesions from {n_pat} patients (>=4 lesions each)")
print("|residual after removing the patient's own median offset| percentiles 50/75/90/95/99 (mm):")
for k, name in enumerate("xyz"):
    print(f"  {name}:", np.percentile(np.abs(res[:, k]), [50, 75, 90, 95, 99]).round(1))
print("share within +-93 mm on all axes:", round(float((np.abs(res) <= 93).all(1).mean()) * 100, 1), "%")
