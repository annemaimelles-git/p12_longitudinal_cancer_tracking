"""Can a label-free guess of the BL->FU shift put the true lesion inside a 192 mm crop?
For each lesion: distance between the true FU position and (cog_bl + candidate shift)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("DATA_DIR", os.path.expanduser("~/Longitudinal_CT"))
import extract_patches_v3 as ep


def centre_mm(g):
    return ep.vox_to_mm(g, (np.array(g.GetSize()) - 1) / 2)


pids = [l.split()[0] for l in open(sys.argv[1]) if l.strip()][: int(sys.argv[2])]
err = {"none (cog_bl)": [], "origin diff": [], "centre diff": [], "leave-one-out median (oracle)": []}
for pid in pids:
    try:
        df, _ = ep.lesion_list(pid)
    except Exception as e:
        print("skip", pid, e); continue
    rows = []
    for _, r in df.iterrows():
        bl = ep.read_header(ep.ct_path(pid, "BL", r["img_id_bl"]))
        fu = ep.read_header(ep.ct_path(pid, "FU", r["img_id_fu"]))
        d = ep.vox_to_mm(fu, ep.parse_xyz(r["cog_fu"])) - ep.vox_to_mm(bl, ep.parse_xyz(r["cog_bl"]))
        rows.append((d, np.array(fu.GetOrigin()) - np.array(bl.GetOrigin()), centre_mm(fu) - centre_mm(bl)))
    D = np.array([x[0] for x in rows])
    for i, (d, o, c) in enumerate(rows):
        err["none (cog_bl)"].append(np.abs(d))
        err["origin diff"].append(np.abs(d - o))
        err["centre diff"].append(np.abs(d - c))
        if len(D) >= 4:
            err["leave-one-out median (oracle)"].append(np.abs(d - np.median(np.delete(D, i, axis=0), axis=0)))
print(f"{'candidate shift':32s} {'n':>4s} {'med |err| x/y/z (mm)':>24s} {'in 192 crop':>12s} {'in 64 cube':>11s}")
for k, v in err.items():
    v = np.array(v)
    print(f"{k:32s} {len(v):4d} {str(np.median(v, axis=0).round(1)):>24s} "
          f"{(v <= 93).all(1).mean() * 100:11.1f}% {(v <= 32).all(1).mean() * 100:10.1f}%")
