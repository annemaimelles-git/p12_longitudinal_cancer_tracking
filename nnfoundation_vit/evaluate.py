"""Label-free lesion localisation with frozen nnFoundationViT, scored against cog_fu.
Per patient and (BL image, FU image) pair:
  1. header shift = centre(FU) - centre(BL)
  2. every lesion: ViT peak in a 192 mm crop at cog_bl + header shift -> displacement estimate
  3. patient shift S = median displacement over that scan pair's lesions (no labels)
  4. every lesion: re-crop at cog_bl + S, ViT peak inside a +-32 mm cube, soft-argmax refinement
Usage: python evaluate.py <patients_file> <out_name> [--start 0] [--n-patients 30] [--temp 0.02]"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import SimpleITK as sitk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("DATA_DIR", os.path.expanduser("~/Longitudinal_CT"))
import extract_patches_v3 as ep
from vit_features import load_encoder, tokens

N, TOK, G, SHIFT, Q = 192, 8, 24, 3.0, 12


def centre_mm(g):
    return ep.vox_to_mm(g, (np.array(g.GetSize()) - 1) / 2)


def stats(img):
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    return float(a.mean()), float(a.std())


def crop(img, centre, mean, std):
    arr = ep.resample_cube(img, np.asarray(centre) - SHIFT, N)
    return ((arr - mean) / std).astype(np.float32)


def token_centres_mm(centre):
    o = np.arange(G) * TOK + (TOK - 1) / 2 - N // 2
    oz, oy, ox = np.meshgrid(o, o, o, indexing="ij")
    base = np.asarray(centre) - SHIFT
    return np.stack([base[0] + ox, base[1] + oy, base[2] + oz], -1)


def sim_map(model, img, centre, st, q):
    f = tokens(model, crop(img, centre, *st))
    return (F.normalize(f, dim=-1) @ q).cpu().numpy(), token_centres_mm(centre)


def peak(sim, cen, mask=None):
    s = sim if mask is None else np.where(mask, sim, -9.0)
    i = np.unravel_index(int(s.argmax()), s.shape)
    return i, cen[i]


def soft_peak(sim, cen, i, temp):
    sl = tuple(slice(max(k - 1, 0), k + 2) for k in i)
    w = np.exp((sim[sl] - sim[i]) / temp).reshape(-1)
    return (cen[sl].reshape(-1, 3) * w[:, None]).sum(0) / w.sum()


def metrics(e):
    d = np.linalg.norm(e, axis=1); a = np.abs(e)
    return {"mean": d.mean(), "median": np.median(d), "MEDx": np.median(a[:, 0]), "MEDy": np.median(a[:, 1]),
            "MEDz": np.median(a[:, 2]), "CPM@5": (d <= 5).mean() * 100, "CPM@10": (d <= 10).mean() * 100,
            "CPM@20": (d <= 20).mean() * 100}


ap = argparse.ArgumentParser()
ap.add_argument("patients_file"); ap.add_argument("out_name")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n-patients", type=int, default=30)
ap.add_argument("--temp", type=float, default=0.02)
a = ap.parse_args()
pids = [l.split()[0] for l in open(a.patients_file) if l.strip()][a.start:a.start + a.n_patients]
out = os.path.expanduser(f"~/nnfoundation/results/{a.out_name}"); os.makedirs(out, exist_ok=True)
model = load_encoder()

rows = []
for n_done, pid in enumerate(pids, 1):
    try:
        df, affine = ep.lesion_list(pid)
    except Exception as e:
        print("skip", pid, e, flush=True); continue
    for (ib, jf), grp in df.groupby(["img_id_bl", "img_id_fu"]):
        bl = sitk.ReadImage(ep.ct_path(pid, "BL", ib)); fu = sitk.ReadImage(ep.ct_path(pid, "FU", jf))
        sb, sf = stats(bl), stats(fu)
        shift0 = centre_mm(fu) - centre_mm(bl)
        recs = []
        for _, r in grp.iterrows():
            p_bl = ep.vox_to_mm(bl, ep.parse_xyz(r["cog_bl"]))
            q = F.normalize(tokens(model, crop(bl, p_bl, *sb))[Q, Q, Q], dim=0)
            s0, cen0 = sim_map(model, fu, p_bl + shift0, sf, q)
            _, p0 = peak(s0, cen0)
            recs.append((r, p_bl, q, p0 - p_bl))
        V = np.array([x[3] for x in recs])
        S = np.median(V, axis=0)
        agree = float((np.linalg.norm(V - S, axis=1) <= 30).mean())   # label-free confidence of the shift
        for r, p_bl, q, _ in recs:
            c1 = p_bl + S
            s1, cen1 = sim_map(model, fu, c1, sf, q)
            cube = np.abs(cen1 - c1).max(-1) <= 32
            i1, p_tok = peak(s1, cen1, cube)
            p_soft = soft_peak(s1, cen1, i1, a.temp)
            p_true = ep.vox_to_mm(fu, ep.parse_xyz(r["cog_fu"]))
            p_prop, _ = ep.initial_estimate_mm(r, fu, affine)
            d = dict(pid=pid, lesion=r["lesion_id"], type=r["lesion_type"], topology=r["topology_class"],
                     n_group=len(recs), agree=agree, sim=float(s1[i1]))
            for name, p in [("true", p_true), ("header", p_bl + shift0), ("consensus", c1), ("tok", p_tok),
                            ("soft", p_soft), ("prop", p_prop if p_prop is not None else [np.nan] * 3)]:
                for k, v in zip("xyz", p):
                    d[f"{name}_{k}"] = float(v)
            rows.append(d)
    print(f"[{n_done}/{len(pids)}] {pid} done ({len(rows)} lesions so far)", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{out}/per_lesion.csv", index=False)


def err(S, m):
    return S[[f"{m}_{k}" for k in "xyz"]].values - S[[f"true_{k}" for k in "xyz"]].values


methods = [("header shift only", "header"), ("patient shift only (ViT consensus)", "consensus"),
           ("ViT token peak", "tok"), ("ViT soft-peak", "soft")]
cols = ["mean", "median", "MEDx", "MEDy", "MEDz", "CPM@5", "CPM@10", "CPM@20"]
lines = []


def table(title, S, with_prop=False):
    lines.append(f"\n{title}  (n={len(S)})")
    lines.append(f"{'method':38s}" + "".join(f"{c:>8s}" for c in cols))
    for name, m in methods + ([("cog_propagated (NOT clinical)", "prop")] if with_prop else []):
        d = metrics(err(S, m))
        lines.append(f"{name:38s}" + "".join(f"{d[c]:8.2f}" for c in cols))


table("ALL lesions", R)
table("Only lesions that have cog_propagated (same lesions, fair comparison)", R.dropna(subset=["prop_x"]), True)
table("Patients/scan pairs with <=3 lesions", R[R.n_group <= 3])
table("Patients/scan pairs with >=4 lesions", R[R.n_group >= 4])
table("Low shift agreement (<50% of lesions agree)", R[R.agree < 0.5]) if (R.agree < 0.5).any() else None
txt = "\n".join(lines)
print(txt)
open(f"{out}/summary.txt", "w").write(txt)
