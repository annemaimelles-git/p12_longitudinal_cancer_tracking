"""Can ViT peaks vote on a per-patient BL->FU shift, without labels or registration?
Diagnostic on TRAINING patients (labels are used only to score). Leave-one-out per lesion.
Usage: python patient_shift.py <patients_file> [--n-patients 20]"""
import argparse, os, sys
import numpy as np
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


ap = argparse.ArgumentParser()
ap.add_argument("patients_file")
ap.add_argument("--n-patients", type=int, default=20)
a = ap.parse_args()
pids = [l.split()[0] for l in open(a.patients_file) if l.strip()]
model = load_encoder()

err = {k: [] for k in ["centre diff (header)", "ViT consensus (all)", "ViT consensus (top half by sim)",
                       "oracle (true, leave-one-out)"]}
n_pat = 0
for pid in pids:
    if n_pat >= a.n_patients:
        break
    try:
        df, _ = ep.lesion_list(pid)
    except Exception as e:
        print("skip", pid, e); continue
    if len(df) < 4:
        continue
    rows = list(df.iterrows())
    r0 = rows[0][1]
    bl = sitk.ReadImage(ep.ct_path(pid, "BL", r0["img_id_bl"]))
    fu = sitk.ReadImage(ep.ct_path(pid, "FU", r0["img_id_fu"]))
    if any(r["img_id_bl"] != r0["img_id_bl"] or r["img_id_fu"] != r0["img_id_fu"] for _, r in rows):
        print("skip", pid, "(lesions on different scans)"); continue
    sb, sf = stats(bl), stats(fu)
    shift0 = centre_mm(fu) - centre_mm(bl)
    d_true, d_vit, conf = [], [], []
    for _, r in rows:
        p_bl = ep.vox_to_mm(bl, ep.parse_xyz(r["cog_bl"]))
        p_tr = ep.vox_to_mm(fu, ep.parse_xyz(r["cog_fu"]))
        c0 = p_bl + shift0
        fb = tokens(model, crop(bl, p_bl, *sb))
        ff = tokens(model, crop(fu, c0, *sf))
        q = F.normalize(fb[Q, Q, Q], dim=0)
        s = (F.normalize(ff, dim=-1) @ q).cpu().numpy()
        b = np.unravel_index(s.argmax(), s.shape)
        d_true.append(p_tr - p_bl); d_vit.append(token_centres_mm(c0)[b] - p_bl); conf.append(float(s[b]))
    D, V, C = np.array(d_true), np.array(d_vit), np.array(conf)
    n_pat += 1
    for i in range(len(D)):
        o = np.arange(len(D)) != i
        keep = o & (C >= np.median(C[o]))
        err["centre diff (header)"].append(np.abs(D[i] - shift0))
        err["ViT consensus (all)"].append(np.abs(D[i] - np.median(V[o], axis=0)))
        err["ViT consensus (top half by sim)"].append(np.abs(D[i] - np.median(V[keep], axis=0)))
        err["oracle (true, leave-one-out)"].append(np.abs(D[i] - np.median(D[o], axis=0)))
    med = np.median(D, axis=0)
    print(f"[{n_pat}] {pid} ({len(D)} lesions): shift error header {np.linalg.norm(med - shift0):6.1f} mm | "
          f"ViT median {np.linalg.norm(med - np.median(V, axis=0)):6.1f} mm", flush=True)

print(f"\n{'shift source':34s} {'n':>4s} {'med |err| x/y/z (mm)':>24s} {'in 192 crop':>12s} {'in 64 cube':>11s}")
for k, v in err.items():
    v = np.array(v)
    print(f"{k:34s} {len(v):4d} {str(np.median(v, axis=0).round(1)):>24s} "
          f"{(v <= 93).all(1).mean() * 100:11.1f}% {(v <= 32).all(1).mean() * 100:10.1f}%")
