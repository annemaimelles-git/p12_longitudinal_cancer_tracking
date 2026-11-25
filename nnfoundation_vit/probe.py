"""Does frozen nnFoundationViT carry lesion-matching signal? Run on TRAINING patients only.
Usage: python probe.py <patients_file> [--n-lesions 40]
Follow-up crop is centred on cog_propagated (diagnostic only, so it is comparable with the NCC rank test)."""
import argparse, os, sys, collections
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("DATA_DIR", os.path.expanduser("~/Longitudinal_CT"))
import extract_patches_v3 as ep
from vit_features import load_encoder, tokens_multi

N, TOK, G, SHIFT, Q = 192, 8, 24, 3.0, 12


def load(path, cache):
    if path not in cache:
        img = sitk.ReadImage(path)
        a = sitk.GetArrayFromImage(img).astype(np.float32)
        cache[path] = (img, float(a.mean()), float(a.std()))
    return cache[path]


def crop(img, centre_mm, mean, std):
    arr = ep.resample_cube(img, np.asarray(centre_mm) - SHIFT, N)
    return ((arr - mean) / std).astype(np.float32)


def token_centres_mm(centre_mm):
    o = np.arange(G) * TOK + (TOK - 1) / 2 - N // 2
    oz, oy, ox = np.meshgrid(o, o, o, indexing="ij")
    base = np.asarray(centre_mm) - SHIFT
    return np.stack([base[0] + ox, base[1] + oy, base[2] + oz], -1)


def sims(fb, ff, mask_tok):
    """All variants: {(pool, centred): (24,24,24) cosine map}. mask_tok: lesion voxels per token."""
    out = {}
    for centred in (False, True):
        b, f = fb, ff
        if centred:
            b = fb - fb.reshape(-1, fb.shape[-1]).mean(0)
            f = ff - ff.reshape(-1, ff.shape[-1]).mean(0)
        fn = F.normalize(f, dim=-1)
        for pool in ("token", "mask"):
            if pool == "mask" and mask_tok.sum() > 0:
                w = torch.from_numpy(mask_tok / mask_tok.sum()).float().cuda()
                q = (b * w[..., None]).sum((0, 1, 2))
            else:
                q = b[Q, Q, Q]
            out[(pool, centred)] = (fn @ F.normalize(q, dim=0)).cpu().numpy()
    return out


ap = argparse.ArgumentParser()
ap.add_argument("patients_file")
ap.add_argument("--n-lesions", type=int, default=40)
a = ap.parse_args()
pids = [l.split()[0] for l in open(a.patients_file) if l.strip()]
model = load_encoder()
res = collections.defaultdict(list)        # variant -> list of (rank_all, rank_cube or nan, argmax_err_cube)
n_done = 0
for pid in pids:
    if n_done >= a.n_lesions:
        break
    try:
        df, affine = ep.lesion_list(pid)
    except Exception as e:
        print("skip", pid, e); continue
    cache = {}
    for _, row in df.iterrows():
        if n_done >= a.n_lesions:
            break
        p_init, _ = ep.initial_estimate_mm(row, ep.read_header(ep.ct_path(pid, "FU", row["img_id_fu"])), affine)
        if p_init is None:
            continue
        bl, mb, sb = load(ep.ct_path(pid, "BL", row["img_id_bl"]), cache)
        fu, mf, sf = load(ep.ct_path(pid, "FU", row["img_id_fu"]), cache)
        p_bl = ep.vox_to_mm(bl, ep.parse_xyz(row["cog_bl"]))
        p_true = ep.vox_to_mm(fu, ep.parse_xyz(row["cog_fu"]))
        mp = ep.mask_path(pid, "BL", row["img_id_bl"])
        mask_tok = np.zeros((G, G, G), np.float32)
        if mp:
            m = ep.resample_cube(sitk.ReadImage(mp), np.asarray(p_bl) - SHIFT, N, is_mask=True) == int(row["lesion_id"])
            mask_tok = m.reshape(G, TOK, G, TOK, G, TOK).sum((1, 3, 5)).astype(np.float32)
        tb = tokens_multi(model, crop(bl, p_bl, mb, sb))
        tf = tokens_multi(model, crop(fu, p_init, mf, sf))
        cen = token_centres_mm(p_init)
        d_true = np.linalg.norm(cen - p_true, axis=-1)
        cube = np.abs(cen - p_init).max(-1) <= 32
        tt = np.unravel_index(d_true.argmin(), d_true.shape)
        if d_true[tt] > 7:                       # truth outside the 192 mm crop: skip
            continue
        for layer in tb:
            for var, s in sims(tb[layer], tf[layer], mask_tok).items():
                sc = np.where(cube, s, -9)
                res[(layer,) + var].append((
                    (s > s[tt]).sum(),
                    (sc > s[tt]).sum() if cube[tt] else np.nan,
                    d_true[np.unravel_index(sc.argmax(), s.shape)]))
        n_done += 1
        print(f"[{n_done}/{a.n_lesions}] {pid} lesion {row['lesion_id']} done", flush=True)

print(f"\n{n_done} lesions (training). Chance: top1% = 1%, top10% = 10%. NCC (4913 cands): top1% 50%, top10% 84.6%")
print(f"{'variant':28s} {'med rank':>9s} {'top1%':>6s} {'top10%':>7s} | in +-32mm cube: {'top1%':>6s} {'top10%':>7s} {'med err':>8s}")
lines = []
for k, v in res.items():
    v = np.array(v, dtype=float)
    ra, rc, e = v[:, 0], v[:, 1], v[:, 2]
    ok = ~np.isnan(rc)
    lines.append((np.mean(rc[ok] < 51) if ok.any() else 0,
                  f"{'/'.join(map(str, k)):28s} {np.median(ra):9.0f} {np.mean(ra < 138) * 100:5.0f}% {np.mean(ra < 1382) * 100:6.0f}% |"
                  f"{'':16s}{np.mean(rc[ok] < 5) * 100 if ok.any() else 0:5.0f}% {np.mean(rc[ok] < 51) * 100 if ok.any() else 0:6.0f}% {np.median(e[ok]) if ok.any() else np.nan:7.1f}"))
for _, l in sorted(lines, reverse=True):
    print(l)
