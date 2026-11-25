"""One lesion: baseline query token vs all follow-up tokens (frozen nnFoundationViT).
Usage: python one_lesion.py <patient_id> <lesion_id> [--no-model]
--no-model uses random features: tests data/geometry code on the login node (results meaningless)."""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                       # repo root: extract_patches_v3.py
os.environ.setdefault("DATA_DIR", os.path.expanduser("~/Longitudinal_CT"))
import extract_patches_v3 as ep

N, TOK = 192, 8
G = N // TOK                                                    # 24 tokens per axis
SHIFT = 3.0   # crop centre is moved by -3 mm so the lesion sits at voxel 99, i.e. the centre of token 12
Q = G // 2    # query token index (12)


def stats(img):
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    return float(a.mean()), float(a.std())


def crop(img, centre_mm, mean, std):
    arr = ep.resample_cube(img, np.asarray(centre_mm) - SHIFT, N)   # (z,y,x), 1 mm, AIR padding
    return ((arr - mean) / std).astype(np.float32)


def token_centres_mm(centre_mm):
    """(G,G,G,3) physical (x,y,z) mm of every token centre, indexed [z,y,x]."""
    o = np.arange(G) * TOK + (TOK - 1) / 2 - N // 2
    oz, oy, ox = np.meshgrid(o, o, o, indexing="ij")
    base = np.asarray(centre_mm) - SHIFT
    return np.stack([base[0] + ox, base[1] + oy, base[2] + oz], -1)


def mm_to_tok(p, centre_mm):
    """Fractional token index (z,y,x) of a physical point (for plotting)."""
    i_xyz = (np.asarray(p) - (np.asarray(centre_mm) - SHIFT) + N // 2 - (TOK - 1) / 2) / TOK
    return i_xyz[::-1]


ap = argparse.ArgumentParser()
ap.add_argument("pid"); ap.add_argument("lid")
ap.add_argument("--no-model", action="store_true")
a = ap.parse_args()

df, affine = ep.lesion_list(a.pid)
row = df[df["lesion_id"].astype(str) == str(a.lid)].iloc[0]
bl = sitk.ReadImage(ep.ct_path(a.pid, "BL", row["img_id_bl"]))
fu = sitk.ReadImage(ep.ct_path(a.pid, "FU", row["img_id_fu"]))
p_bl = ep.vox_to_mm(bl, ep.parse_xyz(row["cog_bl"]))
p_true = ep.vox_to_mm(fu, ep.parse_xyz(row["cog_fu"]))
p_init, src = ep.initial_estimate_mm(row, fu, affine)
print(f"{a.pid} lesion {a.lid} ({row['lesion_type']}, {row['topology_class']}); initial estimate: {src}")

xb = crop(bl, p_bl, *stats(bl))
xf = crop(fu, p_init, *stats(fu))
if a.no_model:
    fb, ff = torch.randn(G, G, G, 1056), torch.randn(G, G, G, 1056)
else:
    from vit_features import load_encoder, tokens
    model = load_encoder()
    fb, ff = tokens(model, xb), tokens(model, xf)

q = F.normalize(fb[Q, Q, Q].float(), dim=0)
sim = (F.normalize(ff.float(), dim=-1) @ q).cpu().numpy()            # (G,G,G) cosine similarity
cen = token_centres_mm(p_init)

d_true = np.linalg.norm(cen - p_true, axis=-1)
d_init = np.abs(cen - p_init).max(-1)
cube = d_init <= 32                                                   # same +-32 mm cube as the earlier pipeline
best = np.unravel_index(sim.argmax(), sim.shape)
best_c = np.unravel_index(np.where(cube, sim, -9).argmax(), sim.shape)
tt = np.unravel_index(d_true.argmin(), sim.shape)                    # token nearest to the true centre

print(f"initial estimate error:               {np.linalg.norm(p_init - p_true):6.1f} mm")
print(f"ViT best token (whole 192 mm crop):   {d_true[best]:6.1f} mm  (sim {sim[best]:.3f})")
print(f"ViT best token (+-32 mm cube):        {d_true[best_c]:6.1f} mm  (sim {sim[best_c]:.3f})")
print(f"nearest token to truth is {d_true[tt]:.1f} mm away (token grid resolution floor); sim there {sim[tt]:.3f}")
print(f"rank of that token: {(sim > sim[tt]).sum()} of {G**3} (0 = best)"
      + (f" | inside cube: {((sim > sim[tt]) & cube).sum()} of {int(cube.sum())}" if cube[tt] else " | truth outside the cube"))

out = os.path.expanduser("~/nnfoundation/results/one_lesion"); os.makedirs(out, exist_ok=True)
np.savez(f"{out}/{a.pid}_{a.lid}.npz", sim=sim, centres=cen, p_true=p_true, p_init=p_init, p_bl=p_bl)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    pts = {"true": (p_true, "r"), "init": (p_init, "c"), "pred": (cen[best], "w")}
    for k, (title, red, ix) in enumerate([("axial (x-y)", 0, (2, 1)), ("coronal (x-z)", 1, (2, 0)), ("sagittal (y-z)", 2, (1, 0))]):
        im = ax[k].imshow(sim.max(red), cmap="viridis"); ax[k].set_title(title)
        for name, (p, c) in pts.items():
            t = mm_to_tok(p, p_init); ax[k].plot(t[ix[0]], t[ix[1]], "x", color=c, ms=9, label=name)
    ax[0].legend(); fig.colorbar(im, ax=ax, shrink=0.8, label="max cosine similarity")
    fig.savefig(f"{out}/{a.pid}_{a.lid}.png", dpi=120, bbox_inches="tight"); print("saved", out)
except ImportError:
    print("matplotlib missing (pip install matplotlib); skipped PNG")
