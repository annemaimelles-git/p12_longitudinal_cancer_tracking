"""Does each baseline prompt survive LL's squash of the scan to 175^3 (the registration input)?
Emulates preprocessing to 3.0 x 0.842 x 0.842 mm, then F.interpolate(size=175^3, mode='nearest-exact').
Approximation: ignores LL's optional z-window crop and the warp itself."""
import csv, collections
import numpy as np
import SimpleITK as sitk

DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
FILES = {"train": "results/lesionlocator_train/evaluation/per_lesion.csv",
         "val":   "results/lesionlocator_val/evaluation/per_lesion.csv"}
TARGET_ZYX = np.array([3.0, 0.842, 0.842])
REG = 175

def nearest_exact(n_in, n_out):
    return np.minimum(np.floor((np.arange(n_out) + 0.5) * n_in / n_out).astype(int), n_in - 1)

todo = collections.defaultdict(list)
for split, path in FILES.items():
    rows = list(csv.DictReader(open(path)))
    meta = {}
    for pid in {r["patient"] for r in rows}:
        for m in csv.DictReader(open(f"{DATA}/{pid}.csv")):
            meta[(pid, m["lesion_id"].strip())] = m
    for r in rows:
        m = meta[(r["patient"], r["lesion_id"].strip())]
        pv = r["pred_voxels"].strip()
        if not m["cog_fu"].strip() or pv in ("", "-", "–", "nan"):
            continue
        e = r["err_lesionlocator_mm"].strip()
        e = float(e) if e not in ("", "nan", "-", "–") else np.nan
        outcome = "empty" if int(float(pv)) == 0 else ("far" if (not np.isnan(e) and e > 50) else "ok")
        todo[(r["patient"], int(float(m["img_id_bl"])))].append(
            dict(pid=r["patient"], lid=int(m["lesion_id"]), outcome=outcome, lung=m["lesion_type"].strip() == "Lung"))

out, zvox = [], []
for i, ((pid, bl_id), L) in enumerate(sorted(todo.items())):
    img = sitk.ReadImage(f"{DATA}/{pid}_BL_mask_{bl_id:02d}.nii.gz")
    m = sitk.GetArrayFromImage(img)
    if not np.issubdtype(m.dtype, np.integer):
        m = np.rint(m).astype(np.int32)
    sp = np.array(img.GetSpacing())[::-1]                    # z, y, x
    shape = np.array(m.shape)
    n_pre = np.maximum(1, np.round(shape * sp / TARGET_ZYX).astype(int))
    idx = [np.clip(np.floor((nearest_exact(n_pre[a], REG) + 0.5) * shape[a] / n_pre[a]).astype(int), 0, shape[a] - 1)
           for a in range(3)]
    cnt = np.bincount(m[np.ix_(*idx)].ravel().astype(np.int64), minlength=int(m.max()) + 1)
    vox = shape * sp / REG
    zvox.append(vox[0])
    for x in L:
        x["survived"] = int(cnt[x["lid"]]) if x["lid"] < len(cnt) else 0
        x["reg_vox_mm"] = np.round(vox, 1)
        out.append(x)
    print(f"\r{i + 1}/{len(todo)} masks", end="", flush=True)
print(f"\nregistration voxel size in z: median {np.median(zvox):.1f} mm, max {np.max(zvox):.1f} mm")

print(f"\n{'prompt voxels at 175^3':<22}{'n':>6}{'empty':>8}{'far >50mm':>11}{'ok':>7}")
for lab, f in (("0 (prompt lost)", lambda v: v == 0), ("1-2", lambda v: 1 <= v <= 2),
               ("3-9", lambda v: 3 <= v <= 9), ("10+", lambda v: v >= 10)):
    s = [x for x in out if f(x["survived"])]
    if s:
        c = collections.Counter(x["outcome"] for x in s)
        print(f"{lab:<22}{len(s):>6}{100*c['empty']/len(s):>7.0f}%{100*c['far']/len(s):>10.0f}%{100*c['ok']/len(s):>6.0f}%")

print("\nknown cases:")
for x in out:
    if (x["pid"], x["lid"]) in {("2ba100d604", l) for l in (1, 4, 8, 10, 12, 14, 15)} | {("0e01938fc4", 1), ("0e01938fc4", 5)}:
        print(f"  {x['pid']} L{x['lid']:<3} prompt voxels at 175^3: {x['survived']:<4} outcome: {x['outcome']:<6} reg voxel (z,y,x) mm: {x['reg_vox_mm']}")
