"""Does the baseline prompt mask survive resampling to LL's spacing (3.0 x 0.842 x 0.842 mm)?
Approximation of nnU-Net's resampling: linear interpolation of the binary mask, threshold 0.5."""
import csv, collections
import numpy as np
import SimpleITK as sitk

DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
FILES = {"train": "results/lesionlocator_train/evaluation/per_lesion.csv",
         "val":   "results/lesionlocator_val/evaluation/per_lesion.csv"}
TARGET = (0.842, 0.842, 3.0)   # SimpleITK order: x, y, z
PAD = 3

def resampled_voxels(crop):
    f = sitk.Cast(crop, sitk.sitkFloat32)
    size = [max(1, int(round(n * s / t))) for n, s, t in zip(crop.GetSize(), crop.GetSpacing(), TARGET)]
    out = sitk.Resample(f, size, sitk.Transform(), sitk.sitkLinear,
                        crop.GetOrigin(), TARGET, crop.GetDirection(), 0.0, sitk.sitkFloat32)
    a = sitk.GetArrayFromImage(out)
    return int((a >= 0.5).sum()), float(a.max())

todo = collections.defaultdict(list)      # (pid, bl_id) -> lesions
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
        todo[(r["patient"], int(float(m["img_id_bl"])))].append(dict(
            pid=r["patient"], lid=int(m["lesion_id"]), lung=m["lesion_type"].strip() == "Lung",
            missed=int(float(pv)) == 0))

out = []
for i, ((pid, bl_id), lesions) in enumerate(sorted(todo.items())):
    mask = sitk.ReadImage(f"{DATA}/{pid}_BL_mask_{bl_id:02d}.nii.gz")
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(mask)
    sp = mask.GetSpacing()
    for L in lesions:
        if not stats.HasLabel(L["lid"]):
            L.update(orig=0, res=0, peak=0.0, zslices=0, note="label missing"); out.append(L); continue
        x, y, z, sx, sy, sz = stats.GetBoundingBox(L["lid"])
        idx = [max(0, v - PAD) for v in (x, y, z)]
        end = [min(n, v + s + PAD) for v, s, n in zip((x, y, z), (sx, sy, sz), mask.GetSize())]
        crop = sitk.RegionOfInterest(mask, [e - b for b, e in zip(idx, end)], idx) == L["lid"]
        res, peak = resampled_voxels(crop)
        L.update(orig=int(stats.GetNumberOfPixels(L["lid"])), res=res, peak=peak,
                 zslices=sz, zmm=sz * sp[2], note="")
        out.append(L)
    print(f"\r{i + 1}/{len(todo)} masks", end="", flush=True)
print()

with open("results/prompt_survival.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["pid", "lid", "lung", "missed", "orig", "res", "peak", "zslices", "zmm", "note"])
    w.writeheader(); w.writerows(out)

print(f"\n{'group':<10}{'status':<8}{'n':>5}{'median orig vox':>17}{'median resampled':>18}{'resampled = 0':>15}{'< 10 vox':>10}")
for grp in (True, False):
    for st in (True, False):
        s = [x for x in out if x["lung"] == grp and x["missed"] == st]
        if s:
            print(f"{'lung' if grp else 'non-lung':<10}{'missed' if st else 'found':<8}{len(s):>5}"
                  f"{np.median([x['orig'] for x in s]):>17.0f}{np.median([x['res'] for x in s]):>18.0f}"
                  f"{sum(x['res'] == 0 for x in s):>15}{sum(x['res'] < 10 for x in s):>10}")

print("\nMiss rate by resampled prompt size")
for lo, hi in ((0, 1), (1, 10), (10, 50), (50, 200), (200, 10**9)):
    s = [x for x in out if lo <= x["res"] < hi]
    if s:
        print(f"  {lo:>4}-{hi if hi < 10**9 else '':<5} vox  {sum(x['missed'] for x in s):>4}/{len(s):<4} {100 * sum(x['missed'] for x in s) / len(s):5.0f}%")
