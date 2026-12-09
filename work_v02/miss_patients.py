import csv, collections
import numpy as np
import SimpleITK as sitk

DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
FILES = {"train": "results/lesionlocator_train/evaluation/per_lesion.csv",
         "val":   "results/lesionlocator_val/evaluation/per_lesion.csv"}

def hdr(path):
    r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
    return r.GetSize(), r.GetSpacing(), np.round(np.array(r.GetDirection()).reshape(3, 3).diagonal(), 2)

recs = []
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
        ei = r["err_initial_mm"].strip()
        recs.append(dict(split=split, pid=r["patient"], lung=m["lesion_type"].strip() == "Lung",
                         vol=float(m["volume_bl"]), missed=int(float(pv)) == 0,
                         img_bl=m["img_id_bl"].strip(), img_fu=m["img_id_fu"].strip(),
                         err_init=float(ei) if ei not in ("", "nan") else None))

per = collections.defaultdict(list)
for x in recs:
    per[x["pid"]].append(x)
worst = sorted(per, key=lambda p: -sum(x["missed"] for x in per[p]))[:12]

print("A) Patients with the most misses")
print(f"{'patient':<12}{'split':<6}{'missed/n':>9}{'lung miss/n':>12}{'med vol':>9}  img_ids(bl/fu)   BL size / spacing / dir-diag  |  FU size / spacing / dir-diag")
for p in worst:
    L = per[p]
    k = sum(x["missed"] for x in L); lu = [x for x in L if x["lung"]]
    ids = sorted({f"{x['img_bl']}/{x['img_fu']}" for x in L})
    bs, bsp, bd = hdr(f"{DATA}/{p}_BL_img_00.nii.gz")
    fs, fsp, fd = hdr(f"{DATA}/{p}_FU_img_00.nii.gz")
    print(f"{p:<12}{L[0]['split']:<6}{f'{k}/{len(L)}':>9}{f'{sum(x[chr(109)+chr(105)+chr(115)+chr(115)+chr(101)+chr(100)] for x in lu)}/{len(lu)}':>12}"
          f"{np.median([x['vol'] for x in L]):>9.0f}  {','.join(ids):<16} "
          f"{bs} {tuple(round(s,2) for s in bsp)} {bd}  |  {fs} {tuple(round(s,2) for s in fsp)} {fd}")

print("\nB) Registration error (err_initial_mm) for missed vs found  [only lesions that have cog_propagated]")
for name, grp in (("lung", True), ("non-lung", False)):
    for status in (True, False):
        e = [x["err_init"] for x in recs if x["lung"] == grp and x["missed"] == status and x["err_init"] is not None]
        if e:
            print(f"  {name:<9}{'missed' if status else 'found':<8} n={len(e):<4} median {np.median(e):6.1f} mm   75th pct {np.percentile(e, 75):6.1f} mm")
