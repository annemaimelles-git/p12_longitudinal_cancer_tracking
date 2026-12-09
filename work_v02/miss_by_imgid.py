import csv, collections
import numpy as np
DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
FILES = {"train": "results/lesionlocator_train/evaluation/per_lesion.csv",
         "val":   "results/lesionlocator_val/evaluation/per_lesion.csv"}
def iid(v):
    try: return int(float(v))
    except ValueError: return -1
tab = collections.defaultdict(list)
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
        grp = "lung" if m["lesion_type"].strip() == "Lung" else "non-lung"
        pair = f"bl{iid(m['img_id_bl'])}/fu{iid(m['img_id_fu'])}"
        ei = r["err_initial_mm"].strip()
        tab[(grp, pair)].append((int(float(pv)) == 0, float(ei) if ei not in ("", "nan") else np.nan))
print(f"{'group':<10}{'img pair':<12}{'missed/n':>10}{'miss %':>8}{'median err_init':>17}")
for k in sorted(tab):
    v = tab[k]; miss = sum(x[0] for x in v)
    print(f"{k[0]:<10}{k[1]:<12}{f'{miss}/{len(v)}':>10}{100*miss/len(v):>7.0f}%{np.nanmedian([x[1] for x in v]):>15.1f} mm")
