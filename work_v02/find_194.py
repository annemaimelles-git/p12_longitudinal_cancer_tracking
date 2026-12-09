import csv
DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
rows = list(csv.DictReader(open("results/lesionlocator_val/evaluation/per_lesion.csv")))
meta = {}
for pid in {r["patient"] for r in rows}:
    for m in csv.DictReader(open(f"{DATA}/{pid}.csv")):
        meta[(pid, m["lesion_id"].strip())] = m

base = [r for r in rows if meta[(r["patient"], r["lesion_id"].strip())]["cog_fu"].strip()
        and r["pred_voxels"].strip() not in ("", "-", "–")]

def found(r): return int(float(r["pred_voxels"])) > 0
def m(r): return meta[(r["patient"], r["lesion_id"].strip())]
def zero(v): return v.strip() in ("", "0", "0.0")

tests = {
    "all with cog_fu":          lambda r: True,
    "no MERGING":               lambda r: r["topology"] != "MERGING",
    "img_id_fu == 0":           lambda r: zero(m(r)["img_id_fu"]),
    "img_id_bl == 0":           lambda r: zero(m(r)["img_id_bl"]),
    "both img_id == 0":         lambda r: zero(m(r)["img_id_fu"]) and zero(m(r)["img_id_bl"]),
    "err_initial present":      lambda r: r["err_initial_mm"].strip() not in ("", "nan"),
    "use_for_challenge true":   lambda r: m(r)["use_for_challenge"].strip().lower() in ("1", "true", "yes", "1.0"),
    "linking_unclear false":    lambda r: m(r)["linking_unclear"].strip().lower() in ("", "0", "false", "no", "0.0"),
}
print(f"{'filter':<26}{'total':>6}{'found':>7}{'empty':>7}")
for name, f in tests.items():
    s = [r for r in base if f(r)]
    print(f"{name:<26}{len(s):>6}{sum(found(r) for r in s):>7}{sum(not found(r) for r in s):>7}")
