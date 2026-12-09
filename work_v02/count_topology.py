import csv, collections
ROOT = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT"
val = [p.strip() for p in open("/gpfs/helios/home/melles/ML_project/work_v02/val_patients.txt") if p.strip()]

first = csv.DictReader(open(f"{ROOT}/inputsTr/{val[0]}.csv"))
print("columns:", first.fieldnames)

counts = collections.Counter()
for pid in val:
    for r in csv.DictReader(open(f"{ROOT}/inputsTr/{pid}.csv")):
        has_bl = bool(r["cog_bl"].strip())
        has_fu = bool(r["cog_fu"].strip())
        counts[(r.get("topology", "?"), has_bl, has_fu)] += 1

for k, n in sorted(counts.items()):
    print(k, n)
print("lesions with both BL and FU centre:", sum(n for (t, b, f), n in counts.items() if b and f))
