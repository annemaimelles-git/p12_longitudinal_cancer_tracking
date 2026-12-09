"""Why does LesionLocator return empty masks? Size vs location (lesion type).
Lesions that exist at follow-up (cog_fu present), train + val. No cog_propagated needed."""
import csv, collections
import numpy as np

DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
FILES = {"train": "results/lesionlocator_train/evaluation/per_lesion.csv",
         "val":   "results/lesionlocator_val/evaluation/per_lesion.csv"}
MIN_N = 20   # lesion types with fewer lesions are pooled as "other"

recs, skipped = [], collections.Counter()
for split, path in FILES.items():
    rows = list(csv.DictReader(open(path)))
    meta = {}
    for pid in {r["patient"] for r in rows}:
        for m in csv.DictReader(open(f"{DATA}/{pid}.csv")):
            meta[(pid, m["lesion_id"].strip())] = m
    for r in rows:
        m = meta[(r["patient"], r["lesion_id"].strip())]
        if not m["cog_fu"].strip():
            skipped["no cog_fu (disappearing)"] += 1; continue
        pv = r["pred_voxels"].strip()
        if pv in ("", "-", "–", "nan"):
            skipped["LL not run"] += 1; continue
        try:
            vol = float(m["volume_bl"])
        except ValueError:
            skipped["no volume_bl"] += 1; continue
        if vol <= 0:
            skipped["volume_bl <= 0"] += 1; continue
        recs.append(dict(split=split, patient=r["patient"],
                         ltype=m["lesion_type"].strip() or "unknown",
                         vol=vol, missed=int(float(pv)) == 0))
print("used:", len(recs), "| skipped:", dict(skipped))

tcount = collections.Counter(x["ltype"] for x in recs)
print("\nlesion_type values:", dict(tcount.most_common()))
for x in recs:
    x["tgroup"] = x["ltype"] if tcount[x["ltype"]] >= MIN_N else "other"
    x["lung"] = "lung" in x["ltype"].lower()
print("counted as lung:", sorted({x["ltype"] for x in recs if x["lung"]}))

vols = np.array([x["vol"] for x in recs])
edges = np.percentile(vols, [25, 50, 75])
labels = [f"<{edges[0]:.0f}", f"{edges[0]:.0f}-{edges[1]:.0f}",
          f"{edges[1]:.0f}-{edges[2]:.0f}", f">{edges[2]:.0f}"]
for x in recs:
    x["q"] = int(np.searchsorted(edges, x["vol"], side="right"))

def cell(sub):
    n = len(sub); k = sum(x["missed"] for x in sub)
    return f"{k}/{n} {100*k/n:4.0f}%" if n else "-"

groups = sorted({x["tgroup"] for x in recs}, key=lambda g: -sum(x["tgroup"] == g for x in recs))

print("\n1) Overall miss rate (empty mask)")
for s in ("train", "val", None):
    print(f"  {s or 'both':<8}{cell([x for x in recs if s is None or x['split'] == s])}")

print("\n2) By lesion type  (are lung lesions smaller?)")
print(f"  {'type':<28}{'missed/n':>14}{'median vol mm3':>17}")
for g in groups:
    sub = [x for x in recs if x["tgroup"] == g]
    print(f"  {g:<28}{cell(sub):>14}{np.median([x['vol'] for x in sub]):>17.0f}")

print("\n3) By baseline volume quartile (mm3)")
for q, lab in enumerate(labels):
    print(f"  {lab:<14}{cell([x for x in recs if x['q'] == q]):>14}")

print("\n4) Type x volume quartile  (missed/n, miss rate)")
print(f"  {'type':<22}" + "".join(f"{lab:>16}" for lab in labels))
for g in groups:
    print(f"  {g[:21]:<22}" + "".join(
        f"{cell([x for x in recs if x['tgroup'] == g and x['q'] == q]):>16}" for q in range(4)))

print("\n5) Lung vs non-lung at matched size")
num = den = 0.0
for q, lab in enumerate(labels):
    s = [x for x in recs if x["q"] == q]
    a = sum(x["lung"] and x["missed"] for x in s);       b = sum(x["lung"] and not x["missed"] for x in s)
    c = sum(not x["lung"] and x["missed"] for x in s);   d = sum(not x["lung"] and not x["missed"] for x in s)
    n = a + b + c + d
    if n: num += a * d / n; den += b * c / n
    print(f"  {lab:<14} lung {cell([x for x in s if x['lung']]):>12}    non-lung {cell([x for x in s if not x['lung']]):>12}")
A = sum(x["lung"] and x["missed"] for x in recs);     B = sum(x["lung"] and not x["missed"] for x in recs)
C = sum(not x["lung"] and x["missed"] for x in recs); D = sum(not x["lung"] and not x["missed"] for x in recs)
crude = (A * D) / (B * C) if B * C else float("nan")
mh = num / den if den else float("nan")
print(f"  odds ratio lung vs non-lung: crude {crude:.2f} | size-adjusted (Mantel-Haenszel) {mh:.2f}")

print("\n6) Logistic regression (odds ratios, 95% CI clustered by patient)")
try:
    import pandas as pd
    import statsmodels.formula.api as smf
except ImportError:
    print("  statsmodels not installed -> pip install --user statsmodels  (sections 1-5 already answer the question)")
else:
    df = pd.DataFrame(recs)
    df["missed"] = df["missed"].astype(int); df["lung"] = df["lung"].astype(int)
    df["log10_vol"] = np.log10(df["vol"])
    ref = next(g for g in groups if g != "other")
    cl = pd.factorize(df["patient"])[0]
    tterm = f"C(tgroup, Treatment(reference='{ref}'))"
    for f in ["missed ~ log10_vol", "missed ~ lung", "missed ~ log10_vol + lung", f"missed ~ log10_vol + {tterm}"]:
        res = smf.logit(f, data=df).fit(disp=0, cov_type="cluster", cov_kwds={"groups": cl})
        ci = np.exp(res.conf_int())
        print(f"\n  {f.replace(tterm, 'type')}   (pseudo-R2 {res.prsquared:.3f})")
        for name in res.params.index[1:]:
            print(f"    {name.replace(tterm, 'type'):<36} OR {np.exp(res.params[name]):5.2f}"
                  f"  [{ci.loc[name, 0]:.2f}, {ci.loc[name, 1]:.2f}]  p={res.pvalues[name]:.3g}")
    print(f"\n  type ORs are relative to '{ref}'; log10_vol OR = change in odds of a miss per 10x larger lesion")

print("\n7) Are misses concentrated in a few patients?")
per = collections.defaultdict(lambda: [0, 0])
for x in recs:
    per[x["patient"]][0] += x["missed"]; per[x["patient"]][1] += 1
ks = sorted((v[0] for v in per.values()), reverse=True)
total = sum(ks)
half = int(np.searchsorted(np.cumsum(ks), total / 2)) + 1
print(f"  {len(per)} patients, {total} misses; {half} patients account for half of them")
print(f"  patients with every lesion missed: {sum(v[0] == v[1] for v in per.values())}"
      f" (of those with >=3 lesions: {sum(v[0] == v[1] and v[1] >= 3 for v in per.values())})")
