import csv, glob, os, collections

DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"

# --- find the per-lesion files ---
cands = glob.glob("results/**/per_lesion.csv", recursive=True)
print("found per_lesion files:")
for c in cands: print("   ", c)
if not cands: raise SystemExit("no per_lesion.csv under results/")

# --- patient CSV header ---
pcsv = sorted(glob.glob(f"{DATA}/*.csv"))[0]
pcols = csv.DictReader(open(pcsv)).fieldnames
print("\npatient csv columns:", pcols)

def pick(cols, *names):
    for n in names:
        for c in cols:
            if c.lower() == n: return c
    return None

TOPO = pick(pcols, "topology_class", "topology", "class")
FU   = pick(pcols, "cog_fu")

# --- lookup table ---
meta = {}
for f in glob.glob(f"{DATA}/*.csv"):
    pid = os.path.basename(f)[:-4]
    for r in csv.DictReader(open(f)):
        meta[(pid, str(r["lesion_id"]).strip())] = r

# --- cross-tab each results file ---
for path in cands:
    rows = list(csv.DictReader(open(path)))
    cols = rows[0].keys() if rows else []
    print(f"\n{'='*60}\n{path}  ({len(rows)} rows)")
    print("columns:", list(cols))

    P = pick(cols, "patient", "patient_id", "pid")
    L = pick(cols, "lesion_id", "lesion", "lid")
    V = pick(cols, "pred_voxels", "n_voxels", "voxels", "pred_n_voxels")
    print(f"using patient={P} lesion={L} voxels={V}")
    if not (P and L):
        print("!! could not identify id columns, skipping"); continue

    tab = collections.Counter()
    unmatched = 0
    for r in rows:
        m = meta.get((str(r[P]).strip(), str(r[L]).strip()))
        if m is None: unmatched += 1; continue
        topo    = (m.get(TOPO) or "NO_TOPO_COL").strip() or "BLANK"
        has_fu  = bool((m.get(FU) or "").strip()) if FU else None
        found   = (int(float(r[V])) > 0) if (V and str(r[V]).strip() not in ("", "-", "–")) else None
        tab[(topo, has_fu, found)] += 1

    print(f"\n{'topology':<16}{'has_cog_fu':<12}{'LL_found':<10}{'n':>5}")
    for k in sorted(tab, key=lambda x: (str(x[0]), str(x[1]), str(x[2]))):
        print(f"{str(k[0]):<16}{str(k[1]):<12}{str(k[2]):<10}{tab[k]:>5}")
    print(f"total matched: {sum(tab.values())}   unmatched: {unmatched}")

    print("\nby topology only:")
    for t, n in collections.Counter(k[0] for k in tab.elements()).most_common():
        print(f"  {t:<20}{n:>5}")
