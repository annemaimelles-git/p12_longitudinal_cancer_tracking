#!/usr/bin/env python3
"""
Rebuild the T8 evaluation on the full scorable set.

  1. Diagnose exactly which scorable lesions are dropped, and why (the missing 14)
  2. Verify what units the coordinates in per_lesion.csv are in
  3. Recompute every metric at CPM@5/10/15/20 -- settling the @15 vs @20 label
  4. Recompute the consensus check, plain and MAD-robust

Run from ~/ML_project/work_v02 :   python rebuild_table.py
Options: --per=<per_lesion.csv>  --data=<inputsTr dir>  --reject=50  --minothers=3
"""
import csv, glob, os, sys
import numpy as np

DATA       = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
PER        = "results/lesionlocator_val/evaluation/per_lesion.csv"
SCORABLE   = {"UNCHANGED", "MERGING"}   # the only topologies with a ground-truth cog_fu
REJECT_MM  = 50.0
MIN_OTHERS = 3
THRESHOLDS = (5, 10, 15, 20)

for a in sys.argv[1:]:
    if a.startswith("--per="):        PER = a.split("=", 1)[1]
    elif a.startswith("--data="):     DATA = a.split("=", 1)[1]
    elif a.startswith("--reject="):   REJECT_MM = float(a.split("=", 1)[1])
    elif a.startswith("--minothers="): MIN_OTHERS = int(a.split("=", 1)[1])


# ----------------------------------------------------------------- helpers --
def num(v):
    if v is None: return None
    s = str(v).strip()
    if s in ("", "-", "–", "NA", "nan", "NaN", "None"): return None
    try:
        f = float(s)
        return None if np.isnan(f) else f
    except ValueError:
        return None


def vec(row, prefix):
    xs = [num(row.get(f"{prefix}_{ax}")) for ax in ("x", "y", "z")]
    return None if any(v is None for v in xs) else np.array(xs, float)


def stats(errors, label):
    e = np.asarray([v for v in errors if v is not None], float)
    if e.size == 0: return {"label": label, "n": 0}
    out = {"label": label, "n": int(e.size),
           "mean": float(e.mean()), "median": float(np.median(e))}
    for t in THRESHOLDS:
        out[f"cpm{t}"] = float(100.0 * (e <= t).mean())
    return out


def show(rows, title, total):
    print(f"\n{title}")
    hdr = (f"{'':<30}{'n':>5}{'mean':>9}{'median':>9}"
           + "".join(f"{'CPM@' + str(t):>9}" for t in THRESHOLDS))
    print(hdr); print("-" * len(hdr))
    for r in rows:
        if r.get("n", 0) == 0:
            print(f"{r['label']:<30}{0:>5}" + f"{'--':>9}" * (2 + len(THRESHOLDS))); continue
        flag = "" if r["n"] == total else "  <- not all lesions!"
        print(f"{r['label']:<30}{r['n']:>5}{r['mean']:>9.2f}{r['median']:>9.2f}"
              + "".join(f"{r['cpm' + str(t)]:>8.1f}%" for t in THRESHOLDS) + flag)


# ------------------------------------------------------------------- load ---
if not os.path.exists(PER):
    c = glob.glob("results/**/per_lesion.csv", recursive=True)
    sys.exit(f"{PER} not found. Candidates:\n  " + "\n  ".join(c) if c else "no per_lesion.csv found")

rows = list(csv.DictReader(open(PER)))
print(f"loaded {len(rows)} rows from {PER}")

meta = {}
for f in glob.glob(f"{DATA}/*.csv"):
    pid = os.path.basename(f)[:-4]
    for r in csv.DictReader(open(f)):
        meta[(pid, str(r["lesion_id"]).strip())] = r

for r in rows:
    r["_key"]  = (str(r["patient"]).strip(), str(r["lesion_id"]).strip())
    r["_meta"] = meta.get(r["_key"], {})
    r["_topo"] = (r.get("topology") or r["_meta"].get("topology_class") or "").strip().upper()
    r["_vox"]  = num(r.get("pred_voxels"))
    r["_has_mask"] = (r["_vox"] or 0) > 0


# ================================================== 1. eligibility funnel ===
print("\n" + "=" * 80)
print("1.  THE FUNNEL -- WHERE DO LESIONS GO?")
print("=" * 80)

scorable = [r for r in rows if r["_topo"] in SCORABLE]
print(f"rows in per_lesion.csv ................... {len(rows)}")
print(f"scorable topology (UNCHANGED/MERGING) .... {len(scorable)}")

eligible, excl = [], {}
for r in scorable:
    why = []
    if vec(r, "true") is None and not (r["_meta"].get("cog_fu") or "").strip():
        why.append("no ground truth (true_xyz and cog_fu both missing)")
    if (r["_meta"].get("linking_unclear") or "").strip().lower() in ("true", "1", "yes"):
        why.append("linking_unclear")
    (excl.setdefault(" + ".join(why), []).append(r["_key"]) if why else eligible.append(r))

print(f"ELIGIBLE (this is your real denominator) . {len(eligible)}")
if excl:
    print("\n  excluded                                            n   examples")
    print("  " + "-" * 76)
    for why, keys in sorted(excl.items(), key=lambda kv: -len(kv[1])):
        print(f"  {why:<48}{len(keys):>4}   " + ", ".join(f"{p}/{l}" for p, l in keys[:3]))

with_mask = [r for r in eligible if r["_has_mask"]]
blank     = [r for r in eligible if not r["_has_mask"]]
print(f"\nof the {len(eligible)} eligible:  {len(with_mask)} with an LL mask, {len(blank)} blank")

print("\ncolumn coverage within the eligible set (missing values are not exclusions,")
print("but a metric computed over fewer than the full set is not comparable):")
checks = [("true_xyz",             lambda r: vec(r, "true") is not None),
          ("init_xyz",             lambda r: vec(r, "init") is not None),
          ("err_initial_mm",       lambda r: num(r.get("err_initial_mm")) is not None),
          ("pred_xyz (masked)",    lambda r: not r["_has_mask"] or vec(r, "pred") is not None),
          ("err_LL_mm (masked)",   lambda r: not r["_has_mask"] or num(r.get("err_lesionlocator_mm")) is not None)]
for name, ok in checks:
    bad = [r["_key"] for r in eligible if not ok(r)]
    mark = "OK " if not bad else ">> "
    print(f"  {mark}{name:<22}{len(eligible) - len(bad):>4}/{len(eligible)}"
          + ("" if not bad else "   missing: " + ", ".join(f"{p}/{l}" for p, l in bad[:4])))

anom = [r["_key"] for r in eligible if r["_has_mask"] and vec(r, "pred") is None]
if anom:
    print(f"\n  !! {len(anom)} lesions claim pred_voxels>0 but carry no pred_xyz")

print(f"\n  >>> if ELIGIBLE is 208 and you have been reporting 194, the 14 are lost")
print(f"      downstream of this file -- in whatever script writes the summary.")
print(f"      If ELIGIBLE is already 194, the reason is printed above.")


# ===================================================== 2. coordinate units ==
print("\n" + "=" * 80)
print("2.  ARE THE COORDINATES IN MM?")
print("=" * 80)

chk = [abs(float(np.linalg.norm(vec(r, "true") - vec(r, "init"))) - num(r["err_initial_mm"]))
       for r in eligible
       if vec(r, "true") is not None and vec(r, "init") is not None
       and num(r.get("err_initial_mm")) is not None]
MM = False
if chk:
    resid = float(np.median(chk))
    MM = resid < 0.5
    print(f"median | ||true-init|| - err_initial_mm | = {resid:.4f}")
    print("-> coordinates ARE in mm." if MM else "-> NOT mm (voxel indices?); using the err_*_mm columns.")
else:
    print("could not check; using the err_*_mm columns")


# ======================================================== 3. core metrics ===
print("\n" + "=" * 80)
print("3.  METRICS ON THE FULL ELIGIBLE SET   (table printed in section 5)")
print("=" * 80)

def err_to(r, point):
    """distance from this lesion's truth to `point` (mm)."""
    t = vec(r, "true")
    if t is None or point is None: return None
    return float(np.linalg.norm(t - point))

def first(*vals):
    for v in vals:
        if v is not None: return v
    return None

for r in eligible:
    r["_e_init"] = first(err_to(r, vec(r, "init")) if MM else None,
                         num(r.get("err_initial_mm")))
    r["_e_ll"]   = first(err_to(r, vec(r, "pred")) if MM else None,
                         num(r.get("err_lesionlocator_mm"))) if r["_has_mask"] else None

out = [stats([r["_e_init"] for r in eligible],   "initial estimate"),
       stats([r["_e_ll"]   for r in with_mask],  "LL (found only)"),
       stats([r["_e_ll"] if r["_has_mask"] else r["_e_init"] for r in eligible],
             "LL, blank -> initial")]


# ===================================================== 4. consensus check ===
print("\n" + "=" * 80)
print("4.  CONSENSUS CHECK   (displacement vs the patient's other lesions)")
print("=" * 80)

cog_bl_mm, hdr = {}, {}
if MM:
    try:
        import SimpleITK as sitk

        def head(pid, iid):
            k = (pid, iid)
            if k not in hdr:
                rd = sitk.ImageFileReader()
                rd.SetFileName(f"{DATA}/{pid}_BL_img_{iid:02d}.nii.gz")
                rd.ReadImageInformation()
                hdr[k] = (np.array(rd.GetOrigin()), np.array(rd.GetSpacing()),
                          np.array(rd.GetDirection()).reshape(3, 3))
            return hdr[k]

        fail = 0
        for r in eligible:
            raw = (r["_meta"].get("cog_bl") or "").strip()
            if not raw: fail += 1; continue
            try:
                o, s, d = head(r["patient"], int(float(r["_meta"].get("img_id_bl") or 0)))
                cog_bl_mm[r["_key"]] = o + d @ (np.array([float(v) for v in raw.split()]) * s)
            except Exception:
                fail += 1
        print(f"cog_bl resolved to mm for {len(cog_bl_mm)}/{len(eligible)} ({fail} failed)")
    except ImportError:
        print("SimpleITK unavailable -- skipping")
else:
    print("coordinates are not mm -- skipping")

npat = len({r["patient"] for r in eligible})
if cog_bl_mm:
    by_pat = {}
    for r in eligible:
        by_pat.setdefault(r["patient"], []).append(r)

    def consensus(robust):
        errs, rej, thin = [], 0, 0
        for group in by_pat.values():
            disp = {r["_key"]: vec(r, "pred") - cog_bl_mm[r["_key"]]
                    for r in group
                    if r["_has_mask"] and vec(r, "pred") is not None and r["_key"] in cog_bl_mm}
            for r in group:
                k = r["_key"]
                if k not in cog_bl_mm:
                    errs.append(r["_e_ll"] if r["_has_mask"] else r["_e_init"]); continue
                others = np.array([v for kk, v in disp.items() if kk != k])
                if len(others) < MIN_OTHERS:
                    thin += 1
                    errs.append(r["_e_ll"] if r["_has_mask"] else r["_e_init"]); continue
                m = np.median(others, axis=0)
                if robust:
                    dev = np.linalg.norm(others - m, axis=1)
                    mad = float(np.median(np.abs(dev - np.median(dev)))) or 1.0
                    keep = others[dev <= np.median(dev) + 2 * 1.4826 * mad]
                    if len(keep) >= MIN_OTHERS: m = np.median(keep, axis=0)
                if k in disp and float(np.linalg.norm(disp[k] - m)) <= REJECT_MM:
                    errs.append(r["_e_ll"])
                else:
                    if k in disp: rej += 1
                    errs.append(err_to(r, cog_bl_mm[k] + m))
        return errs, rej, thin

    for robust, name in ((False, "LL + consensus"), (True, "LL + consensus (robust)")):
        e, rej, thin = consensus(robust)
        out.append(stats(e, name))
        print(f"  {name:<28} rejected {rej:>3} masks, {thin:>3} lesions had <{MIN_OTHERS} siblings")


# ============================================================= 5. results ===
print("\n" + "=" * 80)
print("5.  REBUILT TABLE")
print("=" * 80)
show(out, f"validation -- {len(eligible)} eligible lesions, {npat} patients "
          f"(topology in {sorted(SCORABLE)})", len(eligible))

print("\nper-axis median error (MEDx / MEDy / MEDz, mm):")
if MM:
    for nm, sel, pick in (("initial estimate", eligible,  lambda r: vec(r, "init")),
                          ("LL (found only)",  with_mask, lambda r: vec(r, "pred"))):
        ds = [vec(r, "true") - pick(r) for r in sel
              if vec(r, "true") is not None and pick(r) is not None]
        if ds:
            a = np.median(np.abs(np.array(ds)), axis=0)
            print(f"  {nm:<24}{a[0]:>7.2f}{a[1]:>7.2f}{a[2]:>7.2f}   (n={len(ds)})")
else:
    print("  (needs mm coordinates)")

print("\n>>> the CPM@15 and CPM@20 columns settle which one your 70.6 was.")
print(">>> paste this whole output back.")