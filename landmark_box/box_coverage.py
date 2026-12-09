#!/usr/bin/env python
"""
Step 3: the ADAPTIVE follow-up box. Its settings are chosen on the TRAIN patients; the validation
patients are only used to check the chosen settings (reported separately; nothing is tuned on them).

A lesion is INSIDE its box when the true follow-up centre (cog_fu, used only for this check) lies
within the box on x, y and z. A lesion without a landmark estimate counts as outside.

Every lesion gets its own box, centred on its landmark estimate (Step 2, best variant on train):
  start   half-size = BASE on x, y and z
  rule A  lesion width:  half-size at least half the lesion's largest extent in the BASELINE mask
  rule S  landmarks disagree:  if the k5 spread > S_THRESHOLD (mm), half-size at least S_HALF
  rule C  no landmark nearby:  if the nearest usable landmark is > C_THRESHOLD mm away, at least C_HALF
  rule B  neighbouring lesions (possible merging):  for every other lesion of the same baseline scan
          within B_RADIUS mm, the box is stretched to also cover that lesion's estimate +- BASE
All four rules use only information available before the follow-up is examined.

Settings search (TRAIN): every combination of BASE, S_THRESHOLD, S_HALF, C_THRESHOLD, C_HALF and
B_RADIUS on a grid. Kept: the combination with the SMALLEST MEAN BOX VOLUME whose coverage is at least
--target % (default 99). The same search is repeated with each rule switched off, to show what each
rule is worth.

Outputs (in --out), no per-lesion figures:
  box_selection.html   ONE self-contained page: steps and methods, rules, search, validation check
  box_choice.csv       the chosen settings (read by Step 4)
  lesions_eval.csv     lesions with a follow-up centre (train + val) with the chosen landmark columns
                       (landmark_*), their box (box_lo_x .. box_hi_z, centre box_centre_x/y/z), which rules enlarged it
                       (rule_A, rule_B, rule_S, rule_C) and whether the true centre is inside

Usage:  python box_coverage.py [--target 99]
        python box_coverage.py --apply <results>/test
            final TEST check: the settings in <out>/box_choice.csv (chosen on train) applied unchanged to
            <results>/test/lesions.csv; writes lesions_eval.csv, box_choice.csv (copy) and test_coverage.csv there.
            No search, nothing is chosen on test.
"""
import argparse
import base64
import io
import itertools
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lesion_figure import FONT_DIR, BLUE, AQUA, TEXT, MUTED, RULE   # also sets the Lexend font for charts

VARIANTS = ("k3", "k5", "k10", "vert5")
CUBE = np.arange(5, 155, 5)                 # fixed box half-sizes for comparison (mm)
GRID = dict(base=np.arange(20, 75, 5),      # settings searched (mm; S threshold as a percentile of train spread)
            s_pct=(50, 75, 90), extra=np.arange(10, 90, 10),
            c_mm=(50, 80, 100), b_mm=(20, 30, 50))
LL_MAX_FULL_MM = np.array([215.0, 215.0, 288.0])   # LesionLocator tracking patch, full size x, y, z
RULES = {"A": "lesion width", "B": "neighbouring lesions", "S": "landmarks disagree", "C": "no landmark nearby"}


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------
class Lesions:
    """The arrays the rules need, for one set of lesions."""
    def __init__(self, df, all_lesions, variant):
        self.df = df
        self.est = df[[f"{variant}_x", f"{variant}_y", f"{variant}_z"]].to_numpy(float)
        self.truth = df[["cog_fu_x", "cog_fu_y", "cog_fu_z"]].to_numpy(float)
        self.width = df["max_width_mm"].to_numpy(float)
        self.spread = np.nan_to_num(df[f"{variant}_spread"].to_numpy(float), nan=np.inf)
        self.far = np.nan_to_num(df["nearest_mm"].to_numpy(float), nan=np.inf)
        # neighbours: every other lesion of the same baseline scan (also those without a follow-up centre)
        cog = all_lesions[["cog_bl_x", "cog_bl_y", "cog_bl_z"]].to_numpy(float)
        est_all = all_lesions[[f"{variant}_x", f"{variant}_y", f"{variant}_z"]].to_numpy(float)
        rows = {}
        for i, key in enumerate(zip(all_lesions.patient, all_lesions.bl_scan, all_lesions.lesion)):
            rows.setdefault(key[:2], []).append(i)
        self.nbrs = []
        for _, r in df.iterrows():
            c = np.array([r.cog_bl_x, r.cog_bl_y, r.cog_bl_z])
            same = [i for i in rows[(r.patient, r.bl_scan)] if all_lesions.lesion.iloc[i] != r.lesion]
            self.nbrs.append([(np.linalg.norm(cog[i] - c), est_all[i]) for i in same if not np.isnan(est_all[i]).any()])
        self._ext = {}

    def neighbour_extent(self, base, radius):
        """Corners covering the neighbours' estimates +- base (inf/-inf where there is no neighbour)."""
        if (base, radius) not in self._ext:
            lo = np.full_like(self.est, np.inf); hi = np.full_like(self.est, -np.inf)
            for i, lst in enumerate(self.nbrs):
                for dist, e in lst:
                    if dist <= radius:
                        lo[i] = np.minimum(lo[i], e - base); hi[i] = np.maximum(hi[i], e + base)
            self._ext[(base, radius)] = (lo, hi)
        return self._ext[(base, radius)]


def make_boxes(L, p):
    """p: dict(base, A (bool), s_mm, s_half, c_mm, c_half, b_mm). A rule is off when its value is None.
    Returns lo, hi (n, 3) and which rules enlarged each lesion's box."""
    n = len(L.est)
    half = np.full(n, float(p["base"]))
    used = {}
    used["A"] = (L.width / 2 > half) if p["A"] else np.zeros(n, bool)
    half = np.where(used["A"], L.width / 2, half)
    used["S"] = (L.spread > p["s_mm"]) & (p["s_half"] > half) if p["s_mm"] is not None else np.zeros(n, bool)
    half = np.where(used["S"], p["s_half"], half)
    used["C"] = (L.far > p["c_mm"]) & (p["c_half"] > half) if p["c_mm"] is not None else np.zeros(n, bool)
    half = np.where(used["C"], p["c_half"], half)
    lo, hi = L.est - half[:, None], L.est + half[:, None]
    if p["b_mm"]:
        nlo, nhi = L.neighbour_extent(p["base"], p["b_mm"])
        used["B"] = np.any(nlo < lo, axis=1) | np.any(nhi > hi, axis=1)
        lo, hi = np.minimum(lo, nlo), np.maximum(hi, nhi)
    else:
        used["B"] = np.zeros(n, bool)
    return lo, hi, used


def score(L, lo, hi):
    """Coverage (%), lesions outside, mean full box volume (cm3), boxes larger than LesionLocator's patch."""
    inside = np.all((L.truth >= lo) & (L.truth <= hi), axis=1)          # NaN estimate -> outside
    size = hi - lo
    vol = np.nanmean(np.prod(size, axis=1)) / 1000.0
    over = int(np.sum(np.any(size > LL_MAX_FULL_MM, axis=1)))
    return 100.0 * inside.mean(), int((~inside).sum()), vol, over, inside


def search(L, spread_pct, rules_on):
    """All settings combinations for the rules in rules_on. Returns a DataFrame, one row per combination."""
    rows = []
    s_opts = [(None, None)] if "S" not in rules_on else [(spread_pct[q], q) for q in GRID["s_pct"]]
    c_opts = [None] if "C" not in rules_on else list(GRID["c_mm"])
    b_opts = [0] if "B" not in rules_on else list(GRID["b_mm"])
    extras = list(GRID["extra"])
    for base, (s_mm, s_q), c_mm, b_mm in itertools.product(GRID["base"], s_opts, c_opts, b_opts):
        for s_x, c_x in itertools.product(extras if s_mm is not None else [0], extras if c_mm is not None else [0]):
            p = dict(base=float(base), A="A" in rules_on, s_mm=s_mm, s_half=base + s_x, c_mm=c_mm,
                     c_half=base + c_x, b_mm=b_mm)
            cov, n_out, vol, over, _ = score(L, *make_boxes(L, p)[:2])
            rows.append({**p, "s_pct": s_q, "coverage": cov, "outside": n_out, "volume": vol, "over_patch": over})
    return pd.DataFrame(rows)


def best(results, target):
    ok = results[results.coverage >= target]
    return None if ok.empty else ok.sort_values(["volume", "coverage"], ascending=[True, False]).iloc[0]


def params(row):
    return {k: (None if (isinstance(row[k], float) and np.isnan(row[k])) else row[k])
            for k in ("base", "A", "s_mm", "s_half", "c_mm", "c_half", "b_mm")}


def describe(p):
    parts = [f"base {p['base']:.0f} mm"]
    if p["A"]:
        parts.append("A: ≥ lesion width")
    if p["s_mm"] is not None:
        parts.append(f"S: {p['s_half']:.0f} mm if spread > {p['s_mm']:.1f} mm")
    if p["c_mm"] is not None:
        parts.append(f"C: {p['c_half']:.0f} mm if nearest landmark > {p['c_mm']:.0f} mm")
    if p["b_mm"]:
        parts.append(f"B: cover lesions within {p['b_mm']:.0f} mm")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Page helpers
# ---------------------------------------------------------------------------
def svg(fig):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    s = buf.getvalue()
    return s[s.find("<svg"):]


def frontier_chart(cube, adaptive, chosen, target):
    """Coverage against mean box volume: fixed box sizes vs the best adaptive box for each coverage."""
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(cube.volume, cube.coverage, color="#9db7d9", linewidth=2, marker="o", markersize=3,
            label="fixed box (same half-size for every lesion)")
    ax.plot(adaptive.volume, adaptive.coverage, color=BLUE, linewidth=2, marker="o", markersize=3,
            label="adaptive box, best settings for each coverage")
    ax.plot(chosen["volume"], chosen["coverage"], "D", color=BLUE, markersize=9, markeredgecolor="white")
    ax.annotate(f"chosen: {chosen['coverage']:.1f}% at {chosen['volume']:.0f} cm³", (chosen["volume"], chosen["coverage"]),
                xytext=(10, -14), textcoords="offset points", fontsize=9, color=TEXT)
    ax.axhline(target, color="#999999", linestyle=":", linewidth=0.8)
    ax.set_xscale("log"); ax.set_ylim(90, 100.2); ax.set_xlim(left=50)
    ax.grid(color=RULE, linewidth=0.6, which="both"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("mean box volume (cm³, log scale)", color=TEXT)
    ax.set_ylabel("true centre inside the box (%)", color=TEXT)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    return svg(fig)


def html_table(df, digits=1):
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{f(v)}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def font_face():
    css = ""
    for weight, name in ((400, "Lexend-Regular.ttf"), (600, "Lexend-SemiBold.ttf")):
        p = os.path.join(FONT_DIR, name)
        if os.path.exists(p):
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            css += (f"@font-face{{font-family:'Lexend';font-weight:{weight};"
                    f"src:url(data:font/ttf;base64,{b64}) format('truetype');}}\n")
    return css


CSS = """
body{font-family:'Lexend',system-ui,sans-serif;color:#191919;background:#fff;margin:0;line-height:1.5}
main{max-width:1080px;margin:0 auto;padding:40px 32px 80px}
h1{font-size:28px;font-weight:600;margin:0 0 4px} h2{font-size:19px;font-weight:600;margin:44px 0 6px}
.sub{color:#666;margin:0 0 28px} p{max-width:800px} .muted{color:#666;font-size:14px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:8px 0 8px}
.card{border:1px solid #e3e3e3;border-radius:10px;padding:14px 16px}
.card .v{font-size:26px;font-weight:600} .card .l{color:#666;font-size:13px}
table{border-collapse:collapse;margin:12px 0 4px;font-size:14px}
th{background:#f3f3f3;font-weight:600} th,td{border:1px solid #d9d9d9;padding:5px 12px;text-align:center}
td:first-child,th:first-child{text-align:left}
.rule{background:#f7f7f7;border-left:3px solid #257de0;padding:10px 14px;margin:12px 0;max-width:800px}
.steps td{text-align:left;vertical-align:top} .used{color:#191919;font-weight:600} .notused{color:#666}
svg{max-width:100%;height:auto}
"""


def page(sections, title, subtitle):
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{title}</title>"
            f"<style>{font_face()}{CSS}</style></head><body><main><h1>{title}</h1>"
            f"<p class='sub'>{subtitle}</p>{''.join(sections)}</main></body></html>")


def steps_table(best_variant, chosen):
    """Every step and method, and whether it is used."""
    rows = [
        ("1", "Anatomy", "TotalSegmentator, task 'total' (pretrained), on every BL and FU scan; centre of each of the "
         "117 structures in mm. Structures ≤ 500 voxels or cut by the top/bottom of the scan are not used.", "used"),
        ("2", "Starting estimate", f"Landmark estimate {best_variant}: lesion centre at BL + the 1/distance-weighted "
         "mean movement of the 5 nearest structures found in both scans. Also stored: how much those 5 disagree "
         "(spread).", "used"),
        ("", "", "Variants k3, k10 and vertebrae only.", "compared, not used"),
        ("", "", "Estimate fixes: drop structures whose volume changes, drop landmarks that move differently, add the "
         "lesion's own organ, use the uncut end of cut-off structures.", "tested, not used (no gain)"),
        ("3", "Box", f"Adaptive box per lesion: {describe(chosen)}.", "used"),
        ("", "", "Rule A: box at least as wide as the lesion (baseline mask).", "used"),
        ("", "", "Rule B: stretch the box over other lesions nearby at baseline (they may merge).", "used"),
        ("", "", "Rule S: bigger box when the 5 landmarks disagree.", "used"),
        ("", "", "Rule C: bigger box when no landmark is nearby.", "used"),
        ("", "", "Settings: smallest mean box volume with ≥ 99% of TRAIN lesions inside (grid search).", "used"),
        ("", "", "Fixed box with one size for every lesion; separate size per axis.", "compared, not used"),
        ("4", "Check", "The chosen settings applied unchanged to the VALIDATION patients.", "used"),
        ("5", "Failures", "Every train lesion outside its box: likely cause, counts, one figure each (failures/).", "used"),
    ]
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td class='{'used' if s == 'used' else 'notused'}'>{s}</td></tr>"
                   for a, b, c, s in rows)
    return f"<table class='steps'><thead><tr><th>Step</th><th></th><th>Method</th><th>Status</th></tr></thead><tbody>{body}</tbody></table>"


def eval_rows(d, variant, lo, hi, used, inside):
    """The lesions with the chosen landmark columns, their box (corners and centre, FU world mm),
    the rules that enlarged it and whether the true centre is inside."""
    e = d.copy()
    for c in ("err", "dx", "dy", "dz", "x", "y", "z", "used", "volratio", "spread"):
        e[f"landmark_{c}"] = e[f"{variant}_{c}"]
    e["landmark_variant"] = variant
    for k, a in enumerate("xyz"):
        e[f"box_lo_{a}"], e[f"box_hi_{a}"] = lo[:, k], hi[:, k]
    for k, a in enumerate("xyz"):          # box centre: the estimate, unless rule B stretched the box
        e[f"box_centre_{a}"] = (lo[:, k] + hi[:, k]) / 2
    for r in RULES:
        e[f"rule_{r}"] = used[r]
    e["inside_box"] = inside
    return e


# ---------------------------------------------------------------------------
# Final test check: the train settings, unchanged
# ---------------------------------------------------------------------------
def apply_chosen(out, folder):
    settings = pd.read_csv(out / "box_choice.csv").set_index("setting")["value"]
    num = lambda k: None if pd.isna(settings[k]) else float(settings[k])
    chosen = dict(base=num("base"), A=str(settings["A"]) == "True", s_mm=num("s_mm"), s_half=num("s_half"),
                  c_mm=num("c_mm"), c_half=num("c_half"), b_mm=num("b_mm"))
    variant = settings["variant"]
    lesions = pd.read_csv(folder / "lesions.csv")
    d = lesions[lesions["cog_fu_x"].notna()].reset_index(drop=True)
    L = Lesions(d, lesions, variant)
    lo, hi, used = make_boxes(L, chosen)
    cov, n_out, vol, over, inside = score(L, lo, hi)
    e = eval_rows(d, variant, lo, hi, used, inside)
    e.to_csv(folder / "lesions_eval.csv", index=False)
    settings.reset_index().to_csv(folder / "box_choice.csv", index=False)   # Step 4 reads it from here
    split = "/".join(sorted(d.split.unique()))
    report = pd.DataFrame([{"patients": split, "lesions": len(d), "patients (n)": d.patient.nunique(),
                            "inside (%)": cov, "outside": n_out, "mean volume (cm³)": vol,
                            "over LesionLocator patch": over, "no estimate": int(np.isnan(L.est).any(axis=1).sum()),
                            "median error (mm)": e.landmark_err.median(), "mean error (mm)": e.landmark_err.mean(),
                            **{f"rule {r}: boxes enlarged": int(used[r].sum()) for r in RULES}}])
    report.to_csv(folder / f"{split}_coverage.csv", index=False)
    print(f"variant {variant}; settings from train, unchanged: {describe(chosen)}")
    print(report.round(2).T.to_string(header=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser("~/ML_project/work_v02/results/landmark_box"))
    ap.add_argument("--target", type=float, default=99.0, help="coverage the box must reach on TRAIN (%)")
    ap.add_argument("--apply", metavar="FOLDER", help="only apply the chosen settings to FOLDER/lesions.csv (test)")
    args = ap.parse_args()
    out = Path(args.out)
    if args.apply:
        return apply_chosen(out, Path(args.apply))

    lesions = pd.read_csv(out / "lesions.csv")
    truth_rows = lesions[lesions["cog_fu_x"].notna()]
    train_df = truth_rows[truth_rows.split == "train"].reset_index(drop=True)
    val_df = truth_rows[truth_rows.split == "val"].reset_index(drop=True)

    # 1. landmark variant, chosen on TRAIN: lowest median error, then mean
    vrows = []
    for v in VARIANTS:
        e = train_df[f"{v}_err"]
        vrows.append({"variant": v, "median error": e.median(), "mean error": e.mean(),
                      "MEDz": train_df[f"{v}_dz"].median(), "CPM@10 (%)": 100 * (e <= 10).mean(),
                      "no estimate": int(e.isna().sum())})
    var_tab = pd.DataFrame(vrows)
    variant = var_tab.sort_values(["median error", "mean error"]).iloc[0]["variant"]

    Ltr = Lesions(train_df, lesions[lesions.split == "train"], variant)
    spread_pct = {q: float(np.nanpercentile(train_df[f"{variant}_spread"], q)) for q in GRID["s_pct"]}

    # 2. settings search on TRAIN: all four rules, and each rule switched off
    sets = {"all four rules (A, B, S, C)": "ABSC", "without A": "BSC", "without B": "ASC",
            "without S": "ABC", "without C": "ABS"}
    results = {name: search(Ltr, spread_pct, on) for name, on in sets.items()}
    chosen_row = best(results["all four rules (A, B, S, C)"], args.target)
    if chosen_row is None:
        raise SystemExit(f"No settings reach {args.target}% on train; widen the grid.")
    chosen = params(chosen_row)
    cube = pd.DataFrame([{"half": h, **dict(zip(("coverage", "outside", "volume", "over_patch"),
                                                score(Ltr, Ltr.est - h, Ltr.est + h)[:4]))} for h in CUBE])
    cube_best = cube[cube.coverage >= args.target].iloc[0]

    # 3. apply to TRAIN and VALIDATION (val: the train settings, unchanged)
    report, eval_parts = [], []
    split_sets = [("train", train_df, Ltr)]
    if len(val_df):
        split_sets.append(("val", val_df, Lesions(val_df, lesions[lesions.split == "val"], variant)))
    for split, d, L in split_sets:
        lo, hi, used = make_boxes(L, chosen)
        cov, n_out, vol, over, inside = score(L, lo, hi)
        cb = score(L, L.est - cube_best.half, L.est + cube_best.half)
        report.append({"patients": split, "lesions": len(d), "inside (%)": cov, "outside": n_out,
                       "mean volume (cm³)": vol, "over LesionLocator patch": over,
                       f"fixed {cube_best.half:.0f} mm: inside (%)": cb[0], f"fixed {cube_best.half:.0f} mm: volume (cm³)": cb[2]})
        eval_parts.append(eval_rows(d, variant, lo, hi, used, inside))
    report = pd.DataFrame(report)
    pd.concat(eval_parts).to_csv(out / "lesions_eval.csv", index=False)

    # each rule's contribution: switched off, with the other settings unchanged (train and val)
    contrib = []
    for r in "ABSC":
        p = dict(chosen)
        if r == "A": p["A"] = False
        if r == "S": p["s_mm"] = None
        if r == "C": p["c_mm"] = None
        if r == "B": p["b_mm"] = 0
        row = {"switched off": f"rule {r} ({RULES[r]})"}
        for split, d, L in split_sets:
            cov, n_out, vol, _, _ = score(L, *make_boxes(L, p)[:2])
            row[f"{split}: inside (%)"] = cov; row[f"{split}: volume (cm³)"] = vol
        contrib.append(row)
    contrib = pd.DataFrame(contrib)
    lesions_per_rule = pd.DataFrame([{"rule": f"{r} ({RULES[r]})",
                                      **{f"{s}: boxes enlarged": int(e[f"rule_{r}"].sum()) for (s, _, _), e in zip(split_sets, eval_parts)}}
                                     for r in RULES])

    # settings search summary: best per rule set
    srows = []
    for name, res in results.items():
        b = best(res, args.target)
        srows.append({"rules": name, "settings": describe(params(b)) if b is not None else "–",
                      "train inside (%)": b["coverage"] if b is not None else np.nan,
                      "mean volume (cm³)": b["volume"] if b is not None else np.nan})
    srows.append({"rules": "fixed box", "settings": f"half-size {cube_best.half:.0f} mm",
                  "train inside (%)": cube_best.coverage, "mean volume (cm³)": cube_best.volume})
    search_tab = pd.DataFrame(srows)

    # frontier: for each coverage level, the smallest mean volume (all four rules)
    allr = results["all four rules (A, B, S, C)"].sort_values("volume")
    allr = allr[allr.coverage >= 90]
    front = allr[allr.coverage > allr.coverage.cummax().shift(fill_value=0)]

    # 4. outputs
    pd.DataFrame([{"setting": k, "value": v} for k, v in {
        "variant": variant, "target_coverage": args.target, **chosen,
        "s_pct": chosen_row["s_pct"], "train_coverage": report.iloc[0]["inside (%)"],
        "train_mean_volume_cm3": report.iloc[0]["mean volume (cm³)"]}.items()]).to_csv(out / "box_choice.csv", index=False)

    tr = report.iloc[0]
    va = report.iloc[1] if len(report) > 1 else None
    card = lambda v, l: f"<div class='card'><div class='v'>{v}</div><div class='l'>{l}</div></div>"
    cards = [card(f"{tr['inside (%)']:.1f}%", f"train lesions inside (target ≥ {args.target:.0f}%)")]
    if va is not None:
        cards.append(card(f"{va['inside (%)']:.1f}%", "validation lesions inside (same settings)"))
    cards.append(card(f"{tr['mean volume (cm³)']:.0f} cm³", "mean box volume (train)"))
    cards.append(card(f"{cube_best.volume:.0f} cm³", f"fixed box for {args.target:.0f}%: half-size {cube_best.half:.0f} mm"))
    cards = "<div class='cards'>" + "".join(cards) + "</div>"
    p = chosen
    sections = [
        cards,
        "<h2>1. Steps and methods</h2>" + steps_table(variant, chosen),
        "<h2>2. When is a lesion inside its box?</h2><p>The box is centred on the landmark estimate of the lesion's "
        "follow-up centre. A lesion counts as <b>inside</b> when its true follow-up centre (cog_fu, used only for "
        "this check) is within the box on x, y and z. A lesion without a landmark estimate counts as outside.</p>",
        f"<h2>3. Starting estimate</h2><p>Landmark variants on train; the lowest median error is used: "
        f"<b>{variant}</b>.</p>" + html_table(var_tab),
        "<h2>4. The adaptive box</h2><p>Every lesion gets its own box. All rules use only information available "
        "before the follow-up is examined.</p>"
        f"<div class='rule'><b>Start:</b> half-size {p['base']:.0f} mm on x, y and z.<br>"
        f"<b>A, lesion width:</b> half-size at least half the lesion's largest extent in the baseline mask.<br>"
        f"<b>S, landmarks disagree:</b> half-size {p['s_half']:.0f} mm if the 5 landmarks' movements differ from "
        f"their average by more than {p['s_mm']:.1f} mm (the {chosen_row['s_pct']:.0f}th percentile on train).<br>"
        f"<b>C, no landmark nearby:</b> half-size {p['c_half']:.0f} mm if the nearest landmark is more than "
        f"{p['c_mm']:.0f} mm away.<br>"
        f"<b>B, neighbouring lesions:</b> the box also covers the estimate (± {p['base']:.0f} mm) of every other "
        f"lesion within {p['b_mm']:.0f} mm at baseline, because nearby lesions may merge.</div>"
        + html_table(lesions_per_rule, 0),
        f"<h2>5. Choosing the settings (train)</h2><p>Every combination of the settings on a grid was tried "
        f"(base 20–70 mm, S at the 50/75/90th spread percentile, C at 50/80/100 mm, extra size 10–80 mm, "
        f"B radius 20/30/50 mm). Kept: the smallest mean box volume with at least {args.target:.0f}% of the train "
        f"lesions inside. The same search without one rule shows what that rule is worth.</p>"
        + html_table(search_tab) +
        frontier_chart(cube, front, chosen_row, args.target) +
        "<p class='muted'>Each point of the blue line is the best adaptive box for that coverage; the light line "
        "is the same box size for every lesion.</p>",
        "<h2>6. Check on the validation patients</h2><p>The settings chosen on train, applied unchanged.</p>"
        + html_table(report) +
        "<p>What each rule adds: the chosen settings with one rule switched off.</p>" + html_table(contrib),
        "<h2>7. Lesions outside their box</h2><p>Figures and counts for every train lesion outside its box: "
        "<code>failures/</code> (made by failure_analysis.py).</p>",
    ]
    subtitle = (f"Settings chosen on {len(train_df)} train lesions ({train_df.patient.nunique()} patients)"
                + (f"; checked on {len(val_df)} validation lesions ({val_df.patient.nunique()} patients)" if len(val_df) else "")
                + f". Test patients were not used to choose anything (final test check: test/test_coverage.csv). "
                + f"Generated {date.today().isoformat()}.")
    (out / "box_selection.html").write_text(page(sections, "The adaptive follow-up box", subtitle), encoding="utf-8")
    print(f"variant {variant}; chosen: {describe(chosen)}")
    print(report.round(2).to_string(index=False))
    print(search_tab.round(2).to_string(index=False))
    print(contrib.round(2).to_string(index=False))
    print(lesions_per_rule.to_string(index=False))


if __name__ == "__main__":
    main()
