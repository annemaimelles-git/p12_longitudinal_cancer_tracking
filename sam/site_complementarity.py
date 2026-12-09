#!/usr/bin/env python3
"""
Do LesionLocator and SAM fail on DIFFERENT lesion sites?

For every site, reports LL and SAM side by side on the SAME lesions, plus what
a site-aware combination would give. Only lesions where both models produced a
usable number are compared -- a mismatched denominator is what makes a
complementarity claim fall apart under questioning.

    python site_complementarity.py \
        --ll=~/ML_project/work_v02/results/lesionlocator_val/evaluation/per_lesion.csv \
        --sam=~/ML_project/sam/results_sam/val/per_lesion.csv
"""
import csv, os, sys
import numpy as np

LL  = '~/ML_project/work_v02/results/lesionlocator_val/evaluation/per_lesion.csv'
SAM = '~/ML_project/sam/results_sam/val/per_lesion.csv'
SCORABLE = {'UNCHANGED', 'MERGING'}
for a in sys.argv[1:]:
    if   a.startswith('--ll='):  LL  = a.split('=', 1)[1]
    elif a.startswith('--sam='): SAM = a.split('=', 1)[1]
LL, SAM = os.path.expanduser(LL), os.path.expanduser(SAM)


def num(v):
    s = str(v or '').strip()
    if s in ('', '-', '–', 'nan', 'None', 'NA'): return None
    try:
        f = float(s); return None if np.isnan(f) else f
    except ValueError: return None

def med(xs):
    xs = [x for x in xs if x is not None]
    return np.median(xs) if xs else None

def cpm(xs, t):
    xs = [x for x in xs if x is not None]
    return 100.0 * np.mean([x <= t for x in xs]) if xs else None

def f(v, w=8, p=1):
    return f'{v:>{w}.{p}f}' if v is not None else f'{"--":>{w}}'


lrows = {(r['patient'], r['lesion_id']): r for r in csv.DictReader(open(LL))}
srows = {(r['patient'], r['lesion_id']): r for r in csv.DictReader(open(SAM))}

rec = []
for k, s in srows.items():
    l = lrows.get(k)
    if l is None: continue
    if (s.get('topology') or '').strip().upper() not in SCORABLE: continue
    fires = (num(l.get('pred_voxels')) or 0) > 0
    rec.append(dict(
        site=(s.get('lesion_type') or l.get('lesion_type') or '?').strip() or '?',
        fires=fires,
        e_ll=num(l.get('err_lesionlocator_mm')) if fires else None,
        e_sam=num(s.get('err_lesionlocator_mm')),       # SAM's error, see sam_batch header
        e_init=num(l.get('err_initial_mm')),
        score=num(s.get('sam_score'))))

print(f'{len(rec)} joined scorable lesions\n')

# ---- per site, LL vs SAM on lesions where BOTH have a number ---------------
sites = sorted({r['site'] for r in rec}, key=lambda s: -sum(r['site'] == s for r in rec))
print('WHERE LL FIRES -- head to head on identical lesions')
hdr = (f'{"site":<24}{"n both":>8}{"LL med":>9}{"SAM med":>9}{"LL@10":>8}{"SAM@10":>8}'
       f'{"  winner":>12}')
print(hdr); print('-' * len(hdr))
for s in sites:
    g = [r for r in rec if r['site'] == s and r['fires']
         and r['e_ll'] is not None and r['e_sam'] is not None]
    if not g: continue
    ll_m, sa_m = med([r['e_ll'] for r in g]), med([r['e_sam'] for r in g])
    w = 'LL' if ll_m < sa_m else 'SAM'
    print(f'{s:<24}{len(g):>8}{f(ll_m,9)}{f(sa_m,9)}'
          f'{f(cpm([r["e_ll"] for r in g],10),8)}{f(cpm([r["e_sam"] for r in g],10),8)}'
          f'{w:>12}')

# ---- where LL is silent ----------------------------------------------------
print('\nWHERE LL IS SILENT -- can SAM cover it?')
hdr = (f'{"site":<24}{"blanks":>8}{"n SAM":>8}{"init med":>10}{"SAM med":>9}'
       f'{"SAM@10":>8}{"SAM@20":>8}')
print(hdr); print('-' * len(hdr))
for s in sites:
    b = [r for r in rec if r['site'] == s and not r['fires']]
    g = [r for r in b if r['e_sam'] is not None]
    if not b: continue
    print(f'{s:<24}{len(b):>8}{len(g):>8}{f(med([r["e_init"] for r in g]),10)}'
          f'{f(med([r["e_sam"] for r in g]),9)}'
          f'{f(cpm([r["e_sam"] for r in g],10),8)}{f(cpm([r["e_sam"] for r in g],20),8)}')

# ---- blank rate by site ----------------------------------------------------
print('\nLL BLANK RATE BY SITE')
hdr = f'{"site":<24}{"total":>8}{"fires":>8}{"blank":>8}{"blank %":>10}'
print(hdr); print('-' * len(hdr))
for s in sites:
    g = [r for r in rec if r['site'] == s]
    nb = sum(1 for r in g if not r['fires'])
    print(f'{s:<24}{len(g):>8}{len(g)-nb:>8}{nb:>8}{100*nb/len(g):>9.0f}%')

# ---- strategies, all on the same lesions -----------------------------------
usable = [r for r in rec if (r['e_ll'] if r['fires'] else True) is not None
          and r['e_sam'] is not None
          and (not r['fires'] or r['e_ll'] is not None)]
print(f'\nSTRATEGIES  (n={len(usable)}, identical lesion set for every row)')
hdr = f'{"":<40}{"mean":>9}{"median":>9}{"CPM@5":>8}{"CPM@10":>8}{"CPM@20":>8}'
print(hdr); print('-' * len(hdr))

def report(name, pick):
    e = [pick(r) for r in usable]
    e = [x for x in e if x is not None]
    if not e: return
    e = np.array(e)
    print(f'{name:<40}{e.mean():>9.2f}{np.median(e):>9.2f}'
          + ''.join(f'{100*(e<=t).mean():>7.1f}%' for t in (5, 10, 20)))

report('SAM everywhere',               lambda r: r['e_sam'])
report('LL, blank -> SAM',             lambda r: r['e_ll'] if r['fires'] else r['e_sam'])
report('LL, blank -> initial',         lambda r: r['e_ll'] if r['fires'] else r['e_init'])

# site-aware: use SAM wherever SAM's site median beats LL's, else LL
site_pref = {}
for s in sites:
    g = [r for r in rec if r['site'] == s and r['fires']
         and r['e_ll'] is not None and r['e_sam'] is not None]
    if g:
        site_pref[s] = 'SAM' if (med([r['e_sam'] for r in g]) or 1e9) < (med([r['e_ll'] for r in g]) or 1e9) else 'LL'
report('site-aware pick (fitted on val!)',
       lambda r: (r['e_sam'] if site_pref.get(r['site']) == 'SAM' else r['e_ll'])
                 if r['fires'] else r['e_sam'])

# confidence-aware: take SAM when LL silent, or when SAM is very confident
for thr in (0.85, 0.90):
    report(f'LL, but SAM when score > {thr}',
           lambda r, t=thr: r['e_sam'] if (not r['fires'] or (r['score'] or 0) > t) else r['e_ll'])

print(f'\nsite preference fitted on this set: {site_pref}')
print('the site-aware row is fitted on the data it is scored on -- optimistic.')
print('refit it on TRAIN and re-score here before it goes anywhere near a slide.')