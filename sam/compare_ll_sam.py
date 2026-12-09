#!/usr/bin/env python3
"""
Join the LesionLocator and SAM per-lesion results and answer the question that
matters: what does SAM do on the 75 lesions where LL returns nothing?

    python compare_ll_sam.py \
        --ll=~/ML_project/work_v02/results/lesionlocator_val/evaluation/per_lesion.csv \
        --sam=~/ML_project/sam/results_sam/val/per_lesion.csv

Needs nothing but numpy -- run it in whichever env is handy.
"""
import csv, os, sys
import numpy as np

LL  = '~/ML_project/work_v02/results/lesionlocator_val/evaluation/per_lesion.csv'
SAM = '~/ML_project/sam/results_sam/val/per_lesion.csv'
SCORABLE = {'UNCHANGED', 'MERGING'}
THRESH = (5, 10, 15, 20)

for a in sys.argv[1:]:
    if   a.startswith('--ll='):  LL  = a.split('=', 1)[1]
    elif a.startswith('--sam='): SAM = a.split('=', 1)[1]
LL, SAM = os.path.expanduser(LL), os.path.expanduser(SAM)


def num(v):
    s = str(v or '').strip()
    if s in ('', '-', '–', 'nan', 'NaN', 'None', 'NA'): return None
    try:
        f = float(s); return None if np.isnan(f) else f
    except ValueError:
        return None

def vec(r, p):
    xs = [num(r.get(f'{p}_{a}')) for a in 'xyz']
    return None if any(v is None for v in xs) else np.array(xs, float)

def dist(a, b):
    return None if a is None or b is None else float(np.linalg.norm(a - b))

def key(r):
    return (str(r['patient']).strip(), str(r['lesion_id']).strip())

def stats(errs, label, total=None):
    e = np.array([v for v in errs if v is not None], float)
    if e.size == 0: return f'{label:<34}{"-- no data --":>12}'
    s = (f'{label:<34}{e.size:>5}{e.mean():>9.2f}{np.median(e):>9.2f}'
         + ''.join(f'{100*(e<=t).mean():>8.1f}%' for t in THRESH))
    if total and e.size != total: s += '  <- partial'
    return s

def header(title):
    print(f'\n{title}')
    h = f'{"":<34}{"n":>5}{"mean":>9}{"median":>9}' + ''.join(f'{"CPM@"+str(t):>9}' for t in THRESH)
    print(h); print('-' * len(h))


# ------------------------------------------------------------------ load ---
ll  = {key(r): r for r in csv.DictReader(open(LL))}
sam = {key(r): r for r in csv.DictReader(open(SAM))}
print(f'LL rows  {len(ll)}   from {LL}')
print(f'SAM rows {len(sam)}  from {SAM}')

both = [k for k in sam
        if k in ll and (sam[k].get('topology') or '').strip().upper() in SCORABLE]
print(f'joined scorable lesions: {len(both)}')
missing = [k for k in sam if k not in ll]
if missing:
    print(f'  {len(missing)} SAM lesions absent from LL file, e.g. {missing[:3]}')

# ------------------------------------------------------------- assemble ----
rec = []
for k in both:
    a, b = ll[k], sam[k]
    truth = vec(b, 'true') if vec(b, 'true') is not None else vec(a, 'true')
    e_sam = num(b.get('err_lesionlocator_mm'))           # SAM's error (see sam_batch header)
    if e_sam is None: e_sam = dist(truth, vec(b, 'pred'))
    found = (num(a.get('pred_voxels')) or 0) > 0
    e_ll  = num(a.get('err_lesionlocator_mm')) if found else None
    if found and e_ll is None: e_ll = dist(truth, vec(a, 'pred'))
    rec.append(dict(key=k, truth=truth, found=found,
                    e_init=num(a.get('err_initial_mm')) or dist(truth, vec(a, 'init')),
                    e_ll=e_ll, e_sam=e_sam,
                    p_ll=vec(a, 'pred') if found else None,
                    p_sam=vec(b, 'pred'),
                    score=num(b.get('sam_score')),
                    site=(b.get('lesion_type') or a.get('lesion_type') or '?')))

F = [r for r in rec if r['found']]
B = [r for r in rec if not r['found']]
print(f'\nLL found: {len(F)}    LL blank: {len(B)}')

# ------------------------------------------------------- the key question --
header(f'THE 75: lesions where LL returns NOTHING  (n={len(B)})')
print(stats([r['e_init'] for r in B], 'initial estimate (cog_prop)', len(B)))
print(stats([r['e_sam']  for r in B], 'SAM', len(B)))

header(f'Where LL DOES fire  (n={len(F)})')
print(stats([r['e_init'] for r in F], 'initial estimate', len(F)))
print(stats([r['e_ll']   for r in F], 'LesionLocator', len(F)))
print(stats([r['e_sam']  for r in F], 'SAM', len(F)))

# ------------------------------------------------------------ strategies ---
header(f'FULL SET strategies  (n={len(rec)})')
print(stats([r['e_init'] for r in rec], 'initial estimate', len(rec)))
print(stats([r['e_sam']  for r in rec], 'SAM everywhere', len(rec)))
print(stats([r['e_ll'] if r['found'] else r['e_init'] for r in rec],
            'LL, blank -> initial', len(rec)))
print(stats([r['e_ll'] if r['found'] else r['e_sam'] for r in rec],
            'LL, blank -> SAM   <<<', len(rec)))

# gating: distrust LL when it disagrees with SAM by more than tau
header('LL gated by SAM   (disagree > tau -> take SAM)')
for tau in (10, 15, 20, 25, 30, 40, 50):
    errs, switched = [], 0
    for r in rec:
        if not r['found']:
            errs.append(r['e_sam']); continue
        d = dist(r['p_ll'], r['p_sam'])
        if d is not None and d > tau:
            errs.append(r['e_sam']); switched += 1
        else:
            errs.append(r['e_ll'])
    print(stats(errs, f'tau = {tau:>3} mm   ({switched:>3} switched)', len(rec)))

# -------------------------------------------------------------- by site ----
sites = {}
for r in rec: sites.setdefault(r['site'] or '?', []).append(r)
if len(sites) > 1:
    header('SAM median error by lesion site')
    for s, g in sorted(sites.items(), key=lambda kv: -len(kv[1])):
        e = np.array([x['e_sam'] for x in g if x['e_sam'] is not None])
        if e.size:
            print(f'{s:<34}{e.size:>5}{e.mean():>9.2f}{np.median(e):>9.2f}'
                  + ''.join(f'{100*(e<=t).mean():>8.1f}%' for t in THRESH))
    print('\n  (README warns SAM is weak on bowel/muscle/fat/skin -- check those rows)')

# ------------------------------------------------------------ the score ----
sc = [(r['score'], r['e_sam']) for r in rec if r['score'] is not None and r['e_sam'] is not None]
if sc:
    sc.sort()
    a = np.array(sc)
    print('\n\nis sam_score a usable confidence signal?')
    print(f'  {"score quartile":<22}{"n":>5}{"median err":>12}')
    for i in range(4):
        q = a[i*len(a)//4:(i+1)*len(a)//4]
        if len(q):
            print(f'  {q[0,0]:.3f} - {q[-1,0]:.3f}{"":<6}{len(q):>5}{np.median(q[:,1]):>12.1f}')
    print('  a clean monotone trend means score is usable for gating; flat means it is not.')