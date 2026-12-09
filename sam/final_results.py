#!/usr/bin/env python3
"""
The two deck tables.

TABLE A -- fallbacks, scored only on lesions where LesionLocator returns nothing
TABLE B -- whole-pipeline strategies, every row on the identical lesion set

    python final_results.py --split=val   --sam=results_sam/val/per_lesion_no_e2c.csv
    python final_results.py --split=train --sam=results_sam/train/per_lesion.csv
"""
import csv, glob, os, sys
import numpy as np
import SimpleITK as sitk

ROOT  = '/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT'
W2    = '/gpfs/helios/home/melles/ML_project/work_v02'
SPLIT, SAMP, LLP = 'val', None, None
REJECT_MM, MIN_OTHERS = 50.0, 3
SCORABLE = {'UNCHANGED', 'MERGING'}
T = (5, 10, 15, 20)

for a in sys.argv[1:]:
    if   a.startswith('--split='): SPLIT = a.split('=', 1)[1]
    elif a.startswith('--sam='):   SAMP  = a.split('=', 1)[1]
    elif a.startswith('--ll='):    LLP   = a.split('=', 1)[1]
    elif a.startswith('--reject='): REJECT_MM = float(a.split('=', 1)[1])
SAMP = SAMP or f'results_sam/{SPLIT}/per_lesion.csv'
LLP  = LLP  or f'{W2}/results/lesionlocator_{SPLIT}/evaluation/per_lesion.csv'


def num(v):
    s = str(v or '').strip()
    if s in ('', '-', '–', 'nan', 'None', 'NA'): return None
    try:
        f = float(s); return None if np.isnan(f) else f
    except ValueError: return None

def vec(r, p):
    xs = [num(r.get(f'{p}_{a}')) for a in 'xyz']
    return None if any(v is None for v in xs) else np.array(xs, float)

_h = {}
def mm(path, idx):
    if path not in _h:
        rd = sitk.ImageFileReader(); rd.SetFileName(path); rd.ReadImageInformation()
        _h[path] = (np.array(rd.GetOrigin()), np.array(rd.GetSpacing()),
                    np.array(rd.GetDirection()).reshape(3, 3))
    o, s, d = _h[path]
    return o + d @ (np.asarray(idx, float) * s)

def table(rows, title, n_expect):
    print(f'\n{title}')
    hdr = f'{"":<40}{"n":>5}{"mean":>9}{"median":>9}' + ''.join(f'{"CPM@"+str(t):>9}' for t in T)
    print(hdr); print('-' * len(hdr))
    for name, errs in rows:
        e = np.array([x for x in errs if x is not None], float)
        if e.size == 0:
            print(f'{name:<40}{0:>5}' + f'{"--":>9}' * (2 + len(T))); continue
        flag = '' if e.size == n_expect else f'  ({n_expect-e.size} missing)'
        print(f'{name:<40}{e.size:>5}{e.mean():>9.2f}{np.median(e):>9.2f}'
              + ''.join(f'{100*(e<=t).mean():>8.1f}%' for t in T) + flag)


# --------------------------------------------------------------- assemble --
ll  = {(r['patient'], r['lesion_id']): r for r in csv.DictReader(open(LLP))}
sam = {(r['patient'], r['lesion_id']): r for r in csv.DictReader(open(SAMP))}
meta = {}
for f in glob.glob(f'{ROOT}/inputsTr/*.csv'):
    pid = os.path.basename(f)[:-4]
    for r in csv.DictReader(open(f)):
        meta[(pid, str(r['lesion_id']).strip())] = r

rec, by_pat = [], {}
for k, s in sam.items():
    l = ll.get(k)
    m = meta.get(k)
    if l is None or m is None: continue
    if (s.get('topology') or '').strip().upper() not in SCORABLE: continue
    truth = vec(s, 'true') if vec(s, 'true') is not None else vec(l, 'true')
    if truth is None or not (m.get('cog_bl') or '').strip(): continue
    try:
        cog_bl = mm(f"{ROOT}/inputsTr/{k[0]}_BL_img_"
                    f"{int(float(m.get('img_id_bl') or 0)):02d}.nii.gz",
                    [float(v) for v in m['cog_bl'].split()])
    except Exception:
        continue
    r = dict(key=k, truth=truth, cog_bl=cog_bl,
             fired=(num(l.get('pred_voxels')) or 0) > 0,
             p_ll=vec(l, 'pred'), p_init=vec(l, 'init'), p_sam=vec(s, 'pred'),
             e_ll=num(l.get('err_lesionlocator_mm')),
             e_init=num(l.get('err_initial_mm')),
             e_sam=num(s.get('err_lesionlocator_mm')),
             site=(s.get('lesion_type') or '?'))
    rec.append(r); by_pat.setdefault(k[0], []).append(r)

blanks = [r for r in rec if not r['fired']]
fired  = [r for r in rec if r['fired']]
print(f'{SPLIT}: {len(rec)} lesions both models saw   '
      f'({len(fired)} LL fired, {len(blanks)} LL blank, '
      f'{len(by_pat)} patients)')

# -------------------------------------------------- consensus displacement --
cons, rejected = {}, set()
for pid, g in by_pat.items():
    disp = {r['key']: r['p_ll'] - r['cog_bl'] for r in g
            if r['fired'] and r['p_ll'] is not None}
    for r in g:
        others = np.array([v for kk, v in disp.items() if kk != r['key']])
        if len(others) < MIN_OTHERS: continue
        md = np.median(others, axis=0)
        dev = np.linalg.norm(others - md, axis=1)
        mad = float(np.median(np.abs(dev - np.median(dev)))) or 1.0
        keep = others[dev <= np.median(dev) + 2 * 1.4826 * mad]
        if len(keep) >= MIN_OTHERS: md = np.median(keep, axis=0)
        cons[r['key']] = float(np.linalg.norm(r['truth'] - (r['cog_bl'] + md)))
        if r['key'] in disp and float(np.linalg.norm(disp[r['key']] - md)) > REJECT_MM:
            rejected.add(r['key'])
print(f'consensus available for {len(cons)}/{len(rec)} lesions '
      f'(rest have <{MIN_OTHERS} siblings); {len(rejected)} LL preds rejected')

def cons_or(r, alt):
    """consensus fallback, or `alt` when consensus is unavailable"""
    return cons.get(r['key'], alt)


# ------------------------------------------------------------- TABLE A -----
table([
    ('consensus (current fallback)',   [cons.get(r['key'])  for r in blanks]),
    ('cog_propagated (not clinical)',  [r['e_init']         for r in blanks]),
    ('SAM  <<<',                       [r['e_sam']          for r in blanks]),
], f'TABLE A -- fallback quality on the {len(blanks)} lesions where LL returns NOTHING',
   len(blanks))

strict = [r for r in blanks if cons.get(r['key']) is not None
          and r['e_init'] is not None and r['e_sam'] is not None]
if strict and len(strict) != len(blanks):
    table([
        ('consensus (current fallback)',  [cons[r['key']] for r in strict]),
        ('cog_propagated (not clinical)', [r['e_init']    for r in strict]),
        ('SAM  <<<',                      [r['e_sam']     for r in strict]),
    ], f'   same, restricted to the {len(strict)} lesions where all three exist', len(strict))


# ------------------------------------------------------------- TABLE B -----
def pipe_ll_consensus(r):
    if r['fired'] and r['key'] not in rejected: return r['e_ll']
    return cons_or(r, r['e_init'])

def pipe_ll_sam(r):
    return r['e_ll'] if r['fired'] else r['e_sam']

def pipe_ll_gated_sam(r):
    if r['fired'] and r['key'] not in rejected: return r['e_ll']
    return r['e_sam']

table([
    ('provided baseline (cog_propagated)', [r['e_init'] for r in rec]),
    ('SAM alone',                          [r['e_sam']  for r in rec]),
    ('LL, blank -> cog_propagated',        [r['e_ll'] if r['fired'] else r['e_init'] for r in rec]),
    ('LL + consensus  (CURRENT)',          [pipe_ll_consensus(r) for r in rec]),
    ('LL, blank -> SAM  (PROPOSED)',       [pipe_ll_sam(r)       for r in rec]),
    ('LL + consensus gate, else SAM',      [pipe_ll_gated_sam(r) for r in rec]),
], f'TABLE B -- whole pipeline, all {len(rec)} lesions, identical set every row', len(rec))

print(f'\nLL alone, on the {len(fired)} lesions it fired on only (not comparable to above):')
e = np.array([r['e_ll'] for r in fired if r['e_ll'] is not None], float)
if e.size:
    print(f'{"":<40}{e.size:>5}{e.mean():>9.2f}{np.median(e):>9.2f}'
          + ''.join(f'{100*(e<=t).mean():>8.1f}%' for t in T))

# ------------------------------------------------------------- by site -----
sites = {}
for r in blanks: sites.setdefault(r['site'], []).append(r)
print(f'\nfallback on LL-blank lesions, by site (median mm)')
print(f'{"site":<24}{"blanks":>8}{"consensus":>12}{"cog_prop":>11}{"SAM":>9}')
print('-' * 64)
for s, g in sorted(sites.items(), key=lambda kv: -len(kv[1])):
    def md(xs):
        xs = [x for x in xs if x is not None]
        return np.median(xs) if xs else float('nan')
    print(f'{s:<24}{len(g):>8}{md([cons.get(r["key"]) for r in g]):>12.1f}'
          f'{md([r["e_init"] for r in g]):>11.1f}{md([r["e_sam"] for r in g]):>9.1f}')