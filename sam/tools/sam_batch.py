#!/usr/bin/env python3
"""
Run SAM over every scorable lesion in a split and write a per_lesion.csv that
rebuild_table.py can read unchanged.

    cd ~/ML_project/sam
    python tools/sam_batch.py --split=val
    python tools/sam_batch.py --split=train

Embeddings are computed ONCE per patient and reused across that patient's
lesions -- that is where the speed comes from, so never move the embedding
call inside the lesion loop.

OUTPUT COLUMN NAMING -- read this before interpreting the table:
to stay drop-in compatible with rebuild_table.py, SAM's error is written to
the column named `err_lesionlocator_mm`, and `pred_*` holds SAM's prediction.
So in the rebuilt table the row labelled "LL (found only)" is really SAM.
Extra columns `sam_score`, `sam_pred_vox_*` and `seconds` are appended.
`pred_voxels` is always 1: SAM never abstains.

All coordinates are written in PHYSICAL MM (FU frame), which is what
rebuild_table.py's unit check expects.
"""
import os, sys, csv, json, time, traceback
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from interfaces import init, get_embedding, get_sim_embed_semantic_loc
from utils import read_image

os.chdir(os.path.join(os.path.dirname(__file__), os.pardir))

import SimpleITK as sitk

CONFIG   = 'configs/samv2/samv2_NIHLN.py'
CKPT     = 'checkpoints/SAMv2_iter_20000.pth'
ROOT     = '/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT'
SPLIT    = 'val'
OUT      = None
LIMIT    = 0                     # >0 = only this many patients, for a smoke test
ONLY     = None                  # --patients=a,b,c  -> run only these
SCORABLE = {"UNCHANGED", "MERGING"}

for a in sys.argv[1:]:
    if   a.startswith('--split='): SPLIT = a.split('=', 1)[1]
    elif a.startswith('--root='):  ROOT  = a.split('=', 1)[1]
    elif a.startswith('--out='):   OUT   = a.split('=', 1)[1]
    elif a.startswith('--limit='): LIMIT = int(a.split('=', 1)[1])
    elif a.startswith('--patients='): ONLY = [p for p in a.split('=', 1)[1].split(',') if p]
OUT = OUT or f'results_sam/{SPLIT}/per_lesion.csv'
IN  = f'{ROOT}/inputsTr'

# --- refuse to run on a login node -----------------------------------------
# the model runs in fp16; on CPU that dies with
#   RuntimeError: "Unfold3dCopyCPU" not implemented for 'Half'
import torch
if '--no-cudnn' in sys.argv:
    torch.backends.cudnn.enabled = False; print('cuDNN disabled')
if not torch.cuda.is_available():
    sys.exit(
        "\nERROR: no GPU visible -- you are on a login node.\n\n"
        "  srun --partition=gpu --gres=gpu:tesla:1 --cpus-per-task=4 "
        "--mem=64G --time=02:00:00 --pty bash\n\n"
        "then, once the new prompt appears:\n"
        "  cd ~/ML_project/sam && source env.sh && "
        f"python tools/sam_batch.py --split={SPLIT}\n")
print(f'GPU: {torch.cuda.get_device_name(0)}')

COLS = ['patient', 'lesion_id', 'lesion_type', 'topology', 'pred_voxels',
        'true_x', 'true_y', 'true_z', 'init_x', 'init_y', 'init_z',
        'pred_x', 'pred_y', 'pred_z', 'err_initial_mm', 'err_lesionlocator_mm',
        'sam_score', 'sam_pred_vox_x', 'sam_pred_vox_y', 'sam_pred_vox_z',
        'seconds', 'note']


# ------------------------------------------------------------- geometry ----
_hdr = {}
def header(path):
    if path not in _hdr:
        r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
        _hdr[path] = (np.array(r.GetOrigin()), np.array(r.GetSpacing()),
                      np.array(r.GetDirection()).reshape(3, 3),
                      sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(r.GetDirection()))
    return _hdr[path]

def to_mm(path, idx):
    o, s, d, _ = header(path)
    return o + d @ (np.asarray(idx, float) * s)

def parse(v):
    v = (v or '').strip()
    return np.array([float(x) for x in v.split()]) if v else None


# ---------------------------------------------------------------- split ----
patients = json.load(open(f'{ROOT}/data_split.json'))[SPLIT]
if ONLY:  patients = [p for p in patients if p in ONLY] or ONLY
if LIMIT: patients = patients[:LIMIT]
print(f'split={SPLIT}  {len(patients)} patients  ->  {OUT}')

os.makedirs(os.path.dirname(OUT), exist_ok=True)

t0 = time.time()
model = init(CONFIG, CKPT)
print(f'model loaded in {time.time()-t0:.1f}s\n')

rows, n_done, n_fail, orientations = [], 0, 0, set()

for pi, pid in enumerate(patients, 1):
    csv_path = f'{IN}/{pid}.csv'
    if not os.path.exists(csv_path):
        print(f'[{pi}/{len(patients)}] {pid}: no csv, skipping'); continue

    lesions = [r for r in csv.DictReader(open(csv_path))
               if (r.get('topology_class') or '').strip().upper() in SCORABLE
               and (r.get('cog_bl') or '').strip()
               and (r.get('cog_fu') or '').strip()]
    if not lesions:
        print(f'[{pi}/{len(patients)}] {pid}: no scorable lesions'); continue

    # lesions in one patient may be annotated on DIFFERENT baseline / follow-up
    # images. Group by (img_id_bl, img_id_fu) and embed once per group -- using
    # one image for the whole patient silently mislocates every lesion that
    # belongs to another.
    groups = {}
    for r in lesions:
        k = (int(float(r.get('img_id_bl') or 0)), int(float(r.get('img_id_fu') or 0)))
        groups.setdefault(k, []).append(r)
    if len(groups) > 1:
        print(f'    {pid}: {len(groups)} image pairs -> ' +
              ', '.join(f'BL{a:02d}/FU{b:02d} x{len(g)}' for (a, b), g in groups.items()))

    t_patient, errs_patient = time.time(), []
    for (bl_id, fu_id), lesions in groups.items():
      im1_file = f'{IN}/{pid}_BL_img_{bl_id:02d}.nii.gz'
      im2_file = f'{IN}/{pid}_FU_img_{fu_id:02d}.nii.gz'

      tp = time.time()
      try:
          orientations.add(header(im1_file)[3]); orientations.add(header(im2_file)[3])
          im1, normed_im1, ni1 = read_image(im1_file, is_MRI=False)
          im2, normed_im2, ni2 = read_image(im2_file, is_MRI=False)
          emb1 = get_embedding(normed_im1, model)
          emb2 = get_embedding(normed_im2, model)
          shape2 = (im2['shape'][3], im2['shape'][1], im2['shape'][2])
      except Exception as e:
          print(f'[{pi}/{len(patients)}] {pid} BL{bl_id:02d}/FU{fu_id:02d}: '
                f'LOAD FAILED {type(e).__name__}: {e}')
          n_fail += len(lesions); continue
      t_load = time.time() - tp

      errs = []
      for r in lesions:
          lid = str(r['lesion_id']).strip()
          d = dict.fromkeys(COLS, '')
          d.update(patient=pid, lesion_id=lid,
                   lesion_type=(r.get('lesion_type') or r.get('site') or ''),
                   topology=(r.get('topology_class') or '').strip().upper(),
                   pred_voxels=1)
          tl = time.time()
          try:
              cog_bl = parse(r['cog_bl']); cog_fu = parse(r['cog_fu'])
              true_mm = to_mm(im2_file, cog_fu)
              d.update(zip(('true_x', 'true_y', 'true_z'), np.round(true_mm, 4)))

              cp = parse(r.get('cog_propagated'))
              if cp is not None:
                  init_mm = to_mm(im2_file, cp)
                  d.update(zip(('init_x', 'init_y', 'init_z'), np.round(init_mm, 4)))
                  d['err_initial_mm'] = round(float(np.linalg.norm(true_mm - init_mm)), 4)

              pt_n, score = get_sim_embed_semantic_loc(
                  emb1, emb2, np.array(cog_bl) * ni1, shape2,
                  norm_info=ni2, write_sim=False, use_sim_coarse=True)
              pred_vox = np.asarray(pt_n, dtype=float)
              pred_mm = to_mm(im2_file, pred_vox)
              err = float(np.linalg.norm(true_mm - pred_mm))

              d.update(zip(('pred_x', 'pred_y', 'pred_z'), np.round(pred_mm, 4)))
              d.update(zip(('sam_pred_vox_x', 'sam_pred_vox_y', 'sam_pred_vox_z'),
                           np.round(pred_vox, 2)))
              d['err_lesionlocator_mm'] = round(err, 4)
              d['sam_score'] = round(float(score), 6)
              errs.append(err); n_done += 1
          except Exception as e:
              d['note'] = f'{type(e).__name__}: {e}'
              d['pred_voxels'] = 0
              n_fail += 1
              traceback.print_exc(limit=1)
          d['seconds'] = round(time.time() - tl, 3)
          rows.append(d)

      errs_patient += errs
      med = np.median(errs) if errs else float('nan')
      print(f'[{pi}/{len(patients)}] {pid} BL{bl_id:02d}/FU{fu_id:02d}: '
            f'{len(lesions):3d} lesions  load {t_load:5.1f}s  '
            f'median {med:7.1f} mm  total {time.time()-tp:5.1f}s')

      del emb1, emb2, im1, im2, normed_im1, normed_im2
      try:
          import torch; torch.cuda.empty_cache()
      except Exception:
          pass

    with open(OUT, 'w', newline='') as fh:          # rewrite each patient: crash-safe
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------- summary -----
e = np.array([float(r['err_lesionlocator_mm']) for r in rows
              if str(r['err_lesionlocator_mm']).strip() != ''])
print(f'\n{"="*62}\nwrote {len(rows)} rows to {OUT}')
print(f'matched {n_done}, failed {n_fail}, total {time.time()-t0:.1f}s')
print(f'orientations seen: {sorted(orientations)}  (SAM assumes LPS)')
if e.size:
    print(f'\nSAM on {e.size} lesions:')
    print(f'  mean {e.mean():7.2f}   median {np.median(e):7.2f}')
    for t in (5, 10, 15, 20):
        print(f'  CPM@{t:<3}{100*(e<=t).mean():6.1f}%')
print(f'\nnow:  python rebuild_table.py --per={OUT}')
print('(the row labelled "LL (found only)" in that table is SAM -- see header)')