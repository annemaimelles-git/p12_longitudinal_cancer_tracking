#!/usr/bin/env python3
"""
Why do this patient's lesions index out of bounds?

Prints every shape and scaling factor between the CSV coordinate and the
embedding array, for one patient, and marks which lesions fall outside.

    python tools/diag_3988.py 3988c7f88e
    python tools/diag_3988.py 2ba100d604     # a patient that works, for contrast
"""
import os, sys, csv
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from interfaces import init, get_embedding
from utils import read_image
os.chdir(os.path.join(os.path.dirname(__file__), os.pardir))
import SimpleITK as sitk

CONFIG = 'configs/samv2/samv2_NIHLN.py'
CKPT   = 'checkpoints/SAMv2_iter_20000.pth'
DATA   = '/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr'
PID    = sys.argv[1] if len(sys.argv) > 1 else '3988c7f88e'

rows = [r for r in csv.DictReader(open(f'{DATA}/{PID}.csv'))
        if (r.get('topology_class') or '').strip().upper() in {'UNCHANGED', 'MERGING'}
        and (r.get('cog_bl') or '').strip()]
bl_id = int(float(rows[0].get('img_id_bl') or 0))
fu_id = int(float(rows[0].get('img_id_fu') or 0))
im1_file = f'{DATA}/{PID}_BL_img_{bl_id:02d}.nii.gz'
im2_file = f'{DATA}/{PID}_FU_img_{fu_id:02d}.nii.gz'

for tag, p in (('BL', im1_file), ('FU', im2_file)):
    r = sitk.ImageFileReader(); r.SetFileName(p); r.ReadImageInformation()
    print(f'{tag} on disk   size={r.GetSize()}  spacing={tuple(round(v,3) for v in r.GetSpacing())}')

model = init(CONFIG, CKPT)
im1, normed_im1, ni1 = read_image(im1_file, is_MRI=False)
im2, normed_im2, ni2 = read_image(im2_file, is_MRI=False)
print(f'\nafter read_image:')
print(f'  im1["shape"] {tuple(im1["shape"])}   norm_info_1 {np.round(ni1,4)}')
print(f'  im2["shape"] {tuple(im2["shape"])}   norm_info_2 {np.round(ni2,4)}')
for k in im1:
    if k != 'img':
        try: print(f'  im1[{k!r}] = {im1[k]}')
        except Exception: pass

emb1 = get_embedding(normed_im1, model)
emb2 = get_embedding(normed_im2, model)
for nm, e in (('emb1', emb1), ('emb2', emb2)):
    if isinstance(e, (list, tuple)):
        print(f'  {nm}: list of {len(e)} ->')
        for i, x in enumerate(e):
            print(f'      [{i}] {tuple(x.shape) if hasattr(x,"shape") else type(x)}')
    else:
        print(f'  {nm}: {tuple(e.shape) if hasattr(e,"shape") else type(e)}')

# the shape tuple the demo builds, and the scaled query points
shape2 = (im2['shape'][3], im2['shape'][1], im2['shape'][2])
print(f'\nshape2 passed to matcher = {shape2}')

print(f'\n{"lesion":<8}{"cog_bl (x,y,z)":>26}{"* norm_info_1":>26}   status')
print('-' * 78)
emb_dims = None
if isinstance(emb1, (list, tuple)) and hasattr(emb1[0], 'shape'):
    emb_dims = tuple(emb1[0].shape)
for r in rows:
    c = np.array([float(v) for v in r['cog_bl'].split()])
    q = c * ni1
    flag = ''
    if emb_dims:
        # compare against every trailing dim so we do not assume an axis order
        tail = emb_dims[-3:]
        over = [f'{v:.0f}>{d}' for v, d in zip(q, tail) if v >= d]
        over += [f'{v:.0f}>{d}' for v, d in zip(q[::-1], tail) if v >= d]
        flag = 'OUT OF RANGE ' + ','.join(sorted(set(over))) if over else 'ok'
    print(f'{r["lesion_id"]:<8}{str(np.round(c,1)):>26}{str(np.round(q,1)):>26}   {flag}')

print(f'\nembedding trailing dims: {emb_dims[-3:] if emb_dims else "unknown"}')
print("""
What to compare:
  * the 'after read_image' shape against the on-disk size. If read_image is
    cropping (background removal) rather than only resampling, then the CSV's
    voxel indices no longer address the same voxels and every coordinate needs
    the crop offset applied -- which would make the surviving matches for this
    patient wrong too, not just the 15 that errored.
  * norm_info against spacing/2.0. If it is not simply spacing/2, the scaling
    is doing something else and the query point must be built differently.
Run this on 2ba100d604 as well: that patient works, so the difference between
the two outputs is the bug.""")