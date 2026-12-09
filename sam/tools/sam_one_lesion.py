#!/usr/bin/env python3
"""
Run SAM on ONE of your own lesions and score it against the ground truth.
Adapted from tools/demo_semantic.py -- put this in the repo's tools/ folder.

    cd ~/ML_project/sam
    python tools/sam_one_lesion.py 2ba100d604 14

Prints the predicted FU point, the true FU point, and the error in mm.
Because the demo's coordinate convention isn't documented, this tries the
query point BOTH as (x,y,z) and reversed as (z,y,x) and reports both errors --
whichever is small is the correct convention. Note which one wins; you only
need to determine it once.
"""
import os, sys, csv, time
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from interfaces import init, get_embedding, get_sim_embed_semantic_loc
from utils import read_image

os.chdir(os.path.join(os.path.dirname(__file__), os.pardir))

CONFIG = 'configs/samv2/samv2_NIHLN.py'
CKPT   = 'checkpoints/SAMv2_iter_20000.pth'
DATA   = '/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr'

PID = sys.argv[1] if len(sys.argv) > 1 else '2ba100d604'
LID = sys.argv[2] if len(sys.argv) > 2 else '14'


# ---------------------------------------------------------------- csv row --
row = next((r for r in csv.DictReader(open(f'{DATA}/{PID}.csv'))
            if str(r['lesion_id']).strip() == str(LID)), None)
if row is None:
    sys.exit(f'lesion {PID}/{LID} not in csv')

cog_bl = np.array([float(v) for v in row['cog_bl'].split()])
cog_fu = np.array([float(v) for v in row['cog_fu'].split()]) if row.get('cog_fu', '').strip() else None
bl_id  = int(float(row.get('img_id_bl') or 0))
fu_id  = int(float(row.get('img_id_fu') or 0))

print(f'patient {PID}  lesion {LID}  topology={row.get("topology_class")}')
print(f'  cog_bl (voxel idx) {np.round(cog_bl,1)}')
print(f'  cog_fu (voxel idx) {np.round(cog_fu,1) if cog_fu is not None else "MISSING"}')

im1_file = f'{DATA}/{PID}_BL_img_{bl_id:02d}.nii.gz'
im2_file = f'{DATA}/{PID}_FU_img_{fu_id:02d}.nii.gz'

# ------------------------------------------------- physical mm, for scoring --
import SimpleITK as sitk
def mm_of(path, idx):
    r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
    o = np.array(r.GetOrigin()); s = np.array(r.GetSpacing())
    d = np.array(r.GetDirection()).reshape(3, 3)
    return o + d @ (np.asarray(idx, float) * s)

def orient(path):
    r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
    return sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(r.GetDirection())

print(f'  BL orientation {orient(im1_file)}   FU orientation {orient(im2_file)}'
      f'   (SAM assumes LPS)')

# ------------------------------------------------------------------- model --
t = time.time(); model = init(CONFIG, CKPT); print(f'\nmodel loaded in {time.time()-t:.1f}s')

t = time.time()
im1, normed_im1, norm_info_1 = read_image(im1_file, is_MRI=False)
im2, normed_im2, norm_info_2 = read_image(im2_file, is_MRI=False)
print(f'images loaded in {time.time()-t:.1f}s')
print(f'  im1 shape {im1["shape"]}   norm_info_1 {norm_info_1}')
print(f'  im2 shape {im2["shape"]}   norm_info_2 {norm_info_2}')

t = time.time()
emb1 = get_embedding(normed_im1, model)
emb2 = get_embedding(normed_im2, model)
print(f'embeddings computed in {time.time()-t:.1f}s  <- cost per 2 volumes')
for nm, e in (('emb1', emb1), ('emb2', emb2)):
    try:
        print(f'  {nm}: ' + ', '.join(f'{k}={tuple(v.shape)}' for k, v in e.items())
              if isinstance(e, dict) else f'  {nm}: {tuple(e.shape)}')
    except Exception:
        print(f'  {nm}: {type(e)}')

shape2 = (im2['shape'][3], im2['shape'][1], im2['shape'][2])   # as the demo passes it

# --------------------------------------------- try both coordinate orders ---
print('\n' + '=' * 64)
for label, q in (('cog_bl as (x,y,z)', cog_bl), ('cog_bl reversed (z,y,x)', cog_bl[::-1])):
    try:
        t = time.time()
        pt_n, score = get_sim_embed_semantic_loc(
            emb1, emb2, np.array(q) * norm_info_1, shape2,
            norm_info=norm_info_2, write_sim=False, use_sim_coarse=True)
        pt = np.array(pt_n).astype(float)
        print(f'\n{label}')
        print(f'  predicted idx {np.round(pt,1)}   score {score:.4f}   ({time.time()-t:.1f}s)')
        if cog_fu is not None:
            for order, p in (('as returned', pt), ('reversed', pt[::-1])):
                err = np.linalg.norm(mm_of(im2_file, p) - mm_of(im2_file, cog_fu))
                print(f'    error ({order:<11}) = {err:8.1f} mm')
    except Exception as e:
        print(f'\n{label}\n  FAILED: {type(e).__name__}: {e}')

print('\n' + '=' * 64)
print("""Read it like this:
  one combination gives a small error (single-digit to tens of mm) -> that is
  the right convention, lock it in and drop the others.
  every combination is hundreds of mm -> either the orientation is not LPS,
  or the match genuinely failed. Check the orientation line printed above
  before assuming the model is at fault.""")