import csv, gc
import numpy as np
import SimpleITK as sitk
DATA = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr"
CASES = [("0e01938fc4", "1"), ("0e01938fc4", "5"),
         ("2ba100d604", "1"), ("2ba100d604", "12"), ("2ba100d604", "15"),   # 'found' far away
         ("2ba100d604", "4"), ("2ba100d604", "10"),                         # empty
         ("2ba100d604", "8"), ("2ba100d604", "14")]                         # correct
def zyx(s): return np.array([float(v) for v in s.split()])[::-1]
for pid, lid in CASES:
    p = np.load(f"results/ll_probs/{pid}/{pid}_FU_img_00_lesion_{lid}.npz")["probabilities"][1].astype(np.float32)
    r = sitk.ImageFileReader(); r.SetFileName(f"{DATA}/{pid}_FU_img_00.nii.gz"); r.ReadImageInformation()
    sp = np.array(r.GetSpacing())[::-1]
    row = next(m for m in csv.DictReader(open(f"{DATA}/{pid}.csv")) if m["lesion_id"].strip() == lid)
    fu, bl = zyx(row["cog_fu"]), zyx(row["cog_bl"])
    looked = np.argwhere(np.abs(p - 0.2689) > 0.003)
    lo, hi = looked.min(0), looked.max(0)
    mid = (lo + hi) / 2
    pk = np.array(np.unravel_index(p.argmax(), p.shape))
    print(f"{pid} L{lid:>2}  box {np.round((hi - lo + 1) * sp).astype(int)} mm | "
          f"box centre vox {np.round(mid).astype(int)} | FU truth {np.round(fu).astype(int)} | BL lesion vox {np.round(bl).astype(int)} | "
          f"truth inside: {bool(np.all(lo <= fu) and np.all(fu <= hi))} | "
          f"centre->truth {np.linalg.norm((mid - fu) * sp):5.0f} mm, centre->BL-vox {np.linalg.norm((mid - bl) * sp):5.0f} mm | "
          f"peak p {p.max():.2f} at {pk}")
    del p, looked; gc.collect()
