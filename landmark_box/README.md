# Landmark box: a smaller follow-up box for LesionLocator

This folder gives you, for every baseline (BL) lesion, a **box in the follow-up (FU) CT** where the lesion
should be. The box is built from anatomy found by TotalSegmentator, not from `cog_propagated`, so it can be
used in practice. **The next step is yours:** feed this box to LesionLocator as an extra input instead of
the whole FU scan, which means changing LesionLocator and perhaps retraining it.

| | Train (227 patients) | Validation (28 patients) | Test (29 patients) |
|---|---|---|---|
| Lesions whose true FU centre is inside the box | **99.1%** (2156 of 2176) | **99.0%** (206 of 208) | **98.3%** (283 of 288) |
| Mean box volume | 1505 cm³ (about a 115 mm cube) | 1924 cm³ | 1523 cm³ |

The box settings were chosen on train only. Validation was used once, to check them. Test was run once
at the end (2026-12-09) with the same settings, unchanged. Its 5 misses are all merging lymph nodes of
one patient (`bf97f24695`).

The full method, the numbers and the failure analysis are in [DOCUMENTATION.md](DOCUMENTATION.md).
Ideas that were tried and dropped are in [TRIED.md](TRIED.md).

---

## What is in this folder

| Path | What it is |
|---|---|
| `output/lesions_eval.csv` | **The box for each lesion.** One row per lesion (train + val, 2384 rows). Start here. |
| `output/test/lesions_eval.csv` | The same for the **test** patients (288 rows), boxes from the unchanged train settings |
| `output/test/test_coverage.csv`, `output/test/failures/` | Test result in numbers, and the 5 test lesions outside their box (one figure) |
| `output/box_choice.csv` | The chosen box settings (start size, rule thresholds) |
| `output/anatomy/<patient>/<scan>.json` | TotalSegmentator result for each of the 670 BL/FU scans (train, val and test): centre (mm), volume and "usable" flag of each structure, plus the scan geometry |
| `output/lesions.csv` | Step 2 output: the landmark estimate of every lesion, all variants (k3, k5, k10, vert5) |
| `output/box_selection.html` | One page showing how the box settings were chosen (open it in a browser) |
| `output/failures/` | The 20 train lesions outside their box, with the likely cause |
| `segment_anatomy.py`, `segment_anatomy.sh` | Step 1: run TotalSegmentator (Slurm array, GPU) |
| `landmark_estimate.py` | Step 2: estimate of the lesion centre in FU from the 5 nearest landmarks |
| `box_coverage.py` | Step 3: adaptive box per lesion, settings chosen on train |
| `failure_analysis.py`, `show_patients.py`, `lesion_figure.py` | Figures for failures or any lesion |
| `crop_box.py` | Cut a BL and FU box around one lesion and save them in LesionLocator's file layout |

**Not in git:** the TotalSegmentator label maps (`<scan>_seg.nii.gz`, 740 MB). They are on Rocket in
`/gpfs/helios/home/oskartel/ML_project/work_v02/results/landmark_box/anatomy/`. Ask Oskar for a copy. You
only need them to re-run Step 2 or to draw figures. The boxes and Step 3 do not need them.

---

## The box: how to read it

Each row of `output/lesions_eval.csv` is one lesion (`patient`, `lesion` = the lesion ID in the BL mask).
DISAPPEARING lesions are not included.

| Columns | Meaning | Use as model input? |
|---|---|---|
| `box_centre_x`, `box_centre_y`, `box_centre_z` | **Centre of the box**, in FU world mm: (lo + hi) / 2 | **yes** |
| `box_lo_x`, `box_hi_x`, `box_lo_y`, `box_hi_y`, `box_lo_z`, `box_hi_z` | **The box corners**, in FU world mm | **yes** |
| `landmark_x`, `landmark_y`, `landmark_z` | Estimated lesion centre in FU, world mm. Equal to the box centre unless rule B stretched the box (436 train/val, 69 test lesions) | yes |
| `landmark_spread` | How much the 5 landmarks disagree (mm). High spread means a less reliable estimate | yes |
| `landmark_used` | The 5 structures used, as `name:distance_mm;...` | yes |
| `rule_A`, `rule_B`, `rule_S`, `rule_C` | Which rule enlarged this box (see below) | yes |
| `cog_bl_x/y/z`, `width_*_mm`, `max_width_mm`, `volume_bl_ml` | Lesion in the BL scan: centre (mm) and size | yes |
| `bl_scan`, `fu_scan` | Which image file of the patient (`BL_img_00`, `FU_img_01`, ...) | yes |
| `organ_at_centre`, `organ_overlap`, `nearest_mm`, `n_common`, ... | Anatomy around the lesion | yes |
| `cog_fu_x/y/z`, `landmark_err`, `landmark_dx/dy/dz`, `inside_box`, `volume_fu_ml` | **Ground truth** and errors measured with it | **no**, evaluation only |
| `topology`, `merged_into` | From the FU annotation (e.g. MERGING) | **no**, evaluation only |
| `prop_*` | `cog_propagated` and its error, not available in practice | **no**, comparison only |
| `k3_*`, `k5_*`, `k10_*`, `vert5_*` | The other estimate variants. The box uses k5 (= `landmark_*`) | – |

**Coordinates.** All `*_x/y/z` values are **world millimetres as SimpleITK gives them** (LPS), i.e.
`img.TransformContinuousIndexToPhysicalPoint(index)` of the FU image named in `fu_scan`. They are not voxel
indices. (The `cog_*` columns in the dataset's own CSVs *are* voxel indices. They were converted here.)

**Box size.** Each box starts at ±50 mm around the estimate and is enlarged by these rules. All of them use
only information available before the FU is examined:

| Rule | When | Effect |
|---|---|---|
| A | the lesion is wide | half-size ≥ half the lesion's largest extent in the BL mask |
| S | landmarks disagree (spread > 11.8 mm) | half-size ≥ 60 mm |
| C | no usable landmark within 80 mm | half-size ≥ 80 mm |
| B | another BL lesion within 20 mm (they may merge) | box also covers that lesion's estimate ± 50 mm |

**Cutting the box from the FU scan** (handles flipped axes and clips to the scan):

```python
import numpy as np, pandas as pd, SimpleITK as sitk

row = pd.read_csv("landmark_box/output/lesions_eval.csv").query("patient == 'bf8229696f' and lesion == 1").iloc[0]
fu = sitk.ReadImage(f"{DATA}/inputsTr/{row.patient}_{row.fu_scan}.nii.gz")

corners = [(x, y, z) for x in (row.box_lo_x, row.box_hi_x)
                     for y in (row.box_lo_y, row.box_hi_y)
                     for z in (row.box_lo_z, row.box_hi_z)]
idx = np.array([fu.TransformPhysicalPointToContinuousIndex(c) for c in corners])
lo = np.clip(np.floor(idx.min(0)), 0, None).astype(int)
hi = np.minimum(np.ceil(idx.max(0)).astype(int) + 1, fu.GetSize())
fu_crop = fu[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]   # keeps origin/spacing, so mm positions stay valid
```

`crop_box.py` does this for one lesion with a fixed half-size (`--centre-vox X Y Z --half-mm X Y Z`). It
also crops the BL scan and mask and writes them with LesionLocator's file names. It does not read
`lesions_eval.csv` yet.

---

## Points to know for the LesionLocator change

- **Some boxes are large.** The 99% target costs about 7× the volume of a 95% box. One box is larger than
  LesionLocator's tracking patch (96 × 256 × 256 voxels ≈ 215 × 215 × 288 mm). Larger boxes caused padding
  errors in earlier crop runs.
- **Missed lesions are mostly merging lesions** (13 of the 20 on train). Their true FU centre is the centre
  of the merged mass, so a box around the lesion's own position misses it.
- **3 train lesions have no estimate** (no structure found in both scans). They have no usable box
  (empty box and centre columns).
- **Test set:** boxes are in `output/test/`, made with the train settings unchanged. Do not re-tune
  anything on test.

---

## How to run

The TotalSegmentator environment is **separate** from LesionLocator's, so their torch and nnU-Net
versions do not clash. On Rocket:

```bash
module load miniconda3/25.5.1
conda create -n totalseg python=3.12 -y && source activate totalseg
pip install TotalSegmentator==2.18.0 SimpleITK pandas scipy matplotlib
```

Versions used for the saved output: TotalSegmentator 2.18.0, nnunetv2 2.8.1, torch 2.15.0,
SimpleITK 2.5.8. The pretrained weights are downloaded on the first run.

The scripts' default paths point to `~/ML_project/work_v02/...`. Pass your own with `--data` (folder with
`inputsTr/`), `--anatomy` and `--out`. In `segment_anatomy.sh`, also change the `#SBATCH --output` log path
and the `cd` line.

| Step | Command | Needs | Time |
|---|---|---|---|
| 1 | `sbatch --array=0-269%1 segment_anatomy.sh` | GPU, CT scans | about 22 h on one A100 for 270 patients; finished scans are skipped |
| 2 | `python landmark_estimate.py --splits train val --data ... --anatomy output/anatomy --out output` | JSONs **and** BL `_seg.nii.gz` (for `organ_*`), BL masks | minutes, CPU |
| 3 | `python box_coverage.py --target 99 --out output` | `output/lesions.csv` only | minutes, CPU |
| 4 | `python failure_analysis.py --data ... --anatomy ... --out output` | scans, masks, `_seg.nii.gz` | minutes, CPU |

**Test** (done once, 2026-12-09; the scripts refuse test unless asked explicitly):

```bash
sbatch --array=0-29%1 segment_anatomy.sh --splits test                     # Step 1, about 2 h
python landmark_estimate.py --splits test --out output/test                # Step 2, own folder
python box_coverage.py --out output --apply output/test                    # Step 3: train settings, no search
python failure_analysis.py --split test --out output/test --figures 1      # Step 4
```

To change the box (another coverage target, other rules), re-run Step 3 only. It needs nothing but
`output/lesions.csv`, which is in git.

The figures use the Lexend font from `~/.fonts/lexend` and fall back to the default font if it is missing.
