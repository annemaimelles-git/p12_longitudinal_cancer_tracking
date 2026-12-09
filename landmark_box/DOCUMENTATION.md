# Landmark-based follow-up box for LesionLocator

**Goal.** LesionLocator should get a small box cut from the follow-up (FU) CT instead of the whole scan.
That needs (1) a starting estimate of where each baseline (BL) lesion is in the FU scan and (2) a box
around that estimate that still contains the lesion's true FU centre for at least 99% of lesions, while
being as small as possible.

**Result.**

| | Train (2176 lesions, 227 patients) | Validation (208 lesions, 28 patients) | Test (288 lesions, 29 patients) |
|---|---|---|---|
| Lesions inside their box | **99.1%** (20 outside) | **99.0%** (2 outside) | **98.3%** (5 outside) |
| Mean box volume | **1505 cm³** | 1924 cm³ | 1523 cm³ |
| Fixed box for 99% (half-size 70 mm) | 99.2%, 2744 cm³ | 100%, 2744 cm³ | – |

The adaptive box reaches 99% with **45% less volume** than giving every lesion the same box. The settings were
chosen on train only and then applied unchanged to validation and, once at the end, to test.

---

## What changed

| Before | Now |
|---|---|
| Box centred on `cog_propagated`, which is not available in practice | Box centred on a **landmark estimate** built from anatomy found by TotalSegmentator |
| One box size for every lesion: 28 × 28 × 42 mm half-size, 95% on train | **Adaptive box per lesion**, with settings chosen for **≥ 99%** at the smallest mean volume |
| Comparison with an earlier affine registration planned | Dropped: those results were not relevant |
| – | Four ideas to improve the estimate tested and **not used** (no gain, see below) |

---

## The process

```mermaid
flowchart TD
    D["Data: Longitudinal-CT<br/>train 240 / val 30 / test 30 patients<br/>(test only for the final check)"]

    subgraph S1["Step 1: Anatomy (TotalSegmentator, pretrained, no training)"]
        A1["Segment every BL and FU scan<br/>task 'total', 117 structures, one A100, Slurm job array"]
        A2["Centre of every structure in mm<br/>(each scan's own voxel size)"]
        A3["Not used as landmark: structures of 500 voxels or fewer,<br/>or cut by the top/bottom edge of the scan"]
        A1 --> A2 --> A3
    end

    subgraph S2["Step 2: Starting estimate"]
        B1["Structures found in both BL and FU"]
        B2["5 structures nearest to the BL lesion centre"]
        B3["Estimate = BL lesion centre + their movement,<br/>averaged with weights 1 / distance"]
        B4["Spread = how much these 5 movements disagree"]
        B1 --> B2 --> B3 --> B4
        BX["Compared, not used: 3 or 10 nearest, vertebrae only"]:::notused
        BY["Tested, not used: drop structures whose volume changes,<br/>drop landmarks that move differently, add the lesion's organ,<br/>use the uncut end of cut-off structures"]:::notused
    end

    subgraph S3["Step 3: Adaptive box (settings chosen on TRAIN)"]
        C0["Start: half-size 50 mm around the estimate"]
        CA["Rule A, lesion width:<br/>at least as wide as the lesion in the BL mask"]
        CS["Rule S, landmarks disagree:<br/>half-size 60 mm if spread > 11.8 mm"]
        CC["Rule C, no landmark nearby:<br/>half-size 80 mm if nearest landmark > 80 mm"]
        CB["Rule B, neighbouring lesions:<br/>also cover every lesion within 20 mm at BL (may merge)"]
        CG["Grid search: smallest mean volume<br/>with at least 99% of train lesions inside"]
        C0 --> CA --> CS --> CC --> CB --> CG
        CX["Compared, not used: one fixed size for all lesions,<br/>separate size per axis"]:::notused
    end

    subgraph S4["Step 4: Check"]
        V1["Chosen settings applied unchanged to VALIDATION"]
        V2["Final check: the same settings applied unchanged to TEST"]
        V1 --> V2
    end

    subgraph S5["Step 5: Failure analysis (train)"]
        F1["Every lesion outside its box: likely cause,<br/>counts per group, one figure each"]
    end

    D --> S1 --> S2 --> S3 --> S4
    S3 --> S5
    classDef notused stroke-dasharray: 5 5,color:#666666
```

Dashed boxes mark methods that were tried and not used.

### Step 1: Anatomy (TotalSegmentator)
- TotalSegmentator (task `total`, pretrained, no training) was run on all 606 BL and FU scans of the
  train and val patients, and at the end on the 64 scans of the 30 test patients (about 2 h). That took about 22 hours on one A100, as a Slurm job array of one patient per task;
  the job can be restarted and skips finished scans.
- For every scan it saves the centre of each structure in **world millimetres**, plus its volume and whether it
  touches the top or bottom slice.
- A structure is **not used** as a landmark if it has 500 voxels or fewer, or if the scan cuts it off: the
  centre of a cut-off structure is the centre of the visible part only, which is wrong.
- Different voxel sizes between BL and FU are not a problem, because every position is converted to mm with its
  own scan's voxel size. Checked: lesions in scan pairs with different voxel sizes do not fail more often, and
  the error does not grow with the size difference (correlation ≈ 0).

### Step 2: Starting estimate
For each lesion, using only the BL lesion centre `c_BL` and the anatomy:

    estimate = c_BL + Σ w_i (L_i^FU − L_i^BL) / Σ w_i,     w_i = 1 / d_i

- `L_i` is the centre of landmark *i* in BL or FU, and `d_i` is its distance from the lesion at BL. The sum runs over
  the **5 nearest** structures found in both scans.
- **Spread** is the weighted mean distance between each landmark's movement and the weighted average.
  It measures how much the landmarks disagree.
- On train, the median error is 7.2 mm and the mean error 12.1 mm. When the spread is in the top 25%, the
  median error rises to 14.8 mm (4.6 mm in the lowest 25%), so spread is a useful warning sign.
- The true FU centre `cog_fu` is used **only to measure the error**. `cog_propagated` appears only as a
  reference line.

### Step 3: Adaptive box
Every lesion gets its own box around its estimate. All rules use only information available before the
follow-up is examined.

| | Rule | Setting chosen on train | Boxes enlarged (train / val) |
|---|---|---|---|
| Start | half-size on x, y and z | 50 mm | – |
| A | at least as wide as the lesion (largest extent in the BL mask) | half-size ≥ width / 2 | 24 / 2 |
| S | landmarks disagree | 60 mm if spread > 11.8 mm (90th percentile) | 213 / 29 |
| C | no landmark nearby | 80 mm if the nearest landmark is > 80 mm away | 265 / 55 |
| B | neighbouring lesions (they may merge) | also cover the estimate ± 50 mm of every lesion within 20 mm at BL | 426 / 10 |

**How the settings were chosen.** Every combination on a grid was tried on train: start size 20–70 mm; S at the
50th, 75th or 90th spread percentile; C at 50, 80 or 100 mm; extra size 10–80 mm; B radius 20, 30 or 50 mm.
That is about 19,000 combinations. The one kept has the **smallest mean box volume with at least 99% of train
lesions inside**.

**What each rule is worth at 99%.** The search was repeated with one rule switched off:

| Rules | Train inside | Mean volume |
|---|---|---|
| all four (chosen) | 99.1% | 1505 cm³ |
| without A | 99.0% | 1489 cm³ |
| without B | 99.1% | 1449 cm³ |
| without S | 99.1% | 1666 cm³ |
| without C | 99.0% | 1921 cm³ |
| fixed box, no rules | 99.2% | 2744 cm³ |

At the 99% target, rules **C and S** save the most volume. Rules A and B add little: the 50 mm start
already covers most wide lesions and close neighbours. All four are kept as decided. Dropping B would save
about 4% of the volume.

### Step 4: Check on validation
The chosen settings were applied unchanged to the 30 validation patients: **99.0% inside** (206 of 208
lesions), mean volume 1924 cm³. The two lesions outside are a lung lesion (55 mm off, mostly along z) and a
merging lymph node.

### Final check on test
The same settings, applied unchanged to the 30 test patients (2026-12-09): **98.3% inside** (283 of 288
lesions), mean volume 1523 cm³, median error of the estimate 8.6 mm. All 5 lesions outside are lymph nodes
of one patient (`bf97f24695`) that merge into one large mass at follow-up. They are 57–82 mm from their
estimates and had no other lesion within 20 mm at baseline, so rule B did not apply. Without that patient
every test lesion is inside. Results: `output/test/`, one figure in `output/test/failures/`.

### Step 5: Failure analysis (train)
20 train lesions are outside their box. Each gets a likely cause and a figure in `failures/`.

| Likely cause | Lesions |
|---|---|
| Merging: the FU centre is the centre of the merged mass, not of this lesion | 13 |
| No landmark estimate: no structure found in both scans | 3 |
| Segmentation disagrees between BL and FU near the lesion | 2 |
| FU scan does not cover the same region as BL | 1 |
| No landmark nearby | 1 |

16 of the 20 are in two patients, mostly lymph nodes and soft-tissue lesions that merge into large masses.

---

## Tried and not used

| Idea | Result on train (lesions outside a 30 mm box; k5 = 105) |
|---|---|
| Drop structures whose BL/FU volume differs > 1.5× | 111: removes lung lobes, which change volume with breathing |
| Drop landmarks moving > 15 mm from the median | 126: the "outlier" is often real local motion |
| Add the structure the lesion sits in | 103: too small a gain |
| Uncut end of cut-off structures (e.g. femoral head) | 106 |
| One fixed box for all lesions | needs 2744 cm³ for 99% vs 1505 cm³ adaptive |
| Separate box size per axis (without rules) | about the same volume as one size for all axes |
| Affine registration as comparison | dropped: not relevant |

The full list, with archives of the old version, is in `TRIED.md`.

---

## Data rules followed
- `cog_fu` (the true FU centre) is used only to measure errors; `cog_propagated` only as a reference.
- Only pretrained models are used, nothing is trained, and LesionLocator itself is unchanged.
- Settings are chosen on train only. Validation is used once, as a check. Test is used once, at the end,
  with the settings unchanged (`box_coverage.py --apply`, no search).

## Files and how to run

| Step | Script | Output (`results/landmark_box/`) |
|---|---|---|
| 1 | `segment_anatomy.py` + `segment_anatomy.sh` (Slurm array, GPU) | `anatomy/<patient>/<scan>.json` and `_seg.nii.gz` |
| 2 | `landmark_estimate.py --splits train val` | `lesions.csv` (one row per lesion) |
| 3 | `box_coverage.py --target 99` | `box_selection.html` (one page), `box_choice.csv`, `lesions_eval.csv` (box corners and centre per lesion) |
| test | `box_coverage.py --apply <results>/test` (after Steps 1–2 with `--splits test`) | `test/`: `lesions_eval.csv`, `test_coverage.csv`, `failures/` |
| 4 | `failure_analysis.py` | `failures/`: `failures.csv`, `failure_groups.md`, one figure per failure |
| – | `show_patients.py --lesions <patient>:<lesion>` | `patient_checks/`: figure for any lesion |
| – | `lesion_figure.py` | the shared figure layout (Lexend font) |

Steps 2–4 only read the saved TotalSegmentator output and take a few minutes on a CPU, so the method can be
changed and re-run without segmenting again.

## Open points
- **Merging lesions** cause most of the remaining misses. Their true FU centre is the centre of the merged mass,
  so any estimate of the lesion's own position will miss it.
- **The 99% box is large on average** (1505 cm³, roughly a 115 mm cube). The step from 95% to 99% costs about
  seven times the volume. One box exceeds LesionLocator's tracking patch (215 × 215 × 288 mm).
- **Next:** cut the boxes from the FU scans with `crop_box.py` and run LesionLocator on them.
