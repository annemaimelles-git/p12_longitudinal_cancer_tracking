# Tried and not used

Methods, runs and outputs that were tried and then dropped or replaced. Their files are not in the
project tree; where they were kept, the archive is named.

| What | Status | Why | Where it is now |
|---|---|---|---|
| Box centred on `cog_propagated` (`box_size_sweep.py`, `box_sweep/`, Nov 18) | replaced | `cog_propagated` is not available in practice. Gave a 95% box of 28 × 28 × 42 mm half-size; replaced by the landmark estimate | `~/ML_project/archive/old_cogprop_box_sweep_2026-11-18.tar.gz` (Rocket), `C:\Users\oskar\MLProject_archive\old_cogprop_box_sweep_2026-11-18.tar.gz` (local) |
| Single crop test, patient 2ba100d604 lesion 1 (`crop_box.py --centre propagated`) | replaced | one-off check of the old cog_propagated crop | same archives |
| Affine registration as a comparison line | dropped | its results are not relevant for this task | never computed; code removed |
| Landmark variants k3, k10, vertebrae only (vert5) | computed, not chosen | k5 needs the smallest 95% box on train. Median error k3 7.6, k5 7.2, k10 7.2, vert5 10.2 mm | still computed by `landmark_estimate.py` (columns `k3_*`, `k10_*`, `vert5_*`) |
| TotalSegmentator inside the `lesionlocator` conda env | not done | would change LesionLocator's torch / nnU-Net versions | separate env `totalseg` |
| 10-patient TotalSegmentator test | shortened | cut to 5 patients + the two worst old failures (cedebb6e87, 6a9aeddfc6) | their output is reused by the full run; logs in `logs/totalseg/` |
| Figure header as a block of caption text | replaced | hard to read | new layout in `lesion_figure.py` |
| Separate box size per axis (95%: 25 × 30 × 35 mm half-size) | not used | about the same volume as the 30 mm box with the same size on all axes (210 vs 216 cm³), so no gain | still compared on `box_selection.html` |
| Step 3 output as separate PNG charts + markdown tables | replaced | one page is easier to read and share | `box_selection.html` |
| 5 "representative" failure figures | replaced | one figure for every failure, sorted by cause | `failures/` |
| Earlier 28 × 28 × 42 mm box in the patient figures | replaced | the 30 mm box chosen on train is used everywhere | `box_choice.csv`, row "chosen" |
| Landmark movement drawn as raw arrows (FU − BL) | not used | the move includes the offset between the two scans' coordinate systems (median > 100 mm for most patients) | arrows now show the deviation from the weighted shift |
| Estimate fix: drop structures whose BL/FU volume differs > 1.5× | tested, not used | train: 111 lesions outside the 30 mm box vs 105 for k5 (3 rescued, 9 new failures); it removes lung lobes, which change volume with breathing | code removed (2026-11-29) |
| Estimate fix: drop landmarks moving > 15 mm from the median | tested, not used | train: 126 outside vs 105 (5 rescued, 26 new); the "outlier" is often real local motion of the nearest landmark | code removed |
| Estimate fix: add the structure the lesion sits in | tested, not used | train: 103 outside vs 105 (2 rescued, 0 new): too small to justify | code removed |
| Estimate fix: uncut end of cut-off structures (e.g. femoral head) | tested, not used | train: 106 outside vs 105 (4 rescued incl. 2 lesions without any estimate, 5 new) | code removed |
| All four estimate fixes together | tested, not used | train: 129 outside vs 105 | code removed |
| Fixed 30 mm box for every lesion (95% on train) | replaced | the target is now 99%; the adaptive box (rules A, B, S, C) reaches it with a much smaller mean volume than one size for all | `box_selection.html` compares both |
| Voxel-size mismatch between BL and FU as an error source | checked, not an issue | positions are converted to mm per scan; failure rate is not higher when voxel sizes differ (correlation with the error ≈ 0) | – |

Open decision: TotalSegmentator also ran on the 30 val patients (images only, no labels used,
no val numbers computed). Keep the output for the final val check, or delete it.
