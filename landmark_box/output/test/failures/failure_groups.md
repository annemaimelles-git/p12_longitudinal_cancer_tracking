# Failure groups

Adaptive box from Step 3 (target 99% on train). Failures: 5 outside the box + top-10 errors = 10 of 288 lesions.

Likely cause (first rule that applies):

- no_estimate: 0
- topology_change: 7
- coverage_mismatch: 1
- segmentation: 1
- few_landmarks: 0
- local_motion: 1

Top 4 patients hold 100% of the failures (29 patients in total).

| grouping | group | lesions | failures | failure rate % | share of failures % |
|---|---|---|---|---|---|
| lesion type | Adrenals | 1 | 0 | 0.0 | 0.0 |
| lesion type | CNS | 2 | 0 | 0.0 | 0.0 |
| lesion type | Liver | 24 | 0 | 0.0 | 0.0 |
| lesion type | Lung | 103 | 0 | 0.0 | 0.0 |
| lesion type | Lymph node | 73 | 7 | 9.6 | 70.0 |
| lesion type | Others | 26 | 2 | 7.7 | 20.0 |
| lesion type | Skeleton | 5 | 0 | 0.0 | 0.0 |
| lesion type | Soft tissue / Skin | 41 | 1 | 2.4 | 10.0 |
| lesion type | Spleen | 8 | 0 | 0.0 | 0.0 |
| lesion type | unclear | 5 | 0 | 0.0 | 0.0 |
| organ at lesion centre | (no organ) | 127 | 7 | 5.5 | 70.0 |
| organ at lesion centre | brain | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | clavicula_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | colon | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | costal_cartilages | 4 | 0 | 0.0 | 0.0 |
| organ at lesion centre | gallbladder | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | gluteus_minimus_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | hip_left | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | iliac_vena_left | 2 | 2 | 100.0 | 20.0 |
| organ at lesion centre | iliac_vena_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | iliopsoas_left | 1 | 1 | 100.0 | 10.0 |
| organ at lesion centre | inferior_vena_cava | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | kidney_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | liver | 24 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_lower_lobe_left | 25 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_lower_lobe_right | 23 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_middle_lobe_right | 9 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_upper_lobe_left | 22 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_upper_lobe_right | 24 | 0 | 0.0 | 0.0 |
| organ at lesion centre | small_bowel | 3 | 0 | 0.0 | 0.0 |
| organ at lesion centre | spleen | 9 | 0 | 0.0 | 0.0 |
| organ at lesion centre | stomach | 3 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_L2 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T7 | 1 | 0 | 0.0 | 0.0 |
| lesion size (BL) | 0.5-2 ml | 53 | 0 | 0.0 | 0.0 |
| lesion size (BL) | 2-10 ml | 35 | 3 | 8.6 | 30.0 |
| lesion size (BL) | <0.5 ml | 173 | 2 | 1.2 | 20.0 |
| lesion size (BL) | >10 ml | 27 | 5 | 18.5 | 50.0 |
| landmarks within 50 mm | 0 | 94 | 1 | 1.1 | 10.0 |
| landmarks within 50 mm | 1-2 | 96 | 6 | 6.2 | 60.0 |
| landmarks within 50 mm | 3-5 | 90 | 3 | 3.3 | 30.0 |
| landmarks within 50 mm | >5 | 8 | 0 | 0.0 | 0.0 |
| nearest landmark | 20-50 mm | 162 | 7 | 4.3 | 70.0 |
| nearest landmark | 50-100 mm | 79 | 1 | 1.3 | 10.0 |
| nearest landmark | <20 mm | 32 | 2 | 6.2 | 20.0 |
| nearest landmark | >100 mm | 15 | 0 | 0.0 | 0.0 |
| FU / BL scan length | FU longer (>1.25) | 56 | 7 | 12.5 | 70.0 |
| FU / BL scan length | FU shorter (<0.8) | 26 | 1 | 3.8 | 10.0 |
| FU / BL scan length | similar | 206 | 2 | 1.0 | 20.0 |
| estimate inside FU scan | no | 2 | 0 | 0.0 | 0.0 |
| estimate inside FU scan | yes | 286 | 10 | 3.5 | 100.0 |
| segmentation check | BL/FU disagree near lesion | 80 | 8 | 10.0 | 80.0 |
| segmentation check | consistent | 208 | 2 | 1.0 | 20.0 |
| topology | MERGING | 11 | 7 | 63.6 | 70.0 |
| topology | UNCHANGED | 277 | 3 | 1.1 | 30.0 |
| split | test | 288 | 10 | 3.5 | 100.0 |
| patient (top 10) | bf97f24695 | 21 | 7 | 33.3 | 70.0 |
| patient (top 10) | 8f121ce07d | 22 | 1 | 4.5 | 10.0 |
| patient (top 10) | a8f15eda80 | 20 | 1 | 5.0 | 10.0 |
| patient (top 10) | c4de9fe968 | 9 | 1 | 11.1 | 10.0 |
