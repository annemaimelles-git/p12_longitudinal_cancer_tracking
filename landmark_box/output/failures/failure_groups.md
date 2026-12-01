# Failure groups

Adaptive box from Step 3 (target 99% on train). Failures: 20 outside the box + top-10 errors = 20 of 2176 lesions.

Likely cause (first rule that applies):

- no_estimate: 3
- topology_change: 13
- coverage_mismatch: 1
- segmentation: 2
- few_landmarks: 1
- local_motion: 0

Top 5 patients hold 90% of the failures (227 patients in total).

| grouping | group | lesions | failures | failure rate % | share of failures % |
|---|---|---|---|---|---|
| lesion type | Adrenals | 32 | 0 | 0.0 | 0.0 |
| lesion type | CNS | 1 | 1 | 100.0 | 5.0 |
| lesion type | Heart | 2 | 0 | 0.0 | 0.0 |
| lesion type | Kidney | 6 | 0 | 0.0 | 0.0 |
| lesion type | Liver | 291 | 0 | 0.0 | 0.0 |
| lesion type | Lung | 643 | 0 | 0.0 | 0.0 |
| lesion type | Lymph node | 660 | 8 | 1.2 | 40.0 |
| lesion type | Others | 71 | 2 | 2.8 | 10.0 |
| lesion type | Skeleton | 86 | 0 | 0.0 | 0.0 |
| lesion type | Soft tissue / Skin | 334 | 7 | 2.1 | 35.0 |
| lesion type | Spleen | 16 | 0 | 0.0 | 0.0 |
| lesion type | unclear | 34 | 2 | 5.9 | 10.0 |
| organ at lesion centre | (no organ) | 1048 | 17 | 1.6 | 85.0 |
| organ at lesion centre | adrenal_gland_left | 8 | 0 | 0.0 | 0.0 |
| organ at lesion centre | adrenal_gland_right | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | aorta | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | autochthon_left | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | autochthon_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | brain | 2 | 2 | 100.0 | 10.0 |
| organ at lesion centre | clavicula_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | colon | 7 | 0 | 0.0 | 0.0 |
| organ at lesion centre | costal_cartilages | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | esophagus | 6 | 0 | 0.0 | 0.0 |
| organ at lesion centre | femur_left | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | gallbladder | 4 | 0 | 0.0 | 0.0 |
| organ at lesion centre | gluteus_maximus_left | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | gluteus_maximus_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | gluteus_medius_left | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | gluteus_medius_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | heart | 5 | 0 | 0.0 | 0.0 |
| organ at lesion centre | hip_left | 5 | 0 | 0.0 | 0.0 |
| organ at lesion centre | hip_right | 8 | 0 | 0.0 | 0.0 |
| organ at lesion centre | humerus_left | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | humerus_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | iliac_artery_left | 6 | 0 | 0.0 | 0.0 |
| organ at lesion centre | iliac_artery_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | iliac_vena_left | 13 | 0 | 0.0 | 0.0 |
| organ at lesion centre | iliac_vena_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | iliopsoas_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | inferior_vena_cava | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | kidney_cyst_left | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | kidney_cyst_right | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | kidney_left | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | kidney_right | 3 | 0 | 0.0 | 0.0 |
| organ at lesion centre | liver | 287 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_lower_lobe_left | 141 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_lower_lobe_right | 168 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_middle_lobe_right | 62 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_upper_lobe_left | 133 | 0 | 0.0 | 0.0 |
| organ at lesion centre | lung_upper_lobe_right | 116 | 0 | 0.0 | 0.0 |
| organ at lesion centre | pancreas | 3 | 0 | 0.0 | 0.0 |
| organ at lesion centre | portal_vein_and_splenic_vein | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | pulmonary_vein | 11 | 0 | 0.0 | 0.0 |
| organ at lesion centre | rib_left_3 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | rib_right_5 | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | rib_right_8 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | sacrum | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | small_bowel | 31 | 1 | 3.2 | 5.0 |
| organ at lesion centre | spleen | 13 | 0 | 0.0 | 0.0 |
| organ at lesion centre | sternum | 3 | 0 | 0.0 | 0.0 |
| organ at lesion centre | stomach | 8 | 0 | 0.0 | 0.0 |
| organ at lesion centre | thyroid_gland | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | urinary_bladder | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_C2 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_C3 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_C4 | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_C7 | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_L1 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_L2 | 6 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_L3 | 6 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_L4 | 6 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_S1 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T1 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T10 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T11 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T12 | 3 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T2 | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T3 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T4 | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T5 | 1 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T6 | 3 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T7 | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T8 | 2 | 0 | 0.0 | 0.0 |
| organ at lesion centre | vertebrae_T9 | 3 | 0 | 0.0 | 0.0 |
| lesion size (BL) | 0.5-2 ml | 552 | 4 | 0.7 | 20.0 |
| lesion size (BL) | 2-10 ml | 363 | 7 | 1.9 | 35.0 |
| lesion size (BL) | <0.5 ml | 1054 | 6 | 0.6 | 30.0 |
| lesion size (BL) | >10 ml | 207 | 3 | 1.4 | 15.0 |
| landmarks within 50 mm | 0 | 773 | 12 | 1.6 | 60.0 |
| landmarks within 50 mm | 1-2 | 733 | 5 | 0.7 | 25.0 |
| landmarks within 50 mm | 3-5 | 597 | 3 | 0.5 | 15.0 |
| landmarks within 50 mm | >5 | 73 | 0 | 0.0 | 0.0 |
| nearest landmark | 20-50 mm | 1152 | 8 | 0.7 | 40.0 |
| nearest landmark | 50-100 mm | 644 | 2 | 0.3 | 10.0 |
| nearest landmark | <20 mm | 251 | 0 | 0.0 | 0.0 |
| nearest landmark | >100 mm | 126 | 7 | 5.6 | 35.0 |
| nearest landmark | nan | 0 | 0 | nan | 0.0 |
| FU / BL scan length | FU longer (>1.25) | 327 | 3 | 0.9 | 15.0 |
| FU / BL scan length | FU shorter (<0.8) | 364 | 2 | 0.5 | 10.0 |
| FU / BL scan length | similar | 1485 | 15 | 1.0 | 75.0 |
| estimate inside FU scan | no | 8 | 4 | 50.0 | 20.0 |
| estimate inside FU scan | yes | 2168 | 16 | 0.7 | 80.0 |
| segmentation check | BL/FU disagree near lesion | 643 | 5 | 0.8 | 25.0 |
| segmentation check | consistent | 1533 | 15 | 1.0 | 75.0 |
| topology | MERGING | 147 | 13 | 8.8 | 65.0 |
| topology | UNCHANGED | 2029 | 7 | 0.3 | 35.0 |
| split | train | 2176 | 20 | 0.9 | 100.0 |
| patient (top 10) | a2557a7b2e | 50 | 8 | 16.0 | 40.0 |
| patient (top 10) | d395771085 | 15 | 6 | 40.0 | 30.0 |
| patient (top 10) | 37a749d808 | 77 | 2 | 2.6 | 10.0 |
| patient (top 10) | 6cdd60ea00 | 2 | 1 | 50.0 | 5.0 |
| patient (top 10) | 16a5cdae36 | 43 | 1 | 2.3 | 5.0 |
| patient (top 10) | a7228a7d88 | 9 | 1 | 11.1 | 5.0 |
| patient (top 10) | dc5e819e18 | 18 | 1 | 5.6 | 5.0 |
