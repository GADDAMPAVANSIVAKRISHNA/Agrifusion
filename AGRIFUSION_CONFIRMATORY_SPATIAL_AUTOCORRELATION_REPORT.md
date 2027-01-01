# AgriFusion Phase 7 Step 5 — Residual Spatial Autocorrelation (Moran's I) Report

## 1. Spatial Weights Verification
- **Coordinate Reference System:** Projected India Albers Equal Area / LCC (`EPSG:7755`, meters) transformed from validated WGS84 coordinates (zero duplicate coordinate pairs across all `948` Cohort A / `946` Cohort C sites).
- **Self-Neighbour Exclusion:** Strictly asserted `max(|diag(W)|) == 0.0` for all matrices.
- **Primary Specifications:** Sample-level symmetrized `k=6` nearest-neighbour row-standardized weights; block-centroid-level symmetrized `k=6` nearest-neighbour row-standardized weights (`999` permutations, `seed=42`).
- **Supplementary Specifications:** Sample-level `50 km` inverse-distance band (row-standardized; isolated points/components explicitly reported below); block-centroid `k=8` inverse-distance (km).
- **Privacy:** Zero raw GPS coordinates appear in public reports or charts.

## 2. Cohort C Geographically Validated Land-Only (`n=946`, `57` Blocks) — Primary & Supplementary
| scale | is_supplementary | weights_spec | target_name | model_id | n | n_isolated | n_connected_components | moran_i | expected_i | z_normal_approx | perm_p_two_sided | permutations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 57 | 0 | 1 | 0.174100 | -0.017857 | 2.803843 | 0.011000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S1_ridge_oc_pct_clean | 57 | 0 | 1 | 0.164384 | -0.017857 | 2.661924 | 0.011000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M03 | 57 | 0 | 1 | 0.116686 | -0.017857 | 1.965226 | 0.039000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M05 | 57 | 0 | 1 | 0.116331 | -0.017857 | 1.960032 | 0.034000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S6_D01_oc_pct_clean | 57 | 0 | 1 | 0.109764 | -0.017857 | 1.864109 | 0.046000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S7_M03 | 57 | 0 | 1 | 0.250551 | -0.017857 | 3.920540 | 0.001000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S6_D05_moddrop15_ph_clean | 57 | 0 | 1 | 0.244248 | -0.017857 | 3.828473 | 0.001000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S6_D01_ph_clean | 57 | 0 | 1 | 0.241315 | -0.017857 | 3.785636 | 0.001000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S7_M05 | 57 | 0 | 1 | 0.190104 | -0.017857 | 3.037606 | 0.004000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S4_opt_xgboost_ph_clean | 57 | 0 | 1 | 0.159657 | -0.017857 | 2.592890 | 0.014000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 57 | 0 | 1 | 0.173723 | -0.017857 | 0.699482 | 0.253000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S7_M05 | 57 | 0 | 1 | 0.159971 | -0.017857 | 0.649273 | 0.261000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S7_M03 | 57 | 0 | 1 | 0.117185 | -0.017857 | 0.493056 | 0.367000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S6_D01_oc_pct_clean | 57 | 0 | 1 | 0.090633 | -0.017857 | 0.396111 | 0.401000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S1_ridge_oc_pct_clean | 57 | 0 | 1 | 0.090531 | -0.017857 | 0.395739 | 0.338000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S7_M05 | 57 | 0 | 1 | 0.362555 | -0.017857 | 1.388930 | 0.097000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S7_M03 | 57 | 0 | 1 | 0.361993 | -0.017857 | 1.386875 | 0.096000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S6_D01_ph_clean | 57 | 0 | 1 | 0.348715 | -0.017857 | 1.338396 | 0.117000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S4_opt_xgboost_ph_clean | 57 | 0 | 1 | 0.345866 | -0.017857 | 1.327994 | 0.116000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S6_D05_moddrop15_ph_clean | 57 | 0 | 1 | 0.325194 | -0.017857 | 1.252518 | 0.122000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0 | 30 | 0.808619 | -0.001058 | 46.720413 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M05 | 946 | 0 | 30 | 0.775911 | -0.001058 | 44.833075 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0 | 30 | 0.775605 | -0.001058 | 44.815404 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0 | 30 | 0.757598 | -0.001058 | 43.776340 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M03 | 946 | 0 | 30 | 0.718191 | -0.001058 | 41.502483 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S7_M03 | 946 | 0 | 30 | 0.639167 | -0.001058 | 36.942566 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S6_D01_ph_clean | 946 | 0 | 30 | 0.617338 | -0.001058 | 35.683012 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S4_opt_xgboost_ph_clean | 946 | 0 | 30 | 0.612710 | -0.001058 | 35.415983 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0 | 30 | 0.587649 | -0.001058 | 33.969886 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S7_M05 | 946 | 0 | 30 | 0.562539 | -0.001058 | 32.520940 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 11 | 43 | 0.812373 | -0.001058 | 68.254289 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S7_M05 | 946 | 11 | 43 | 0.771253 | -0.001058 | 64.803967 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 11 | 43 | 0.758351 | -0.001058 | 63.721335 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 11 | 43 | 0.747728 | -0.001058 | 62.829971 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S7_M03 | 946 | 11 | 43 | 0.681060 | -0.001058 | 57.235921 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S4_opt_xgboost_ph_clean | 946 | 11 | 43 | 0.591709 | -0.001058 | 49.738556 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S7_M03 | 946 | 11 | 43 | 0.584370 | -0.001058 | 49.122747 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S6_D01_ph_clean | 946 | 11 | 43 | 0.580843 | -0.001058 | 48.826809 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 11 | 43 | 0.533321 | -0.001058 | 44.839259 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S7_M05 | 946 | 11 | 43 | 0.494188 | -0.001058 | 41.555641 | 0.001000 | 999 |

## 3. Cohort A Complete (`n=948`, `59` Blocks, Including 2 Offshore Artifacts)
| scale | is_supplementary | weights_spec | target_name | model_id | n | n_isolated | n_connected_components | moran_i | expected_i | z_normal_approx | perm_p_two_sided | permutations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 59 | 0 | 1 | 0.236859 | -0.017241 | 3.772303 | 0.003000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M05 | 59 | 0 | 1 | 0.189833 | -0.017241 | 3.074174 | 0.005000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S1_ridge_oc_pct_clean | 59 | 0 | 1 | 0.187401 | -0.017241 | 3.038069 | 0.009000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M03 | 59 | 0 | 1 | 0.185276 | -0.017241 | 3.006514 | 0.006000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | oc_pct_clean | S6_D01_oc_pct_clean | 59 | 0 | 1 | 0.164321 | -0.017241 | 2.695433 | 0.011000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S7_M03 | 59 | 0 | 1 | 0.300377 | -0.017241 | 4.715273 | 0.001000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S6_D01_ph_clean | 59 | 0 | 1 | 0.276180 | -0.017241 | 4.356053 | 0.001000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S6_D05_moddrop15_ph_clean | 59 | 0 | 1 | 0.268855 | -0.017241 | 4.247309 | 0.001000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S7_M05 | 59 | 0 | 1 | 0.233106 | -0.017241 | 3.716596 | 0.002000 | 999 |
| block_centroid_level | False | EPSG:7755 block-centroid symmetrized k=6 NN row-standardized | ph_clean | S4_opt_xgboost_ph_clean | 59 | 0 | 1 | 0.146804 | -0.017241 | 2.435378 | 0.011000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 59 | 0 | 1 | 0.179409 | -0.017241 | 0.727682 | 0.226000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S7_M05 | 59 | 0 | 1 | 0.162948 | -0.017241 | 0.666773 | 0.226000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S7_M03 | 59 | 0 | 1 | 0.122933 | -0.017241 | 0.518700 | 0.345000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S6_D01_oc_pct_clean | 59 | 0 | 1 | 0.093580 | -0.017241 | 0.410081 | 0.390000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S1_ridge_oc_pct_clean | 59 | 0 | 1 | 0.086587 | -0.017241 | 0.384207 | 0.376000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S7_M03 | 59 | 0 | 1 | 0.376037 | -0.017241 | 1.455285 | 0.098000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S7_M05 | 59 | 0 | 1 | 0.374434 | -0.017241 | 1.449351 | 0.092000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S6_D01_ph_clean | 59 | 0 | 1 | 0.367595 | -0.017241 | 1.424044 | 0.111000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S6_D05_moddrop15_ph_clean | 59 | 0 | 1 | 0.342707 | -0.017241 | 1.331952 | 0.122000 | 999 |
| block_centroid_level | True | EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S4_opt_xgboost_ph_clean | 59 | 0 | 1 | 0.338031 | -0.017241 | 1.314647 | 0.117000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 948 | 0 | 29 | 0.807820 | -0.001056 | 46.740363 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M05 | 948 | 0 | 29 | 0.774952 | -0.001056 | 44.841090 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S1_ridge_oc_pct_clean | 948 | 0 | 29 | 0.772935 | -0.001056 | 44.724547 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S6_D01_oc_pct_clean | 948 | 0 | 29 | 0.756465 | -0.001056 | 43.772823 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | oc_pct_clean | S7_M03 | 948 | 0 | 29 | 0.717142 | -0.001056 | 41.500568 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S7_M03 | 948 | 0 | 29 | 0.637310 | -0.001056 | 36.887538 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S6_D01_ph_clean | 948 | 0 | 29 | 0.618527 | -0.001056 | 35.802162 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S4_opt_xgboost_ph_clean | 948 | 0 | 29 | 0.608395 | -0.001056 | 35.216745 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S6_D05_moddrop15_ph_clean | 948 | 0 | 29 | 0.585906 | -0.001056 | 33.917212 | 0.001000 | 999 |
| sample_level | False | EPSG:7755 symmetrized k=6 NN row-standardized | ph_clean | S7_M05 | 948 | 0 | 29 | 0.561036 | -0.001056 | 32.480128 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 948 | 13 | 45 | 0.813555 | -0.001056 | 68.353463 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S7_M05 | 948 | 13 | 45 | 0.772017 | -0.001056 | 64.868056 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S1_ridge_oc_pct_clean | 948 | 13 | 45 | 0.755674 | -0.001056 | 63.496720 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S6_D01_oc_pct_clean | 948 | 13 | 45 | 0.748146 | -0.001056 | 62.864997 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | oc_pct_clean | S7_M03 | 948 | 13 | 45 | 0.681514 | -0.001056 | 57.274003 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S4_opt_xgboost_ph_clean | 948 | 13 | 45 | 0.590803 | -0.001056 | 49.662469 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S7_M03 | 948 | 13 | 45 | 0.579699 | -0.001056 | 48.730719 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S6_D01_ph_clean | 948 | 13 | 45 | 0.578562 | -0.001056 | 48.635354 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S6_D05_moddrop15_ph_clean | 948 | 13 | 45 | 0.531540 | -0.001056 | 44.689756 | 0.001000 | 999 |
| sample_level | True | EPSG:7755 50km distance-band inverse-distance row-std [Supplementary] | ph_clean | S7_M05 | 948 | 13 | 45 | 0.491143 | -0.001056 | 41.300081 | 0.001000 | 999 |

## 4. Scientific Interpretation
- Sample-level residual Moran's I quantifies fine-scale spatial clustering of errors **within and between** nearby sites (where `471/946` terrestrial sites occupy 3 dense `50 km` blocks); strong positive sample-level Moran's I directly confirms that row-independent tests/resampling would severely understate standard errors.
- Block-centroid Moran's I (`57` terrestrial blocks) isolates coarser regional spatial correlation after averaging within each `50 km` block, matching the Phase 6 Step 6/7 reporting convention.
- In the supplementary `50 km` distance-band graph, geographically isolated blocks with no neighbour within `50 km` produce `n_isolated > 0` and disconnected components; those counts are explicitly preserved without fabricating links.