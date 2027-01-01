# AgriFusion Phase 6 Step 6 — Missing-Modality Robustness & Seed Stability Report

## 1. Controlled Missing-Modality Inference Stress Test (`1,446` Complete Validation Rows)
| target | model_variant | scenario | masked_modalities | n_samples | mae | rmse | r2 | delta_mae | pct_degradation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | D05 | baseline_complete | none | 1446 | 0.53432 | 0.70899 | 0.38060 | 0.00000 | 0.00000 |
| ph_clean | D05 | mask_s1 | sentinel1 | 1446 | 0.54285 | 0.72107 | 0.35932 | 0.00853 | 1.59685 |
| ph_clean | D05 | mask_s2 | sentinel2 | 1446 | 0.55335 | 0.74288 | 0.31998 | 0.01903 | 3.56086 |
| ph_clean | D05 | mask_ls | landsat | 1446 | 0.62140 | 0.82500 | 0.16133 | 0.08708 | 16.29753 |
| ph_clean | D05 | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.59021 | 0.78538 | 0.23995 | 0.05589 | 10.45976 |
| ph_clean | D05 | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.58298 | 0.77340 | 0.26296 | 0.04866 | 9.10686 |
| ph_clean | D05 | mask_weather | weather | 1446 | 0.67694 | 0.86723 | 0.07327 | 0.14261 | 26.69090 |
| ph_clean | D05 | mask_terrain | terrain | 1446 | 0.55897 | 0.74347 | 0.31890 | 0.02465 | 4.61366 |
| ph_clean | D05_moddrop15 | baseline_complete | none | 1446 | 0.53366 | 0.69798 | 0.39969 | 0.00000 | 0.00000 |
| ph_clean | D05_moddrop15 | mask_s1 | sentinel1 | 1446 | 0.53383 | 0.70079 | 0.39485 | 0.00017 | 0.03202 |
| ph_clean | D05_moddrop15 | mask_s2 | sentinel2 | 1446 | 0.55170 | 0.72013 | 0.36100 | 0.01804 | 3.38108 |
| ph_clean | D05_moddrop15 | mask_ls | landsat | 1446 | 0.53376 | 0.70050 | 0.39534 | 0.00010 | 0.01942 |
| ph_clean | D05_moddrop15 | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.56236 | 0.73180 | 0.34012 | 0.02870 | 5.37870 |
| ph_clean | D05_moddrop15 | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.56278 | 0.73334 | 0.33733 | 0.02912 | 5.45669 |
| ph_clean | D05_moddrop15 | mask_weather | weather | 1446 | 0.77368 | 0.95060 | -0.11348 | 0.24002 | 44.97712 |
| ph_clean | D05_moddrop15 | mask_terrain | terrain | 1446 | 0.54402 | 0.71088 | 0.37730 | 0.01036 | 1.94089 |
| ph_clean | D08 | baseline_complete | none | 1446 | 0.55433 | 0.73572 | 0.33302 | 0.00000 | 0.00000 |
| ph_clean | D08 | mask_s1 | sentinel1 | 1446 | 0.64874 | 0.82507 | 0.16118 | 0.09441 | 17.03152 |
| ph_clean | D08 | mask_s2 | sentinel2 | 1446 | 0.63551 | 0.84192 | 0.12657 | 0.08118 | 14.64437 |
| ph_clean | D08 | mask_ls | landsat | 1446 | 0.70076 | 0.95131 | -0.11515 | 0.14642 | 26.41440 |
| ph_clean | D08 | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.67840 | 0.91556 | -0.03290 | 0.12406 | 22.38064 |
| ph_clean | D08 | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.82144 | 1.10313 | -0.49948 | 0.26710 | 48.18475 |
| ph_clean | D08 | mask_weather | weather | 1446 | 0.71057 | 0.91757 | -0.03744 | 0.15624 | 28.18489 |
| ph_clean | D08 | mask_terrain | terrain | 1446 | 0.56750 | 0.75593 | 0.29588 | 0.01316 | 2.37472 |
| oc_pct_clean | D05 | baseline_complete | none | 1446 | 0.24595 | 0.39532 | 0.18517 | 0.00000 | 0.00000 |
| oc_pct_clean | D05 | mask_s1 | sentinel1 | 1446 | 0.24638 | 0.39233 | 0.19742 | 0.00043 | 0.17458 |
| oc_pct_clean | D05 | mask_s2 | sentinel2 | 1446 | 0.24565 | 0.39473 | 0.18756 | -0.00030 | -0.12136 |
| oc_pct_clean | D05 | mask_ls | landsat | 1446 | 0.24593 | 0.39217 | 0.19807 | -0.00002 | -0.00861 |
| oc_pct_clean | D05 | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.25094 | 0.39383 | 0.19127 | 0.00500 | 2.03120 |
| oc_pct_clean | D05 | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.25279 | 0.39500 | 0.18648 | 0.00685 | 2.78312 |
| oc_pct_clean | D05 | mask_weather | weather | 1446 | 0.28703 | 0.42554 | 0.05579 | 0.04109 | 16.70498 |
| oc_pct_clean | D05 | mask_terrain | terrain | 1446 | 0.25085 | 0.40904 | 0.12760 | 0.00490 | 1.99121 |
| oc_pct_clean | D05_moddrop15 | baseline_complete | none | 1446 | 0.24789 | 0.39532 | 0.18516 | 0.00000 | 0.00000 |
| oc_pct_clean | D05_moddrop15 | mask_s1 | sentinel1 | 1446 | 0.24840 | 0.39436 | 0.18911 | 0.00050 | 0.20319 |
| oc_pct_clean | D05_moddrop15 | mask_s2 | sentinel2 | 1446 | 0.24879 | 0.39621 | 0.18147 | 0.00090 | 0.36157 |
| oc_pct_clean | D05_moddrop15 | mask_ls | landsat | 1446 | 0.24879 | 0.39293 | 0.19499 | 0.00089 | 0.36055 |
| oc_pct_clean | D05_moddrop15 | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.24986 | 0.39363 | 0.19211 | 0.00197 | 0.79393 |
| oc_pct_clean | D05_moddrop15 | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.25286 | 0.39298 | 0.19475 | 0.00497 | 2.00397 |
| oc_pct_clean | D05_moddrop15 | mask_weather | weather | 1446 | 0.29128 | 0.43467 | 0.01486 | 0.04339 | 17.50180 |
| oc_pct_clean | D05_moddrop15 | mask_terrain | terrain | 1446 | 0.24982 | 0.40388 | 0.14949 | 0.00193 | 0.77935 |
| oc_pct_clean | D08 | baseline_complete | none | 1446 | 0.24711 | 0.40646 | 0.13859 | 0.00000 | 0.00000 |
| oc_pct_clean | D08 | mask_s1 | sentinel1 | 1446 | 0.27771 | 0.42005 | 0.08002 | 0.03060 | 12.38523 |
| oc_pct_clean | D08 | mask_s2 | sentinel2 | 1446 | 0.26352 | 0.44230 | -0.02002 | 0.01641 | 6.64121 |
| oc_pct_clean | D08 | mask_ls | landsat | 1446 | 0.26203 | 0.41696 | 0.09351 | 0.01492 | 6.03747 |
| oc_pct_clean | D08 | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.26376 | 0.44238 | -0.02041 | 0.01665 | 6.73842 |
| oc_pct_clean | D08 | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.27810 | 0.42704 | 0.04915 | 0.03099 | 12.54205 |
| oc_pct_clean | D08 | mask_weather | weather | 1446 | 0.26605 | 0.43219 | 0.02607 | 0.01894 | 7.66494 |
| oc_pct_clean | D08 | mask_terrain | terrain | 1446 | 0.24836 | 0.41259 | 0.11239 | 0.00125 | 0.50707 |

## 2. Training-Time Modality Dropout (`p=0.15`) Summary
| target | experiment_id | modality_dropout_p | val_mae | val_rmse | val_r2 | dev_epochs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | D05 | 0.15000 | 0.54052 | 0.70641 | 0.38930 | 20 |
| oc_pct_clean | D05 | 0.15000 | 0.24629 | 0.39276 | 0.18347 | 10 |

## 3. Random Seed Initialization Stability (`seeds = 42, 101, 202`)
| target | experiment_id | seed | val_mae | val_rmse | val_r2 | cv_mean_mae | dev_epochs | train_seconds |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | D05 | 42 | 0.54091 | 0.71920 | 0.36700 | 0.57577 | 19 | 131.51203 |
| ph_clean | D05 | 101 | 0.54753 | 0.72122 | 0.36344 | 0.58577 | 16 | 56.59861 |
| ph_clean | D05 | 202 | 0.53912 | 0.71817 | 0.36881 | 0.58182 | 14 | 47.36260 |
| oc_pct_clean | D05 | 42 | 0.24468 | 0.39289 | 0.18294 | 0.27742 | 8 | 54.10296 |
| oc_pct_clean | D05 | 101 | 0.24337 | 0.38786 | 0.20372 | 0.27635 | 8 | 24.96555 |
| oc_pct_clean | D05 | 202 | 0.25522 | 0.39509 | 0.17375 | 0.27859 | 8 | 24.99822 |
