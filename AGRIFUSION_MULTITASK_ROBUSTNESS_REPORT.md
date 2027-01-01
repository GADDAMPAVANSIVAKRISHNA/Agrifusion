# AgriFusion Phase 6 Step 7 — Missing-Modality Robustness, Seed Stability & Loss Diagnostics

## 1. Controlled Missing-Modality Stress Test (`n=1,446` Complete Validation Rows)
- **`M05` vs `M04` All-Satellite Outage (`ph_clean`):** `M04` degrades `+5.23%` (`MAE=0.58790`) vs `M05` (`p=0.15` dropout) `+1.58%` (`MAE=0.55039`).
- **`M05` vs `M04` All-Satellite Outage (`oc_pct_clean`):** `M04` degrades `+6.72%` (`MAE=0.26668`) vs `M05` (`p=0.15` dropout) `+0.36%` (`MAE=0.25084`).

| experiment_id | target | scenario | masked_modalities | n_samples | mae | rmse | r2 | delta_mae | pct_degradation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M03 | ph_clean | baseline_complete | none | 1446 | 0.52897 | 0.69211 | 0.40975 | 0.00000 | 0.00000 |
| M03 | oc_pct_clean | baseline_complete | none | 1446 | 0.24569 | 0.39442 | 0.18886 | 0.00000 | 0.00000 |
| M03 | ph_clean | mask_s1 | sentinel1 | 1446 | 0.52327 | 0.68777 | 0.41714 | -0.00569 | -1.07655 |
| M03 | oc_pct_clean | mask_s1 | sentinel1 | 1446 | 0.24828 | 0.39548 | 0.18450 | 0.00259 | 1.05418 |
| M03 | ph_clean | mask_s2 | sentinel2 | 1446 | 0.52679 | 0.70133 | 0.39393 | -0.00218 | -0.41152 |
| M03 | oc_pct_clean | mask_s2 | sentinel2 | 1446 | 0.24562 | 0.39995 | 0.16597 | -0.00007 | -0.02699 |
| M03 | ph_clean | mask_ls | landsat | 1446 | 0.63936 | 0.84949 | 0.11080 | 0.11039 | 20.86871 |
| M03 | oc_pct_clean | mask_ls | landsat | 1446 | 0.25080 | 0.39238 | 0.19721 | 0.00511 | 2.07978 |
| M03 | ph_clean | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.57064 | 0.76555 | 0.27784 | 0.04168 | 7.87915 |
| M03 | oc_pct_clean | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.25131 | 0.39409 | 0.19022 | 0.00562 | 2.28827 |
| M03 | ph_clean | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.56165 | 0.75495 | 0.29770 | 0.03269 | 6.17953 |
| M03 | oc_pct_clean | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.25564 | 0.39880 | 0.17076 | 0.00995 | 4.05171 |
| M03 | ph_clean | mask_weather | weather | 1446 | 0.68882 | 0.88119 | 0.04319 | 0.15985 | 30.22017 |
| M03 | oc_pct_clean | mask_weather | weather | 1446 | 0.26900 | 0.41453 | 0.10403 | 0.02331 | 9.48760 |
| M03 | ph_clean | mask_terrain | terrain | 1446 | 0.54110 | 0.71143 | 0.37633 | 0.01213 | 2.29292 |
| M03 | oc_pct_clean | mask_terrain | terrain | 1446 | 0.24758 | 0.40571 | 0.14176 | 0.00189 | 0.76950 |
| M04 | ph_clean | baseline_complete | none | 1446 | 0.55869 | 0.72878 | 0.34554 | 0.00000 | 0.00000 |
| M04 | oc_pct_clean | baseline_complete | none | 1446 | 0.24989 | 0.39948 | 0.16792 | 0.00000 | 0.00000 |
| M04 | ph_clean | mask_s1 | sentinel1 | 1446 | 0.55415 | 0.72796 | 0.34701 | -0.00454 | -0.81184 |
| M04 | oc_pct_clean | mask_s1 | sentinel1 | 1446 | 0.24873 | 0.39800 | 0.17405 | -0.00117 | -0.46660 |
| M04 | ph_clean | mask_s2 | sentinel2 | 1446 | 0.54117 | 0.70770 | 0.38285 | -0.01752 | -3.13562 |
| M04 | oc_pct_clean | mask_s2 | sentinel2 | 1446 | 0.25044 | 0.39906 | 0.16965 | 0.00055 | 0.21929 |
| M04 | ph_clean | mask_ls | landsat | 1446 | 0.66675 | 0.89051 | 0.02284 | 0.10806 | 19.34111 |
| M04 | oc_pct_clean | mask_ls | landsat | 1446 | 0.25750 | 0.39937 | 0.16837 | 0.00760 | 3.04195 |
| M04 | ph_clean | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.59481 | 0.79348 | 0.22419 | 0.03612 | 6.46586 |
| M04 | oc_pct_clean | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.26177 | 0.39827 | 0.17294 | 0.01187 | 4.75119 |
| M04 | ph_clean | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.58790 | 0.79917 | 0.21301 | 0.02921 | 5.22915 |
| M04 | oc_pct_clean | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.26668 | 0.40150 | 0.15947 | 0.01679 | 6.71754 |
| M04 | ph_clean | mask_weather | weather | 1446 | 0.74473 | 0.91353 | -0.02834 | 0.18604 | 33.29960 |
| M04 | oc_pct_clean | mask_weather | weather | 1446 | 0.27269 | 0.42588 | 0.05429 | 0.02280 | 9.12393 |
| M04 | ph_clean | mask_terrain | terrain | 1446 | 0.54624 | 0.71514 | 0.36981 | -0.01245 | -2.22770 |
| M04 | oc_pct_clean | mask_terrain | terrain | 1446 | 0.25040 | 0.40205 | 0.15717 | 0.00051 | 0.20222 |
| M05 | ph_clean | baseline_complete | none | 1446 | 0.54181 | 0.71587 | 0.36852 | 0.00000 | 0.00000 |
| M05 | oc_pct_clean | baseline_complete | none | 1446 | 0.24994 | 0.39829 | 0.17287 | 0.00000 | 0.00000 |
| M05 | ph_clean | mask_s1 | sentinel1 | 1446 | 0.54587 | 0.72619 | 0.35018 | 0.00407 | 0.75033 |
| M05 | oc_pct_clean | mask_s1 | sentinel1 | 1446 | 0.25093 | 0.39853 | 0.17185 | 0.00100 | 0.39896 |
| M05 | ph_clean | mask_s2 | sentinel2 | 1446 | 0.54551 | 0.71593 | 0.36842 | 0.00370 | 0.68364 |
| M05 | oc_pct_clean | mask_s2 | sentinel2 | 1446 | 0.24999 | 0.39998 | 0.16584 | 0.00006 | 0.02230 |
| M05 | ph_clean | mask_ls | landsat | 1446 | 0.54736 | 0.72512 | 0.35210 | 0.00556 | 1.02545 |
| M05 | oc_pct_clean | mask_ls | landsat | 1446 | 0.24939 | 0.39321 | 0.19382 | -0.00055 | -0.21924 |
| M05 | ph_clean | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.54976 | 0.72732 | 0.34816 | 0.00795 | 1.46796 |
| M05 | oc_pct_clean | mask_optical_s2_ls | sentinel2,landsat | 1446 | 0.25010 | 0.39373 | 0.19168 | 0.00017 | 0.06641 |
| M05 | ph_clean | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.55039 | 0.73266 | 0.33857 | 0.00858 | 1.58384 |
| M05 | oc_pct_clean | mask_all_satellites | sentinel1,sentinel2,landsat | 1446 | 0.25084 | 0.39387 | 0.19110 | 0.00090 | 0.36147 |
| M05 | ph_clean | mask_weather | weather | 1446 | 0.67090 | 0.84596 | 0.11818 | 0.12910 | 23.82675 |
| M05 | oc_pct_clean | mask_weather | weather | 1446 | 0.27035 | 0.42390 | 0.06307 | 0.02042 | 8.16896 |
| M05 | ph_clean | mask_terrain | terrain | 1446 | 0.54728 | 0.72571 | 0.35106 | 0.00547 | 1.00945 |
| M05 | oc_pct_clean | mask_terrain | terrain | 1446 | 0.25126 | 0.40829 | 0.13079 | 0.00133 | 0.53136 |

## 2. Multi-Seed Stability (`seeds = 42, 101, 202`)
| experiment_id | target | seed | val_mae | val_rmse | val_r2 | val_mean_bias | cv_mean_mae | dev_epochs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M03 | ph_clean | 42 | 0.53467 | 0.70134 | 0.39804 | -0.03274 | 0.57952 | 15 |
| M03 | oc_pct_clean | 42 | 0.24449 | 0.39217 | 0.18592 | -0.04862 | 0.27648 | 15 |
| M03 | ph_clean | 101 | 0.55331 | 0.73325 | 0.34203 | -0.07600 | 0.58978 | 11 |
| M03 | oc_pct_clean | 101 | 0.25008 | 0.39102 | 0.19069 | -0.01731 | 0.27691 | 11 |
| M03 | ph_clean | 202 | 0.53019 | 0.70965 | 0.38370 | 0.05463 | 0.58288 | 13 |
| M03 | oc_pct_clean | 202 | 0.24735 | 0.39083 | 0.19148 | -0.03458 | 0.27789 | 13 |
| M04 | ph_clean | 42 | 0.56561 | 0.73711 | 0.33507 | -0.21160 | 0.58501 | 16 |
| M04 | oc_pct_clean | 42 | 0.24859 | 0.39642 | 0.16818 | -0.02773 | 0.27589 | 16 |
| M04 | ph_clean | 101 | 0.55205 | 0.72848 | 0.35056 | 0.00906 | 0.58219 | 13 |
| M04 | oc_pct_clean | 101 | 0.24257 | 0.39250 | 0.18457 | -0.05299 | 0.27267 | 13 |
| M04 | ph_clean | 202 | 0.53643 | 0.71384 | 0.37639 | -0.02887 | 0.58502 | 11 |
| M04 | oc_pct_clean | 202 | 0.24224 | 0.39437 | 0.17678 | -0.06536 | 0.27531 | 11 |

## 3. Secondary CV-Only Diagnostic: Huber vs MSE (L2) Impact on Right-Skewed OC Mean Bias
- **Negative OC Bias Diagnostic (`M04`, Train 5-Fold Spatial CV Only):** Switching `M04` training loss from `Huber` (`cv_bias=-0.04625`, `cv_mae=0.27589`, `cv_r2=0.1203`) to `MSE (L2)` (`cv_bias=-0.03941`, `cv_mae=0.27925`, `cv_r2=0.0847`) directly shifts mean signed prediction bias, testing whether Huber's median-seeking L1 tail compresses right-skewed OC predictions below the conditional mean. On pH (`ph_clean`), `Huber` vs `MSE` yields `cv_mae=0.58501` (`bias=+0.04304`) vs `cv_mae=0.59307` (`bias=+0.03619`).

| experiment_id | loss_type | scope | target | cv_mean_mae | cv_mean_rmse | cv_mean_r2 | cv_mean_bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M04 | huber | train_spatial_cv_only | ph_clean | 0.58501 | 0.77473 | 0.48799 | 0.04304 |
| M04 | huber | train_spatial_cv_only | oc_pct_clean | 0.27589 | 0.51610 | 0.12032 | -0.04625 |
| M04 | mse | train_spatial_cv_only | ph_clean | 0.59307 | 0.78515 | 0.47480 | 0.03619 |
| M04 | mse | train_spatial_cv_only | oc_pct_clean | 0.27925 | 0.52509 | 0.08468 | -0.03941 |
