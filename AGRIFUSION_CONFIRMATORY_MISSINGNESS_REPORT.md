# AgriFusion Confirmatory Missingness & Coverage Report

- **Authorized Sites:** `948` | **Complete All 5 Modalities:** `919` (`96.94%`) | **Partial Modalities:** `29` (`3.06%`) | **Failed All Modalities:** `0` | **Technical RPC Failures:** `0`.

## 1. Failure Reason Breakdown (Genuine Physical Gaps vs API Errors)
- Sentinel-1: `{"available": 935, "no_s1_overpasses_in_45d": 13}`
- Sentinel-2: `{"available": 935, "cloud_or_scl_qa_filtered_lt25pct_clear": 13}`
- Landsat 8/9: `{"available": 946, "cloud_or_qa_radsat_filtered_lt25pct_clear": 2}`
- ERA5-Land Weather: `{"available": 946, "era5_land_ocean_masked_gt25km_offshore": 2}`
- DEM + MERIT Terrain: `{"available": 948}`

## 2. Predictor Missingness Summary (`126` Approved Predictors)
- Zero-missingness static weather/terrain predictors (`44/44`): `11 / 44` complete across all `948` sites.
- Top missing predictors reflect monsoon cloud gaps in Sentinel-2 (`s2_*`), overcast Landsat windows (`ls_*`), and sparse single-orbit S1 temporal deltas (`s1_delta_*` requiring `>= 2` same-orbit passes).

## 3. Preliminary Model-Specific Input Availability (`n=948`)
| Model ID | Role | Scope | Eligible Non-Error | Complete All-5 | Partial Sat Gap Tolerated |
|---|---|---|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | Recommended Soil pH Model | Full Multimodal (126 predictors) | `948` | `919` | `29` |
| `S6_D01_oc_pct_clean` | Recommended Soil Organic Carbon Model (Research DL) | Weather + Terrain (44 static) | `946` | `946` | `0` |
| `S5_A10_random_forest_oc_pct_clean` | Recommended Unbiased Tree Calibration Companion (Soil OC & Zero-Satellite pH) | weather, terrain | `946` | `946` | `0` |
| `S7_M03` | Recommended Unified Multitask Research Model | S1+S2+LS sequences + Wx+Ter static | `948` | `919` | `29` |
| `S6_D01_ph_clean` | Recommended Ultra-Lightweight Static Model (Soil pH) | Weather + Terrain (44 static) | `946` | `946` | `0` |
| `S1_ridge_oc_pct_clean` | Recommended Linear Interpretable Baseline (Soil OC) | All 126 predictors (S1+S2+LS+Wx+Ter) | `948` | `919` | `29` |
| `S7_M05` | Recommended Missing-Modality Fallback Multitask Model | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | `948` | `919` | `29` |
| `S6_D05_moddrop15_ph_clean` | Recommended Missing-Modality Fallback Single-Target Model (pH) | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | `948` | `919` | `29` |
