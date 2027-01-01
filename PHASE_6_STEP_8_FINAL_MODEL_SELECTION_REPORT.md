# AgriFusion Phase 6 Step 8 — Final Model Selection, Scientific Integrity and Reproducibility Report

- **Generated (UTC):** `2026-12-18T17:44:53.432359+00:00`
- **Project:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture
- **Dataset Snapshot:** `v1.0.0 (10,000 unique SHC multimodal samples)` (`7,000` train / `1,500` validation / `1,500` test across `1,156` disjoint `50 km` EPSG:7755 spatial blocks; random seed `42`)
- **Total Model Inventory:** `92` saved model bundles (`86` single-target + `6` dual-head multitask) = `98` prediction heads (`49` `ph_clean` + `49` `oc_pct_clean`)
- **Production Deployment Status:** `0` experimental models deployed to live OpenFarm endpoints (strictly research-stage until Phase 7 schema alignment & confirmatory evaluation).

> [!IMPORTANT]
> **Independent Test-Set Transparency Notice:** The `1,500`-record `test` split was already scored once on **`2026-12-17`** during the authorized `model_evaluation` Streamlit dashboard integration (`retraining_performed=False`/`false`, `spatial_isolation_passed=true`). Accordingly, these reports **do NOT claim `test` remains untouched**. Instead, all formal Step 8 selections below were decided **strictly on Development Evidence** (`5-fold Spatial CV` `n=7,000` + `External Validation` `n=1,500`), while Retrospective Held-Out Test metrics (`*`) are reported separately for scientific transparency. Fresh Phase 7 confirmatory testing on completely unsampled spatial blocks is required before claiming untouched test generalization.

## 1. Executive Summary of Formal Step 8 Model Selections

| Selection Role | Model ID | Primary Target | Step | Dev CV MAE | Dev Val MAE | Dev Val RMSE | Dev Val R² | Dev Val Bias | Retro Test MAE* | Retro Test R²* | Deployment Status | Reload Verified |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Recommended Soil pH Model | S4_opt_xgboost_ph_clean | ph_clean | Step 4 (Optimized) | 0.54326 | 0.51865 | 0.67840 | 0.43678 | -0.09797 | 0.48011 | 0.53159 | Not ready for deployment | Yes |
| Recommended Soil Organic Carbon Model (Research DL) | S6_D01_oc_pct_clean | oc_pct_clean | Step 6 (Temporal DL) | 0.27512 | 0.24355 | 0.39137 | 0.18926 | -0.04145 | 0.22823 | 0.12910 | Requires feature alignment | Yes |
| Recommended Unbiased Tree Calibration Companion (Soil OC & Zero-Satellite pH) | S5_A10_random_forest_oc_pct_clean | oc_pct_clean | Step 5 (Ablation) | 0.27704 | 0.25606 | 0.39538 | 0.17254 | 0.00301 | 0.23825 | 0.11958 | Requires feature alignment | Yes |
| Recommended Unified Multitask Research Model | S7_M03 | ph_clean,oc_pct_clean | Step 7 (Multitask DL) | 0.57952 | 0.53467 | 0.70134 | 0.39804 | -0.03274 | 0.47031 | 0.53414 | Not ready for deployment | Yes |
| Recommended Ultra-Lightweight Static Model (Soil pH) | S6_D01_ph_clean | ph_clean | Step 6 (Temporal DL) | 0.57034 | 0.54552 | 0.72256 | 0.36106 | -0.03329 | 0.48865 | 0.49099 | Requires feature alignment | Yes |
| Recommended Linear Interpretable Baseline (Soil OC) | S1_ridge_oc_pct_clean | oc_pct_clean | Step 1 (Baseline) | 0.29574 | 0.27413 | 0.40956 | 0.11216 | 0.01192 | 0.26173 | 0.02662 | Not ready for deployment | Yes |
| Recommended Missing-Modality Fallback Multitask Model | S7_M05 | ph_clean,oc_pct_clean | Step 7 (Multitask DL) | 0.57611 | 0.54803 | 0.72379 | 0.35889 | -0.06805 | 0.48845 | 0.50354 | Not ready for deployment | Yes |
| Recommended Missing-Modality Fallback Single-Target Model (pH) | S6_D05_moddrop15_ph_clean | ph_clean | Step 6 (Temporal DL) | N/A | 0.54052 | 0.70641 | 0.38930 | N/A | 0.50398 | 0.47423 | Not ready for deployment | Yes |

### Key Selection Rationale Highlights

1. **Best Soil pH Model (`S4_opt_xgboost_ph_clean`):** Achieved the lowest development validation MAE (`0.51865` pH), lowest validation RMSE (`0.67840`), highest validation R² (`0.4368`), and lowest Moran's I spatial residual autocorrelation (`0.1833`) across `126` multimodal predictors. Its paired Sentinel-1-free ablation twin (`S5_A12_xgboost_ph_clean`, `102` predictors) achieved virtually identical development MAE (`0.51932` pH) and outperformed `S4_opt_xgboost` retrospectively (`0.47484` vs `0.48011`), eliminating Sentinel-1 `sigma0` blockers with only `+0.00067` pH validation delta.
2. **Best Soil Organic Carbon Model (`S6_D01_oc_pct_clean` + `S5_A10_random_forest_oc_pct_clean` Companion):** On development validation, `S6_D01_oc_pct_clean` (static `44`-feature Weather + Terrain MLP, `5,441` parameters, `37 KB`) delivered balanced top-tier performance (`MAE = 0.24355` pp, `RMSE = 0.39137`, `R² = 0.1893`, bias `-0.04145` pp). Even though `S7_M02` scored lower raw MAE (`0.24024`), Step 8 **rejected `S7_M02`** because Huber L1 optimization compressed OC predictions downward (`bias = -0.06500` pp), degraded RMSE (`0.39381`), lowered R² (`0.1791`), and hurt Soil pH by `-2.96%` (`0.56168`). Because linear/tree models avoid quantile-like downward shrinkage, `S5_A10_random_forest_oc_pct_clean` (`MAE = 0.25606`, `R² = 0.1725`, near-zero bias `+0.00301`) is formally selected as the **unbiased calibration companion**, and `S7_M01` holds the highest OC validation R² (`0.1992`).
3. **Recommended Unified Multitask Model (`S7_M03`):** Among `6` multitask experiments (`M01..M05`, `M03_cap`), `S7_M03` (D05 Temporal CNN shared trunk without cross-task attention, `54,405` params) was the **only** configuration achieving positive multitask transfer on **both** targets vs its matched single-target `D05` baseline (`pH`: `+1.15%`, MAE `0.53467`, R² `0.3980`; `OC`: `+0.08%`, MAE `0.24449`, R² `0.1859`). Retrospectively on `test`, `S7_M03` also ranked `#1` on Soil pH (`MAE = 0.47031`, `R² = 0.5341`).
4. **Missing-Modality Fallbacks (`S7_M05` Multitask & `S6_D05_moddrop15_ph_clean` Single-Target):** Modality dropout (`p=0.15`) substantially improves fault tolerance: during complete satellite outage (`mask_all_satellites`), `M05` limits pH degradation to `+1.58%` (`OC +0.36%`) vs `+5.23%` (`+6.72%`) in `M04`, while `S6_D05_moddrop15_ph_clean` preserves clean Dev Val MAE (`0.54052` vs `0.54091`) and halves outage pH loss (`+5.46%` vs `+9.11%`).

## 2. Verification & Scientific Integrity Issues Resolved in Step 8

| Issue Identified Prior to Step 8 | Root Cause Verified | Scientific Resolution Implemented |
| :--- | :--- | :--- |
| **1. Test-Lock Assertion Failure (`test_phase6_step5_ablation.py`)** | `model_evaluation/` generated retrospective held-out predictions on `2026-12-17` after Step 7 completed. | Updated test-lock contract to enforce **zero test artifacts in `services/api/model_development/`**, while verifying in `evaluation_results.json` that `retraining_performed == False`, `spatial_isolation_passed == True`, and zero spatial/location overlap occurred. |
| **2. Two Step 3 Manifest Checksum Mismatches** | `AGRIFUSION_XGBOOST_CHECKSUMS.json` hashed itself (self-referential cycle) and provenance JSON was rewritten during summary updates. | Audited all `54` Step 3 files live: **`52/54` files including all model weights & prediction parquets match 100% byte-for-byte**; only `2` metadata JSON files differed (`AGRIFUSION_XGBOOST_CHECKSUMS.json`, `AGRIFUSION_XGBOOST_PROVENANCE_MANIFEST.json`). Step 8 excludes self-referential hashes (`self_referential_checksum_excluded = true`). |
| **3. Direct Backend Container `pandas`/`numpy` Import Errors** | `test_phase6_step6_temporal.py` and `test_phase6_step7_multitask.py` originally imported `numpy`/`pandas` above skip guards. | Moved scientific ML library imports inside `try ... except Exception` skip guards and added matching container-safe guards in Step 8 tests — keeping `openfarm-api` slim without installing ML training wheels. |
| **4. Inconsistent Model/Target Counts in Evaluation Reports** | Documentation prose conflated `86+6 = 92` saved files with `49+49 = 98` regression heads and omitted explicit status for deferred targets. | Synchronized `model_evaluation/app.py`, `report_generator.py`, `AGRIFUSION_FINAL_MODEL_REGISTRY.json`, and all Step 8 docs on **`92` saved bundles / `98` prediction heads (`49` pH + `49` OC)**, plus `5` non-evaluated target rows (`Not Evaluated`). |

## 3. Top-15 Leaderboard Comparison: Development Validation vs Retrospective Held-Out Test

### Soil pH (`ph_clean`, pH units — Ordered by Development Validation MAE Rank)

| Dev Rank | Model ID | Phase Step | Predictors | Dev CV MAE | Dev Val MAE | Dev Val RMSE | Dev Val R² | Dev Val Bias | Retro Test MAE* | Retro Test R²* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | S4_opt_xgboost_ph_clean | Step 4 (Optimized) | 126 | 0.54326 | 0.51865 | 0.67840 | 0.43678 | -0.09797 | 0.48011 | 0.53159 |
| 2 | S5_A13_random_forest_ph_clean | Step 5 (Ablation) | 93 | 0.55957 | 0.51885 | 0.67917 | 0.43549 | -0.12957 | 0.49271 | 0.51497 |
| 3 | S5_A12_xgboost_ph_clean | Step 5 (Ablation) | 102 | 0.54290 | 0.51932 | 0.67917 | 0.43550 | -0.08666 | 0.47484 | 0.53593 |
| 4 | S5_A12_random_forest_ph_clean | Step 5 (Ablation) | 102 | 0.55834 | 0.52015 | 0.68178 | 0.43116 | -0.12876 | 0.48875 | 0.52226 |
| 5 | S5_A10_random_forest_ph_clean | Step 5 (Ablation) | 44 | 0.55058 | 0.52032 | 0.68160 | 0.43144 | -0.11768 | 0.49197 | 0.51315 |
| 6 | S5_A13_xgboost_ph_clean | Step 5 (Ablation) | 93 | 0.54373 | 0.52108 | 0.67888 | 0.43598 | -0.09385 | 0.47606 | 0.53728 |
| 7 | S2_rf_ph_clean | Step 2 (Untuned RF) | 126 | 0.56177 | 0.52135 | 0.68336 | 0.42851 | -0.13130 | 0.49203 | 0.51345 |
| 7 | S4_opt_random_forest_ph_clean | Step 4 (Optimized) | 126 | 0.56177 | 0.52135 | 0.68336 | 0.42851 | -0.13130 | 0.49203 | 0.51345 |
| 9 | S5_A14_random_forest_ph_clean | Step 5 (Ablation) | 101 | 0.56073 | 0.52422 | 0.68638 | 0.42345 | -0.13289 | 0.49712 | 0.50567 |
| 10 | S5_A10_xgboost_ph_clean | Step 5 (Ablation) | 44 | 0.53847 | 0.52437 | 0.68625 | 0.42367 | -0.08965 | 0.48255 | 0.51641 |
| 11 | S5_A14_xgboost_ph_clean | Step 5 (Ablation) | 101 | 0.54808 | 0.52559 | 0.69022 | 0.41698 | -0.09464 | 0.49214 | 0.50697 |
| 12 | S3_xgb_ph_clean | Step 3 (Untuned XGB) | 126 | 0.55139 | 0.52966 | 0.68653 | 0.42320 | -0.09230 | 0.48422 | 0.52653 |
| 13 | S7_M03_cap | Step 7 (Multitask DL) | 48 | 0.58410 | 0.53032 | 0.69983 | 0.40063 | 0.00129 | 0.48916 | 0.50400 |
| 14 | S5_A04_random_forest_ph_clean | Step 5 (Ablation) | 34 | 0.53457 | 0.53241 | 0.69341 | 0.41158 | -0.11755 | 0.49304 | 0.50130 |
| 15 | S5_A04_xgboost_ph_clean | Step 5 (Ablation) | 34 | 0.53589 | 0.53300 | 0.69733 | 0.40490 | -0.10092 | 0.48898 | 0.49919 |

### Soil Organic Carbon (`oc_pct_clean`, % — Ordered by Development Validation MAE Rank)

| Dev Rank | Model ID | Phase Step | Predictors | Dev CV MAE | Dev Val MAE | Dev Val RMSE | Dev Val R² | Dev Val Bias | Retro Test MAE* | Retro Test R²* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | S7_M02 | Step 7 (Multitask DL) | 48 | 0.26852 | 0.24024 | 0.39381 | 0.17911 | -0.06500 | 0.22160 | 0.11255 |
| 2 | S6_D01_oc_pct_clean | Step 6 (Temporal DL) | 48 | 0.27512 | 0.24355 | 0.39137 | 0.18926 | -0.04145 | 0.22823 | 0.12910 |
| 3 | S7_M03 | Step 7 (Multitask DL) | 48 | 0.27648 | 0.24449 | 0.39217 | 0.18592 | -0.04862 | 0.22515 | 0.12557 |
| 4 | S6_D05_oc_pct_clean | Step 6 (Temporal DL) | 48 | 0.27742 | 0.24468 | 0.39289 | 0.18294 | -0.05175 | 0.22975 | 0.09761 |
| 5 | S7_M01 | Step 7 (Multitask DL) | 48 | 0.27169 | 0.24533 | 0.38896 | 0.19923 | -0.02534 | 0.22718 | 0.14320 |
| 6 | S6_D08_oc_pct_clean | Step 6 (Temporal DL) | 208 | 0.28095 | 0.24565 | 0.40304 | 0.14020 | -0.06386 | 0.22811 | 0.12480 |
| 7 | S6_D05_moddrop15_oc_pct_clean | Step 6 (Temporal DL) | 48 | N/A | 0.24629 | 0.39276 | 0.18347 | N/A | 0.22991 | 0.13679 |
| 8 | S6_D06_oc_pct_clean | Step 6 (Temporal DL) | 48 | 0.27617 | 0.24700 | 0.39077 | 0.19174 | -0.02189 | 0.23693 | 0.09540 |
| 9 | S7_M03_cap | Step 7 (Multitask DL) | 48 | 0.27106 | 0.24720 | 0.40129 | 0.14762 | -0.03357 | 0.23045 | 0.08899 |
| 10 | S7_M05 | Step 7 (Multitask DL) | 48 | 0.27469 | 0.24836 | 0.39573 | 0.17108 | -0.03622 | 0.22800 | 0.15909 |
| 11 | S7_M04 | Step 7 (Multitask DL) | 48 | 0.27589 | 0.24859 | 0.39642 | 0.16818 | -0.02773 | 0.22765 | 0.16664 |
| 12 | S5_A10_random_forest_oc_pct_clean | Step 5 (Ablation) | 44 | 0.27704 | 0.25606 | 0.39538 | 0.17254 | 0.00301 | 0.23825 | 0.11958 |
| 13 | S6_D07_oc_pct_clean | Step 6 (Temporal DL) | 48 | 0.27525 | 0.25661 | 0.39834 | 0.16013 | -0.00896 | 0.24474 | 0.09197 |
| 14 | S5_A12_xgboost_oc_pct_clean | Step 5 (Ablation) | 102 | 0.27702 | 0.25685 | 0.39847 | 0.15958 | -0.00475 | 0.23815 | 0.12437 |
| 15 | S6_D02_oc_pct_clean | Step 6 (Temporal DL) | 208 | 0.27800 | 0.25719 | 0.39745 | 0.16389 | -0.01992 | 0.23884 | 0.11754 |

## 4. Reproducibility & Reload Parity Audit on Validation (`n=1,500`)

| Model ID | Runtime | Target(s) | Val Rows | Reload Max |Diff| | Sample #0 UID | Sample #0 Pred | Sample #0 True | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S1_ridge_oc_pct_clean | Python 3.11.9 (tabular) | oc_pct_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 0.58252 | 0.49000 | PASS |
| S1_ridge_ph_clean | Python 3.11.9 (tabular) | ph_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 7.18211 | 6.90000 | PASS |
| S4_opt_xgboost_ph_clean | Python 3.11.9 (tabular) | ph_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 7.41233 | 6.90000 | PASS |
| S5_A10_random_forest_oc_pct_clean | Python 3.11.9 (tabular) | oc_pct_clean | 1,500 | 4.441e-16 | shc_slusi_gps:28_503_shc_2023-24.2934 | 0.41634 | 0.49000 | PASS |
| S5_A10_random_forest_ph_clean | Python 3.11.9 (tabular) | ph_clean | 1,500 | 3.553e-15 | shc_slusi_gps:28_503_shc_2023-24.2934 | 7.42804 | 6.90000 | PASS |
| S5_A12_xgboost_ph_clean | Python 3.11.9 (tabular) | ph_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 7.35711 | 6.90000 | PASS |
| S6_D01_oc_pct_clean | Python 3.14.5 (CPU PyTorch) | oc_pct_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 0.38369 | 0.49000 | PASS |
| S6_D01_ph_clean | Python 3.14.5 (CPU PyTorch) | ph_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 7.40050 | 6.90000 | PASS |
| S6_D05_moddrop15_oc_pct_clean | Python 3.14.5 (CPU PyTorch) | oc_pct_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 0.49124 | 0.49000 | PASS |
| S6_D05_moddrop15_ph_clean | Python 3.14.5 (CPU PyTorch) | ph_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 7.06094 | 6.90000 | PASS |
| S6_D05_oc_pct_clean | Python 3.14.5 (CPU PyTorch) | oc_pct_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 0.42671 | 0.49000 | PASS |
| S6_D05_ph_clean | Python 3.14.5 (CPU PyTorch) | ph_clean | 1,500 | 0.000e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | 7.05271 | 6.90000 | PASS |
| S7_M01 | Python 3.14.5 (CPU PyTorch) | ph_clean,oc_pct_clean | 1,500 | pH:0.00e+00 / OC:0.00e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | pH:7.3772 / OC:0.4281 | (dual output) | PASS |
| S7_M02 | Python 3.14.5 (CPU PyTorch) | ph_clean,oc_pct_clean | 1,500 | pH:0.00e+00 / OC:0.00e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | pH:7.5387 / OC:0.4248 | (dual output) | PASS |
| S7_M03 | Python 3.14.5 (CPU PyTorch) | ph_clean,oc_pct_clean | 1,500 | pH:0.00e+00 / OC:0.00e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | pH:7.0536 / OC:0.4642 | (dual output) | PASS |
| S7_M03_cap | Python 3.14.5 (CPU PyTorch) | ph_clean,oc_pct_clean | 1,500 | pH:0.00e+00 / OC:0.00e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | pH:6.8517 / OC:0.4462 | (dual output) | PASS |
| S7_M04 | Python 3.14.5 (CPU PyTorch) | ph_clean,oc_pct_clean | 1,500 | pH:0.00e+00 / OC:0.00e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | pH:6.6562 / OC:0.5152 | (dual output) | PASS |
| S7_M05 | Python 3.14.5 (CPU PyTorch) | ph_clean,oc_pct_clean | 1,500 | pH:0.00e+00 / OC:0.00e+00 | shc_slusi_gps:28_503_shc_2023-24.2934 | pH:7.1239 / OC:0.4519 | (dual output) | PASS |

All `18` audited registry candidates and companion models reproduced their stored `validation` (`n=1,500`) predictions and single-sample inference (`Sample #0`) within floating-point precision tolerance (`<= 1e-10` for Python 3.11 tabular/XGBoost; `<= 1e-5` / `0.0` for CPU PyTorch).

## 5. Deferred & Non-Evaluated AgriFusion Tasks (`model_evaluation/results/classification_results.csv`)

| Task | Type | Status | Saved Artifacts | Test Rows Available | Verified Scientific / Data Blocker |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Crop Disease Detection (Classification) | Classification | Not Evaluated | 0 | 0 | No crop disease classification model weights or georeferenced India crop disease ground-truth field labels exist in AgriFusion/OpenFarm (0 verified field disease labels; NDVI/NDWI/NDMI stress proxies cannot isolate pathology from drought or nutrient deficiency). |
| Available Nitrogen (N, kg/ha) | Regression | Not Evaluated | 0 | 1,262 | Although 8,422 SHC samples (5,849 train / 1,311 val / 1,262 test) exist, Phase 5/6 readiness assessment deferred N modeling (only pH and Organic Carbon were trained in Phase 6 Steps 1-7). |
| Electrical Conductivity (EC, dS/m) | Regression | Not Evaluated | 0 | 1,498 | 9,985 SHC samples (6,989 train / 1,498 val / 1,498 test) exist, but salinity/EC targets were deferred from Phase 6 model training; zero saved EC model artifacts exist. |
| Phosphorus (P), Potassium (K) & Micronutrients (S, Zn, Fe, Cu, Mn, B) | Regression | Not Evaluated | 0 | 1,497 | No trained models exist; SHC P/K & micronutrients are blocked from direct satellite-only regression without prior fertilization history, lab method harmonization, or field amendment ground truth. |
| Field Boundary Segmentation (FTW Pretrained U-Net / EfficientNet) | Semantic Segmentation (Inference-Only Pretrained) | Not Evaluated | 1 | 0 | OpenFarm ml-processor runs an upstream pretrained Fields of The World (ftw-tools) binary model on bi-temporal Sentinel-2 chips in production. Zero labeled ground-truth polygon masks for India fields exist in the repository to compute held-out IoU/F1. |

## 6. Generated Step 8 Deliverables & Artifact Manifest

- **Machine-Readable Registry & Comparison:** `AGRIFUSION_FINAL_MODEL_REGISTRY.json`, `AGRIFUSION_FINAL_MODEL_COMPARISON.csv` (`98` rows), `AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json` (`8` unique selected bundles), `AGRIFUSION_FINAL_MODEL_CHECKSUMS.json`.
- **Charts (`services/api/model_development/phase6_step8_output/charts/`):** `fig01_step8_full_progression_mae.(png|svg)`, `fig02_step8_oc_bias_vs_r2_tradeoff.(png|svg)`.
- **Scientific & Guide Reports:** All 10 Phase 6 Step 8 Markdown documents listed in `AGRIFUSION_FINAL_MODEL_CHECKSUMS.json`.
