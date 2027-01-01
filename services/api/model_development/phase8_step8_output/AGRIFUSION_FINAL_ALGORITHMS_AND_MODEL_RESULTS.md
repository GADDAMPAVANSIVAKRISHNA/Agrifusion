# AgriFusion — Final Algorithms, Inventory & Model Results

![Authoritative 10-Head MAE Comparison](charts/chart_01_final_10head_mae_comparison.png)

## 1. Exact Trained Model Inventory (Verified from `AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json`)
- **Total Saved Bundles:** **`92`** (`86` single-target + `6` dual-head multitask)
- **Total Prediction Heads:** **`98`** (`49` pH + `49` OC)
- **Selected for Confirmatory Benchmark & Option D Worker:** **`8`** bundles / **`10`** prediction heads
- **Breakdown by Phase 6 Step:** Step 1 Baseline (`8`), Step 2 Untuned RF (`2`), Step 3 Untuned XGB (`2`), Step 4 Optimized (`4`), Step 5 Ablation (`52`), Step 6 Temporal DL (`18`), Step 7 Multitask DL (`6`).

## 2. Phase 6 Step 8 Formal Model Selections (Selected on Dev Evidence Only)
| Formal Role | Model ID | Target(s) | Family | Scope | Dev Val MAE | Deployment Status |
|---|---|---|---|---|---:|---|
| Recommended Soil pH Model | `S4_opt_xgboost_ph_clean` | `ph_clean` | `xgboost` | Full Multimodal (126 predictors) | 0.51865 | `Not ready for deployment` |
| Recommended Soil Organic Carbon Model (Research DL) | `S6_D01_oc_pct_clean` | `oc_pct_clean` | `pytorch_single` | Weather + Terrain (44 static) | 0.24355 | `Requires feature alignment` |
| Recommended Unbiased Tree Calibration Companion (Soil OC & Zero-Satellite pH) | `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | `random_forest` | weather, terrain | 0.25606 | `Requires feature alignment` |
| Recommended Unified Multitask Research Model | `S7_M03` | `ph_clean,oc_pct_clean` | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.53467 | `Not ready for deployment` |
| Recommended Ultra-Lightweight Static Model (Soil pH) | `S6_D01_ph_clean` | `ph_clean` | `pytorch_single` | Weather + Terrain (44 static) | 0.54552 | `Requires feature alignment` |
| Recommended Linear Interpretable Baseline (Soil OC) | `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.27413 | `Not ready for deployment` |
| Recommended Missing-Modality Fallback Multitask Model | `S7_M05` | `ph_clean,oc_pct_clean` | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | 0.54803 | `Not ready for deployment` |
| Recommended Missing-Modality Fallback Single-Target Model (pH) | `S6_D05_moddrop15_ph_clean` | `ph_clean` | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | 0.54052 | `Not ready for deployment` |

## 3. Authoritative 10-Head Regression Comparison (`Dev CV` vs `Dev Val` vs `Retro Test` vs `Confirmatory Cohort A`)
| Model ID | Target | Phase Step | Dev CV MAE | Dev Val MAE (n=1,500) | Dev Val R² | Retro Test MAE (n=1,500) | Confirmatory A MAE (n=948) | Confirmatory A RMSE | Confirmatory A R² | Confirmatory A Bias | Block-Wtd MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | Step 4 (Optimized) | 0.54326 | 0.51865 | 0.4368 | 0.48011 | 0.54335 | 0.67887 | 0.6019 | -0.03331 | 0.72905 |
| `S6_D01_ph_clean` | `ph_clean` | Step 6 (Temporal DL) | 0.57034 | 0.54552 | 0.3611 | 0.48865 | 0.56195 | 0.72409 | 0.5471 | 0.05739 | 0.76247 |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | Step 6 (Temporal DL) | N/A | 0.54052 | 0.3893 | 0.50398 | 0.56704 | 0.72403 | 0.5472 | -0.04766 | 0.77852 |
| `S7_M03` | `ph_clean` | Step 7 (Multitask DL) | 0.57952 | 0.53467 | 0.3980 | 0.47031 | 0.61844 | 0.79597 | 0.4527 | -0.05186 | 0.77025 |
| `S7_M05` | `ph_clean` | Step 7 (Multitask DL) | 0.57611 | 0.54803 | 0.3589 | 0.48845 | 0.55221 | 0.71885 | 0.5536 | -0.12630 | 0.75791 |
| `S7_M05` | `oc_pct_clean` | Step 7 (Multitask DL) | 0.27469 | 0.24836 | 0.1711 | 0.22800 | 0.29403 | 0.54217 | 0.1642 | -0.05882 | 0.33473 |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | Step 6 (Temporal DL) | 0.27512 | 0.24355 | 0.1893 | 0.22823 | 0.29875 | 0.53025 | 0.2005 | -0.04266 | 0.33728 |
| `S7_M03` | `oc_pct_clean` | Step 7 (Multitask DL) | 0.27648 | 0.24449 | 0.1859 | 0.22515 | 0.30275 | 0.52403 | 0.2192 | -0.07783 | 0.32890 |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | Step 1 (Baseline) | 0.29574 | 0.27413 | 0.1122 | 0.26173 | 0.32498 | 0.56454 | 0.0938 | 0.00011 | 0.40141 |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | Step 5 (Ablation) | 0.27704 | 0.25606 | 0.1725 | 0.23825 | 0.33088 | 0.56262 | 0.1000 | 0.01367 | 0.36551 |

> **Note:** `R²` is the dimensionless coefficient of determination (**not** classification accuracy; can be negative). Cohort A (`n=948`) is permanently evaluated and must never be described as untouched.

## 4. Non-Evaluated & Out-of-Scope Tasks (Zero Fabricated Metrics)
| Task | Type | Status | Trained Models | Test Samples | Accuracy / F1 / ROC-AUC | Reason |
|---|---|---|---:|---:|---|---|
| Crop Disease Detection (Classification) | Classification | `Not Evaluated` | 0 | 0 | N/A | No crop disease classification model weights or georeferenced India crop disease ground-truth field labels exist in AgriFusion/OpenFarm (0 verified field disease labels; NDVI/NDWI/NDMI stress proxies cannot isolate pathology from drought or nutrient deficiency). |
| Available Nitrogen (N, kg/ha) | Regression | `Not Evaluated` | 0 | 1262 | N/A | Although 8,422 SHC samples (5,849 train / 1,311 val / 1,262 test) exist, Phase 5/6 readiness assessment deferred N modeling (only pH and Organic Carbon were trained in Phase 6 Steps 1-7). |
| Electrical Conductivity (EC, dS/m) | Regression | `Not Evaluated` | 0 | 1498 | N/A | 9,985 SHC samples (6,989 train / 1,498 val / 1,498 test) exist, but salinity/EC targets were deferred from Phase 6 model training; zero saved EC model artifacts exist. |
| Phosphorus (P), Potassium (K) & Micronutrients (S, Zn, Fe, Cu, Mn, B) | Regression | `Not Evaluated` | 0 | 1497 | N/A | No trained models exist; SHC P/K & micronutrients are blocked from direct satellite-only regression without prior fertilization history, lab method harmonization, or field amendment ground truth. |
| Field Boundary Segmentation (FTW Pretrained U-Net / EfficientNet) | Semantic Segmentation (Inference-Only Pretrained) | `Not Evaluated` | 1 | 0 | N/A | OpenFarm ml-processor runs an upstream pretrained Fields of The World (ftw-tools) binary model on bi-temporal Sentinel-2 chips in production. Zero labeled ground-truth polygon masks for India fields exist in the repository to compute held-out IoU/F1. |

## 5. Key Scientific Findings (Summary)
- **Best Dev pH Model:** `S4_opt_xgboost_ph_clean` (Dev Val MAE `0.51865`, Confirmatory A MAE `0.54335`, R² positive across splits).
- **Best Dev OC Research Model:** `S6_D01_oc_pct_clean` (44 static weather+terrain features, 5,441 params, 37 KB; Dev Val MAE `0.24355`, Confirmatory A MAE `0.29875`).
- **OC Dispersion Collapse & Tail Bias:** All 5 OC heads' confirmatory R² 95% CIs include zero; `std(pred)/std(obs)` collapses to `0.3497–0.4885` with severe underprediction of High-OC soils (`>=1.00%` bias `-0.8027` to `-0.8814`).
- **Unclipped Ridge Safety Finding:** `S1_ridge_oc_pct_clean` emitted `2` physically impossible negative OC values on Cohort A (both `|z|>5` OOD) and flipped `119/128` rows `< 0% OC` under `drop_landsat_thermal` stress in Step 5 — therefore **suppressed** (`RESEARCH_ONLY_SUPPRESSED`) in the AI Soil UI by default.
- **Hypothesis Testing:** `0/4` primary and `0/4` secondary Holm-adjusted paired tests rejected H0; non-significance does **not** prove equivalence.
