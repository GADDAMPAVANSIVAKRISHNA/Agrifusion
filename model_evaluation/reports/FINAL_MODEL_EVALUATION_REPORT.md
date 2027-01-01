# AgriFusion — Complete AI/ML Model Evaluation Report

**Generated (UTC):** 2026-12-17T09:15:19.010021+00:00  
**Evaluation Partition:** `test` (`n=1,500` retrospective held-out spatial partition; first exposed 2026-12-17 during Streamlit integration)  
**Formal Model Selection Basis:** Development Evidence Only (`5-fold Spatial CV` `n=7,000` + `External Validation` `n=1,500`)  
**Retraining Performed:** `False` (Zero retraining; frozen saved artifacts evaluated with training-fitted preprocessors)  
**Spatial Isolation Verified:** `True` (`0` duplicate UIDs, `0` overlapping 50 km EPSG:7755 blocks across train/val/test)  

## 1. Existing AI/ML Model Inventory & Implementation Status

- **Evaluated Saved Model Bundles:** `92` bundles (`98` continuous prediction heads = `49` Soil pH + `49` Soil Organic Carbon: `86` single-target bundles + `6` dual-head Step 7 multitask bundles).
- **Test-Set Exposure Notice:** The `n=1,500` held-out partition was evaluated during the 2026-12-17 dashboard integration and is therefore documented as **retrospective held-out evidence**, not an untouched future confirmatory test set.
- **Evaluated Targets:** Soil pH (`ph_clean`, `n=1,500` held-out test) and Soil Organic Carbon (`oc_pct_clean`, `n=1,500` held-out test).
- **Inference-Only External Model:** Fields of The World (`ftw-tools`) bi-temporal Sentinel-2 boundary segmentation (`ml-processor`) — **Not Evaluated** quantitatively due to zero labeled Indian field polygon masks.
- **Untrained / Unavailable Modules:** Crop Disease Detection (Classification), Available Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`), Electrical Conductivity (`EC`), and Micronutrients — marked **Not Evaluated** with exact scientific reasons below.

### Phase-Wise Evaluated Model Counts

| Development Stage | Saved Model Bundles |
|---|---:|
| Step 1 (Baseline) | 8 |
| Step 2 (Untuned RF) | 2 |
| Step 3 (Untuned XGB) | 2 |
| Step 4 (Optimized) | 4 |
| Step 5 (Ablation) | 52 |
| Step 6 (Temporal DL) | 18 |
| Step 7 (Multitask DL) | 6 |

## 2. Classification & Unavailable Tasks (Honest Audit)

| Task | Type | Status | Trained Models | Held-Out Test Samples | Exact Reason |
|---|---|---|---:|---:|---|
| Crop Disease Detection (Classification) | Classification | **Not Evaluated** | 0 | 0 | No crop disease classification model weights or georeferenced India crop disease ground-truth field labels exist in AgriFusion/OpenFarm (0 verified field disease labels; NDVI/NDWI/NDMI stress proxies cannot isolate pathology from drought or nutrient deficiency). |
| Available Nitrogen (N, kg/ha) | Regression | **Not Evaluated** | 0 | 1262 | Although 8,422 SHC samples (5,849 train / 1,311 val / 1,262 test) exist, Phase 5/6 readiness assessment deferred N modeling (only pH and Organic Carbon were trained in Phase 6 Steps 1-7). |
| Electrical Conductivity (EC, dS/m) | Regression | **Not Evaluated** | 0 | 1498 | 9,985 SHC samples (6,989 train / 1,498 val / 1,498 test) exist, but salinity/EC targets were deferred from Phase 6 model training; zero saved EC model artifacts exist. |
| Phosphorus (P), Potassium (K) & Micronutrients (S, Zn, Fe, Cu, Mn, B) | Regression | **Not Evaluated** | 0 | 1497 | No trained models exist; SHC P/K & micronutrients are blocked from direct satellite-only regression without prior fertilization history, lab method harmonization, or field amendment ground truth. |
| Field Boundary Segmentation (FTW Pretrained U-Net / EfficientNet) | Semantic Segmentation (Inference-Only Pretrained) | **Not Evaluated** | 1 | 0 | OpenFarm ml-processor runs an upstream pretrained Fields of The World (ftw-tools) binary model on bi-temporal Sentinel-2 chips in production. Zero labeled ground-truth polygon masks for India fields exist in the repository to compute held-out IoU/F1. |

## 3. Retrospective Held-Out Test Results — Soil pH (`ph_clean`, `n=1500`)

**Lowest MAE on Retrospective Held-Out Test Set:** `S7_M03` — **M03: D05 Temporal CNN Shared Multitask**  
**Retrospective Test Scores:** R² = `0.5341` | MAE = `0.4703` pH units | RMSE = `0.6211` | MSE = `0.3858` | Median AE = `0.3654` | Bias = `-0.0284` | (Dev Val MAE = `0.5347`)

### Top 15 Models on Retrospective Held-Out Test Set (vs Development Evidence)

| Rank | Model ID | Family | Stage | Test R² | Test MAE | Test RMSE | Test MSE | Median AE | Bias | Val MAE | CV MAE | Latency (ms/sample) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `S7_M03` | pytorch_multitask | Step 7 (Multitask DL) | 0.5341 | 0.4703 | 0.6211 | 0.3858 | 0.3654 | -0.0284 | 0.5347 | 0.5795 | 0.1711 |
| 2 | `S5_A12_xgboost_ph_clean` | xgboost | Step 5 (Ablation) | 0.5359 | 0.4748 | 0.6199 | 0.3843 | 0.3694 | -0.0288 | 0.5193 | 0.5429 | 0.0097 |
| 3 | `S5_A13_xgboost_ph_clean` | xgboost | Step 5 (Ablation) | 0.5373 | 0.4761 | 0.6190 | 0.3832 | 0.3762 | -0.0388 | 0.5211 | 0.5437 | 0.0078 |
| 4 | `S4_opt_xgboost_ph_clean` | xgboost | Step 4 (Optimized) | 0.5316 | 0.4801 | 0.6228 | 0.3879 | 0.3842 | -0.0434 | 0.5186 | 0.5433 | 0.0149 |
| 5 | `S5_A10_xgboost_ph_clean` | xgboost | Step 5 (Ablation) | 0.5164 | 0.4826 | 0.6328 | 0.4005 | 0.3788 | -0.0294 | 0.5244 | 0.5385 | 0.0109 |
| 6 | `S7_M01` | pytorch_multitask | Step 7 (Multitask DL) | 0.5140 | 0.4827 | 0.6344 | 0.4024 | 0.3774 | -0.0737 | 0.5459 | 0.5706 | 0.0131 |
| 7 | `S3_xgb_ph_clean` | xgboost | Step 3 (Untuned XGB) | 0.5265 | 0.4842 | 0.6262 | 0.3921 | 0.3785 | -0.0475 | 0.5297 | N/A | 0.0173 |
| 8 | `S7_M02` | pytorch_multitask | Step 7 (Multitask DL) | 0.4819 | 0.4873 | 0.6551 | 0.4291 | 0.3534 | -0.0070 | 0.5617 | 0.5640 | 0.0569 |
| 9 | `S7_M05` | pytorch_multitask | Step 7 (Multitask DL) | 0.5035 | 0.4884 | 0.6412 | 0.4111 | 0.3774 | -0.0581 | 0.5480 | 0.5761 | 0.1644 |
| 10 | `S6_D01_ph_clean` | pytorch_single | Step 6 (Temporal DL) | 0.4910 | 0.4887 | 0.6493 | 0.4215 | 0.3729 | +0.0093 | 0.5455 | 0.5703 | 0.0035 |
| 11 | `S5_A12_random_forest_ph_clean` | random_forest | Step 5 (Ablation) | 0.5223 | 0.4888 | 0.6290 | 0.3956 | 0.3948 | -0.0757 | 0.5201 | 0.5583 | 0.1208 |
| 12 | `S5_A04_xgboost_ph_clean` | xgboost | Step 5 (Ablation) | 0.4992 | 0.4890 | 0.6440 | 0.4147 | 0.3846 | -0.0329 | 0.5330 | 0.5359 | 0.0086 |
| 13 | `S7_M03_cap` | pytorch_multitask | Step 7 (Multitask DL) | 0.5040 | 0.4892 | 0.6409 | 0.4108 | 0.3800 | +0.0311 | 0.5303 | 0.5841 | 0.1433 |
| 14 | `S5_A10_random_forest_ph_clean` | random_forest | Step 5 (Ablation) | 0.5132 | 0.4920 | 0.6350 | 0.4032 | 0.3946 | -0.0665 | 0.5203 | 0.5506 | 0.0885 |
| 15 | `S4_opt_random_forest_ph_clean` | random_forest | Step 4 (Optimized) | 0.5134 | 0.4920 | 0.6348 | 0.4029 | 0.3912 | -0.0782 | 0.5213 | 0.5618 | 0.1133 |

## 3. Retrospective Held-Out Test Results — Soil Organic Carbon (%) (`oc_pct_clean`, `n=1500`)

**Lowest MAE on Retrospective Held-Out Test Set:** `S7_M02` — **M02: Static Wx+Ter Multitask Cross-Task Attention**  
**Retrospective Test Scores:** R² = `0.1125` | MAE = `0.2216` % (percentage points) | RMSE = `0.3428` | MSE = `0.1175` | Median AE = `0.1439` | Bias = `-0.0392` | (Dev Val MAE = `0.2402`)

### Top 15 Models on Retrospective Held-Out Test Set (vs Development Evidence)

| Rank | Model ID | Family | Stage | Test R² | Test MAE | Test RMSE | Test MSE | Median AE | Bias | Val MAE | CV MAE | Latency (ms/sample) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `S7_M02` | pytorch_multitask | Step 7 (Multitask DL) | 0.1125 | 0.2216 | 0.3428 | 0.1175 | 0.1439 | -0.0392 | 0.2402 | 0.2685 | 0.0569 |
| 2 | `S7_M03` | pytorch_multitask | Step 7 (Multitask DL) | 0.1256 | 0.2251 | 0.3402 | 0.1158 | 0.1567 | -0.0256 | 0.2445 | 0.2765 | 0.1711 |
| 3 | `S7_M01` | pytorch_multitask | Step 7 (Multitask DL) | 0.1432 | 0.2272 | 0.3368 | 0.1134 | 0.1624 | +0.0005 | 0.2453 | 0.2717 | 0.0131 |
| 4 | `S7_M04` | pytorch_multitask | Step 7 (Multitask DL) | 0.1666 | 0.2277 | 0.3322 | 0.1103 | 0.1652 | -0.0040 | 0.2486 | 0.2759 | 0.1460 |
| 5 | `S7_M05` | pytorch_multitask | Step 7 (Multitask DL) | 0.1591 | 0.2280 | 0.3337 | 0.1113 | 0.1632 | -0.0054 | 0.2484 | 0.2747 | 0.1644 |
| 6 | `S6_D08_oc_pct_clean` | pytorch_single | Step 6 (Temporal DL) | 0.1248 | 0.2281 | 0.3404 | 0.1159 | 0.1596 | -0.0332 | 0.2457 | 0.2810 | 0.1823 |
| 7 | `S6_D01_oc_pct_clean` | pytorch_single | Step 6 (Temporal DL) | 0.1291 | 0.2282 | 0.3396 | 0.1153 | 0.1594 | -0.0157 | 0.2435 | 0.2751 | 0.0837 |
| 8 | `S6_D05_oc_pct_clean` | pytorch_single | Step 6 (Temporal DL) | 0.0976 | 0.2297 | 0.3456 | 0.1195 | 0.1582 | -0.0300 | 0.2447 | 0.2774 | 0.2235 |
| 9 | `S6_D05_moddrop15_oc_pct_clean` | pytorch_single | Step 6 (Temporal DL) | 0.1368 | 0.2299 | 0.3381 | 0.1143 | 0.1640 | -0.0074 | N/A | N/A | 0.3080 |
| 10 | `S7_M03_cap` | pytorch_multitask | Step 7 (Multitask DL) | 0.0890 | 0.2304 | 0.3473 | 0.1206 | 0.1579 | -0.0094 | 0.2472 | 0.2711 | 0.1433 |
| 11 | `S5_A04_xgboost_oc_pct_clean` | xgboost | Step 5 (Ablation) | 0.1484 | 0.2347 | 0.3358 | 0.1127 | 0.1714 | +0.0195 | 0.2594 | 0.2764 | 0.0126 |
| 12 | `S5_A04_random_forest_oc_pct_clean` | random_forest | Step 5 (Ablation) | 0.1557 | 0.2355 | 0.3343 | 0.1118 | 0.1787 | +0.0280 | 0.2574 | 0.2780 | 0.0831 |
| 13 | `S5_A10_xgboost_oc_pct_clean` | xgboost | Step 5 (Ablation) | 0.1252 | 0.2367 | 0.3403 | 0.1158 | 0.1720 | +0.0201 | 0.2585 | 0.2775 | 0.0067 |
| 14 | `S6_D06_oc_pct_clean` | pytorch_single | Step 6 (Temporal DL) | 0.0954 | 0.2369 | 0.3461 | 0.1198 | 0.1686 | +0.0091 | 0.2470 | 0.2762 | 0.4292 |
| 15 | `S5_A12_xgboost_oc_pct_clean` | xgboost | Step 5 (Ablation) | 0.1244 | 0.2381 | 0.3405 | 0.1159 | 0.1757 | +0.0195 | 0.2568 | 0.2770 | 0.0107 |

## 4. Scientific Conclusions & Honest Limitations

1. **Leakage-Free Retrospective Evaluation:** All predictions strictly use frozen training-fitted preprocessors on `n=1,500` samples across `233` spatially disjoint 50 km EPSG:7755 blocks (`0` overlap with `7,000` train or `1,500` validation samples). Because these test scores were viewed prior to Step 8 final selection, formal model selection rests strictly on development evidence, and confirmatory validation requires fresh Phase 7 data (`73` unused 50 km SHC blocks / `2.28M` unseen SHC locations).
2. **Soil pH vs Soil Organic Carbon Predictability:** Remote sensing + climate + terrain features explain substantially more spatial variance in Soil pH than Soil Organic Carbon, consistent with regional parent-material/climate buffering of pH versus management-driven organic matter variability.
3. **No Synthetic Disease Metrics:** Because zero verified georeferenced crop disease labels exist across OpenFarm or AgriFusion, Crop Disease Classification accuracy, precision, recall, F1-score, and confusion matrices remain strictly **Not Evaluated**.
4. **Soil Fertility Nutrients:** N, P, K, EC, and micronutrients have zero trained regression models in Phase 6 and remain **Not Evaluated** until dedicated models are trained.
