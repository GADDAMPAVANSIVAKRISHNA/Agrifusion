# AgriFusion Independent Test-Set Exposure Audit & Confirmatory Data Plan

## 1. Chronological Audit of the `1,500`-Record Test Split

| Event / Stage | Date / Status | Action Taken on `test` (`n=1,500`) | Integrity Assessment |
| :--- | :--- | :--- | :--- |
| **Phase 5 Step 5** | Completed prior | `1,500` records isolated across `233` disjoint `50 km` EPSG:7755 spatial blocks (`0` train/val block or location-group overlap). | **Clean.** Strict spatial isolation confirmed (`AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet`). |
| **Phase 6 Steps 1–7** | Completed prior | `0` test predictions or test metrics written anywhere under `services/api/model_development/`. Hyperparameter search (`80` configs, `630` fits), ablation, temporal tuning, and multitask tuning used **only** `train` + `validation`. | **Clean.** Zero training or tuning leakage into Step 1–7 weights. |
| **Streamlit `model_evaluation` Integration** | **`2026-12-17`** (`2026-12-17T09:15:19.010021+00:00`) | Authorized evaluation pipeline scored all `92` model bundles (`98` regression heads) once on `test` (`n=1,500`), generating `model_evaluation/results/evaluation_results.json`, `regression_results.csv`, and `test_predictions.parquet` (`retraining_performed=false`). | **Exposed (Single-Pass Retrospective Evaluation).** Cannot be described as "untouched" going forward. |
| **Phase 6 Step 8 (Current)** | `2026-12-18T17:44:53.432359+00:00` | Step 8 model selection locked exclusively to Development CV + Validation metrics (`used_for_step8_selection=false`). Existing `model_evaluation/results/` preserved untouched; UI & report labels updated to **Retrospective Held-Out Evaluation**. | **Scientifically Honest & Unbiased Selection Preserved.** |

## 2. Why Single-Pass Retrospective Test Still Remains Scientifically Meaningful — With Caveats

- Because **`retraining_performed = false`**, **zero gradients, tree splits, thresholds, or preprocessing statistics** ever touched the `1,500` test rows.
- Every prediction inside `model_evaluation/results/test_predictions.parquet` is an exact out-of-sample forward pass of weights frozen during Steps 1–7.
- **However**, once test scores across `98` candidate heads are visible in human/agent memory and dashboard tables, subsequent selection *would* become biased if test winners (such as `S7_M03` rank #1 on `ph_clean` `test` at `0.47031` MAE vs `0.53467` on `validation`) were chosen over validation winners (`S4_opt_xgboost_ph_clean`). Step 8 therefore explicitly locks selection to Development Validation (`0.51865` vs `0.53467`) and treats retrospective `test` results purely as non-selective reporting until Phase 7.

## 3. Updated Verification Contract (`test_phase6_step5_ablation.py`)

`test_no_test_predictions_generated_in_dev` now verifies both rules simultaneously:
1. `services/api/model_development/` contains **0** files matching `*test_prediction*` or `*test_metric*`.
2. `model_evaluation/results/evaluation_results.json` confirms `retraining_performed == False`, `spatial_isolation_passed == True`, `duplicate_sample_uids == 0`, and `0` `train/val/test` block overlaps.

## 4. Genuine Unseen Independent Confirmatory Data Available for Phase 7

To perform **genuinely untouched confirmatory evaluation** in Phase 7 without any prior exposure:

| Candidate Soil Source in Repository | Availability & Temporal Audit | Usability for Modern Sentinel-1/2 Confirmatory Testing |
| :--- | :--- | :--- |
| **ISRIC WoSIS India (`wosis_ml_horizons` in PostgreSQL)** | `1,192` total ML horizons; `216` spatially valid (`±0.01°` filter); **`0` records post-2017** (`max(sampling_year) = 2014`). | **Unsuitable** for modern Sentinel-1/2 (`2015+/2017+`) confirmatory testing due to pre-satellite sampling dates (usable only with Landsat 5/7/8 archive + weather). |
| **Canonical SHC Cleaned Shards (`services/api/data/soil_cleaned/v1.0.0/canonical_shc_cleaned/`, `33` state Parquet shards)** | **`2,282,908`** strict non-conflicting joint `(ph_clean, oc_pct_clean)` records at completely unseen `location_group_id`s, including **`1,881` strict non-conflicting (`5,626` total) joint records inside `73` completely un-sampled `50 km` EPSG:7755 spatial blocks** across `22` Indian states/UTs (`0` overlap with all `1,156` blocks in the `10,000`-row split). | **Primary Confirmatory Pool for Phase 7.** Requires extracting GEE/Open-Meteo multimodal predictors on those unseen blocks (~`1,500–1,881` samples) using frozen `batch_extractor.py` pipelines. |
