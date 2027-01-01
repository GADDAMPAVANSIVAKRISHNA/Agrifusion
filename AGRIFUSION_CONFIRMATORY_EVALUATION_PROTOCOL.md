# AgriFusion Phase 7 Confirmatory Evaluation Protocol (Pre-Registered & Frozen)

- **Protocol Version:** `7.1.0` (`seed=42`)
- **Strict Rules:** Zero retraining, zero fine-tuning, zero hyperparameter updates, zero calibration on confirmatory targets, zero target-informed preprocessing fitting, zero calculation of classification accuracy on regression targets.
- **Confirmatory Dataset:** `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet` (`n=948` unique clean sites across `59` disjoint `50 km` blocks & `20` states/UTs; protected targets isolated under `phase7_step1_output/protected/`).

## Frozen Models & Verified SHA-256 Registry (`8` Selected Bundles)

| Role | Model ID | Target(s) | Step | Runtime | Dev Val MAE | Retro Test MAE* | Step 1 Eligible |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Recommended Soil pH Model | S4_opt_xgboost_ph_clean | ph_clean | Step 4 (Optimized) | python311_tabular | 0.519 | 0.480 | 948 |
| Recommended Soil Organic Carbon Model (Research DL) | S6_D01_oc_pct_clean | oc_pct_clean | Step 6 (Temporal DL) | python314_torch | 0.244 | 0.228 | 948 |
| Recommended Unbiased Tree Calibration Companion (Soil OC & Zero-Satellite pH) | S5_A10_random_forest_oc_pct_clean | oc_pct_clean | Step 5 (Ablation) | python311_tabular | 0.256 | 0.238 | 948 |
| Recommended Unified Multitask Research Model | S7_M03 | ph_clean, oc_pct_clean | Step 7 (Multitask DL) | python314_torch | 0.535 | 0.470 | 948 |
| Recommended Ultra-Lightweight Static Model (Soil pH) | S6_D01_ph_clean | ph_clean | Step 6 (Temporal DL) | python314_torch | 0.546 | 0.489 | 948 |
| Recommended Linear Interpretable Baseline (Soil OC) | S1_ridge_oc_pct_clean | oc_pct_clean | Step 1 (Baseline) | python311_tabular | 0.274 | 0.262 | 948 |
| Recommended Missing-Modality Fallback Multitask Model | S7_M05 | ph_clean, oc_pct_clean | Step 7 (Multitask DL) | python314_torch | 0.548 | 0.488 | 948 |
| Recommended Missing-Modality Fallback Single-Target Model (pH) | S6_D05_moddrop15_ph_clean | ph_clean | Step 6 (Temporal DL) | python314_torch | 0.541 | 0.504 | 948 |

*(Exact artifact paths & full SHA-256 hashes are sealed inside `AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json`.)*

## Frozen Evaluation Metrics & Pre-Specified Execution Sequence for Phase 7 Steps 2–3
1. **Phase 7 Step 2 (Feature Extraction Only):** Run frozen `batch_extractor.py` on `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet` WITHOUT reading `AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet`. Record actual complete vs partial optical/SAR extraction yields (`sentinel1`, `sentinel2`, `landsat`, `era5-land`, `dem/merit`).
2. **Phase 7 Step 3 (Single-Pass Confirmatory Scoring):** Run frozen Python `3.11.9` (`tabular`) and Python `3.14.5` (`PyTorch`) weights once using frozen `preprocessor_meta.json` / `.joblib` transformers. Join predictions strictly at scoring time to `AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet` and compute **MAE** (primary), **RMSE**, **R²**, **MSE**, **Mean Bias (`pred - true`)**, and **Median AE** alongside missing-modality robustness subsets.
