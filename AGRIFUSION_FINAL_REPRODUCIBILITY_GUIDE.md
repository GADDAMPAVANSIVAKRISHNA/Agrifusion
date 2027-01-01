# AgriFusion Final Reproducibility & Artifact Integrity Guide

## 1. Environment & Dependency Matrix

| Environment | Exact Binary / Container | Installed Key Packages | Scope |
| :--- | :--- | :--- | :--- |
| **Tabular ML Env (Steps 1–5)** | `C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe` | Python `3.11.9`, scikit-learn `1.9.1`, XGBoost `3.2.0`, pandas, pyarrow, joblib | Steps 1–5 training/validation/ablation + `final_selection_tabular_check.py` + host tests `test_phase5_*`..`test_phase6_step5_*` |
| **Deep Learning & Eval Env (Steps 6–8)** | `C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe` | Python `3.14.5`, PyTorch `2.15.0+cpu`, Streamlit `1.62.0`, Plotly `6.9.0`, reportlab, pytest | Steps 6–8 temporal/multitask DL + `final_selection.py` + `model_evaluation/` dashboard + Step 6/7/8 tests |
| **Production Backend Container** | `openfarm-api` (Docker Compose) | FastAPI, SQLAlchemy, GeoAlchemy2, rasterio, shapely, Celery | Slim serving image **without** pandas/PyTorch training wheels (`unittest` skips host-only ML tests cleanly) |

## 2. Deterministic Dataset & Split Lineage

- **Primary Master Split:** `services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet` (`10,000` unique SHC locations, `50 km` EPSG:7755 spatial blocks, `7,000` train / `1,500` validation / `1,500` test, `seed=42`).
- **Predictor Contract:** `AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json` (`126` numeric predictors across Sentinel-1, Sentinel-2, Landsat, ERA5-Land weather, Copernicus DEM + MERIT terrain).
- **Pretrained Sequence Packing:** Chronological `[T, C]` arrays (`45d` S1/S2, `60d` Landsat) normalized strictly against fold/train means & stds stored in each bundle's `preprocessor_meta.json`.

## 3. Exact Reload Verification on External Validation (`n=1,500`)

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

## 4. Forensic Diagnosis of Step 3 Two Manifest Checksum Mismatches

Prior verification reported two checksum mismatches in `services/api/model_development/phase6_step3_output/AGRIFUSION_XGBOOST_CHECKSUMS.json`. Live SHA-256 verification of all `54` entries proves:

- **`52/54` files match 100% byte-for-byte**, including:
  - `services/api/model_development/phase6_step3_output/ph_clean_xgboost_model.json`
  - `services/api/model_development/phase6_step3_output/oc_pct_clean_xgboost_model.json`
  - All XGBoost `.joblib` preprocessors, OOF prediction parquets, and validation prediction parquets.
- **Only `2` metadata JSON files differed (`mismatched`):**
  1. `AGRIFUSION_XGBOOST_CHECKSUMS.json` hashed itself (`self-referential hash`), making an exact match mathematically impossible on write.
  2. `AGRIFUSION_XGBOOST_PROVENANCE_MANIFEST.json` was regenerated after initial checksum recording when diagnostic Step 3 summary files were appended.
- **Conclusion:** **Zero** trained XGBoost weights, preprocessors, or predictions were modified or corrupted. Step 8 prevents self-referential errors via `self_referential_checksum_excluded = true` and seals `AGRIFUSION_FINAL_MODEL_CHECKSUMS.json` as the final step after all reports & manifests finish writing.

## 5. Exact Commands to Reproduce Verification

```powershell
# 1. Host Python 3.11 tabular ML suite
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m unittest discover -s services/api/tests -p "test_phase*.py" -v

# 2. Host Python 3.14 temporal, multitask, Step 8 & Streamlit evaluation suite
C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe -m unittest services/api/tests/test_phase6_step6_temporal.py services/api/tests/test_phase6_step7_multitask.py services/api/tests/test_phase6_step8_final_selection.py model_evaluation/tests/test_evaluation_pipeline.py -v

# 3. Verify all Step 8 SHA-256 artifact checksums (0 mismatches)
C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe -c "import json, hashlib, pathlib; d=json.loads(pathlib.Path('AGRIFUSION_FINAL_MODEL_CHECKSUMS.json').read_text()); bad=[k for k,v in d['files'].items() if hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()!=v['sha256']]; print('verified=', len(d['files']), 'bad=', bad)"

# 4. Run slim backend container regression suite (API container without pandas/torch)
docker compose -f docker-compose.yml -f docker-compose.dev.yml exec -T api python -m unittest discover -s tests -p "test_*.py"
```
