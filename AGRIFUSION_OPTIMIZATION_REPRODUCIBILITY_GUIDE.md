# AgriFusion Phase 6 Step 4: Reproducibility Guide

## 1. Software & Seed Pinning
- **Python Environment:** `C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe` (`Python 3.11.9`)
- **Pinned Versions:** `scikit-learn 1.9.1`, `xgboost 3.2.0` (`tree_method="hist"`, `device="cpu"`), `numpy 2.4.6`, `pandas 3.1.2`, `pyarrow 26.0.1`, `scipy 1.17.1`, `joblib 1.6.0`, `matplotlib 3.11.2`.
- **Random Seed:** `42` across candidate sampling, RF/XGBoost model training, and spatial block bootstrap (`1,000` replicates).

## 2. Exact Commands to Reproduce

### Step 1: Run Unit & Contract Tests (Host ML Suite)
```powershell
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m unittest services/api/tests/test_phase6_step4_hyperopt.py -v
```

### Step 2: Run Resumable Spatial CV Search (`7,000`-Row Training Partition Only)
```powershell
$env:PYTHONPATH='c:\OpenFarm\OpenFarm\services\api'
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m model_development.hyperopt_search --algo all --target all --n-candidates 20 --n-jobs 8
```
- Reads [agrifusion_fused_10000_v1.0.0.parquet](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet), [AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet), and [AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json).
- Resumes from [search_results_checkpoint.csv](file:///c:/OpenFarm/OpenFarm/services/api/model_development/phase6_step4_output/search_results_checkpoint.csv) without duplicating completed candidates.

### Step 3: Train Frozen Models, Run Paired Bootstrap & Generate Manifests
```powershell
$env:PYTHONPATH='c:\OpenFarm\OpenFarm\services\api'
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m model_development.train_optimized_models
```

## 3. Reloading Optimized Models Safely
- **Random Forest:** Load `*_random_forest_optimized_model.joblib` (self-contained `ColumnTransformer` + `RandomForestRegressor` pipeline); verified `max |Δ| <= 3.55e-15`.
- **XGBoost:** Load BOTH `*_xgboost_optimized_preprocessor.joblib` (`transform_with_xgb_preprocessor()`) and native JSON `*_xgboost_optimized_model.json` (`xgb.XGBRegressor().load_model()`); verified `max |Δ| = 0.0`.
- **Independent Test Lock:** Do NOT modify `primary_split == "test"` filtering until Phase 7 final reporting.
