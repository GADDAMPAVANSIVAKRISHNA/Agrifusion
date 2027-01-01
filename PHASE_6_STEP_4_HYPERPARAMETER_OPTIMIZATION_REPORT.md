# AgriFusion Phase 6 — Step 4: Spatial Cross-Validation & Controlled Hyperparameter Optimization Report

**Completion Date:** 2026-12-12  
**Status:** Complete; `1,500`-row independent test set remains strictly locked (`0` test predictions/metrics generated).

---

## 1. Executive Summary

Controlled, leakage-safe hyperparameter optimization was executed across **4 target-algorithm pairs** (`ph_clean` & `oc_pct_clean` × `Random Forest` & `XGBoost`) strictly within the **`7,000`-row training partition** across the **5 locked `EPSG:7755` `50 km` spatial folds** (`seed = 42`). All **80 candidate configurations** (`400` spatial CV fold fits + `230` bounded nested CV fits = `630` total controlled fits) completed with **`0` failed candidates**.

Frozen optimized configurations were trained on all `7,000` training records using training-only preprocessing, reload-verified (`max |Δ| <= 3.55e-15`), and evaluated once on the `1,500`-row external validation partition (`233` spatial blocks):

| Target | Strongest Model | Validation MAE | Validation RMSE | Validation R² | vs Untuned Counterpart (MAE) | vs Strongest Linear/Simple Baseline |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **`ph_clean`** (`pH units`) | **Optimized XGBoost (`idx=13`)** | **`0.518648`** | **`0.678400`** | **`0.436776`** | **`+2.08%`** (`p95 [-0.0202, -0.0006]`) | **`+10.84%`** vs Ridge (`0.581682`) |
| **`ph_clean`** (`pH units`) | Optimized RF (`idx=0`) | `0.521346` | `0.683360` | `0.428509` | `0.00%` *(untuned Step 2 won CV)* | `+10.37%` vs Ridge |
| **`oc_pct_clean`** (`% OC`) | **Optimized XGBoost (`idx=1`)** | **`0.257636`** | `0.398901` | `0.157753` | **`+2.73%`** (`p95 [-0.0125, -0.0015]`) | **`+4.94%`** vs Median (`0.271018`) |
| **`oc_pct_clean`** (`% OC`) | **Optimized RF (`idx=8`)** | `0.259780` | **`0.397158`** | **`0.165101`** | `+0.37%` MAE / `+1.56%` RMSE | `+4.15%` vs Median |

**Key Honest Findings:**
1. **Did optimization help?** Yes for **XGBoost** (`+2.08%` pH MAE, `+2.73%` OC MAE with 95% spatial block-bootstrap CIs strictly excluding zero vs untuned XGBoost) and for **OC Random Forest overfitting/RMSE** (`-0.0063` RMSE, `+0.0267` R², train-validation MAE gap cut `83.8%`, `16.6x` faster `5.75s` training). For **pH Random Forest**, none of the 19 sampled alternatives beat the Step 2 reference configuration on 5-fold spatial CV (`0.561772`).
2. **Optimized XGBoost vs Optimized Random Forest:** Optimized XGBoost posted marginally lower validation MAE (`-0.002698` pH; `-0.002144` % OC), **but 90% and 95% paired spatial block-bootstrap intervals crossed zero for both targets.** Neither algorithm can be claimed statistically superior.
3. **Targets & Scope Compliance:** No Nitrogen, EC, Phosphorus, Potassium, micronutrient, crop disease, CNN, Transformer, or test-set evaluations were run.

---

## 2. Environment, Split Integrity & Search Budget

- **Environment:** Windows host `Python 3.11.9`, `scikit-learn 1.9.1`, `xgboost 3.2.0` (`hist`/`cpu`), `numpy 2.4.6`, `pandas 3.1.2`, `pyarrow 26.0.1`, `scipy 1.17.1`, `joblib 1.6.0`, `matplotlib 3.11.2`; `8` physical / `16` logical CPUs, `13.86 GB` RAM (`n_jobs=8` kept peak RSS <= `511.43 MB`), `$0` paid cloud resources.
- **Preserved Splits & Allowlist:** Exactly `7,000` training (`5` folds × `5,600 / 1,400`), `1,500` validation (`233` `50 km` spatial blocks), `1,500` locked test (`0` reads/predictions), and `126` approved predictors (`0` constant predictors dropped in training, `208` transformed RF cols, `130` transformed XGB cols). All `12` previous Step 1–3 artifacts remain untouched.
- **Controlled Budget (`5,867.23s` / `97.79 min` total search):** `20` unique candidates × `4` combinations = `80` candidates (`400` spatial CV fits) + bounded `5 outer × 4 inner` nested spatial CV (`ph` 5-cand pool = `105` fits, `oc` 6-cand pool = `125` fits).

---

## 3. Selected Hyperparameters & Selection Optimism Audit

| Target & Model | Selected Index (`vs Untuned 0`) | Selected Hyperparameters | Tuning CV Mean MAE (`± SD`) | Nested XGB CV MAE (`Optimism`) | Validation MAE |
| :--- | :---: | :--- | ---: | :--- | ---: |
| `ph_clean` RF | `0` (`same`) | `n_estimators=300, max_depth=20, min_samples_split=5, min_samples_leaf=3, max_features=0.7, max_samples=1.0` | `0.561772 ± 0.025485` | — | `0.521346` |
| `ph_clean` XGB | `13` (`new`) | `n_estimators=500, lr=0.05, max_depth=8, min_child_weight=3, subsample=0.8, colsample_bytree=1.0, reg_alpha=0.1, reg_lambda=3.0, gamma=0.0` | `0.543265 ± 0.021330` | `0.545734` (`+0.002469`) | **`0.518648`** |
| `oc_pct_clean` RF | `8` (`new`) | `n_estimators=150, max_depth=12, min_samples_split=5, min_samples_leaf=20, max_features=0.5, max_samples=0.6` | `0.277903 ± 0.017862` | — | `0.259780` |
| `oc_pct_clean` XGB | `1` (`new`) | `n_estimators=750, lr=0.01, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=10.0, gamma=0.5` | `0.277313 ± 0.017728` | `0.279117` (`+0.001803`) | **`0.257636`** |

Detailed paired comparisons, overfitting/tail diagnostics (`low_oc <= 0.30%` bias `+0.275`, `high_oc >= 1.00%` bias `-0.775`, `k=8` block Moran's I `0.091–0.248`), and hardware cost breakdowns appear in [AGRIFUSION_OPTIMIZED_MODEL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZED_MODEL_COMPARISON.md), [AGRIFUSION_OPTIMIZATION_STATISTICAL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_STATISTICAL_COMPARISON.md), [AGRIFUSION_OPTIMIZATION_RESIDUAL_ANALYSIS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_RESIDUAL_ANALYSIS.md), and [AGRIFUSION_OPTIMIZATION_RESOURCE_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_RESOURCE_REPORT.md).

---

## 4. Artifact Reload Verification, Testing & Environment Integrity

- **Saved Models & Preprocessors (`16` total primary models across Steps 1–4):** `ph_clean_random_forest_optimized_model.joblib` (`16,218,741` B, reload diff `3.553e-15`), `ph_clean_xgboost_optimized_model.json` (`8,121,554` B, reload diff `0.000e+00`), `oc_pct_clean_random_forest_optimized_model.joblib` (`765,104` B, reload diff `4.441e-16`), `oc_pct_clean_xgboost_optimized_model.json` (`2,639,055` B, reload diff `0.000e+00`), plus 4 standalone fitted `*_optimized_preprocessor.joblib` files (`3,842` / `1,842` B). Re-verified directly against saved validation Parquets (`1,500` rows each).
- **Independent Test Lock:** `test_predictions_generated = false`, `test_metrics_generated = false`, `independent_test_locked = true`; `0` `*test_prediction*` / `*test_metric*` files exist across the repository (`1,500` test rows remain untouched in `AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet`).
- **Preserved Prior Artifacts & Datasets:** Step 1 (`AGRIFUSION_BASELINE_CHECKSUMS.json`: `102/102`), Step 2 (`AGRIFUSION_RANDOM_FOREST_CHECKSUMS.json`: `42/42`), Step 3 core artifacts (`52/52` including native XGBoost JSONs; 2 self-referential metadata manifests excluded), Phase 5 core artifacts (`15/15` including fused/split Parquets; 2 self-referential metadata manifests excluded), and Step 4 (`AGRIFUSION_OPTIMIZATION_CHECKSUMS.json`) all verified with `0` core content mismatches.
- **Host Unit & Contract Tests (`Python 3.11.9`):** `39/39` passed (`0` failed, `0` skipped, `11.348s`) spanning Phase 5 Step 3–6 (`test_phase5_step3..step6`) and Phase 6 Step 1–4 (`test_phase6_step1..step4`, including `test_phase6_step4_hyperopt.py`: `7/7`). Six GIS/DB test modules requiring `rasterio`/`shapely`/`sqlalchemy` execute inside the Docker API container.
- **Docker Container Architecture & Regression Suite:** Kept `services/api/pyproject.toml` and `services/api/Dockerfile` clean (ML training libraries isolated on host Python `3.11.9`, removing prior temporary container-side `nvidia-nccl-cu13` wheel). Rebuilt only `api` cleanly via `docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --no-deps --build api` and ensured all `8` services are healthy (`api`, `db`, `redis`, `processor`, `ml-processor`, `minio`, `tiler`, `web`). Inside `api`: `pip check` passed (`No broken requirements found.`), and `python -m unittest discover -s tests -v` passed **`68` tests, `0` failed, `0` errors, `20` host-only skips** (`Ran 88 tests in 0.259s -> OK (skipped=20)` across `test_phase5_step6_training_readiness` and `test_phase6_step1..step4`).
- **Frontend Static Checks & Isolated Node 20 Build (`@openfarm/web`):** `next lint` (`No ESLint warnings or errors`), `tsc --noEmit` (`0` errors), and fresh isolated `node:20-alpine` (`v20.20.2`) production build (`npm run lint && npm run type-check && next build`, `✓ Generating static pages (27/27)`) all passed cleanly.
- **Live Services, PostgreSQL & Field 43/11 Verification (Read-Only):** Verified HTTP `200` on `http://localhost:3000/en`, `http://localhost:8000/healthz`, `http://localhost:8000/docs`, `http://localhost:8080/healthz`, `http://localhost:9000/minio/health/live`. PostgreSQL confirmed intact (`shc_samples = 5,181,660`, `shc_village_aggregates = 374,146`, `shc_district_summaries = 2,861`, `wosis_observations = 9,456`, `wosis_ml_horizons = 1,192`, `farms = 3`, `fields = 24`, `detected_boundaries = 119`). Populated `Field 43` (`a59c6675-47e0-4c0d-8e6f-a9227a7b2564`, `4.4727 ha`, `255` raster layers, `13` S1, `14` Landsat, `368` weather days, terrain, SoilGrids pH `7.31`) and populated `Field 11` (`0286c521-7539-4f3c-aafb-5fdc8b291653`, `0.9778 ha`, `71` raster layers, `8` S1, `14` Landsat, `366` weather days, terrain, SoilGrids pH `7.21`) returned HTTP `200` across all `19` per-field endpoints (plus `/v1/farms`, `/v1/alerts`, `/v1/wosis/summary`, `/v1/shc/summary`). Note: a second empty field also labeled `Field 11` (`53397b93-e9cb-40e8-8be4-c85c2f0fbb5d`, `0.4406 ha`) has `0` processed layers.

---

## 5. Recommendations for Phase 6 — Step 5: Multimodal Feature Ablation & Baseline Comparison

1. **Use Both Regularized Model Families:** Carry **both** Optimized XGBoost (`idx=13` pH / `idx=1` OC) and Optimized/Regularized Random Forest (`idx=0` pH / `idx=8` OC) into Step 5 modality ablation (`S1`, `S2`, `Landsat`, `Weather`, `Terrain`, `Optical`, `Satellite+Weather`, `Satellite+Terrain`, `Full Multimodal`), since paired block-bootstrap intervals show statistical parity between them while RF (`5.75s` OC) and XGBoost (`0.015s` predict) exhibit complementary bias-variance trade-offs.
2. **Fair Ablation Protocol:** Freeze exact `7,000 / 1,500` split & 5 spatial folds (`seed=42`), refit training-only preprocessors inside every modality subset, evaluate complete (`n=1,446`) and partial (`n=54`) validation subsets separately, and only conclude multimodal synergy where paired block-bootstrap CIs clear zero against the strongest single modality.
3. **Do Not Modify Predictor Schema Yet:** Keep Step 4's `126` approved predictors identical across ablations so Step 5 isolates pure sensor contribution cleanly.

---

## 6. Complete Deliverable Index (All 20 Artifacts Verified)

1. [PHASE_6_STEP_4_HYPERPARAMETER_OPTIMIZATION_REPORT.md](file:///c:/OpenFarm/OpenFarm/PHASE_6_STEP_4_HYPERPARAMETER_OPTIMIZATION_REPORT.md)
2. [AGRIFUSION_HYPERPARAMETER_SEARCH_CONFIG.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_HYPERPARAMETER_SEARCH_CONFIG.json)
3. [AGRIFUSION_RANDOM_FOREST_SEARCH_RESULTS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_RANDOM_FOREST_SEARCH_RESULTS.csv)
4. [AGRIFUSION_XGBOOST_SEARCH_RESULTS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_XGBOOST_SEARCH_RESULTS.csv)
5. [AGRIFUSION_OPTIMIZATION_CV_RESULTS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_CV_RESULTS.csv)
6. [AGRIFUSION_BEST_HYPERPARAMETERS.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_BEST_HYPERPARAMETERS.json)
7. [AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv)
8. [AGRIFUSION_OPTIMIZED_MODEL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZED_MODEL_COMPARISON.md)
9. [AGRIFUSION_OPTIMIZATION_STATISTICAL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_STATISTICAL_COMPARISON.md)
10. [AGRIFUSION_OPTIMIZATION_RESOURCE_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_RESOURCE_REPORT.md)
11. [AGRIFUSION_OPTIMIZATION_RESIDUAL_ANALYSIS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_RESIDUAL_ANALYSIS.md)
12. [AGRIFUSION_OPTIMIZATION_EXPERIMENT_MANIFEST.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_EXPERIMENT_MANIFEST.json)
13. [AGRIFUSION_OPTIMIZED_MODEL_ARTIFACT_MANIFEST.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZED_MODEL_ARTIFACT_MANIFEST.json)
14. [AGRIFUSION_OPTIMIZATION_REPRODUCIBILITY_GUIDE.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_REPRODUCIBILITY_GUIDE.md)
15. Four optimized models (`services/api/model_development/phase6_step4_output/*_optimized_model.{joblib,json}`)
16. Four fitted preprocessors (`services/api/model_development/phase6_step4_output/*_optimized_preprocessor.joblib`)
17. Validation, OOF & train diagnostic Parquets (`services/api/model_development/phase6_step4_output/*_optimized_*_predictions.parquet`)
18. Search checkpoint & candidate logs (`search_results_checkpoint.csv`, `candidate_search_log.csv`)
19. `15` PNG + `15` SVG charts (`services/api/model_development/phase6_step4_output/charts/`)
20. [AGRIFUSION_OPTIMIZATION_PROVENANCE_MANIFEST.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_PROVENANCE_MANIFEST.json) & [AGRIFUSION_OPTIMIZATION_CHECKSUMS.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_OPTIMIZATION_CHECKSUMS.json)
21. [PHASE_6_STEP_4_FINAL_VERIFICATION_HANDOVER.md](file:///c:/OpenFarm/OpenFarm/PHASE_6_STEP_4_FINAL_VERIFICATION_HANDOVER.md)
