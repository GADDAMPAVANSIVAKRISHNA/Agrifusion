# AgriFusion — Phase 8 Deployment Readiness Handover (Do NOT Start Phase 8 Yet)

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`
- **Current Production Decision:** **RESEARCH-READY / NOT PRODUCTION-DEPLOYED (`0` custom research models serving live field requests).**
- **Completing Phase 7 does NOT make the models scientifically ready for production.**

## 1. Frozen Selected Models Carried Forward (Unchanged From Phase 6 Step 8)
- **Primary Soil pH Model:** `S4_opt_xgboost_ph_clean` (`xgboost`, 126 predictors, `python311_tabular`, Confirmatory Cohort A MAE `0.543347`, R² `0.601907`).
- **Primary Soil OC Model:** `S6_D01_oc_pct_clean` (`pytorch_single`, 44 static Wx+Ter -> 48, `5,441` params, `37 KB`, Cohort A MAE `0.298750`, R² `0.200545`).
- **Unified Multitask Model:** `S7_M03` (`pytorch_multitask`, 1D Temporal CNN + 44 static, `54,405` params, `262.5 KB`, Cohort A pH MAE `0.618444` / OC MAE `0.302750`, R² `0.219204`, RMSE `0.524030`).
- **Robustness / Companion Alternatives:** `S7_M05` (missing-modality multitask fallback, `p=0.15` dropout, `88,709` params, `405.5 KB`), `S6_D05_moddrop15_ph_clean` (single-target pH fallback, `49,988` params), `S5_A10_random_forest_oc_pct_clean` (unbiased zero-satellite OC companion), `S1_ridge_oc_pct_clean` (linear baseline — NOTE: unclipped extrapolation risks negative OC!).

## 2. Required Predictor Schemas & Runtime Loading
- **Tabular 126-feature schema:** `AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json` (`34` weather, `10` terrain, `24` S1, `33` S2, `25` Landsat).
- **Temporal sequence schema:** `AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json` (`S1` 45d `vv_db, vh_db, rvi`; `S2` 45d `ndvi, ndmi, bsi`; `LS` 60d `lst_c, ndvi`).
- **Runtime split:** `python311_tabular` (`sklearn 1.9.1`, `xgboost 3.2.0`, `joblib 1.6.0`) vs `python314_torch` (`torch 2.15.0+cpu`). Never bloat `openfarm-api` with training wheels; prefer a dedicated inference microservice or exported lightweight runtime.

## 3. Blocked Deployment Gates & Exact Engineering Gaps
| Gate | Status | Blocking Gaps Requiring Phase 8 Resolution |
| --- | --- | --- |
| **Gate 1: Offline Accuracy & Field Uncertainty** | **Partial Pass (BLOCKED for farmer advice)** | No frozen development-only calibrated individual field-level prediction intervals (conformal/quantile split needed on NEW independent data — never repurpose the 948 confirmatory labels!). OC remains experimental with high-OC underprediction. |
| **Gate 2: Training-to-Inference Schema Parity** | **FAIL (BLOCKED)** | (1) **Weather:** `tasks/weather.py` aliases IFS `0–1 cm` into ERA5-Land `0–7 cm`; route solely via `weather_features.py` (`open_meteo_era5_land_archive`) and guard `-0.900 mm/day` GEE-vs-Open-Meteo FAO-56 ET0 offset. (2) **Terrain:** Live uses local `3x3 km` D8 TWI proxy vs training `MERIT/Hydro/v1_0_1` global TWI. (3) **SAR:** Live Planetary Computer RTC **`gamma0` + 3×3 Lee filter** vs training GEE **`sigma0` unsmoothed** — CRITICAL mismatch! (4) **S2/Landsat:** Live stores only 5 S2 indices and lacks `B2..B12`, red-edge, `BSI`, `ls_lst_c_usable`, and `45d/60d` chronological sequences. |
| **Gate 3: Point-to-Polygon Support** | **Not Yet Validated (BLOCKED)** | Models were trained on 20–30 m point buffers, not `0.4–5.0 ha` smallholder polygon zonal averages (`Field 11`, `Field 43`). |
| **Gate 4: Confirmatory Generalization** | **Completed Once (Scope-Limited)** | `948` sites (`59` blocks) permanently evaluated; strong pH transfer, experimental OC, high dominant-block concentration (`49.68%`), positive residual Moran's I. No nationwide uniform accuracy claim permitted. |
| **Gate 5: Container Runtime Separation** | **PASS (Architecture Ready)** | Clean separation preserved (`0` research weights inside `openfarm-api`). |

## 4. Scientific Deployment Restrictions
- Never overwrite live WoSIS / SHC / SoilGrids layers with uncalibrated AgriFusion predictions.
- Never display unvalidated percentage "confidence" scores for individual soil predictions.
- Never extrapolate `S1_ridge` unclipped below `0%` OC.
- Never present predictions as confirmed crop disease diagnosis or fertilizer prescriptions.
