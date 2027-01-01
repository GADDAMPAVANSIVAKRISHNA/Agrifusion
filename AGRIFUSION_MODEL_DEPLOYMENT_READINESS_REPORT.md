# AgriFusion Model Deployment Readiness Report

- **Overall Readiness Decision:** **RESEARCH-READY / NOT PRODUCTION-DEPLOYED (`0` live inference models swapped).**
- **Existing OpenFarm Application Preservation:** All 8 Docker services, Google OAuth, Field Boundary Detection (pretrained FTW), SoilGrids, WoSIS, SHC lookup, Sentinel-1/2 & Landsat visual/index layers, and Open-Meteo/ERA5 weather dashboards continue operating undisturbed.

## 1. Five Production Readiness Gates

| Gate | Requirement for Production Serving | Current Verification State | Blocking Item(s) |
| :--- | :--- | :--- | :--- |
| **Gate 1: Offline Accuracy & Uncertainty Characterization** | Quantified `50 km` spatial generalization, bias, and prediction intervals calibrated for farm-level agronomic risk | **Partial Pass.** Strong `ph_clean` signal (`~0.52` MAE, `R² 0.44` dev / `0.53` retro test); `oc_pct_clean` has modest `R²` (`0.17–0.20` dev / `0.11–0.17` test) and neural downward tail bias. | High-variance point errors (`95th percentile |err| ~1.29 pH`, `~0.70% OC`) must be shown with uncertainty intervals rather than single-point soil lab claims. |
| **Gate 2: Training-to-Inference Schema Parity** | Zero unit, depth, radiometric, or missing-feature divergence between `batch_extractor.py` and live API inputs | **Fail (Blocked Until Phase 7).** `tasks/weather.py` depth aliasing, GEE-vs-Open-Meteo ET0 offset (`-0.900 mm/day`), `MERIT Hydro` vs `3x3 km` D8 TWI proxy, and `sigma0` vs `gamma0` SAR mismatch. | Implement Tier A weather/terrain adapters before serving `D01` or `A10`; Tier B optical zonal columns before serving `A12`. |
| **Gate 3: Point-to-Polygon Spatial Support Mapping** | Validate `20 m`/`30 m` point-trained weights on `0.4–5.0 ha` smallholder field polygons | **Not Yet Validated.** Training used point buffers around SHC GPS coordinates; live fields compute polygon zonal averages. | Phase 7 sensitivity test comparing polygon-mean vs multi-point grid inference on `AgriFusion Test Farm` (`Field 11`, `Field 43`). |
| **Gate 4: Confirmatory Generalization on Unseen Blocks** | Confirm performance on genuinely untouched data after `2026-12-17` test exposure | **Pending Phase 7.** | Extract features & evaluate on subset of `73` unused `50 km` SHC spatial blocks (`1,881` strict non-conflicting joint samples). |
| **Gate 5: Container Runtime & Separation of Concerns** | Keep fast CPU inference decoupled from PyTorch/training weight bloat in `openfarm-api` | **Pass (Architecture Clean).** Separate Streamlit dashboard (`:8501`) and lightweight NumPy/XGBoost/Torch runtime paths designed cleanly; `0` experimental weights inside `openfarm-api`. | Serve Phase 7 adapters either via dedicated microservice/worker or lightweight JSON XGBoost/ONNX runtime with schema tests. |

## 2. Explicit Scope Guardrails for Live User Displays

Until Gates 1–4 pass in Phase 7:
- **Never** overwrite OpenFarm's live ISRIC WoSIS / Soil Health Card / SoilGrids layers with uncalibrated AgriFusion neural/tree predictions.
- **Never** interpret satellite index dips (NDVI/NDMI/NDWI) or Soil pH/OC predictions as confirmed crop disease or fertilizer prescription.
- Keep experimental interactive scoring strictly within `model_evaluation` (`Live Model Testing` tab) with explicit **"RESEARCH POINT-SAMPLE INFERENCE ONLY — NOT PRODUCTION FIELD PREDICTION"** banners (already added in Step 8).
