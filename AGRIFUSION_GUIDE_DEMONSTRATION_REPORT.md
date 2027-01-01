# AgriFusion — Project Guide Review & Demonstration Report

**Project Title:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture  
**Platform Foundation:** OpenFarm open-source farm monitoring stack extended with Indian soil & multi-sensor satellite pipelines (`8` Docker services + dedicated Streamlit Model Performance UI).

---

## 1. What Was Built (Clear Architecture Summary)

1. **Production Web Application (OpenFarm + AgriFusion Data Extensions — Preserved Live):**
   - **Frontend (`http://localhost:3000`):** Next.js 16 geospatial farm dashboard (farm creation, automatic ML field boundary delineation, SoilGrids + WoSIS + Soil Health Card views, Sentinel-1 radar, Sentinel-2 & Landsat 8/9 indices, Open-Meteo / ERA5 historical & forecast weather, plus new **"Model Performance"** button).
   - **Backend (`http://localhost:8000`):** FastAPI + PostgreSQL/PostGIS (`5,181,660` India Soil Health Card records, `9,456` ISRIC WoSIS observations, `AgriFusion Test Farm` fields e.g. `Field 11`, `Field 43`) + Celery workers + Silo object storage + TiTiler tile server.
2. **Reproducible Multimodal ML Dataset (`10,000` Unique Indian Soil Sampling Sites):**
   - Curated strictly from deduplicated India Soil Health Card GPS records across **`30` Indian states/UTs** and **`1,156` distinct `50 km × 50 km` spatial blocks** (`7,000` train / `1,500` spatial validation / `1,500` held-out test, zero spatial block overlap).
   - **`126` Leak-Free Predictors** aligned strictly *before* each soil sampling date: Sentinel-1 SAR (`24` cols), Sentinel-2 L2A Optical (`33`), Landsat 8/9 SR + Surface Temp (`25`), ERA5-Land Historical Weather `7–90d` windows (`34`), Copernicus DEM + MERIT Hydro Terrain (`10`), plus chronological satellite time-series sequences (`45d` S1/S2, `60d` Landsat).
3. **Complete Model Progression (`92` Trained Model Files / `98` Target Heads Across `7` Experimental Steps):**
   - **Step 1 (`8` heads):** Mean, Median, OLS Linear, Ridge Regression baselines.
   - **Steps 2–4 (`8` heads):** Untuned & Spatially Hyperparameter-Tuned Random Forest & XGBoost (`80` configs / `630` controlled fits).
   - **Step 5 (`52` heads):** `16`-configuration Modality Ablation (Weather-only, Terrain-only, Optical-only, SAR-only, Optical+Wx+Ter, Full Fusion).
   - **Step 6 (`18` heads):** `8` PyTorch Single-Target Sequence Architectures (`D01` Static MLP, `D03/D05` 1D Temporal CNN, `D04/D06` Temporal Transformer, `D07/D08` Hybrid CNN-Transformer + Modality Dropout `D05_moddrop15`).
   - **Step 7 (`6` dual-head bundles = `12` heads):** `6` Multitask Neural Models predicting Soil pH & Organic Carbon simultaneously (`M01` Shared MLP, `M02` Static Cross-Task Attention, `M03` Shared Temporal CNN, `M03_cap` Parameter-Matched Control, `M04` Temporal CNN Cross-Task Attention, `M05` + Modality Dropout `p=0.15`).
4. **Interactive Evaluation Dashboard (`http://localhost:8501`):**
   - `8`-page Streamlit suite showing exact held-out regression metrics, non-evaluated classification audit, interactive residual/scatter diagnostics, model comparison charts, live single-sample testing on validation/held-out samples, and downloadable Markdown/PDF academic reports.

---

## 2. Formal Step 8 Final Recommended Models (Selected Without Test Leakage)

> All winners were selected strictly using **5-Fold Spatial CV (`n=7,000`)** and **Spatial Validation (`n=1,500`)** before inspecting retrospective test rankings.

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

---

## 3. Key Scientific Insights for Viva / Thesis Defense

1. **Multimodal Hierarchy Discovered:** Historical climate (`ERA5-Land`) + terrain (`30 m` DEM) explains the bulk of Indian regional soil pH (`R² ~0.43`) and Organic Carbon (`R² ~0.17`), while Sentinel-2 + Landsat optical bands refine Soil pH slightly (`XGB A12` `0.51932` Dev Val / `0.47484` Test) and raw Sentinel-1 SAR adds minimal gain — proving a practical **SAR-optional deployment path** (`A12`) is just as accurate and avoids SAR radiometric blockers!
2. **Honest Negative Result on Cross-Task Attention (`M04`):** Contrary to naive assumptions, adding cross-task attention (`M04`) hurt Soil pH significantly (`-4.56%`, Holm `p=0.02997`) compared to a simple shared Temporal CNN trunk (`M03`), which was the **only** multitask model with positive transfer on *both* pH (`+1.15%`, achieving `#1` retrospective test pH MAE `0.47031`, `R² 0.5341`) and OC (`+0.08%`).
3. **Why Honest Calibration Matters (`M02` Rejected):** `M02` had the lowest OC MAE (`0.24024`) only by shrinking predictions downward toward median carbon (`bias = -0.06500` pp), reducing variance explained and hurting pH. We transparently rejected it in favor of balanced `S6_D01_oc_pct_clean` + unbiased `S5_A10_random_forest`.
4. **Strict Research Guardrails Preserved:** Zero synthetic ground-truth data was fabricated; crop disease detection, N/P/K/EC prediction, and Indian polygon FTW benchmarks are explicitly reported as **`Not Evaluated`** due to missing ground-truth labels; and experimental research models remain **isolated** from live OpenFarm production fields until Phase 7 schema alignment (`weather_features.py`, `MERIT Hydro` TWI, and `sigma0`/SAR alignment) completes.
