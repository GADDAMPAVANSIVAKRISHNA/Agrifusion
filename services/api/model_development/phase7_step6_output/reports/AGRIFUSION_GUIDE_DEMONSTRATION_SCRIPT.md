# AgriFusion — Project Guide Demonstration Script

## 1. Project Overview (Plain English)
- **Title:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture.
- **Problem:** Lab soil testing is accurate but slow and sparse across India; farmers need scalable screening tools, while researchers need honest spatial validation without data leakage.
- **Objectives:** Integrate real Indian soil datasets (SHC/SLUSI + WoSIS), satellite observations (Sentinel-1, Sentinel-2, Landsat 8/9), weather (ERA5-Land), and terrain (DEM/MERIT) into OpenFarm, train and rigorously evaluate regression models for **Soil pH** and **Organic Carbon**, and present transparent results in a Streamlit dashboard.
- **Key Result:** Soil pH generalized well (`S4_opt_xgboost_ph_clean`: MAE `0.543347`, RMSE `0.678868`, R² `0.601907` on 948 unseen sites). Soil Organic Carbon remains experimental (`S7_M05` MAE `0.294027`, `S7_M03` R² `0.219204`, all 5 OC R² 95% CIs include zero).

## 2. Five-Minute Demonstration Script
1. **(0:00–1:00) OpenFarm Web App (`http://localhost:3000`):** Show the working dashboard, AgriFusion Test Farm (Fields 11 & 43), satellite indices (NDVI/EVI/SAVI/NDWI/NDMI), weather, and soil layers. Click **Model Performance** in the navigation bar.
2. **(1:00–2:00) Evaluation Dashboard Overview (`http://localhost:8501`):** Point to the headline cards — `92` trained bundles (`98` heads), `8` confirmatory models (`10` heads), `948` unseen SHC locations across `59` spatial blocks and `20` states/UTs. Explain clearly that this is **regression** (no fake classification accuracy) and `0` custom research models are deployed to live field advice yet.
3. **(2:00–3:15) Model Performance & Statistical Significance:** Filter `confirmatory_primary_inclusive` → `Soil pH` (`S4_opt_xgboost_ph_clean` MAE `0.543347`, R² `0.601907`) and `Organic Carbon` (`S7_M05` MAE `0.294027`; `S7_M03` RMSE `0.524030`, R² `0.219204`). Open **Statistical Significance** to show `0/4` primary and `0/4` secondary Holm-adjusted rejections, plus the exploratory `E4` sample-weighted vs equal-block caveat.
4. **(3:15–4:15) Geographic Robustness & Residuals:** Show that `471/948` (`49.68%`) samples sit in just 3 blocks, Moran's I shows clustered residuals, and high OC (`>0.75%`) is underpredicted.
5. **(4:15–5:00) Multitask Architecture & Downloads:** Show the real `M03` (`54,405` params) vs `M05` (`88,709` params) 1D temporal CNN diagrams and download buttons for the Final Scientific PDF Report and CSV/JSON tables.

## 3. Ten-Minute Technical Explanation Outline
- **Minutes 0–2:** Data provenance (SHC `5.18M` raw → `5.12M` canonical, WoSIS `9,456` obs, GEE S1/S2/LS/ERA5/DEM/MERIT) & spatial blocking (`50 km` `EPSG:7755`, `>=10 km` buffer, zero shared ERA5 cells).
- **Minutes 2–4:** Model progression (`S1` baselines → `S2` RF → `S3` XGB → `S4` hyperopt → `S5` ablations → `S6` 1D temporal DL → `S7` multitask → `S8` dev-only selection & retrospective transparency).
- **Minutes 4–6:** Two-stage confirmatory execution (`9,480` primary / `33,180` total frozen predictions sealed before reading targets) and exact reproduction (`2.137e-15`).
- **Minutes 6–8:** Statistical inference (1,000/5,000 block bootstrap, 10,000 paired block sign-flip permutations + Holm-Bonferroni, Moran's I, dominant-block & 57-block LOBO exclusions).
- **Minutes 8–10:** Honest limitations (OC dispersion collapse, Ridge negatives, temporal Day-0 spectral caveat, no calibrated individual field prediction intervals, Phase 8 schema-alignment blockers) and future work.

## 4. Simple Explanations of Metrics
- **MAE (Mean Absolute Error):** Average size of prediction error in the real unit (e.g., `0.54` pH units off on average). Easy for farmers/guides to interpret.
- **MSE (Mean Squared Error):** Average of squared errors — penalizes large mistakes heavily.
- **RMSE (Root Mean Squared Error):** Square root of MSE, back in the original unit. If RMSE is much larger than MAE, a few big outlier errors exist.
- **R² (Coefficient of Determination):** Fraction of variance explained compared to simply predicting the average value (`1.0` = perfect, `0.0` = same as predicting the mean, **negative** = worse than predicting the mean). It is **NOT** percentage accuracy!
