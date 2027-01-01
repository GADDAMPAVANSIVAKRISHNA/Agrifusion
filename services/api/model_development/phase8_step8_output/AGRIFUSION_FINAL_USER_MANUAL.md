# AgriFusion — Final User Manual

## 1. Signing In & Exploring Fields
1. Open `http://localhost:3000/en` (switch language between English `EN` and Spanish `ES` anytime).
2. Click **Sign in** and complete Google OAuth authentication.
3. Select a farm and click a field (e.g., **Field 43**, `4.47 ha`) to view existing OpenFarm tabs: Overview, Satellite Imagery (NDVI, EVI, SAVI, NDWI, NDMI), Radar (Sentinel-1), Landsat, Historical Weather & 7-Day Forecast, Soil (SoilGrids + WoSIS/SHC), and the new **AI Soil** tab.

## 2. Using the Experimental AI Soil Tab
1. Read the top **Experimental Research Disclaimer** banner (`Gate 10` prediction intervals and `Gate 15` field lab validation are **BLOCKED**).
2. Confirm worker availability badge (`Online` when `openfarm-ai-soil-inference-1` is started).
3. Choose an allowlisted frozen model (e.g., `S4_opt_xgboost_ph_clean` for pH, `S6_D01_oc_pct_clean` for OC, or `S7_M03` for multitask pH+OC) and click **Run Offline Dev-Fixture Prediction**.
   - Note: Live private-field GEE extraction (`live_gee_blocked`) is intentionally disabled (`HTTP 403`) until explicitly authorized.
4. Review the 7 dashboard sections:
   - **Disclaimer & Gate Status** (`experimental_only`, `NULL` intervals).
   - **Run Controls & Cancel Button** (supports cooperative cancellation of pending/running jobs).
   - **Prediction Cards** (note `S1_ridge_oc_pct_clean` and uncalibrated RF fallbacks may show `RESEARCH_ONLY_SUPPRESSED` where flagged).
   - **5-Modality Availability Matrix** (S1, S2, Landsat, ERA5-Land, Terrain).
   - **5 Reliability Tiers** (`EXPERIMENTAL_ELIGIBLE`, `EXPERIMENTAL_CAUTION`, `EXPERIMENTAL_LOW_RELIABILITY`, `RESEARCH_ONLY_SUPPRESSED`, `WITHHELD_UNRELIABLE`).
   - **Separate Reference Cards:** SoilGrids (`t/ha` SOC stock — **not** `% OC`), SHC, and WoSIS nearby observations.
   - **Filterable Job & Prediction History** + **Model Performance** link to `http://localhost:8501`.

## 3. Reading the Model Performance Dashboard (`:8501`)
- Use the Streamlit v2.0 dashboard to inspect all `92` trained bundles (`98` heads), compare Dev Val / Retro Test / Confirmatory Cohort A (`n=948`) `MAE`, `RMSE`, `R²`, and `Bias`, and confirm **Crop Disease Detection** is honestly listed as `Not Evaluated (0 trained models)`.

## 4. Important Interpretation Warning
Never substitute experimental AI predictions for certified laboratory soil testing when making fertilizer, lime, or agronomic investment decisions.
