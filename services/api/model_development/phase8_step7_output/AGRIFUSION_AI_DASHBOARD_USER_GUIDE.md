# AgriFusion AI Soil Prediction Dashboard — User Guide

## Accessing the Tab
1. Sign in to AgriFusion at `http://localhost:3000`.
2. Open **Farms** → select your farm → select any field.
3. Click the panel toggle icon (top-right, or `Ctrl+.` / `⌘+.`) if the side panel is collapsed.
4. Click the **AI Soil** tab beside **Soil**.

## Running an Experimental Prediction
1. Confirm the pill at top-right shows **Worker online**. (If it says **Worker offline**, start the optional worker with `docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference up -d ai-soil-inference`.)
2. Leave the default model (`XGBoost Optimized — pH`) or choose another frozen bundle. Tier-3 research-only models (`Random Forest A10`, `Ridge Linear`) run checks normally, but their numeric values stay intentionally **Suppressed**.
3. Keep spatial anchor on **Max-interior (recommended)** to avoid field-edge contamination.
4. Click **Generate Prediction**. Polling checks status every `1.5 s` (bounded to `90 s`) and stops automatically on completion, cancellation, tab switch, or unmount.
5. Click **Cancel** at any time while a job is `pending` or `running`.

## Reading Outputs Safely
- **Experimental only:** These estimates are derived from offline cached/development fixtures and regional Earth-observation relationships — **never use them as a substitute for accredited soil laboratory testing** or definitive fertilizer prescriptions.
- **Units:** Organic Carbon is reported as **`% OC`** (percentage by weight), **not** carbon stock (`t/ha`).
- **Confidence & Intervals:** No calibrated confidence percentage or prediction interval is displayed because **Gate 10 & Gate 15 remain `BLOCKED`** pending independent prospective soil laboratory samples.
- **Model Performance:** Click **View Model Performance (MAE, RMSE, R²)** inside the banner (or in the left sidebar) to inspect the Streamlit research dashboard.
