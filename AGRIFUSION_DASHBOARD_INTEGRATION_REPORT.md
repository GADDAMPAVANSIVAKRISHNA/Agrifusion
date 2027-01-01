# AgriFusion — Dashboard & Website Integration Report

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`
- **Upgraded Dashboard Entry Point:** `model_evaluation/app_v2.py` (v2.0, Phase 7 Step 6).
- **Preserved Original Entry Point:** `model_evaluation/app.py` (v1.0, untouched for backwards compatibility and existing `model_evaluation/tests/test_evaluation_pipeline.py` contract).
- **Startup Script:** `start_model_performance_dashboard.ps1` (uses host Python 3.14.5 with Streamlit `1.62.0` + Plotly `6.9.0` on port `8501`).
- **Website Integration Preserved (Zero Unrelated Redesign):**
  - [utils.ts](file:///C:/OpenFarm/OpenFarm/apps/web/src/lib/utils.ts#L8-L15): `getModelPerformanceUrl()` reads `NEXT_PUBLIC_MODEL_PERFORMANCE_URL` and defaults to `http://localhost:8501` in development (`http://<hostname>:8501` on localhost/127.0.0.1).
  - [sidebar.tsx](file:///C:/OpenFarm/OpenFarm/apps/web/src/components/sidebar.tsx#L300-L333): Sidebar **Model Performance** button links to `modelPerfUrl` in a new tab.
  - [landing-page.tsx](file:///C:/OpenFarm/OpenFarm/apps/web/src/components/landing-page.tsx#L278-L286): Landing page navigation link points to `modelPerfUrl`.
  - [en.json](file:///C:/OpenFarm/OpenFarm/apps/web/messages/en.json#L25) / [es.json](file:///C:/OpenFarm/OpenFarm/apps/web/messages/es.json#L25): Existing translations preserved.
- **No Production Endpoint Changes:** Zero custom research models were wired into `openfarm-api`.
- **Private Data Protection:** `app_v2.py` reads strictly from sanitized aggregate files (`AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json`, `AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv`, `AGRIFUSION_DASHBOARD_DATA_PROVENANCE.json`).
