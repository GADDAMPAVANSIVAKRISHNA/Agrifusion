# Phase 8 — Detailed Phased Implementation Plan (For Authorization After Step 1)

- **Step 2 (Feature Adapter — Tier A First):** Build isolated `weather_features.py` archive-only adapter, resolve `-0.900 mm/day` ET0 bias (GEE ET0 or retraining), and add `MERIT Hydro` TWI COG reader. Verify `<=1e-5` parity on reference fixtures (no live endpoints yet).
- **Step 3 (Isolated CPU Inference Worker):** Add lightweight Docker service (`ai-inference-worker`, `mem_limit: 1.5g`) connected to Redis queue `ai_soil_inference`, pinned matching runtime, read-only model mount, SHA-256 startup verification, and frozen OOD envelope gate.
- **Step 4 (API Contract & Security):** Implement `/v1/fields/{field_id}/ai-soil-predictions` routes with org/field RBAC, rate limits, idempotency, cancellation, and PostgreSQL migration for `ai_soil_predictions` table (only after backup!).
- **Step 5 (Point-to-Polygon & Uncertainty Validation):** Run hybrid multi-point vs polygon comparison on independent composite field soil samples; fit conformal intervals on a **new** independent calibration split (never reusing the 948 evaluated confirmatory sites).
- **Step 6 (Frontend Panel & E2E Tests):** Add `AgriFusion AI Soil Intelligence` panel alongside existing SoilGrids tab with explicit warnings, dates, coverage, and link to Streamlit `:8501`; run full regression & browser E2E suite.
