# Phase 8 Step 6 — Isolated AI Inference Worker & Backend API Integration Report

**Status:** `COMPLETED` (Stages 6A–6F complete; **Gate 10 & Gate 15 strictly `BLOCKED`**; **Phase 8 Step 7 NOT started**).
**Important Distinction:** Software integration readiness has been verified end-to-end; **scientific field-level validation and calibrated uncertainty remain `BLOCKED`**.

## 1. What Was Built
- **Non-Destructive Database Migration:** `services/api/alembic/versions/0020_add_ai_soil_predictions.py` (`0019 → 0020`) creating `ai_soil_prediction_jobs` & `ai_soil_predictions` with PostgreSQL `CheckConstraint`s guaranteeing `experimental_only = true`, `production_serving_authorized = false`, `calibrated_confidence_pct IS NULL`, and `calibrated_prediction_interval_json IS NULL`.
- **Authenticated FastAPI `/v1` Endpoints (`services/api/app/routers/ai_soil.py`):** 6 routes covering catalog, idempotent enqueue (`202`), list, single prediction, job status, and cooperative cancellation.
- **Dedicated Isolated CPU Worker (`services/ai_soil_inference/` + `docker-compose.ai-inference.yml`):** Profile-disabled-by-default (`profiles: ["ai-inference"]`), `python:3.11-slim`, `torch 2.10.0+cpu`, non-root `10001:10001`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges: true`, `mem_limit: 2g`, `cpus: 1.0`, zero exposed public ports, minimal `:ro` mounts (no `.env`, no `data/` `test`/`confirmatory`, no `phase7_step4_output/`).

## 2. Live Verification Summary
- **All `9/9` Docker Services Healthy:** 8 existing OpenFarm services + `openfarm-ai-soil-inference-1` (`Up (healthy)`).
- **In-Container Parity (`128` dev fixtures, 8 bundles / 10 heads):** `all_tol_pass = true`, `max_abs_diff_vs_step4 = 4.768e-07`, `repeat_diff = 0.0`, `non_finite = 0`.
- **Peak Container Memory:** Selftest `529.14 MiB`; live 6-job sequence **`548.80 MiB / 2,048 MiB`** (`26.8%` of budget; idle `273.3 MiB`).
- **Live E2E API + Redis + Worker + DB:** `ALL_PASSED` (auth, RBAC, cross-org isolation, idempotency, conflict `409`, `live_gee_blocked=403`, Ridge/RF `RESEARCH_ONLY_SUPPRESSED`, narrow-field `EXPERIMENTAL_CAUTION`, DB CheckConstraints, invalid Redis payload `job_rejected`).
- **Database Preservation:** `fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192` — **100% unchanged**.
- **Updated Deployment Gates (`15`):** `{'PASS': 2, 'PARTIAL': 10, 'BLOCKED': 2, 'NOT_TESTED': 1}`.
