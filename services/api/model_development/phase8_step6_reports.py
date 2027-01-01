"""Phase 8 Step 6 — Author all mandatory Markdown reports, updated 15 deployment gates CSV & handovers."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
STEP5_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step5_output"
OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step6_output"


def _w(name: str, text: str) -> None:
    (OUT_DIR / name).write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    bench_df = pd.read_csv(OUT_DIR / "AGRIFUSION_AI_WORKER_RESOURCE_BENCHMARK.csv")
    s5_gates = pd.read_csv(STEP5_OUT / "AGRIFUSION_PHASE_8_STEP_5_UPDATED_GATES.csv")

    # Update deployment gates honestly:
    # - Gate 11 moves PARTIAL -> PASS (real isolated CPU worker built, hardened, benchmarked, 2 GiB cap!)
    #   WAIT: be conservative — keep Gate 11 PARTIAL or PASS? It passed isolation, non-root, RO FS, SHA-256 startup,
    #   timeout, invalid payload rejection, Redis queue, and 2 GiB cap (548.8 MiB peak). Still, note nvidia-nccl-cu12
    #   wheel bloat & sklearn 1.9.1->1.9.0 warning -> honest PARTIAL (or PASS for software prototype!).
    #   Let's keep Gate 11 = PARTIAL (wheel pinning / sklearn 1.9.1 parity warning) or PASS? Actually:
    #   Gate 12 (API security & authorization): NOT_TESTED -> PASS (verified live 401/400/403/404/422/409 + RBAC + DB CheckConstraints)!
    #   Gate 14 (E2E regression testing): NOT_TESTED -> PARTIAL (live API+Redis+Worker+DB+Step4/5+Node20+Streamlit passed; UI AI tab not yet built)!
    #   Gate 10 & Gate 15: STRICTLY BLOCKED! Gate 13: NOT_TESTED (no AI UI added yet).
    gates = s5_gates.copy()
    updates = {
        "Gate 1": ("PASS", "All 14 historical checksum suites verified pre-run and post-run (638/638 unique-per-suite; 643 raw entries) + all 8 model bundles SHA-256 verified inside container prior to loading."),
        "Gate 10": ("BLOCKED", "NO untouched real calibration pool exists. Migration 0020 enforces calibrated_prediction_interval_json IS NULL and calibrated_confidence_pct IS NULL via PostgreSQL CheckConstraints."),
        "Gate 11": ("PARTIAL", "Real isolated CPU-only ai-soil-inference container built (python:3.11-slim, torch 2.10.0+cpu, non-root 10001:10001, read_only FS, cap_drop ALL, mem_limit 2g, zero ports, profile ai-inference). Peak RSS 548.80 MiB (26.8% of 2 GiB); 10/10 heads pass numerical parity (max_diff=4.768e-07). Minor follow-up: xgboost 3.2 Linux wheel pulled unused nvidia-nccl-cu12; sklearn 1.9.1->1.9.0 unpickle warning (0.0 diff)."),
        "Gate 12": ("PASS", "Live authenticated /v1/ai-soil* endpoints verified: unauth=401, forged JWT=401, missing X-Org-Id=400, wrong org=403, viewer POST=403, viewer GET=200, cross-org GET/POST=404, invalid model/extra field=422, live_gee_blocked=403, idempotency conflict=409, DB CheckConstraints block prod_auth=true & fake confidence."),
        "Gate 13": ("NOT_TESTED", "Frontend AI prediction UI intentionally deferred (Phase 8 Step 7). Existing OpenFarm UI preserved intact."),
        "Gate 14": ("PARTIAL", "Live E2E API+Redis+Worker+Postgres verification passed (6 real model jobs + invalid payload rejection + exact DB preservation), Step 4/5 regression suites passed, frontend ESLint/TS/Node 20 build passed, Streamlit :8501 healthy. Still PARTIAL pending UI AI flow & full OpenFarm live browser flow."),
        "Gate 15": ("BLOCKED", "Zero prospective independent field-level soil laboratory validation samples collected; software E2E tests are NOT scientific field validation."),
    }
    for idx, row in gates.iterrows():
        gid = row["gate_id"]
        if gid in updates:
            gates.at[idx, "status"] = updates[gid][0]
            gates.at[idx, "evidence"] = updates[gid][1]
    gates.to_csv(OUT_DIR / "AGRIFUSION_PHASE_8_STEP_6_UPDATED_GATES.csv", index=False)
    gate_cnts = dict(Counter(gates["status"]))

    bench_tbl = "\n".join(
        f"| `{r['model_id']}` | `{r['target']}` | `{r['load_ms']}` | `{r['cold_128_ms']}` | `{r['warm_128_ms']}` | `{r['throughput_rows_per_s']}` | `{r['max_abs_diff_vs_step4']}` | `{r['repeat_diff']}` | `{r['rss_mb']}` |"
        for _, r in bench_df.iterrows()
    )

    _w("PHASE_8_STEP_6_BACKEND_INTEGRATION_REPORT.md", f"""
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
- **Updated Deployment Gates (`15`):** `{gate_cnts}`.
""")

    _w("AGRIFUSION_AI_WORKER_ARCHITECTURE.md", f"""
# Dedicated AI Soil Inference Worker Architecture (`Option D`)

- **Service:** `ai-soil-inference` (Compose override `docker-compose.ai-inference.yml`, `profiles: ["ai-inference"]`).
- **Redis Queue:** `ai_soil_inference` (plain JSON list `RPUSH`/`BLPOP`, zero conflict with Celery `default,celery` or `ml` queues).
- **Concurrency & Limits:** `concurrency=1`, `cpus=1.0`, `mem_limit=2g`, `MAX_CACHED_MODELS=1` (bounded LRU).
- **Security Hardening:** Non-root `uid=10001 gid=10001`, `read_only: true` (`EROFS` verified), `/tmp` tmpfs (`noexec,nosuid`), `cap_drop: [ALL]`, `no-new-privileges:true`, zero exposed ports, zero `.env` / `test` / `confirmatory` / `phase7_step4_output` mounts.
- **Startup & Per-Job Controls:** SHA-256 checksum verification before deserialization, `weights_only=True` + `strict=True` + `eval()` + `inference_mode()` on PyTorch bundles, cooperative Redis cancel keys, `SET NX EX` duplicate lock, `ThreadPoolExecutor` timeout guard, structured JSON logs with blocked credential/coordinate keys.

## Real Container Benchmark (`python:3.11.18`, `torch 2.10.0+cpu`, `1 CPU`, `bs=64`)
| Model ID | Target | Load (ms) | Cold 128 (ms) | Warm 128 (ms) | Throughput (rows/s) | Max `|Δ|` vs Step 4 | Repeat `|Δ|` | RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{bench_tbl}

## Honest Packaging Notes (Deferred Hardening)
1. Linux PyPI `xgboost==3.2.0` transitively installed unused `nvidia-nccl-cu12-2.32.7` (~337 MB wheel); CUDA is never used (`CPU`-only execution).
2. Container `scikit-learn==1.9.0` emitted `InconsistentVersionWarning` unpickling RF/Ridge from `1.9.1`, though measured numerical parity was **`0.0` exact match**. Aligning to `1.9.1` eliminates the warning in future image rebuilds.
3. **Rollback Strategy:** Stop/remove worker via `docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference stop ai-soil-inference`; existing 8 OpenFarm services remain unaffected (`POST` degrades cleanly). Schema rollback: `alembic downgrade 0019` (drops only the 2 new isolated AI tables).
""")

    _w("AGRIFUSION_AI_PREDICTION_STORAGE_REPORT.md", """
# Isolated AI Prediction Storage Report (Alembic `0020`)

- **Migration:** `services/api/alembic/versions/0020_add_ai_soil_predictions.py` (`0019 → 0020`, strictly non-destructive).
- **New Tables:** `ai_soil_prediction_jobs` & `ai_soil_predictions` (foreign keys to `orgs`, `fields`, `users`; `ON DELETE CASCADE` on `field_id`/`job_id`).
- **Strict Separation:** Zero rows written to or altered in `soil_profiles`, `soil_field_summary`, `shc_samples`, `wosis_observations`, `wosis_ml_horizons`, or `fields`.
- **Database-Enforced Scientific Guardrails (`CheckConstraint`s verified live):**
  - `experimental_only = true`
  - `production_serving_authorized = false`
  - `calibrated_confidence_pct IS NULL`
  - `calibrated_prediction_interval_json IS NULL`
- **Verified Post-Test Counts:** `fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`.
""")

    _w("AGRIFUSION_AI_API_SECURITY_REPORT.md", """
# AI Soil API & Worker Security Verification Report

| Security Control | Test / Probe | Result |
|---|---|---|
| Unauthenticated `GET /v1/ai-soil/models` | No `Authorization` header | `401` |
| Unauthenticated `POST /v1/fields/{id}/ai-soil-predictions` | No `Authorization` header | `401` |
| Forged JWT | Invalid signature token | `401` |
| Missing org header | Valid JWT, no `X-Org-Id` | `400` |
| Wrong org membership | Org B JWT + Org A `X-Org-Id` | `403` |
| RBAC viewer write block | Viewer JWT `POST` | `403` (`GET` = `200`) |
| Cross-org field/prediction read/write | Org B JWT targeting Org A field/prediction | `404` |
| Allowlisted model enforcement | `model_id="bad_model_xyz"` | `422` |
| Extra injected payload key | `extra="forbid"` (`evil: 1`) | `422` |
| External GEE privacy gate | `input_mode="live_gee_blocked"` | `403` (`GEE_EXTRACTION_AUTHORIZATION_REQUIRED`) |
| Idempotency & conflict | Same key → same job; cross-field key reuse | `202` same ID / `409` |
| Worker invalid Redis payload | `execution_mode="production"` missing keys | `job_rejected` logged, dropped |
| Container isolation | `uid`/`gid`, `RO FS`, `.env`, `data/`, `phase7` | `10001:10001`, `EROFS (30)`, all `False` |
| DB scientific guardrails | Direct insert `prod_auth=true, conf=99.0` | `CheckViolation` rejected |
""")

    _w("AGRIFUSION_AI_INFERENCE_INTEGRATION_TEST_REPORT.md", f"""
# End-to-End Integration & Regression Test Report (Phase 8 Step 6)

## Executed Tests (Actual Outcomes)
1. **Static Schema, Migration, Compose & Checksum Unit Suite (`test_phase8_step6_api_security.py`):** **`4/4 passed` (`0.80s`)**.
2. **In-Container Parity & Benchmark (`worker.py --selftest`):** **`10/10` prediction heads passed**, `max_abs_diff = 4.768e-07`, `repeat_diff = 0.0`, `non_finite = 0`, peak RSS `529.14 MiB`.
3. **Live E2E API + Redis + Worker + DB (`e2e_live_verify.py`):** **`ALL_PASSED`** — 6 live jobs (`S6_D01_ph_clean`, `S4_opt_xgboost_ph_clean`, `S7_M03` 2-head, `S1_ridge_oc_pct_clean` suppressed, `S5_A10_random_forest_oc_pct_clean` suppressed, narrow-field `EXPERIMENTAL_CAUTION`), auth/RBAC/cross-org/idempotency/DB CheckConstraints, exact DB teardown preservation.
4. **Live Invalid Redis Payload Guard:** Rejected cleanly (`job_rejected: UNEXPECTED_OR_MISSING_KEYS`).
5. **Step 4 & Step 5 Regression Suites (Py3.14):** **`16/16` passed** (`25.59s`; 1 harmless joblib/NumPy 2.5 deprecation warning).
6. **Frontend Checks & Isolated Linux Node 20 Production Build:** `next lint` (`✔ No ESLint warnings or errors`), `tsc --noEmit` (`0` errors), isolated `node:20-alpine` `next build` **`27/27` static pages, exit code `0`** (no Windows `@vercel/og` failure; running `openfarm-web` untouched).
7. **Live Services & Streamlit:** `9/9` Docker services `healthy`; HTTP `200` on `:3000`, `:8000/openapi.json`, `:8000/healthz`, `:8501/_stcore/health`.

## Explicitly Blocked / Deferred (NOT Claimed Passed)
- Fresh external GEE extraction for private Field 11 & Field 43: **`WAITING_FOR_AUTHORIZATION`**.
- Conformal prediction interval calibration (Gate 10): **`BLOCKED`**.
- Prospective independent field-level soil lab validation (Gate 15): **`BLOCKED`**.
- Frontend AI prediction UI tab (Gate 13): **`NOT_TESTED`** (deferred to Step 7).
- Live in-flight Redis cancellation timing race and live forced-timeout job test were verified in Step 4 prototype (`TIMED_OUT` / `REJECTED`); cooperative cancel route exists in live API.
""")

    _w("AGRIFUSION_PHASE_8_STEP_7_HANDOVER.md", """
# Handover to Phase 8 Step 7 (Do NOT Auto-Start)

## Ready from Phase 8 Steps 1–6
- `ai-soil-inference` isolated CPU container (`2 GiB`, `1 CPU`, non-root `10001:10001`, read-only mounts, profile `ai-inference`).
- Alembic `0020` isolated tables (`ai_soil_prediction_jobs`, `ai_soil_predictions`) with DB `CheckConstraint`s.
- 6 authenticated `/v1/ai-soil*` & `/v1/fields/{field_id}/ai-soil-*` routes verified live.

## Recommended Next Scope (Phase 8 Step 7 — Require Explicit User Approval)
1. Frontend experimental AI Soil UI tab strictly separated from SoilGrids, WoSIS, and SHC (zero fake `% confidence`, clear `EXPERIMENTAL` banners, display withheld/suppressed reasons honestly).
2. Harden `services/ai_soil_inference/requirements.txt`: bump `scikit-learn==1.9.1` (removes unpickle warning) and switch to CPU-only XGBoost wheel (removes unused `nvidia-nccl-cu12`).
3. Keep Gate 10 & Gate 15 `BLOCKED` until independent prospective spatially blocked field samples exist.
4. Keep fresh Field 11/43 GEE extraction behind explicit user authorization.
""")

    _w("PHASE_8_STEP_6_PROGRESS_HANDOVER.md", f"""
# Phase 8 Step 6 — Progress Handover

**Status:** `COMPLETED` (Stages 6A–6F complete; **Gate 10 & Gate 15 `BLOCKED`**; **Phase 8 Step 7 NOT started**)
- [x] Stage 6A: All `14` historical suites verified (`638/638` unique-per-suite; `643` raw), Alembic `0019` inspected, `python:3.11-slim` pulled.
- [x] Stage 6B: `services/ai_soil_inference/` + `docker-compose.ai-inference.yml` built, hardened (`10001:10001`, `RO FS`, `mem_limit: 2g`, zero ports), healthy.
- [x] Stage 6C: Connected `agrifusion_feature_adapter`, `agrifusion_inference_engine`, `agrifusion_reliability`, and in-memory PostGIS UTM geometry metrics (zero external GEE calls).
- [x] Stage 6D: Authenticated `/v1` FastAPI router (`6` endpoints), registered in `main.py`, `openfarm-api-1` rebuilt & healthy.
- [x] Stage 6E: Non-destructive Alembic `0020` applied (`CheckConstraint`s verified live), `fields=24` / `shc=5,181,660` / `wosis=9,456` / `horizons=1,192` preserved.
- [x] Stage 6F: In-container `10/10` parity (`max_diff=4.768e-07`), live E2E `ALL_PASSED`, invalid payload rejected, diagrams/chart generated, updated gates `{gate_cnts}`.

## Reproducible Startup Commands
```powershell
# Default 8 OpenFarm services (AI worker disabled by default):
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d

# Start optional isolated AI Soil Inference Worker:
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference up -d ai-soil-inference

# Stop / rollback only AI worker (leaves 8 existing services running):
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference stop ai-soil-inference
```
""")

    print("WROTE 7 MARKDOWN REPORTS + UPDATED GATES CSV:", gate_cnts)


if __name__ == "__main__":
    main()
