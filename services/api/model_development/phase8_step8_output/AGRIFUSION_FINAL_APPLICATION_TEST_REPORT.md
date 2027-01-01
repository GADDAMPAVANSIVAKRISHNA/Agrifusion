# AgriFusion — Final Application Test & Verification Report

## 1. Automated Test Suites Executed
| Suite | Environment | Result | Notes |
|---|---|---|---|
| Step 4 + Step 5 + Step 6 `pytest` | Host Python 3.14 | **`20 passed, 10 warnings in 18.98s`** | Harmless joblib / NumPy 2.5 `array.shape` deprecation warnings |
| Step 4 + Step 5 `unittest` | Host Python 3.11 | **`Ran 16 tests in 1.651s — OK (skipped=1)`** | 1 skipped (`torch` intentionally absent in host Py3.11) |
| Worker `--selftest` (Step 6) | `openfarm-ai-soil-inference-1` | **`10/10 heads PASS`** | `max_abs_diff = 4.768e-07`, `repeat_diff = 0.0`, `non_finite = 0` |
| Live E2E API/Redis/Worker/DB (Step 6) | `openfarm-api-1` | **`ALL_PASSED`** | 6 live Redis jobs, auth `401/400/403/404/422/409`, `live_gee_blocked=403`, invalid payload `job_rejected` |
| Live Cooperative Cancellation (Step 8) | `openfarm-api-1` | **`PASS`** | Deterministic `pending -> cancelled` (HTTP `200`, Redis cancel key set, idempotent repeat) + live enqueue `202` -> immediate cancel `200` (`final_status_after_2s="cancelled"`) |
| Frontend ESLint (Step 7) | Node 20 isolated build | **`0 errors, 0 warnings`** | `next lint` clean |
| Frontend TypeScript (Step 7) | Node 20 isolated build | **`0 errors`** | `tsc --noEmit` clean |
| Frontend Production Build (Step 7) | `openfarm-web:latest` (9.93 MB ctx) | **`27/27 static pages, exit 0`** | Field page First Load JS: `382 kB -> 384 kB` |
| Historical Checksum Verification (Step 8) | Python SHA-256 verifier | **`16/16 suites PASS (668/668 unique; 673 raw)`** | `bad=0`, `missing=0` |

## 2. Live Infrastructure & Endpoint Verification (Step 8)
- **Docker Compose (`9/9` services running & healthy):** `openfarm-api-1`, `openfarm-db-1`, `openfarm-minio-1`, `openfarm-ml-processor-1`, `openfarm-processor-1`, `openfarm-redis-1`, `openfarm-tiler-1`, `openfarm-web-1`, `openfarm-ai-soil-inference-1`.
- **PostgreSQL Exact Record Preservation:** `orgs=1`, `farms=3`, `fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `shc_village_aggregates=374,146`, `shc_district_summaries=2,861`, `wosis_sites=142`, `wosis_profiles=221`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`, `ai_soil_prediction_jobs=0`, `ai_soil_predictions=0`.
- **Live HTTP Health:** `:3000/en` (`200`), `:8000/healthz` (`200`), `:8000/openapi.json` (`200`, `81` paths), `:8501/_stcore/health` (`200`).

## 3. Deferred Testing (Transparently Disclosed)
- **Interactive Chrome Click-Through & Screenshots:** `DEFERRED` because `DevToolsActivePort` was unavailable (`ENOENT`) and `playwright` is not installed (`playwright_installed: False`). See `demo_screenshots/README_SCREENSHOT_STATUS.md`.
- **Fresh External GEE Field 11/43 Extraction:** `WAITING_FOR_AUTHORIZATION` (private geometries not sent externally).
- **Prospective Blind Field Soil Lab Validation:** `BLOCKED` (Gate 15).
