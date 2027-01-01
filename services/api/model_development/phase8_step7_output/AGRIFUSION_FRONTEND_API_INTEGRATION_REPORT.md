# Frontend API Integration Report (Phase 8 Step 7)

## Integrated Authenticated Endpoints (`apps/web/src/lib/api.ts`)
All calls reuse OpenFarm's existing `apiFetch()` helper (`Authorization: Bearer <JWT>` + `X-Org-Id` header) with `AbortSignal` cleanup:

| Method & Path | Helper | Purpose |
|---|---|---|
| `GET /v1/ai-soil/models` | `aiSoilApi.models(signal)` | Catalog, research-only tags, worker heartbeat, Gate 10/15 status |
| `POST /v1/fields/{field_id}/ai-soil-predictions` | `aiSoilApi.submit(fieldId, payload)` | Enqueue idempotent experimental job (`202`) |
| `GET /v1/fields/{field_id}/ai-soil-predictions` | `aiSoilApi.list(fieldId, limit, signal)` | List isolated jobs & predictions for field |
| `GET /v1/fields/{field_id}/ai-soil-predictions/{prediction_id}` | `aiSoilApi.getPrediction(fieldId, predictionId, signal)` | Single prediction lookup |
| `GET /v1/fields/{field_id}/ai-soil-prediction-jobs/{job_id}` | `aiSoilApi.getJob(fieldId, jobId, signal)` | Bounded job status polling |
| `POST /v1/fields/{field_id}/ai-soil-prediction-jobs/{job_id}/cancel` | `aiSoilApi.cancelJob(fieldId, jobId)` | Cooperative job cancellation |
| `GET /v1/fields/{field_id}/soil/wosis-nearby` | `aiSoilApi.getWosisNearby(fieldId, 300, 5, signal)` | Separate regional WoSIS profiles (read-only) |

Reused existing helpers: `soilApi.getSummary(fieldId)` (SoilGrids `topsoil_soc_stock_t_ha` in `t/ha`, explicitly kept separate from `% OC`) and `soilApi.getShcContext(fieldId, 25)` (nearby SHC records).

## Resilience & Security Controls
- **Duplicate Submission Lock:** Synchronous `submitLockRef` + unique `idempotency_key`.
- **Bounded Polling & Cleanup:** `1.5 s` interval, max `60` attempts (`90 s`), stops immediately on terminal status, `401/403/404`, tab switch, field/org change, or unmount.
- **Role & Error Handling:** Read-only UI lock for `viewer` role (`user.orgs` lookup), explicit banners for worker offline, `401` session expiration, `403`, `404`, `409`, and `429` rate limiting.
- **Zero Sensitive Logging:** Static audit confirmed `console.log: False`, `PRODUCTION_APPROVED: False`, zero raw JWT or geometry printing.
- **Data Integrity:** No backend contracts changed; zero incompatible fields introduced.
