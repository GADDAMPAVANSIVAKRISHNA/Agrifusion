# Proposed Future Inference API Contract (Design Only — NOT Implemented)

> **Routing Convention Verified:** OpenFarm `services/api/app/main.py` mounts **all** routers under **`PREFIX = "/v1"`** (NOT `/api/v1`).

## Proposed Endpoints
- `GET /v1/fields/{field_id}/ai-soil-predictions` — Fetch latest cached prediction record(s) (org/field RBAC required).
- `POST /v1/fields/{field_id}/ai-soil-predictions/run` — Enqueue idempotent async inference job on Redis queue `ai_soil_inference` (`202 Accepted`).
- `GET /v1/fields/{field_id}/ai-soil-predictions/status` — Poll job status (`queued | running | completed | failed | cancelled`).

## Required Response Fields
- `field_id`, `reference_date` (`<= latest_archive_date`), `target_name` (`ph_clean | oc_pct_clean`), `predicted_value`, `unit` (`pH units | % OC`)
- `model_id`, `model_version`, `feature_schema_version`, `extraction_timestamp_utc`, `feature_source_summary`
- `satellite_coverage` (`s1/s2/ls` counts & lookback dates), `weather_availability` (`archive_era5_land`), `missing_modalities[]`
- `ood_flag`, `ood_features[]`, `uncertainty_status` (`"NOT_CALIBRATED"` until Gate 10 passes), `reliability_warnings[]`, `lab_testing_recommended: true`
- **Privacy:** Never return raw training coordinates, `sample_uid`s, or internal stack traces.
- **Security & Ops:** Reuse existing OpenFarm auth dependencies, `SlowAPI` rate limits, `X-Org-Id` authorization, idempotency keys, cancellation support, and 60 s worker timeout.
