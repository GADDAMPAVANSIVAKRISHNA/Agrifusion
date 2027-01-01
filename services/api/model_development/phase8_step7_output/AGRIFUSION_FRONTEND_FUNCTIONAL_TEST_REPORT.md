# Frontend Functional & Regression Test Report (Phase 8 Step 7)

## Executed & Passed
1. **ESLint (`next lint`):** `✔ No ESLint warnings or errors`.
2. **TypeScript (`tsc --noEmit`):** `0` errors (caught and fixed `currentRole` lookup via `user.orgs` and explicit `ModStatus` typing).
3. **Isolated Linux Node 20 Production Build (`openfarm-web:latest`):** `27/27` static pages generated, exit code `0`.
4. **Static Component Safety Audit:** `console.log: False`, `PRODUCTION_APPROVED: False`, disclaimer present, `NOT carbon stock` present, `Unavailable (Gate 10)` present.
5. **Backing Live API & Worker Verification (Phase 8 Step 6, unchanged backend):** `ALL_PASSED` across auth (`401/400/403`), viewer (`403/200`), cross-org (`404`), `live_gee_blocked (403)`, `422` validation, `409` idempotency conflict, suppressed Ridge/RF, narrow-field `EXPERIMENTAL_CAUTION`, and 6 live worker jobs.
6. **Live Services & Streamlit:** `9/9` Docker services `healthy`; HTTP `200` on `:3000`, `:8000/healthz`, `:8501/_stcore/health`.
7. **Database Preservation:** All counts unchanged (`fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`).
8. **Historical Checksums (`15` suites):** `657/657` unique-per-suite (`662` raw entries, `0` bad, `0` missing).

## Deferred / Blocked (Honest Accounting)
- **Interactive Chrome click-through & desktop/mobile screenshots:** `DEFERRED` (`DevToolsActivePort ENOENT` — Chrome remote debugging not enabled).
- **Gate 10 (Conformal prediction intervals):** `BLOCKED` (no untouched real calibration pool).
- **Gate 15 (Prospective field-level lab validation):** `BLOCKED`.
- **Fresh Field 11/43 GEE extraction:** `WAITING_FOR_AUTHORIZATION`.
