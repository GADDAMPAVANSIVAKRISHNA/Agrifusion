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
