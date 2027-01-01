# AgriFusion — Final Application Quality Corrections Report

**Date:** 2026-12-20
**Scope:** Strictly targeted final application quality corrections only — **zero new development phase started, zero models retrained, zero trained weights/datasets/historical results modified.**
**Production Status:** **`PRODUCTION_APPROVED = false`** (Option D worker & AI Soil tab are integrated for **offline `dev_fixture` demonstration only**; **Gate 10** calibrated intervals and **Gate 15** independent field-level lab validation remain **`BLOCKED`**).

---

## 1. Per-Card Model Attribution (`apps/web/src/components/field/ai-soil-tab.tsx`)
- **Defect Found:** `latestPh` and `latestOc` cards could originate from different models, jobs, and dates, yet shared a single `<dl>` below both cards displaying only `latestAny.model_id` / `latestAny.reference_date` / `latestAny.created_at`. Sections 3–5 similarly risked cross-attributing the selected dropdown model or latest job across both targets.
- **Correction Applied:**
  - Each `PredictionResultCard` now displays its own **`model_id`**, **`reference_date`**, **`created_at` (with seconds)**, **`source_mode` badge**, and `ReliabilityBadge`.
  - When `latestPh.job_id !== latestOc.job_id`, an explicit notice warns that the pH and OC cards come from **different runs / models**.
  - Removed the misleading shared `Model / Version` `<dl>` row beneath both cards while keeping `Calibrated interval: Unavailable (Gate 10 BLOCKED)`.
  - **Data Availability (Section 3)** now binds strictly to `latestAny`'s own model metadata (falling back to the dropdown selection only before any run exists) and reads `temporal_usability_json.sensors.{s1,s2,ls}` so sequence models (`S7_M03`, `S7_M05`, `S6_D05`) show real observation counts (`3 obs`, `4 obs`, `7 obs`) instead of wrongly showing `Unavailable`.
  - **Reliability Assessment (Section 4)** explicitly scopes its header to `{model_id} · {target_variable} · {source_mode}`.
  - **Separate Soil Reference Sources (Section 5)** lists per-target model IDs and reference dates separately from SoilGrids (`t/ha`), SHC, and WoSIS.

## 2. Duplicate Prediction History Investigation (Live PostgreSQL Audit)
- **Root Cause Verified (Zero Backend/DB/Worker Bug):**
  - Live `ai_soil_prediction_jobs` contains `5` rows (`6` `ai_soil_predictions` rows). All existing rows were preserved untouched.
  - The two identical `S6_D01_oc_pct_clean` entries (`0.383688 % OC`, `dev_fixture`) on field `a59c6675...` are **two separate valid user submissions 10 seconds apart**, each carrying a distinct client idempotency key:
    - `23283ef3...` at `2026-12-20 05:18:34.457211+00` (`ui_a59c6675_S6D01ocpctcl_mxveb612_uz5p5`)
    - `246892e2...` at `2026-12-20 05:18:44.385695+00` (`ui_a59c6675_S6D01ocpctcl_mxvebdsm_ira1k`)
  - Dual `S7_M03` rows (`ph_clean` + `oc_pct_clean`) share one `job_id` (`8f26c113...`) — legitimate dual-head multitask outputs.
  - No SQL duplicate join, worker retry duplication, or React double-submit defect was present.
- **UX Correction Applied:** Prediction History now displays timestamp **seconds**, short **`job_id` prefix**, full **`idempotency_key`** & **`job_id`** inside expandable details, **`Multitask head (same job)`** badges for dual-head outputs, and **`Repeated submission (same input)`** badges when identical `(model, target, ref_date, source_mode, value)` runs recur.

## 3. `S7_M03` Missing-Satellite Contract Verification (Real Container PyTorch Run)
- **Contract (`AGRIFUSION_INFERENCE_MODEL_REGISTRY_V1.json` + `agrifusion_reliability/`):** `S7_M03` requires `44` static weather+terrain predictors plus `3` temporal sequences (`["s1", "s2", "ls"]`) and handles missing satellite sequences via median imputation + binary missingness indicator + learned missing embedding (`PARTIAL_MISSING_SATELLITE_MODALITY` → `EXPERIMENTAL_CAUTION`, `display_eligible = true`). Only missing static `weather`/`terrain` triggers `WITHHELD_UNRELIABLE`.
- **Live Verification Inside `openfarm-ai-soil-inference-1` (Real Weights, Zero DB Writes):**
  | Scenario | pH (`ph_clean`) | OC (`oc_pct_clean`) | Tier | `missing_modalities` | Satellite Flag |
  |---|---:|---:|---|---|---|
  | `baseline_all_sat` | `7.053611` | `0.464205` | `EXPERIMENTAL_ELIGIBLE` | `[]` | None |
  | `missing_s1` | `6.948837` | `0.462971` | `EXPERIMENTAL_CAUTION` | `["sentinel1"]` | `PARTIAL_MISSING_SATELLITE_MODALITY` |
  | `missing_s2` | `7.394983` | `0.476758` | `EXPERIMENTAL_CAUTION` | `["sentinel2"]` | `PARTIAL_MISSING_SATELLITE_MODALITY` |
  | `missing_ls` | `6.803644` | `0.429142` | `EXPERIMENTAL_CAUTION` | `["landsat"]` | `PARTIAL_MISSING_SATELLITE_MODALITY` |
  | `missing_all_sat` | `7.336472` | `0.423447` | `EXPERIMENTAL_CAUTION` | `["landsat","sentinel1","sentinel2"]` | `PARTIAL_MISSING_SATELLITE_MODALITY` |
- **UI Defect Fixed:** Fixed `ai-soil-tab.tsx` Section 3 so `S7_M03` displays `s1 / s2 / ls` observation counts from `temporal_usability_json.sensors` rather than falsely showing `Unavailable`.

## 4. Explicit Offline Demonstration Labeling (`dev_fixture`)
- Controls button renamed to **`Run Offline Demo Prediction`**.
- Results header badge updated to **`Offline Demo · Not Live Field`**.
- Each `PredictionResultCard`, Reliability Assessment header, `AgriFusion AI Estimate` comparison card, and every Prediction History entry now renders **`Offline Demo (dev_fixture)`** explicitly (strictly distinguishing pre-packaged fixtures from live field estimates).

## 5. Unsupported pH Laboratory Method Labels Removed
- **Updated (preserving verified WoSIS `ph_h2o`/`ph_cacl2`/`ph_kcl` metadata & already-accurate `soil_standardization.py` untouched):**
  - `apps/web/src/components/field/ai-soil-tab.tsx` (pH card unit, Guide text, and `formatOutputUnit` display sanitizer for historical stored rows without mutating DB history).
  - `agrifusion_inference_engine/registry.py` (`TARGET_UNITS["ph_clean"]` → `"pH units (method ratio unspecified in SHC source)"`).
  - `agrifusion_reliability/contracts.py` (`PHASE7_AGGREGATE_CONTEXT["ph_clean"]["unit"]` → `"pH units (method ratio unspecified in SHC source)"`).
- Verified zero remaining occurrences of `"1:2.5 soil:water"` across `apps/web/src`, `apps/web/messages`, `agrifusion_inference_engine`, and `agrifusion_reliability`.
- Live worker reload confirmed `TARGET_UNITS_PH: pH units (method ratio unspecified in SHC source)`.

## 6. Streamlit Overview Metric Attribution & Outdated Deployment Status Fixed
- **Preservation Note:** Sealed Phase 7 Step 6 files `model_evaluation/app_v2.py` and `start_model_performance_dashboard.ps1` (tracked by `AGRIFUSION_PHASE_7_FINAL_CHECKSUMS.json`) plus legacy `model_evaluation/app.py` were kept **100% byte-for-byte untouched**.
- **New Corrected Live Entry Points:**
  - `model_evaluation/app_v2_final.py`
  - `start_model_performance_dashboard_final.ps1` (serving `http://127.0.0.1:8501`)
- **Fixes Applied in `app_v2_final.py`:**
  - Fixed Overview KPI card `k5`: previously combined `S7_M05` MAE (`0.2940%`) with `S7_M03` R² (`0.2192`) and `S7_M03`'s model ID. Now displays `oc_mae_lead`'s own `MAE`, `R²`, and `model_id` (`S7_M05`), with a separate caption reporting `S7_M03` as highest OC R² leader.
  - Updated deployment status banners, pill (`0 PRODUCTION-APPROVED MODELS`), sidebar caption, and hero banner to reflect Phase 8 accurately: Option D CPU worker + API + AI Soil tab are integrated for **offline `dev_fixture` demo only**; **`0` custom models are production-approved** (`Gate 10` & `Gate 15` remain `BLOCKED`).

## 7. Regression Verification Results
- **Frontend Image Rebuild (`openfarm-web:latest` from staged context):** `exit 0`, `✔ No ESLint warnings or errors`, `tsc --noEmit` (`0` errors), `27/27` static pages compiled, Field page First Load JS `384 kB`.
- **Host Python 3.14 `pytest` (Steps 4–6):** **`20 passed, 10 warnings in 31.14s`** (harmless NumPy 2.5/joblib deprecation warnings).
- **Host Python 3.11 `unittest` (Steps 4–5):** **`Ran 8 tests (Step 4, OK, skipped=1: torch absent) + Ran 8 tests (Step 5, OK) = 16/16 OK`**.
- **Live Docker Stack:** `9/9` services `running (healthy)`, Redis `ai_soil_inference:heartbeat = 1`.
- **Interactive Browser Verification & Desktop/Mobile Screenshots:** **`VERIFIED_AND_CAPTURED`** in real Google Chrome (`127.0.0.1:9222`) across desktop (`1440×900`) and mobile (`390×844`) — `10` real PNG screenshots saved in `demo_screenshots/` (see `demo_screenshots/README_SCREENSHOT_STATUS.md`). Follow-up fixes caught and verified during live Chrome inspection:
  1. `Repeated demo output (diff ref date)` badge fixed for `S6_D01_oc_pct_clean` runs (`246892e2` vs `23283ef3`, identical checksum/output despite differing `ref_date`).
  2. Mobile (`390×844`) map floating top toolbar hidden when the field drawer is open and drawer z-index raised (`z-30` / toggle `z-40`) so `Info`, `Indices`, and `Hide panel` have zero overlap.
  3. Stacked `grid-cols-1` result cards and date/anchor inputs inside the narrow sidebar panel; wrapped `RELIABILITY ASSESSMENT` header (`S7_M03 · oc_pct_clean · Offline Demo` untruncated); added seconds to `Last completed:`; put history pills on crisp single lines.
  4. Polished `model_evaluation/app_v2_final.py` Overview (`delta_color="off"`, `0.5433` & `0.2940%` untruncated, full-width Step 8 table showing complete `Model ID` column, Title Case `Classification & Deferred Tasks` headers).
- **Updated Gate Tally (`AGRIFUSION_FINAL_DEPLOYMENT_GATES.csv`):** `PASS=3` (Gates 1, 12, 13), `PARTIAL=10` (Gates 2–9, 11, 14), `BLOCKED=2` (Gates 10, 15).
