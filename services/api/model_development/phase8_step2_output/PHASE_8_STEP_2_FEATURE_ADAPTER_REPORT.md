# Phase 8 Step 2 — Feature Adapter & Numerical Parity Report

**Status:** `COMPLETED` (Stages 2A–2E finished; zero production serving, zero inference, zero live DB/API/UI changes)
**Package:** `agrifusion_feature_adapter/` (isolated outside sealed research directories; contract `v8.2.0-v1`)
**Output Directory:** `services/api/model_development/phase8_step2_output/`
**Approved Future Serving Architecture:** Option D — Dedicated isolated CPU inference worker using existing Redis queue `ai_soil_inference` (`1.5 GiB` is an **initial engineering budget**, unverified for full model serving).

## 1. Executive Summary

| Verification Level | Scope | Result | Notes |
|---|---|---:|---|
| **Level 1 — Structural** | Frozen 126 / 44 / 82 predictor contract | **`126/126` PASS** | Exact order, units, dtypes; 30 prohibited columns rejected |
| **Level 2 — Cached Offline** | `n=160` disjoint dev fixtures (`28` states) | **`126/126` CACHED_NUMERICAL_PARITY** | Weather `34/34` from **raw daily** ERA5-Land SQLite; Sat/Ter from cached post-reduced dicts + formula recompute |
| **Level 3 — Fresh GEE** | `n=20` disjoint dev locations (`18` states, `4` RPCs) | **`126/126` FRESH_EXTRACTION_PARITY** | `125/126` exact `0.0`; `s2_ndmi_temporal_mean` max_abs_diff=`1e-06` (6th-dp rounding) |
| **Level 4 — Frozen Preprocessors** | All `8` Tier 1/2/3 bundles (`n=48` val rows) | **`8/8` PASS (`max_abs_diff = 0.0`)** | `5` Py3.14 + `3` Py3.11; ZERO `.pt` weights loaded; firewall active |
| **Level 5 — Temporal Sequences** | `s1` (5), `s2` (32), `ls` (24) | **`3/3` PASS (exact values/masks/offsets)** | Fresh GEE sequence JSON exact match: S1 `20/20`, S2 `20/20`, LS `20/20` |

## 2. Historical Integrity & Data Boundaries

- **All 10 checksum suites verified BEFORE Step 2 (`457/457` SHA-256 hashes, `0` bad, `0` missing):** Phase 6 Step 8 (`37/37`), Phase 7 Steps 1–6 (`26/26`, `44/44`, `56/56`, `66/66`, `71/71`, `70/70`), Step 4 predictions (`28/28`), selected models/preprocessors (`25/25`), and Phase 8 Step 1 (`34/34`).
- **Authorized Data Only:** `agrifusion_train_10000_v1.0.0.parquet` (`n=7,000`) and `agrifusion_validation_10000_v1.0.0.parquet` (`n=1,500`), all 13 target columns and `lab_vec_12_hash` dropped immediately on load.
- **Strictly Excluded:** `test` (`n=1,500`), `confirmatory` (`n=948`), protected labels/residuals, and `Field 11` / `Field 43`.

## 3. Approved Engineering Tiers (Priorities Only — Not Production Authorization)

- **Tier 1:** `S6_D01_ph_clean`, `S6_D01_oc_pct_clean`, `S4_opt_xgboost_ph_clean`
- **Tier 2:** `S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean`
- **Tier 3 (Research comparison only):** `S5_A10_random_forest_oc_pct_clean`, `S1_ridge_oc_pct_clean`

These tiers do **not** replace formal Phase 6 Step 8 model selection and do **not** authorize live production predictions.

## 4. Key Scientific Findings

1. **ET0 Discrepancy Resolved (`75,073` paired days, `830` grid cells):** Phase 8 Step 1's `-0.900 mm/day` equals **`GEE − Open-Meteo = -0.9001 mm/day`** (`Open-Meteo − GEE = +0.9001 mm/day`, `MAE = 0.9728 mm/day`). Open-Meteo ET0 is *higher* (`4.8989` vs `3.9987 mm/day`), peaking in Zaid (`+1.1517 mm/day`) and co-occurring with higher Open-Meteo daily `wind_speed_10m_max` (`+4.3099 km/h`) and `relative_humidity_mean` (`+4.6879%`). Zero arbitrary offset was applied; the adapter reads direct GEE `ECMWF/ERA5_LAND/DAILY_AGGR`.
2. **Independence Honesty:** Reusing authoritative Phase 5/7 formulas ensures exact training-to-adapter regression parity, while raw daily ERA5-Land re-aggregation (`n=160`) and fresh GEE extraction (`n=20`) verify genuine upstream-to-output parity. Small sample size (`n=20`) does not substitute for full point-to-polygon field validation (Phase 8 Step 3).
3. **Deployment Gates Updated:** `PASS=1` (Gate 1), `PARTIAL=7` (Gates 2, 3, 4, 5, 6, 8, 9), `BLOCKED=3` (Gates 7, 10, 15), `NOT_TESTED=4` (Gates 11, 12, 13, 14).
