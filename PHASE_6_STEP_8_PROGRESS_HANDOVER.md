# Phase 6 Step 8 — Final Model Selection, Scientific Integrity & Reproducibility Handover

- **Completed (UTC):** `2026-12-18T17:44:53.432359+00:00`
- **Status:** **Phase 6 Steps 1–8 COMPLETE.** Production OpenFarm & AgriFusion Streamlit dashboards remain operational (`0` experimental models pushed to live farm endpoints).

## 1. Completed Step 8 Checklist

- [x] **Exact Model Inventory Harmonized:** `92` saved model bundles (`86` single-target + `6` dual-head multitask) = `98` prediction heads (`49` `ph_clean` + `49` `oc_pct_clean`); `5` non-evaluated tasks transparently documented in `classification_results.csv`.
- [x] **Step 3 Checksum Forensic Audit:** Verified `52/54` Step 3 files intact byte-for-byte; documented self-referential manifest cause for the 2 JSON metadata differences without erasing history.
- [x] **Test-Lock Contract Harmonized (`test_phase6_step5_ablation.py`):** Preserves strict `0` test predictions inside `services/api/model_development/` while validating `model_evaluation/results/evaluation_results.json` metadata (`retraining_performed == False`, `spatial_isolation_passed == True`).
- [x] **Container Import Guards Updated:** All host-only ML test files skip cleanly inside slim `openfarm-api` container (`0` errors) without installing training bloat.
- [x] **Test-Set Exposure Documented Transparently:** Clearly marked `test` (`n=1,500`, exposed `2026-12-17`) as **Retrospective Held-Out Evaluation** in `AGRIFUSION_TEST_SET_EXPOSURE_AUDIT.md`, `AGRIFUSION_FINAL_MODEL_REGISTRY.json`, `model_evaluation/app.py`, `report_generator.py`, and `FINAL_MODEL_EVALUATION_REPORT.md/.pdf`.
- [x] **Development-Only Final Selections Sealed:** All `8` registry slots selected from Development Spatial CV + External Validation ONLY; full reload & single-sample parity verified on `validation` (`n=1,500`).
- [x] **Non-Self-Referential SHA-256 Checksums Sealed:** Generated `AGRIFUSION_FINAL_MODEL_CHECKSUMS.json` after all manifests, charts, and 10 reports completed.

## 2. Phase 7 Engineering & Scientific Handoff Priorities

1. **Tier A Adapter Implementation (`S6_D01`, `S5_A10_random_forest`):** Align live prediction pipeline strictly on `weather_features.py` (`open_meteo_era5_land_archive` `0-7/7-28/28-100 cm`), adjust/guard `-0.900 mm/day` ET0 bias, and pair with `MERIT Hydro` TWI (or retrained `3x3 km` D8 proxy).
2. **Untouched Confirmatory Evaluation (`73` Unused SHC Blocks):** Extract features once for the `1,881` strict non-conflicting joint `(ph_clean, oc_pct_clean)` SHC records across `73` completely unsampled `50 km` EPSG:7755 blocks (`canonical_shc_cleaned`) and evaluate frozen Step 8 finalists cleanly. Do NOT use `wosis_ml_horizons` for modern Sentinel-1/2 confirmation (`0` post-2017 records; max year `2014`).
3. **Polygon-vs-Point Calibration & Uncertainty Wrapping:** Benchmark `20 m`/`30 m` point predictions vs polygon zonal averages (`AgriFusion Test Farm`: `Field 11`, `Field 43`) and wrap predictions with spatially validated conformal/quantile error bands before any Phase 8 UI exposure.
