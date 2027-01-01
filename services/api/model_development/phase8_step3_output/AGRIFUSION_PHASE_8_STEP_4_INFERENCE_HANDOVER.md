# Handover to Phase 8 Step 4 (Do NOT Auto-Start)

## Completed Inputs (Steps 1–3)
- Isolated `agrifusion_feature_adapter/` (`126/126` L1–L3 parity, `8/8` L4 preprocessors `max_diff=0.0`, `3/3` L5 sequences).
- Isolated `agrifusion_spatial_validation/` (UTM geometry audit, Methods A–E, 10 synthetic fixtures, 11 eligibility statuses, Scenarios A/B/C date shift audit).
- Exact Step 2 OOD addendum (`151/1500 = 10.07%`).

## Prerequisites Still Pending Before Any Live Model Serving
1. **Explicit owner authorization** for fresh GEE feature extraction on `Field_11_populated` & `Field_43_populated` (`<= 10` interior points, `<= 4` RPCs) to complete feature-level Method B vs C vs D comparison.
2. **Boundary-clearance constraint update** in `Method E` (`clearance >= buffer_m` before placing secondary points).
3. **Unified Option D CPU container image** reconciling Py3.14 (`torch 2.15`, `ee 1.7.53`) vs Py3.11 (`xgboost 3.2.0`, `sklearn 1.9.1`), followed by **actual loaded-model RSS benchmarking** (do not assume `1.5 GiB` suffices!).
4. **Gates Remaining Blocked/Partial:** Gate 7 (`PARTIAL`), Gate 10 (`BLOCKED` — conformal intervals), Gate 11–14 (`NOT_TESTED`), Gate 15 (`BLOCKED` — independent field lab benchmark).
