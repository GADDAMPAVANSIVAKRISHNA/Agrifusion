# Handover to Phase 8 Step 3 — Point-to-Polygon Validation (Do NOT Auto-Start)

## Ready Inputs Produced by Phase 8 Step 2
1. Standalone package `agrifusion_feature_adapter/` (`v1.0.0`, contract `v8.2.0-v1`).
2. Verified `126/126` L1 structural, `126/126` L2 cached (`n=160`), `126/126` L3 fresh GEE (`n=20`, `18` states, `4` RPCs), `8/8` L4 preprocessors (`max_diff = 0.0`), `3/3` L5 sequences.
3. Explicit `legacy_research` vs `operational_strict` date modes and 10-scenario missing-modality taxonomy.
4. Development-train (`n=7,000`) OOD envelope (`logs/ood_train_envelope_v1.json`).

## Required Scope for Phase 8 Step 3 (Deferred Until Authorized)
1. **Point-vs-Polygon Spatial Support Validation** on `Field 11` (`0.9778 ha`, `<1` native Landsat TIRS pixel) and `Field 43` (`4.4727 ha`, `compactness=0.170` elongated concave geometry) comparing centroid vs interior representative point vs multi-point grid vs polygon zonal mean across all 5 modalities (`S1/S2/LS/Wx/Ter`).
2. **Operational-Strict Date Shift Evaluation** assessing impact of `obs_date < ref_date` and 7-day ERA5-Land lag on feature distributions.
3. **Production Source Gap Plan** (GEE adapter vs retraining on Planetary Computer `gamma0` + Element84 D8 TWI + 5-COG S2).
4. **Full Inference Worker Prototype** only after explicit authorization — **do NOT skip Gate 7 (point-to-polygon), Gate 10 (uncertainty calibration), or Gate 15 (independent field validation)**.
