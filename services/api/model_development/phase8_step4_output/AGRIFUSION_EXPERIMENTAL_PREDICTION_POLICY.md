# Experimental Prediction Safety Policy

All `14` statuses implemented in `agrifusion_inference_engine/policy.py`:
`EXPERIMENTAL_PREDICTION_AVAILABLE`, `EXTERNAL_VALIDATION_REQUIRED`, `MODEL_ARTIFACT_INVALID`, `INCOMPATIBLE_RUNTIME`, `INVALID_FEATURE_SCHEMA`, `MISSING_REQUIRED_MODALITY`, `INSUFFICIENT_FEATURE_COVERAGE`, `OUT_OF_DISTRIBUTION`, `UNSUPPORTED_SPATIAL_SUPPORT`, `OPERATIONAL_DATE_UNVERIFIED`, `NUMERICALLY_INVALID_OUTPUT`, `PHYSICALLY_IMPLAUSIBLE_OUTPUT`, `PRODUCTION_SERVING_BLOCKED`, `RESEARCH_ONLY_MODEL`.

- Raw values kept privately for reproducibility; user-facing `predicted_value` suppressed when physically implausible (e.g., negative `% OC`), non-finite, research-only (`S1_ridge_oc_pct_clean`, `S5_A10_random_forest_oc_pct_clean`), or missing required static anchor.
- `oc_pct_clean` unit explicitly states **`% OC (organic carbon percentage points; NOT carbon stock t/ha)`**.
- Every record sets `experimental_only: true`, `production_serving_authorized: false`, `calibrated_confidence_pct: null`.
