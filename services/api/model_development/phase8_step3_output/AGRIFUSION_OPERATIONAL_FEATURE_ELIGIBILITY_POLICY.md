# Operational Reference-Date & Spatial Feature Eligibility Policy

Module: `agrifusion_spatial_validation/eligibility_policy.py`. **Engineering eligibility statuses only — NEVER prediction confidence or agronomic advice.**

## 11 Defined Deterministic Statuses
`SPATIAL_SUPPORT_ACCEPTABLE`, `SPATIAL_SUPPORT_PARTIAL`, `FIELD_TOO_NARROW`, `BOUNDARY_CONTAMINATION_RISK`, `INSUFFICIENT_NATIVE_PIXEL_SUPPORT`, `INCOMPLETE_HISTORICAL_WINDOW`, `WEATHER_PUBLICATION_PENDING`, `SATELLITE_QUALITY_INSUFFICIENT`, `OPERATIONAL_DATE_UNVERIFIED`, `FEATURE_VALIDATION_READY`, `FIELD_VALIDATION_REQUIRED`.

## Example Evaluations (As of `2026-12-19`, Field-Specific GEE Extraction Pending Auth)
- **`Field_11_populated`:** `['INSUFFICIENT_NATIVE_PIXEL_SUPPORT', 'SPATIAL_SUPPORT_PARTIAL', 'WEATHER_PUBLICATION_PENDING', 'INCOMPLETE_HISTORICAL_WINDOW', 'OPERATIONAL_DATE_UNVERIFIED', 'FIELD_VALIDATION_REQUIRED']` | `ready_for_feature_validation=False` | `ready_for_operational_prediction=False`
  - Reasons: `['landsat_native_100m_tirs_equiv_0.98px_lt_1.5', 'ref_date_gt_estimated_era5_archive_cutoff_2026-12-12', 'weather_90d_days_0_lt_90', 'as_of_publication_timestamps_unavailable_in_archive_metadata']`
- **`Field_43_populated`:** `['SPATIAL_SUPPORT_ACCEPTABLE', 'WEATHER_PUBLICATION_PENDING', 'INCOMPLETE_HISTORICAL_WINDOW', 'OPERATIONAL_DATE_UNVERIFIED', 'FIELD_VALIDATION_REQUIRED']` | `ready_for_feature_validation=False` | `ready_for_operational_prediction=False`
  - Reasons: `['ref_date_gt_estimated_era5_archive_cutoff_2026-12-12', 'weather_90d_days_0_lt_90', 'as_of_publication_timestamps_unavailable_in_archive_metadata']`
