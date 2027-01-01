# 7-Pillar Reliability Decision Policy & Non-Coordinate Spatial Stress Test

## 1. Decision Tier Distribution (`n=128 × 10 heads = 1,280` Decisions)
| Model ID | Target | Withheld | Research-Only Suppressed | Exp. Low Rel. | Exp. Caution | Exp. Eligible |
|---|---|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `2` | `0` | `0` | `28` | `98` |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | `0` | `0` | `1` | `2` | `125` |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | `0` | `128` | `0` | `0` | `0` |
| `S7_M03` | `ph_clean` | `0` | `0` | `1` | `51` | `76` |
| `S7_M03` | `oc_pct_clean` | `0` | `0` | `1` | `51` | `76` |
| `S6_D01_ph_clean` | `ph_clean` | `0` | `0` | `1` | `2` | `125` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `2` | `126` | `0` | `0` | `0` |
| `S7_M05` | `ph_clean` | `0` | `0` | `1` | `51` | `76` |
| `S7_M05` | `oc_pct_clean` | `0` | `0` | `1` | `51` | `76` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `0` | `0` | `1` | `51` | `76` |

- Note: ALL `oc_pct_clean` records carry `OC_VARIANCE_COMPRESSION_CAVEAT` (from aggregate Phase 7 evidence: `pred_std/obs_std = 0.3497–0.4885` and High-OC underprediction). Zero records are `PRODUCTION_APPROVED`.
- Top global flags: `{'OC_VARIANCE_COMPRESSION_CAVEAT': 640, 'RESEARCH_ONLY_MODEL': 256, 'SPARSE_TEMPORAL_SEQUENCE': 135, 'PARTIAL_MISSING_SATELLITE_MODALITY': 125, 'STALE_SATELLITE_OBSERVATION': 115, 'OUT_OF_DISTRIBUTION_UNIVARIATE': 48, 'OUT_OF_DISTRIBUTION_MULTIVARIATE': 26, 'MODERATE_MISSINGNESS': 18, 'OUTSIDE_TRAIN_ENVELOPE': 10, 'EXCESSIVE_MISSINGNESS': 4}`.

## 2. Non-Coordinate Spatial Compatibility Stress Test (Step 3 Aggregate Geometries)
| Field Alias | Mode | Area (ha) | Holes | Clearance (m) | Native 100m TIRS Px | Tier | Flags |
|---|---|---:|---:|---:|---:|---|---|
| `Field_11_populated` | `centroid` | `0.977875` | `2` | `10.495` | `0.978` | `PARTIAL_NATIVE_PIXEL_LIMIT` | `PARTIAL_NATIVE_PIXEL_SUPPORT` |
| `Field_11_populated` | `max_interior` | `0.977875` | `2` | `29.336` | `0.978` | `PARTIAL_NATIVE_PIXEL_LIMIT` | `PARTIAL_NATIVE_PIXEL_SUPPORT` |
| `Field_11_empty_dup` | `centroid` | `0.440647` | `0` | `30.768` | `0.441` | `PARTIAL_NATIVE_PIXEL_LIMIT` | `PARTIAL_NATIVE_PIXEL_SUPPORT` |
| `Field_11_empty_dup` | `max_interior` | `0.440647` | `0` | `31.474` | `0.441` | `PARTIAL_NATIVE_PIXEL_LIMIT` | `PARTIAL_NATIVE_PIXEL_SUPPORT` |
| `Field_43_populated` | `centroid` | `4.47293` | `5` | `1.665` | `4.473` | `UNSUITABLE_BOUNDARY_OR_NARROW` | `UNSUITABLE_SPATIAL_SUPPORT` |
| `Field_43_populated` | `max_interior` | `4.47293` | `5` | `53.978` | `4.473` | `COMPATIBLE_INTERIOR_ANCHORED` | `NONE` |

- `Field_43_populated` flips from **`UNSUITABLE_BOUNDARY_OR_NARROW`** (`centroid` clearance `1.665 m`!) to **`COMPATIBLE_INTERIOR_ANCHORED`** (`max_interior` clearance `53.978 m`!).
- `Field_11_populated` remains **`PARTIAL_NATIVE_PIXEL_LIMIT`** under both anchor modes (`0.978` native 100 m TIRS px < `1.5`).
