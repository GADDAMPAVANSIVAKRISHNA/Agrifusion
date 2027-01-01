# Missing-Modality Handling Report

Module: `agrifusion_feature_adapter/missing_modality.py`.

## Five-Category Taxonomy
- `DATA_UNAVAILABLE` — No upstream overpass/archive records exist.
- `VALID_SCIENTIFIC_MISSINGNESS` — Overpass existed but cloud/SCL/QA/thermal mask legitimately filtered it, or no same-orbit S1 pass.
- `UNSUPPORTED_MODEL_INPUT` — Required static anchor (0/90 ERA5 days or DEM nodata) absent.
- `PROVIDER_FAILURE` — Upstream RPC error (never conflated with cloud cover or absence).
- `EXTRAPOLATION_RISK` — All satellites missing, sparse sequences, partial `<90d` weather, or suspected ocean/coastal fallback terrain.

## Scenarios Observed in `n=160` Dev Fixtures
| Scenario | Count |
|---|---:|
| `missing_all_satellite_modalities` | `4` |
| `missing_landsat` | `24` |
| `missing_sentinel1` | `26` |
| `missing_sentinel2` | `27` |
| `missing_thermal_data` | `10` |
| `partially_valid_temporal_sequences` | `39` |

## Strict Invariants
- Zero silent zero-fill of scientific predictors (zeros appear only inside right-padded/masked sequence tensors accompanied by `pad_mask=False` / `channel_mask=0`).
- Zero automatic fallback model selection during Phase 8 Step 2 (`auto_fallback_performed = False`).
