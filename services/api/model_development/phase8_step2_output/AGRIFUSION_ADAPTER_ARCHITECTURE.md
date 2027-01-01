# AgriFusion Isolated Feature Adapter Architecture

Package location: `agrifusion_feature_adapter/` (repo root, outside `services/api/app/` and outside sealed research directories).

## Module Layout (17 Python files)

| Module | Responsibility | Production Coupling |
|---|---|---|
| `__init__.py` | Package & version constants (`1.0.0`, contract `v8.2.0-v1`) | None |
| `__main__.py` / `cli.py` | Local CLI (`verify-schema`, `availability-check`, `offline-parity`, `fresh-extract`, `benchmark-resources`) | None |
| `contracts.py` | Loads authoritative 126/44/82 contract; enforces exact column order, rejects duplicates/extras/30 prohibited columns | None |
| `validators.py` | WGS84 location checks, India advisory bbox, `legacy_research` vs `operational_strict` date modes, 8 availability statuses | None |
| `cache.py` | `AdapterCache` (SQLite, SHA-256 hashed keys, payload hash verification) + `ReadOnlyResearchCache` (`mode=ro`) | None |
| `provenance.py` | Privacy-safe strict RFC-8259 JSON provenance writer (`allow_nan=False`, zero raw GPS/UID) | None |
| `weather_adapter.py` | GEE `ECMWF/ERA5_LAND/DAILY_AGGR` daily conversion, FAO-56 PM ET0, `7/14/30/60/90d` windows, 6 window diffs, ET0 bias diagnostic | None |
| `terrain_adapter.py` | Copernicus DEM GLO-30 + `MERIT/Hydro/v1_0_1` TWI & landform classifier; rejects silent D8 proxy substitution | None |
| `satellite_adapters.py` | Sentinel-1 (24), Sentinel-2 (33), Landsat 8/9 (25) scaling, indices, sequence summaries, LST quarantine | None |
| `gee_extractor.py` | Budget-capped (`MAX_FRESH_LOCATIONS_CAP = 20`) GEE client with IPv4 SSL fix & error taxonomy | None |
| `assembly.py` | Deterministic `assemble_static_44` & `assemble_tabular_126` with metadata separation & no-infinity checks | None |
| `sequence_builder.py` | Exact D05/M03/M05 tensor packer (`s1=5`, `s2=32`, `ls=24`, `LST<-5.0C` mask, cutoff AssertionError) | None |
| `preprocessing_adapter.py` | Transform-only frozen preprocessor loader with SHA-256 verification & runtime `no_fit_no_predict_firewall()` | None |
| `missing_modality.py` | 10-scenario, 5-category missingness classifier (no silent zero-fill, no auto fallback selection) | None |
| `ood_diagnostics.py` | Non-predictive `train`-only (`n=7,000`) envelope & `|z|>5` screener (`provisional_dev_derived`) | None |
| `parity.py` | Predeclared tolerances & L1–L5 numerical/array comparison utilities | None |

Diagrams: `diagrams/adapter_01_feature_pipeline_architecture.{png,svg}`, `diagrams/adapter_02_temporal_and_option_d_boundary.{png,svg}`.
