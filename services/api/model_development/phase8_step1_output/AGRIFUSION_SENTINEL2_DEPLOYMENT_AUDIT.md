# Sentinel-2 Optical Deployment Compatibility Audit (`33` Predictors)

- **Training Source:** GEE `COPERNICUS/S2_SR_HARMONIZED` (PB04+ harmonized), scale `0.0001`, 20 m point buffer, SCL `{0,1,3,8,9,10}` mask, **10 bands (`B2..B12`) + 9 indices (`NDVI..CI_rededge`, `BSI`) + 45d stats**.
- **Live Source:** Element84 `sentinel-2-l2a` STAC (`services/api/app/tasks/pipeline.py`, `indices.py`) — PB>=04.00 scaling verified in Phase 3, polygon zonal clipping, persists **only 5 COG indices (`NDVI, EVI, SAVI, NDWI, NDMI`)**.
- **Compatibility Counts:** `5` `SPATIAL_MISMATCH` (polygon vs 20 m point buffer on the 5 indices); `28` `MISSING` (raw bands `B2..B12`, red-edge `NDRE1/2`, `CI_rededge`, `BSI`, and 45d summary/sequence stats).
- **Rule:** Never substitute unavailable raw bands with unrelated indices. Extend `tasks/pipeline.py` (or a dedicated inference feature extractor) before serving `S4_opt_xgboost_ph_clean`, `S5_A12`, or sequence models.
