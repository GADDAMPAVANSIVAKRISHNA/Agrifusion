# Terrain & Hydrology Deployment Compatibility Audit (`10` Predictors)

- **Training Source:** GEE `COPERNICUS/DEM/GLO30_2024_1` (30 m) + global **`MERIT/Hydro/v1_0_1`** (~90 m) TWI, point pixel extraction.
- **Live Source:** Element84 `cop-dem-glo-30` (`core/terrain_features.py`, `public.field_terrain`), UTM projected, polygon zonal mean, **local `3x3 km` Priority-Flood D8 TWI proxy** (NO MERIT Hydro).
- **Compatibility:** Elevation, Horn slope, circular northness/eastness, and Riley TRI match physically on 30 m grid (`SPATIAL_MISMATCH` due to polygon smoothing vs point pixel). **`ter_twi_mean` is `SOURCE_MISMATCH`** — local 3×3 km D8 truncates large catchments and must not be treated as interchangeable with global MERIT Hydro TWI.
