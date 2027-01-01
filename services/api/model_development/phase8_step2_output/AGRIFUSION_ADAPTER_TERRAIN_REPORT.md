# Terrain Feature Adapter Report (`10` Predictors)

- **Authoritative Sources:** `COPERNICUS/DEM/GLO30_2024_1` (30 m DEM, 45 m point buffer) + `MERIT/Hydro/v1_0_1` (`upa` native ~90 m, `TWI = ln((upa * 1e6 / 90) / max(tan(slope), 0.005))`, fallback `0.0081 km²` flagged explicitly).
- **No Silent Proxy Substitution:** `terrain_adapter.build_terrain_10_features()` raises `TerrainSourceMismatchError` if local 3 km × 3 km D8 TWI proxy is passed as MERIT Hydro TWI without explicit override.
- **Cached Parity (L2, `n=160`):** `10/10` `CACHED_NUMERICAL_PARITY` (post-reduced cached dict normalization + landform rule verification).
- **Fresh GEE Parity (L3, `n=20` across `18` states):** **`10/10` `FRESH_EXTRACTION_PARITY`** (`max_abs_diff = 0.0`, including `ter_landform_class` exact string match).
- **Deferred Work:** Point-vs-polygon terrain smoothing (Field 11/43) belongs to Phase 8 Step 3. Gate 5 remains **`PARTIAL`**.
