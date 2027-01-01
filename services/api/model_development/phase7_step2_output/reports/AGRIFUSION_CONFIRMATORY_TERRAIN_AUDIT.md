# AgriFusion Confirmatory Terrain & Hydrological Feature Audit

- **Sources:** `COPERNICUS/DEM/GLO30_2024_1` (`30 m`, explicit `.setDefaultProjection(dem_col.first().projection())` prior to `ee.Terrain.products()`) + global `MERIT/Hydro/v1_0_1` (`upa` km² -> TWI `ln(sca / max(tan(beta), 0.005))`), `45 m` plot buffer.
- **Convention Guarantee:** Strictly preserves the frozen Phase 5 `MERIT/Hydro` TWI and GEE GLO-30 curvature/TRI/TPI (`150 m`) definitions; never substitutes live application `3x3 km` D8 proxy.
- **Available Sites:** `948 / 948`.
- **Landform Class Counts:** `{"flat_plain_or_low_relief": 283, "ridge_or_upland_crest": 238, "gentle_undulation": 207, "valley_or_concavity": 128, "moderate_to_steep_slope": 92}`.
- **Physical Ranges:** `elevation_m = [0.00, 3694.25]`, `slope_deg = [0.00, 47.15]`, `twi_mean = [4.86, 17.92]`.
