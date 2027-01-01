# AgriFusion Confirmatory 44-Feature Static Schema Audit

- **Dataset:** `AGRIFUSION_CONFIRMATORY_STATIC_44.parquet` (`948 × 69`: `34` ERA5-Land weather + `10` DEM/MERIT terrain + `25` excluded metadata cols).
- **Parity vs `AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet`:** Exact column-order match, exact NaN-mask match, **`max_abs_diff = 0.0`** across all `44` shared predictors.
- **Alignment to `S6_D01` (`ph_clean`, `oc_pct_clean`) and `S5_A10` Random Forest:** Both expect exact `44` Weather+Terrain inputs (`43` numeric + `ter_landform_class`) transformed into **`48`** columns via their frozen `ColumnTransformer` objects (`946/948` complete without imputation; `2` offshore sites imputed across `33` ERA5 vars = `66` cells).
