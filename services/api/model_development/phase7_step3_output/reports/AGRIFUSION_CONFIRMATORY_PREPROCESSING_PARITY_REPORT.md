# AgriFusion Confirmatory Development-Sample Preprocessing Parity Report (Section 10)

- **Verified Set:** `24` deterministically sampled Phase 6 external `validation` rows (excluding locked retrospective `test` and zero confirmatory samples).
- **Checks Run:** Raw feature extraction, transformed tabular arrays (`130`/`48`/`208`), static normalized vectors (`48`), sequence normalization (`vv/vh/rvi`, `ndvi/ndmi/bsi`, `lst_c/ndvi`), relative day offsets, cap trimming (including trimmed `S2 > 32` dev rows), padding masks, channel masks, and `avail` masks.

| Model ID | Runtime | Samples | Tensor / Matrix Shape | Comparison Scope & Disclosure | Max Abs Diff | Mask Exact Match | Status |
|---|---|---:|---|---|---:|---|---|
| `S4_opt_xgboost_ph_clean` | `python311_tabular` | `24` | `[24, 130]` | transform_with_xgb_preprocessor shared + independent column_stack cross-checked | `0.0` | `True` | **PASS** |
| `S5_A10_random_forest_oc_pct_clean` | `python311_tabular` | `24` | `[24, 48]` | Isolated ColumnTransformer (standalone vs pipeline.named_steps['preprocessor']) | `0.0` | `None` | **PASS** |
| `S1_ridge_oc_pct_clean` | `python311_tabular` | `24` | `[24, 208]` | Isolated pipeline.named_steps['preprocessor'] vs independent stepwise imputer/scaler/OHE | `0.0` | `None` | **PASS** |
| `S6_D01_oc_pct_clean` | `python314_torch` | `24` | `static=[24, 48]` | Independent pure-Python/NumPy sequence packer & z-scorer vs TemporalFoldPreprocessor | `0.0` | `True` | **PASS** |
| `S7_M03` | `python314_torch` | `24` | `static=[24, 48]` | Independent pure-Python/NumPy sequence packer & z-scorer vs TemporalFoldPreprocessor | `0.0` | `True` | **PASS** |
| `S6_D01_ph_clean` | `python314_torch` | `24` | `static=[24, 48]` | Independent pure-Python/NumPy sequence packer & z-scorer vs TemporalFoldPreprocessor | `0.0` | `True` | **PASS** |
| `S7_M05` | `python314_torch` | `24` | `static=[24, 48]` | Independent pure-Python/NumPy sequence packer & z-scorer vs TemporalFoldPreprocessor | `0.0` | `True` | **PASS** |
| `S6_D05_moddrop15_ph_clean` | `python314_torch` | `24` | `static=[24, 48]` | Independent pure-Python/NumPy sequence packer & z-scorer vs TemporalFoldPreprocessor | `0.0` | `True` | **PASS** |
