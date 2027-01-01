# Temporal Sequence & Multimodal Compatibility Report (`D05`, `M03`, `M05`)

- **Frozen Schema:** `AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json`
  - **S1 (`45d` lookback):** `vv_db, vh_db, rvi` → `7-d` step vector `[norm(3), ch_mask(3), t_rel(1)]`, right-padded, observed dev max len `5` (med `4`).
  - **S2 (`45d` lookback):** `ndvi, ndmi, bsi` → `7-d` step vector, right-padded, trimmed `>32` oldest-first.
  - **Landsat (`60d` lookback):** `lst_c, ndvi` → `5-d` step vector, `lst_c < -5.0 C` masked per-channel, observed dev max len `24`.
- **Static Branch (`44` raw → `48` preprocessed):** `34` weather + `10` terrain predictors + `4` binary missing indicators.
- **Preprocessing Parity Rule:** Load frozen `preprocessor_meta.json` (`seq_mean`, `seq_std`, `y_mean`, `y_std`) and `static_transformer.joblib` verbatim — **never refit** scalers or imputers at inference time. Preserve `pad_mask` (`True` = valid token) and `avail_mask` (`1` if len>=1 else `0`) polarity.
- **Modality Dropout:** Active during **training only** (`p=0.15` in `M05` & `D05_moddrop15`); strictly disabled (`model.eval()`) at inference.
