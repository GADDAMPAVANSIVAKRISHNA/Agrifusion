# AgriFusion Phase 6 Step 6 — Temporal Serving & Training-to-Inference Compatibility Requirements

**Current Production Deployment Status:** **NOT DEPLOYED** — Experimental temporal PyTorch models remain isolated from live OpenFarm field inference.

## Critical Compatibility Blockers Between Training and Live OpenFarm
1. **Radar Radiometric Convention:** Training sequences (`s1_temporal_seq_json`) use GEE `COPERNICUS/S1_GRD_FLOAT` unsmoothed **$\sigma^0$** (`20 m` point buffer), whereas live OpenFarm uses Planetary Computer RTC **$\gamma^0$** with `3x3` Lee speckle filtering across field polygons. Never feed $\gamma^0$ directly into $\sigma^0$ encoders.
2. **Genuine Historical Sequences Required:** Live inference must supply chronological pre-reference sequences `[date, channels]` matching exact channels/units (`S1`: `vv_db, vh_db, rvi` in `45d`; `S2`: `ndvi, ndmi, bsi` in `45d`; `Landsat`: `lst_c, ndvi` in `60d` with `lst_c < -5.0 C` masked per-channel).
3. **Weather & Terrain Alignment:** Static `44`-feature branch (`D05`–`D07`) requires `open_meteo_era5_land_archive` (`weather_features.py` depth `0-7/7-28/28-100 cm`, NOT `weather.py` IFS forecast aliases; recalibrate/guard `-0.900 mm/day` GEE-vs-Open-Meteo ET0 offset) and `MERIT Hydro` compatible `ter_twi_mean` rather than local 3x3 km D8 proxy.
4. **Preprocessing & Masking Parity:** Sequence normalization stats (`seq_mean`, `seq_std`), `y_mean/y_std`, `static_transformer.joblib`, `ContinuousTimeEncoding` lookback denominators (`45/45/60`), right-padding `pad_mask`, and empty-modality gating (`avail_mask`) must match `preprocessor_meta.json` identically.
