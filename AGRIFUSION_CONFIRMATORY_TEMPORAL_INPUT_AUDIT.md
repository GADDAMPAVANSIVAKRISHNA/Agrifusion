# AgriFusion Confirmatory Temporal Sequence Input Compatibility Audit

- **Dataset:** `AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet` (`948 × 22`)
- **Models Audited:** `S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean` (NO neural forward pass executed on confirmatory inputs).
- **Frozen Sequence Caps (`SENSOR_CAPS`):** `s1 = 5`, `s2 = 32`, `ls = 24`; policy = chronological ascending `(-offset_days, orig_idx)`, right-padded with `0.0`, keeping most recent `cap` observations (`parsed_steps[-cap:]`) when exceeded.

| Sensor | Lookback | Channels | Packed Shape `(N, T, 2C+1)` | Total Raw Items | Avail Sequences | Cap | Trimmed Sequences (%) | Items Dropped by Trim | Self-Contained Masking |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| Sentinel-1 | 45d | `vv_db, vh_db, rvi` | `(948, 5, 7)` | `3302` | `935` | `5` | `0` (`0.00%`) | `0` | Finite check only |
| Sentinel-2 | 45d | `ndvi, ndmi, bsi` | `(948, 32, 7)` | `8736` | `935` | `32` | `6` (`0.63%` all / `0.64%` avail) | `49` | Finite check only |
| Landsat 8/9 | 60d | `lst_c, ndvi` | `(948, 24, 5)` | `7961` | `947` | `24` | `0` (`0.00%`) | `0` | `2` steps `< -5.0 C` masked (`cmask_lst=0`, `ndvi` kept) |

- **Masked High-Altitude Winter Steps (`lst_c < -5.0 C`):** `shc_slusi_gps:2_21_shc_2023-24.89` (2024-01-28, `lst_c=-5.618 C`, `ndvi=0.0786`); `shc_slusi_gps:2_21_shc_2023-24.91` (2024-01-28, `lst_c=-5.658 C`, `ndvi=0.0767`)
- **Static + Sequence Fusion Integrity:** `sample_uid` sorted identically (`static`: `(948, 48)` `float32`); independent NumPy reimplementation matches `pack_sequences_from_df` + `TemporalFoldPreprocessor` / `MultitaskFoldPreprocessor` to `0.0` max abs diff.
