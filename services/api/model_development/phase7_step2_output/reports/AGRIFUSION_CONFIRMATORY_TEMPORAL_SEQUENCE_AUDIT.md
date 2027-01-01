# AgriFusion Confirmatory Genuine Temporal Sequence Audit

- **Sequence Dataset:** `AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet` (`948` rows × `22` cols, `spatial_image_patches_available = 0`).
- **Temporal Cutoff Compliance:** `0` future sequence items (`offset_days < 0` or `obs_date > sample_date`).

| Sensor | Lookback | Channels | Confirmatory Avail (`n=948`) | Confirmatory Mean / Med / Max Len | Dev (`n=8,500`) Mean / Med / Max Len | Total Steps | Day-0 (`offset=0`) Items |
|---|---:|---|---:|---:|---:|---:|---:|
| Sentinel-1 SAR | 45d | `vv_db, vh_db, rvi` | `935` (`98.63%`) | `3.532` / `4.0` / `4` | `3.584` / `4.0` / `5` | `3302` | `151` (151 rows) |
| Sentinel-2 L2A | 45d | `ndvi, ndmi, bsi` | `935` (`98.63%`) | `9.343` / `7.0` / `63` | `8.76` / `7.0` / `99` | `8736` | `161` (111 rows) |
| Landsat 8/9 C2 | 60d | `lst_c, ndvi` | `947` (`99.89%`) | `8.407` / `8.0` / `21` | `7.093` / `6.0` / `24` | `7961` | `107` (85 rows) |

- **Same-Day Acquisition Transparency:** Day-0 acquisitions occur strictly under the frozen Phase 5 inclusive `obs_date <= sample_date` policy and are explicitly flagged with `same_day_calendar_cutoff_risk` in Step 3.
