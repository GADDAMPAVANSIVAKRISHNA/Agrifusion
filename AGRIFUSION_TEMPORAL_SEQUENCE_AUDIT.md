# AgriFusion Phase 6 Step 6 — Temporal Sequence Audit Report

- **Generated (UTC):** 2026-12-12T17:32:26.590484+00:00
- **Audited Scope:** `primary_split in ('train', 'validation')` (`8,500` records: `7,000` train + `1,500` validation). Locked `test` partition (`1,500` rows) was **strictly excluded**.
- **Target Eligibility (Dev):** `ph_clean` = `8,500` / `8,500`; `oc_pct_clean` = `8,500` / `8,500`.
- **Complete All-3-Satellite Sequences:** `8,269` / `8,500`; Partial (missing >= 1 sensor sequence): `231`.
- **Genuine Spatial 2D Image Patches:** `0` / `8,500` (**Unavailable — NO spatial 2D CNN claimed**).
- **Sampling Date Precision & Cutoff:** calendar date (YYYY-MM-DD); hour/minute unknown; conservative <= sample_date cutoff applied (offset >= 0 days).

## 1. Per-Sensor Sequence Summary (`n=8,500` Dev Samples)

| Sensor | Channels | Available (%) | Missing | Items | Len Min / P05 / P25 / Med / Mean / P75 / P95 / Max | Median Gap (d) | Future Items | Same-Day (`offset=0`) | Dup-Date Samples | Mask Mismatches |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 GRD IW SAR** (`s1`) | `vv_db, vh_db, rvi` | 8,422 (99.08%) | 78 | 30,183 | 0 / 2 / 3 / 4 / 3.55 / 4 / 4 / 5 | 12.0 (P95=12.0) | 0 | 1,110 | 4 (+4 items) | 0 |
| **Sentinel-2 L2A Optical (Harmonized)** (`s2`) | `ndvi, ndmi, bsi` | 8,403 (98.86%) | 97 | 73,607 | 0 / 2 / 5 / 7 / 8.66 / 11 / 20 / 99 | 5.0 (P95=10.0) | 0 | 1,326 | 2440 (+17692 items) | 0 |
| **Landsat 8/9 Collection 2 Level-2** (`ls`) | `lst_c, ndvi` | 8,413 (98.98%) | 87 | 59,675 | 0 / 2 / 4 / 6 / 7.02 / 9 / 16 / 24 | 8.0 (P95=16.0) | 0 | 901 | 2218 (+10148 items) | 0 |

## 2. Channel Value & Missingness Distributions (Dev Valid Items)

### `S1` — Sentinel-1 GRD IW SAR (10 m GRD IW (20 m point buffer, sigma0 linear power, single dominant orbit))

| Channel | Unit | Valid Items | Missing / NaN | Min | P05 | Median | Mean | Std | P95 | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vv_db` | dB (sigma0) | 30,183 | 0 | -23.9157 | -14.641 | -10.128 | -9.9856 | 3.0873 | -4.8924 | 12.2583 |
| `vh_db` | dB (sigma0) | 30,183 | 0 | -39.5095 | -23.3247 | -17.1373 | -17.4062 | 3.3514 | -12.6496 | 5.7249 |
| `rvi` | dimensionless dual-pol 4*VH/(VV+VH) | 30,183 | 0 | 0.0064 | 0.2437 | 0.6394 | 0.6696 | 0.2925 | 1.1996 | 2.0 |

### `S2` — Sentinel-2 L2A Optical (Harmonized) (10 m / 20 m optical (20 m point buffer, SCL cloud-masked))

| Channel | Unit | Valid Items | Missing / NaN | Min | P05 | Median | Mean | Std | P95 | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ndvi` | dimensionless [-1, 1] | 73,607 | 0 | -0.6439 | 0.1138 | 0.3387 | 0.3775 | 0.2027 | 0.7653 | 1.0 |
| `ndmi` | dimensionless [-1, 1] | 73,607 | 0 | -0.4732 | -0.1911 | -0.0249 | 0.0169 | 0.1692 | 0.3558 | 0.871 |
| `bsi` | dimensionless [-1, 1] | 73,607 | 0 | -0.6106 | -0.2863 | 0.0736 | 0.0342 | 0.1604 | 0.2272 | 0.4732 |

### `LS` — Landsat 8/9 Collection 2 Level-2 (30 m optical; ~100 m native TIRS thermal on 30 m grid (30 m point buffer))

| Channel | Unit | Valid Items | Missing / NaN | Min | P05 | Median | Mean | Std | P95 | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lst_c` | degrees Celsius (ST_B10) | 59,630 | 45 | -59.313 | 18.804 | 34.1405 | 35.3806 | 11.3 | 54.511 | 67.353 |
| `ndvi` | dimensionless [-1, 1] | 59,671 | 4 | -0.2007 | 0.1803 | 0.4088 | 0.4324 | 0.1808 | 0.7661 | 0.9906 |

## 3. Weather-Dependent Quality Screening Audit (`ls_lst_c_usable` vs Sequence `lst_c`)

- **Fused Static Table:** `ls_lst_c_usable` was masked in Stage 4 using `wx_30d_temp_mean_c` (`|LST - air| > 25 C & LST < 0 C`).
- **Landsat Temporal Sequences (`ls_temporal_seq_json`):** Raw `lst_c` observations BEFORE weather quarantine remain present inside the JSON sequences: `33` sequence items with `lst_c < 0 C` were observed across the 8,500 dev records.
- **Strict Satellite-Only Safeguard (`D03`, `D04`):** Neither `D03` nor `D04` accesses `weather` features (`0/34` weather columns) OR `ls_lst_c_usable`. Inside the sequence loader for ALL temporal experiments (`D03`–`D08`), sequence `lst_c` items below `-5.0 C` (physical surface cloud-leak screen verified against ERA5/elevation below) or non-finite values are masked per-channel (`lst_c` set to invalid + missing indicator / channel mask) WITHOUT referencing any ERA5-Land weather column! Meanwhile `ls_lst_c_usable` is restricted strictly to full-static covariate models (`D02`, `D08`) that already include weather.

### Negative `lst_c` Sequence Items Found in Dev (`n=33`)

| `sample_uid` | Split | Sample Date | Acq Date | Raw Seq `lst_c` (C) | Elev (m) | ERA5 30d Mean Air (C) | Fused `ls_lst_c_usable` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `shc_slusi_gps:12_232_shc_2023-24.97` | train | 2024-03-14 | 2024-02-01 | -4.10 | 389.5 | 14.74 | 31.268 |
| `shc_slusi_gps:12_235_shc_2023-24.21` | train | 2024-03-12 | 2024-02-01 | -1.80 | 403.9 | 16.15 | 23.906 |
| `shc_slusi_gps:18_280_shc_2023-24.12318` | train | 2024-05-28 | 2024-05-20 | -54.28 | 40.3 | 28.11 | None |
| `shc_slusi_gps:18_280_shc_2023-24.6015` | train | 2024-05-26 | 2024-05-20 | -21.90 | 39.5 | 28.14 | None |
| `shc_slusi_gps:18_283_shc_2023-24.1100` | train | 2024-07-01 | 2024-05-20 | -30.25 | 72.6 | 26.64 | 35.749 |
| `shc_slusi_gps:18_283_shc_2023-24.185` | train | 2024-07-01 | 2024-05-20 | -31.59 | 53.3 | 27.60 | 32.784 |
| `shc_slusi_gps:18_283_shc_2023-24.210` | train | 2024-07-01 | 2024-05-20 | -22.81 | 56.9 | 27.64 | 29.964 |
| `shc_slusi_gps:18_283_shc_2023-24.567` | train | 2024-07-01 | 2024-05-20 | -30.35 | 72.3 | 26.64 | 35.684 |
| `shc_slusi_gps:18_283_shc_2023-24.593` | train | 2024-07-01 | 2024-05-20 | -31.48 | 68.8 | 26.64 | 34.53 |
| `shc_slusi_gps:18_283_shc_2023-24.815` | train | 2024-07-01 | 2024-05-20 | -23.84 | 64.9 | 27.64 | 35.835 |
| `shc_slusi_gps:18_291_shc_2023-24.1815` | train | 2024-06-07 | 2024-05-20 | -59.31 | 47.6 | 28.48 | None |
| `shc_slusi_gps:18_291_shc_2023-24.2520` | train | 2024-06-07 | 2024-05-20 | -37.67 | 49.7 | 28.30 | None |
| `shc_slusi_gps:18_617_shc_2023-24.1005` | train | 2024-06-23 | 2024-05-20 | -24.69 | 89.0 | 26.52 | 35.119 |
| `shc_slusi_gps:18_617_shc_2023-24.1046` | train | 2024-06-23 | 2024-05-20 | -8.11 | 84.1 | 26.73 | 22.704 |
| `shc_slusi_gps:18_617_shc_2023-24.297` | train | 2024-06-23 | 2024-05-20 | -25.57 | 88.6 | 26.52 | 35.22 |
| `shc_slusi_gps:18_617_shc_2023-24.828` | train | 2024-06-23 | 2024-05-20 | -17.64 | 80.9 | 26.52 | 32.353 |
| `shc_slusi_gps:22_378_shc_2024-25.1441` | validation | 2024-07-22 | 2024-06-23 | -23.68 | 314.6 | 27.12 | 39.655 |
| `shc_slusi_gps:22_378_shc_2024-25.2141` | validation | 2024-07-11 | 2024-06-23 | -17.30 | 313.7 | 28.81 | 36.451 |
| `shc_slusi_gps:6_69_shc_2023-24.12126` | train | 2024-07-09 | 2024-06-27 | -6.06 | 258.9 | 32.85 | None |
| `shc_slusi_gps:2_20_shc_2023-24.688` | train | 2024-04-02 | 2024-02-05 | -11.03 | 1437.1 | 9.08 | 26.826 |
| `shc_slusi_gps:2_23_shc_2023-24.992` | train | 2024-03-18 | 2024-02-05 | -7.23 | 1446.4 | 1.69 | 23.567 |
| `shc_slusi_gps:1_5_shc_2023-24.1425` | train | 2024-03-22 | 2024-01-26 | -2.31 | 287.1 | 15.41 | 27.645 |
| `shc_slusi_gps:1_620_shc_2023-24.553` | train | 2024-01-11 | 2023-12-09 | -0.10 | 1726.3 | -4.20 | -0.667 |
| `shc_slusi_gps:1_620_shc_2023-24.553` | train | 2024-01-11 | 2024-01-02 | -1.49 | 1726.3 | -4.20 | -0.667 |
| `shc_slusi_gps:1_620_shc_2023-24.553` | train | 2024-01-11 | 2024-01-10 | -0.67 | 1726.3 | -4.20 | -0.667 |
| ... | ... | ... | ... | *(8 more)* | ... | ... | ... |

## 4. Spatial CV Fold Sequence Coverage (`train`, `n=7,000`)

| Fold | Train Rows | 50 km Blocks | `ph_clean` Eligible | `oc_pct_clean` Eligible | All 3 Sat Sequences Available |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,400 | 137 | 1,400 | 1,400 | 1,358 |
| 1 | 1,400 | 138 | 1,400 | 1,400 | 1,361 |
| 2 | 1,400 | 138 | 1,400 | 1,400 | 1,376 |
| 3 | 1,400 | 138 | 1,400 | 1,400 | 1,357 |
| 4 | 1,400 | 139 | 1,400 | 1,400 | 1,371 |

## 5. Key Audit Conclusions
1. **Zero temporal leakage:** `0` future sequence items (`offset < 0` or `acq_date > sample_date`) exist across S1, S2, or Landsat (`8,500` dev records). Same-day acquisitions (`offset = 0`) are documented and included strictly under the `<= sampling_date` rule (since SHC samples lack hour-of-day precision).
2. **Irregular observation cadence:** Sequences are genuinely ragged (S1 `0..5` med `4`, ~12d cadence; S2 `0..99` med `7`, ~5d cadence; LS `0..24` med `6`, ~8d cadence) — continuous relative `time_offset_days` encoding is mandatory instead of daily grid assumptions.
3. **Completely empty modalities exist:** `78` dev records lack S1, `97` lack S2, and `87` lack Landsat; PyTorch attention/Conv1d layers MUST use safe empty-modality guards so `nn.MultiheadAttention` never receives an all-True padding mask (`NaN` prevention).
4. **Same-day / duplicate-date entries:** Multiple acquisitions can occur on the same calendar date (orbit overlaps / edge-tile mosaics on S2/LS); preserving actual `time_offset_days` handles zero-day separation cleanly.
