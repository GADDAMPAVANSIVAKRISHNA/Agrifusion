# AgriFusion Confirmatory Input Distribution Shift & Technical QA Report

> **Strict Target-Blind QA:** Compares extracted Phase 7 confirmatory input features (`n=948`) against Phase 5–6 development records (`train + validation`, `n=8,500`) solely to detect extraction bugs and document genuine geographic shift across unseen `50 km` blocks. Zero confirmatory target labels accessed.

- **Infinite / Non-Finite Numeric Values (`126` predictors):** `0`
- **Constant Confirmatory Predictors:** `[]`
- **Dev vs Confirmatory Feature Missingness:** Weather & terrain remain `0.0%` missing in both cohorts; Sentinel-2 clear rate in confirmatory is `98.63%` vs `98.86%` in dev due to higher share of wet humid states (Meghalaya, Andaman & Nicobar, Mizoram, West Bengal).

## Top 20 Shifted Input Predictors (`|SMD|` Confirmatory `n=948` vs Dev `n=8,500`)

| Predictor | Modality | Dev Mean ± SD | Conf Mean ± SD | Conf Min..Max | Dev Miss % | Conf Miss % | SMD | KS |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `ter_slope_deg` | `terrain` | 3.3106 ± 5.3241 | 6.9721 ± 7.837 | [0.0, 47.15] | 0.0% | 0.0% | 0.547 | 0.284 |
| `ter_tri_m` | `terrain` | 4.2454 ± 6.7514 | 8.9226 ± 10.0513 | [0.0, 76.46] | 0.0% | 0.0% | 0.546 | 0.299 |
| `ter_twi_mean` | `terrain` | 9.1819 ± 1.7925 | 8.3058 ± 1.8821 | [4.86, 17.92] | 0.0% | 0.0% | -0.477 | 0.254 |
| `ls_blue_mean` | `landsat` | 0.0582 ± 0.0427 | 0.0993 ± 0.1807 | [0.0, 0.9153] | 1.05% | 0.21% | 0.313 | 0.122 |
| `ls_clear_scene_count_60d` | `landsat` | 7.0206 ± 4.1832 | 8.3977 ± 4.6444 | [0.0, 21.0] | 0.0% | 0.0% | 0.312 | 0.194 |
| `ls_lst_temporal_min_c` | `landsat` | 29.0215 ± 10.1982 | 25.6863 ± 11.3116 | [-5.658, 54.163] | 1.12% | 1.69% | -0.31 | 0.26 |
| `ls_nir_mean` | `landsat` | 0.2648 ± 0.0675 | 0.3001 ± 0.1466 | [0.0, 0.958] | 1.02% | 0.11% | 0.309 | 0.088 |
| `ls_green_mean` | `landsat` | 0.0978 ± 0.0447 | 0.1355 ± 0.1714 | [0.0115, 0.9064] | 1.02% | 0.11% | 0.301 | 0.14 |
| `wx_90d_heat_days_gt35c` | `weather` | 21.5631 ± 27.7132 | 13.9061 ± 24.049 | [0.0, 79.0] | 0.0% | 0.0% | -0.295 | 0.198 |
| `s1_vh_temporal_min_db` | `sentinel1` | -18.9637 ± 3.4307 | -17.9213 ± 3.8627 | [-37.7687, -4.0082] | 0.92% | 1.37% | 0.285 | 0.183 |
| `wx_90d_temp_mean_c` | `weather` | 23.6542 ± 6.4807 | 21.3059 ± 9.6745 | [-18.747, 32.794] | 0.0% | 0.21% | -0.285 | 0.161 |
| `ls_lst_observation_count` | `landsat` | 7.0153 ± 4.1883 | 8.2848 ± 4.7535 | [0.0, 21.0] | 0.0% | 0.0% | 0.283 | 0.194 |
| `wx_30d_rh_mean_pct` | `weather` | 56.7887 ± 16.7981 | 61.2831 ± 15.9162 | [22.72, 88.621] | 0.0% | 0.21% | 0.275 | 0.253 |
| `s1_vh_temporal_median_db` | `sentinel1` | -17.3943 ± 3.0205 | -16.5028 ± 3.4762 | [-32.5339, -2.6806] | 0.92% | 1.37% | 0.274 | 0.19 |
| `ls_bsi_mean` | `landsat` | 0.0094 ± 0.1485 | -0.032 ± 0.158 | [-0.6042, 0.2372] | 1.05% | 0.21% | -0.27 | 0.161 |
| `s2_ndmi_mean_45d` | `sentinel2` | 0.025 ± 0.1591 | 0.0706 ± 0.1806 | [-0.3829, 0.8318] | 1.14% | 1.37% | 0.268 | 0.129 |
| `s2_ndmi_temporal_mean` | `sentinel2` | 0.025 ± 0.1591 | 0.0706 ± 0.1806 | [-0.3829, 0.8318] | 1.14% | 1.37% | 0.268 | 0.129 |
| `wx_30d_vpd_mean_kpa` | `weather` | 1.588 ± 1.0026 | 1.3233 ± 0.9757 | [0.041, 4.598] | 0.0% | 0.21% | -0.268 | 0.232 |
| `s1_vh_temporal_mean_db` | `sentinel1` | -17.4058 ± 2.993 | -16.5426 ± 3.5092 | [-33.4904, -2.3275] | 0.92% | 1.37% | 0.265 | 0.199 |
| `ter_northness` | `terrain` | -0.0014 ± 0.4837 | -0.1333 ± 0.5287 | [-0.991, 1.0] | 0.0% | 0.0% | -0.26 | 0.125 |
