# AgriFusion Confirmatory Input Distribution Shift & Applicability Audit (Section 15)

- **Comparison:** Confirmatory Cohort A (`n=948`) vs Phase 5–6 Development Set (`n=8,500`, `train + validation`). Zero target values used.
- **Confirmed Top `|SMD|` Shifts:** `ter_slope_deg` (`0.5463`), `ter_tri_m` (`0.5461`), `ter_twi_mean` (`-0.4766`), `ls_blue_mean` (`0.3129`), `ls_lst_temporal_min_c` (`-0.3096`).
- **Training-Range Exceedances:** `62 / 125` numeric predictors have at least one confirmatory sample outside development `[min, max]`. At the sample level: **`86 / 948`** (`9.07%`) exceed at least one dev `[min, max]` bound (`67` on Wx+Ter predictors), and **`182 / 948`** (`19.2%`) exhibit at least one predictor with `|z| > 5.0` vs dev mean/SD (`116` on 43 Wx+Ter static cols).
- **Driver:** Unseen spatial blocks shift toward steeper humid hill/island terrain (Meghalaya `17.7%`, Andaman & Nicobar `8.1%`, Mizoram `3.0%`, Himachal `5.6%`) compared with alluvial/peninsular dev blocks.
- **Descriptive-Only Policy:** Flagged transparently in `AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet` (`ood_125_range_exceed_count`, `ood_max_abs_z_125`, `ood_flag_z_gt5`); NO samples removed and NO domain adaptation or model recalibration applied.

## Top 10 Input Feature Shifts

| Predictor | Modality | Dev Mean ± SD | Conf Mean ± SD | SMD | KS | Outside Dev [min,max] |
|---|---|---:|---:|---:|---:|---:|
| `ter_slope_deg` | `terrain` | 3.3106 ± 5.3245 | 6.9721 ± 7.8412 | 0.5463 | 0.2841 | 0 |
| `ter_tri_m` | `terrain` | 4.2454 ± 6.7518 | 8.9226 ± 10.0566 | 0.5461 | 0.2987 | 1 |
| `ter_twi_mean` | `terrain` | 9.1819 ± 1.7926 | 8.3058 ± 1.8831 | -0.4766 | 0.2535 | 0 |
| `ls_blue_mean` | `landsat` | 0.0582 ± 0.0427 | 0.0993 ± 0.1808 | 0.3129 | 0.1220 | 0 |
| `ls_clear_scene_count_60d` | `landsat` | 7.0206 ± 4.1835 | 8.3977 ± 4.6469 | 0.3115 | 0.1937 | 0 |
| `ls_lst_temporal_min_c` | `landsat` | 29.0215 ± 10.1988 | 25.6863 ± 11.3177 | -0.3096 | 0.2596 | 0 |
| `ls_nir_mean` | `landsat` | 0.2648 ± 0.0675 | 0.3001 ± 0.1467 | 0.3090 | 0.0876 | 10 |
| `ls_green_mean` | `landsat` | 0.0978 ± 0.0447 | 0.1355 ± 0.1715 | 0.3004 | 0.1401 | 3 |
| `wx_90d_heat_days_gt35c` | `weather` | 21.5631 ± 27.7148 | 13.9061 ± 24.0617 | -0.2950 | 0.1981 | 0 |
| `s1_vh_temporal_min_db` | `sentinel1` | -18.9637 ± 3.4309 | -17.9213 ± 3.8647 | 0.2853 | 0.1826 | 0 |
