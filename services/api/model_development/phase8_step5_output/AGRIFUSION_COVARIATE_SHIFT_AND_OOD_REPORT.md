# Covariate Shift (`train n=7,000` vs `val n=1,500`) & Multi-Method OOD Report

## 1. Per-Modality Shift Summary (Target-Free KS, PSI, SMD)
| Modality | Features | Mean PSI | Max PSI | Max KS | Max SMD | Minor | Major |
|---|---:|---:|---:|---:|---:|---:|---:|
| `landsat` | `25` | `0.04743` | `0.1091` | `0.14008` | `0.32538` | `10` | `4` |
| `sentinel1` | `24` | `0.02347` | `0.0837` | `0.11276` | `0.27332` | `8` | `2` |
| `sentinel2` | `33` | `0.03422` | `0.06552` | `0.11355` | `0.19546` | `19` | `0` |
| `terrain` | `10` | `0.066` | `0.21639` | `0.10443` | `0.28266` | `2` | `2` |
| `weather` | `34` | `0.05909` | `0.20837` | `0.14614` | `0.31555` | `15` | `4` |

## 2. Top 15 Features by Validation-vs-Train PSI
| Feature | Modality | PSI | KS | SMD | Δ Missing (pp) | Level |
|---|---|---:|---:|---:|---:|---|
| `ter_elevation_m` | `terrain` | `0.21639` | `0.10152` | `0.04723` | `0.0` | `MINOR` |
| `wx_90d_temp_mean_c` | `weather` | `0.20837` | `0.13824` | `0.28883` | `0.0` | `MAJOR` |
| `wx_90d_gdd_sum_c_days` | `weather` | `0.20439` | `0.14614` | `0.31555` | `0.0` | `MAJOR` |
| `ter_slope_deg` | `terrain` | `0.10964` | `0.10081` | `0.28266` | `0.0` | `MAJOR` |
| `ls_lst_temporal_mean_c` | `landsat` | `0.1091` | `0.1311` | `0.32139` | `0.019` | `MAJOR` |
| `ls_lst_temporal_median_c` | `landsat` | `0.10731` | `0.14008` | `0.32538` | `0.019` | `MAJOR` |
| `wx_60d_temp_mean_c` | `weather` | `0.10511` | `0.11719` | `0.24099` | `0.0` | `MINOR` |
| `ter_tri_m` | `terrain` | `0.10387` | `0.10443` | `0.27953` | `0.0` | `MAJOR` |
| `ls_lst_temporal_min_c` | `landsat` | `0.10198` | `0.12595` | `0.28867` | `0.019` | `MAJOR` |
| `ls_lst_temporal_max_c` | `landsat` | `0.09876` | `0.13122` | `0.28033` | `0.019` | `MAJOR` |
| `wx_30d_wind_max_mean_kmh` | `weather` | `0.09159` | `0.1219` | `0.24286` | `0.0` | `MINOR` |
| `wx_et0_30d_minus_90d_mm` | `weather` | `0.08449` | `0.11976` | `0.26187` | `0.0` | `MAJOR` |
| `s1_days_before_ref` | `sentinel1` | `0.0837` | `0.10563` | `0.25699` | `1.071` | `MAJOR` |
| `wx_90d_soil_moisture_28_100cm` | `weather` | `0.08362` | `0.07548` | `0.04969` | `0.0` | `STABLE` |
| `wx_water_balance_30d_minus_90d_mm` | `weather` | `0.07988` | `0.12848` | `0.20036` | `0.0` | `MINOR` |

## 3. Model-Scoped Multi-Method OOD Screening (`validation n=1,500`)
| Scope | Any Multi-Method | Legacy Univariate Union | `|z|>5` | Mahalanobis > `p99` | PCA Recon > `p99` | Outside India BBox |
|---|---:|---:|---:|---:|---:|---:|
| `126_full` | `152` (10.13%) | `151` (10.07%) | `137` | `11` (0.73%) | `14` (0.93%) | `0` |
| `44_static` | `40` (2.67%) | `33` (2.2%) | `24` | `7` (0.47%) | `18` (1.2%) | `0` |

- All multivariate covariance matrices use pure-NumPy diagonal shrinkage (`alpha=0.15`) fitted strictly on `train` (`n=7,000`, target-free, clipped `±8` solely for robust covariance estimation).
- `126`-col legacy univariate union reproduced **`151/1,500` (`10.07%`)**, confirming exact agreement with the Step 3 Corrective Addendum!
- `outside_india_bbox_count = 0` using real `validate_location()`.
