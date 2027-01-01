# AgriFusion Phase 6 Step 5 — Leave-One-Modality-Out (LOMO) Analysis

**Definition:** `Removal Effect = MAE_without_modality - MAE_full_fusion (A11)`. Positive values (`> 0`) indicate removing the modality increased prediction error (the modality provided conditional predictive value under the frozen model). Negative values (`< 0`) indicate removing the modality reduced validation error. These represent conditional predictive associations under frozen Step 4 hyperparameters and do not imply causal soil mechanisms.

## Target: `ph_clean` (`pH units`)

### Algorithm: `random_forest` (Full Fusion A11 Ref: MAE=`0.521346`, RMSE=`0.683360`, R²=`0.428509`, CV MAE=`0.561772`)
| LOMO Config | Removed Modality | Predictors | Val MAE (`Δ MAE`) | Rel MAE Δ (%) | Δ RMSE | Δ R² | Δ Bias | Δ CV MAE | Compute Δ (s) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A12` | Sentinel-1 SAR | 102 | `0.520148` (`-0.001198`) | `-0.23%` | `-0.001585` | `+0.002649` | `+0.002545` | `-0.003435` | `-262.9s` |
| `A13` | Sentinel-2 Optical | 93 | `0.518851` (`-0.002495`) | `-0.48%` | `-0.004186` | `+0.006981` | `+0.001731` | `-0.002203` | `-273.3s` |
| `A14` | Landsat 8/9 C2 L2 | 101 | `0.524217` (`+0.002871`) | `+0.55%` | `+0.003019` | `-0.005061` | `-0.001594` | `-0.001038` | `-267.6s` |
| `A15` | Historical Weather (alias of A09) | 92 | `0.593564` (`+0.072217`) | `+13.85%` | `+0.076476` | `-0.135070` | `-0.053305` | `+0.112671` | `-271.2s` |
| `A16` | Terrain DEM/MERIT (alias of A08) | 116 | `0.536387` (`+0.015041`) | `+2.89%` | `+0.012852` | `-0.021699` | `-0.004830` | `-0.010786` | `-245.3s` |

### Algorithm: `xgboost` (Full Fusion A11 Ref: MAE=`0.518648`, RMSE=`0.678400`, R²=`0.436776`, CV MAE=`0.543265`)
| LOMO Config | Removed Modality | Predictors | Val MAE (`Δ MAE`) | Rel MAE Δ (%) | Δ RMSE | Δ R² | Δ Bias | Δ CV MAE | Compute Δ (s) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A12` | Sentinel-1 SAR | 102 | `0.519318` (`+0.000670`) | `+0.13%` | `+0.000766` | `-0.001272` | `+0.011314` | `-0.000365` | `-36.9s` |
| `A13` | Sentinel-2 Optical | 93 | `0.521083` (`+0.002435`) | `+0.47%` | `+0.000481` | `-0.000798` | `+0.004117` | `+0.000462` | `-48.8s` |
| `A14` | Landsat 8/9 C2 L2 | 101 | `0.525595` (`+0.006947`) | `+1.34%` | `+0.011822` | `-0.019801` | `+0.003326` | `+0.004820` | `-37.0s` |
| `A15` | Historical Weather (alias of A09) | 92 | `0.586565` (`+0.067917`) | `+13.10%` | `+0.077091` | `-0.135278` | `-0.041532` | `+0.117174` | `-27.0s` |
| `A16` | Terrain DEM/MERIT (alias of A08) | 116 | `0.541783` (`+0.023135`) | `+4.46%` | `+0.025022` | `-0.042315` | `-0.014160` | `+0.004335` | `+1290.9s` |

## Target: `oc_pct_clean` (`percentage points`)

### Algorithm: `random_forest` (Full Fusion A11 Ref: MAE=`0.259780`, RMSE=`0.397158`, R²=`0.165101`, CV MAE=`0.277903`)
| LOMO Config | Removed Modality | Predictors | Val MAE (`Δ MAE`) | Rel MAE Δ (%) | Δ RMSE | Δ R² | Δ Bias | Δ CV MAE | Compute Δ (s) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A12` | Sentinel-1 SAR | 102 | `0.259017` (`-0.000763`) | `-0.29%` | `-0.001102` | `+0.004625` | `-0.001530` | `-0.000857` | `-4.4s` |
| `A13` | Sentinel-2 Optical | 93 | `0.258709` (`-0.001071`) | `-0.41%` | `-0.000112` | `+0.000472` | `-0.002377` | `-0.000374` | `-7.8s` |
| `A14` | Landsat 8/9 C2 L2 | 101 | `0.258948` (`-0.000832`) | `-0.32%` | `-0.000773` | `+0.003248` | `-0.002387` | `-0.000462` | `-3.4s` |
| `A15` | Historical Weather (alias of A09) | 92 | `0.267896` (`+0.008116`) | `+3.12%` | `+0.006594` | `-0.027954` | `+0.001711` | `+0.003886` | `-8.1s` |
| `A16` | Terrain DEM/MERIT (alias of A08) | 116 | `0.262025` (`+0.002245`) | `+0.86%` | `+0.003980` | `-0.016817` | `+0.005887` | `+0.002347` | `-0.3s` |

### Algorithm: `xgboost` (Full Fusion A11 Ref: MAE=`0.257636`, RMSE=`0.398901`, R²=`0.157753`, CV MAE=`0.277313`)
| LOMO Config | Removed Modality | Predictors | Val MAE (`Δ MAE`) | Rel MAE Δ (%) | Δ RMSE | Δ R² | Δ Bias | Δ CV MAE | Compute Δ (s) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A12` | Sentinel-1 SAR | 102 | `0.256846` (`-0.000789`) | `-0.31%` | `-0.000432` | `+0.001823` | `-0.001790` | `-0.000298` | `-6.7s` |
| `A13` | Sentinel-2 Optical | 93 | `0.257521` (`-0.000115`) | `-0.04%` | `-0.000535` | `+0.002258` | `+0.000376` | `+0.001220` | `-14.6s` |
| `A14` | Landsat 8/9 C2 L2 | 101 | `0.257698` (`+0.000063`) | `+0.02%` | `-0.000923` | `+0.003894` | `+0.001015` | `-0.000296` | `-5.9s` |
| `A15` | Historical Weather (alias of A09) | 92 | `0.268806` (`+0.011170`) | `+4.34%` | `+0.007014` | `-0.029879` | `+0.003786` | `+0.004753` | `-8.2s` |
| `A16` | Terrain DEM/MERIT (alias of A08) | 116 | `0.259923` (`+0.002287`) | `+0.89%` | `+0.003652` | `-0.015493` | `+0.003428` | `+0.003403` | `+3.0s` |

