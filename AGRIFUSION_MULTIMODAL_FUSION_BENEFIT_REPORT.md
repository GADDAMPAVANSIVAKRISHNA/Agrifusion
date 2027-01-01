# AgriFusion Phase 6 Step 5 — Multimodal Fusion Benefit Analysis

**Formula:** `Improvement (%) = ((Baseline_Error - Fusion_Error) / Baseline_Error) × 100` (negative values indicate fusion increased error). R² change is reported as absolute difference (`R²_fusion - R²_baseline`). Evaluated on the identical `1,500`-row external validation partition.

## Target: `ph_clean` (`pH units`)

### Algorithm: `random_forest` (Best Single=`A04`, Best Reduced=`A13`, Overall Lowest Validation MAE=`A13`)
| Comparison (`Baseline -> Target`) | Baseline MAE | Target MAE | MAE Improvement (%) | Baseline RMSE | Target RMSE | RMSE Improvement (%) | Δ R² (`Target − Base`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best Single vs Combined Optical (A06) (`A04->A06`) | `0.532414` | `0.618897` | `-16.24%` | `0.693409` | `0.790694` | `-14.03%` | `-0.176693` |
| Best Single vs All Satellites (A07) (`A04->A07`) | `0.532414` | `0.618981` | `-16.26%` | `0.693409` | `0.788440` | `-13.71%` | `-0.172338` |
| All Satellites (A07) vs Sat + Weather (A08) (`A07->A08`) | `0.618981` | `0.536387` | `+13.34%` | `0.788440` | `0.696213` | `+11.70%` | `+0.167570` |
| All Satellites (A07) vs Sat + Terrain (A09) (`A07->A09`) | `0.618981` | `0.593564` | `+4.11%` | `0.788440` | `0.759836` | `+3.63%` | `+0.054199` |
| All Satellites (A07) vs Weather + Terrain (A10) (`A07->A10`) | `0.618981` | `0.520324` | `+15.94%` | `0.788440` | `0.681604` | `+13.55%` | `+0.192202` |
| Weather + Terrain (A10) vs Full Fusion (A11) (`A10->A11`) | `0.520324` | `0.521346` | `-0.20%` | `0.681604` | `0.683360` | `-0.26%` | `-0.002934` |
| Best Single vs Full Fusion (A11) (`A04->A11`) | `0.532414` | `0.521346` | `+2.08%` | `0.693409` | `0.683360` | `+1.45%` | `+0.016930` |
| Best Reduced (A13) vs Full Fusion (A11) (`A13->A11`) | `0.518851` | `0.521346` | `-0.48%` | `0.679174` | `0.683360` | `-0.62%` | `-0.006981` |
| Step 1 Median vs Full Fusion (`A11`) | `0.705625` | `0.521346` | `+26.12%` | `0.907206` | `0.683360` | `+24.67%` | `+0.435722` |
| Step 1 Ridge (`126` feats) vs Full Fusion (`A11`) | `0.581682` | `0.521346` | `+10.37%` | `0.756291` | `0.683360` | `+9.64%` | `+0.128492` |

### Algorithm: `xgboost` (Best Single=`A04`, Best Reduced=`A12`, Overall Lowest Validation MAE=`A11`)
| Comparison (`Baseline -> Target`) | Baseline MAE | Target MAE | MAE Improvement (%) | Baseline RMSE | Target RMSE | RMSE Improvement (%) | Δ R² (`Target − Base`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best Single vs Combined Optical (A06) (`A04->A06`) | `0.532999` | `0.623176` | `-16.92%` | `0.697335` | `0.802955` | `-15.15%` | `-0.193924` |
| Best Single vs All Satellites (A07) (`A04->A07`) | `0.532999` | `0.614999` | `-15.38%` | `0.697335` | `0.792752` | `-13.68%` | `-0.174000` |
| All Satellites (A07) vs Sat + Weather (A08) (`A07->A08`) | `0.614999` | `0.541783` | `+11.91%` | `0.792752` | `0.703422` | `+11.27%` | `+0.163564` |
| All Satellites (A07) vs Sat + Terrain (A09) (`A07->A09`) | `0.614999` | `0.586565` | `+4.62%` | `0.792752` | `0.755490` | `+4.70%` | `+0.070601` |
| All Satellites (A07) vs Weather + Terrain (A10) (`A07->A10`) | `0.614999` | `0.524367` | `+14.74%` | `0.792752` | `0.686249` | `+13.43%` | `+0.192770` |
| Weather + Terrain (A10) vs Full Fusion (A11) (`A10->A11`) | `0.524367` | `0.518648` | `+1.09%` | `0.686249` | `0.678400` | `+1.14%` | `+0.013109` |
| Best Single vs Full Fusion (A11) (`A04->A11`) | `0.532999` | `0.518648` | `+2.69%` | `0.697335` | `0.678400` | `+2.72%` | `+0.031879` |
| Best Reduced (A12) vs Full Fusion (A11) (`A12->A11`) | `0.519318` | `0.518648` | `+0.13%` | `0.679165` | `0.678400` | `+0.11%` | `+0.001272` |
| Step 1 Median vs Full Fusion (`A11`) | `0.705625` | `0.518648` | `+26.50%` | `0.907206` | `0.678400` | `+25.22%` | `+0.443988` |
| Step 1 Ridge (`126` feats) vs Full Fusion (`A11`) | `0.581682` | `0.518648` | `+10.84%` | `0.756291` | `0.678400` | `+10.30%` | `+0.136759` |

## Target: `oc_pct_clean` (`percentage points`)

### Algorithm: `random_forest` (Best Single=`A04`, Best Reduced=`A10`, Overall Lowest Validation MAE=`A10`)
| Comparison (`Baseline -> Target`) | Baseline MAE | Target MAE | MAE Improvement (%) | Baseline RMSE | Target RMSE | RMSE Improvement (%) | Δ R² (`Target − Base`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best Single vs Combined Optical (A06) (`A04->A06`) | `0.257379` | `0.284369` | `-10.49%` | `0.400035` | `0.421185` | `-5.29%` | `-0.091935` |
| Best Single vs All Satellites (A07) (`A04->A07`) | `0.257379` | `0.283502` | `-10.15%` | `0.400035` | `0.420095` | `-5.01%` | `-0.087079` |
| All Satellites (A07) vs Sat + Weather (A08) (`A07->A08`) | `0.283502` | `0.262025` | `+7.58%` | `0.420095` | `0.401138` | `+4.51%` | `+0.082403` |
| All Satellites (A07) vs Sat + Terrain (A09) (`A07->A09`) | `0.283502` | `0.267896` | `+5.50%` | `0.420095` | `0.403752` | `+3.89%` | `+0.071266` |
| All Satellites (A07) vs Weather + Terrain (A10) (`A07->A10`) | `0.283502` | `0.256061` | `+9.68%` | `0.420095` | `0.395384` | `+5.88%` | `+0.106662` |
| Weather + Terrain (A10) vs Full Fusion (A11) (`A10->A11`) | `0.256061` | `0.259780` | `-1.45%` | `0.395384` | `0.397158` | `-0.45%` | `-0.007442` |
| Best Single vs Full Fusion (A11) (`A04->A11`) | `0.257379` | `0.259780` | `-0.93%` | `0.400035` | `0.397158` | `+0.72%` | `+0.012141` |
| Best Reduced (A10) vs Full Fusion (A11) (`A10->A11`) | `0.256061` | `0.259780` | `-1.45%` | `0.395384` | `0.397158` | `-0.45%` | `-0.007442` |
| Step 1 Median vs Full Fusion (`A11`) | `0.271018` | `0.259780` | `+4.15%` | `0.438819` | `0.397158` | `+9.49%` | `+0.184348` |
| Step 1 Ridge (`126` feats) vs Full Fusion (`A11`) | `0.274135` | `0.259780` | `+5.24%` | `0.409557` | `0.397158` | `+3.03%` | `+0.052945` |

### Algorithm: `xgboost` (Best Single=`A04`, Best Reduced=`A12`, Overall Lowest Validation MAE=`A12`)
| Comparison (`Baseline -> Target`) | Baseline MAE | Target MAE | MAE Improvement (%) | Baseline RMSE | Target RMSE | RMSE Improvement (%) | Δ R² (`Target − Base`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best Single vs Combined Optical (A06) (`A04->A06`) | `0.259397` | `0.283651` | `-9.35%` | `0.404860` | `0.423463` | `-4.59%` | `-0.081562` |
| Best Single vs All Satellites (A07) (`A04->A07`) | `0.259397` | `0.283345` | `-9.23%` | `0.404860` | `0.420967` | `-3.98%` | `-0.070408` |
| All Satellites (A07) vs Sat + Weather (A08) (`A07->A08`) | `0.283345` | `0.259923` | `+8.27%` | `0.420967` | `0.402553` | `+4.37%` | `+0.080265` |
| All Satellites (A07) vs Sat + Terrain (A09) (`A07->A09`) | `0.283345` | `0.268806` | `+5.13%` | `0.420967` | `0.405915` | `+3.58%` | `+0.065879` |
| All Satellites (A07) vs Weather + Terrain (A10) (`A07->A10`) | `0.283345` | `0.258512` | `+8.76%` | `0.420967` | `0.400906` | `+4.77%` | `+0.087271` |
| Weather + Terrain (A10) vs Full Fusion (A11) (`A10->A11`) | `0.258512` | `0.257636` | `+0.34%` | `0.400906` | `0.398901` | `+0.50%` | `+0.008487` |
| Best Single vs Full Fusion (A11) (`A04->A11`) | `0.259397` | `0.257636` | `+0.68%` | `0.404860` | `0.398901` | `+1.47%` | `+0.025349` |
| Best Reduced (A12) vs Full Fusion (A11) (`A12->A11`) | `0.256846` | `0.257636` | `-0.31%` | `0.398469` | `0.398901` | `-0.11%` | `-0.001823` |
| Step 1 Median vs Full Fusion (`A11`) | `0.271018` | `0.257636` | `+4.94%` | `0.438819` | `0.398901` | `+9.10%` | `+0.177000` |
| Step 1 Ridge (`126` feats) vs Full Fusion (`A11`) | `0.274135` | `0.257636` | `+6.02%` | `0.409557` | `0.398901` | `+2.60%` | `+0.045597` |

