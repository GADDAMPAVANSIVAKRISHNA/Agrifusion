# Prediction Perturbation Stability & Modality Dropout Report (`n=128` Frozen Models)

**Zero targets accessed.** Quantifies sensitivity of frozen predictions to bounded input noise (`1%`, `2%`, `5%` of `train` std, physical bounds enforced, NaN preserved) and complete single-modality ablation.

## 1. Bounded Noise Perturbation (`sigma = 5%` of `train` SD)
| Model ID | Target | Mean `|Δ|` | p95 `|Δ|` | Max `|Δ|` | Bound Flips |
|---|---|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `0.098744` | `0.249064` | `0.461918` | `0` |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | `0.006295` | `0.018022` | `0.030109` | `0` |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | `0.016414` | `0.043729` | `0.123299` | `0` |
| `S7_M03` | `ph_clean` | `0.017574` | `0.081503` | `0.143954` | `0` |
| `S7_M03` | `oc_pct_clean` | `0.004024` | `0.011875` | `0.078917` | `0` |
| `S6_D01_ph_clean` | `ph_clean` | `0.045941` | `0.111197` | `0.785324` | `0` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `0.037966` | `0.093418` | `0.123586` | `0` |
| `S7_M05` | `ph_clean` | `0.02772` | `0.104895` | `0.248669` | `0` |
| `S7_M05` | `oc_pct_clean` | `0.004261` | `0.012468` | `0.05022` | `0` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `0.026719` | `0.096909` | `0.336399` | `0` |

## 2. Single-Modality Dropout Sensitivity (Satellite-Consuming Heads Only)
| Model ID | Target | Perturbation | Mean `|Δ|` | p95 `|Δ|` | Max `|Δ|` | Bound Flips |
|---|---|---|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `drop_sentinel1` | `0.120438` | `0.29781` | `0.586622` | `0` |
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `drop_sentinel2` | `0.166295` | `0.405852` | `0.774837` | `0` |
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `drop_landsat` | `0.193227` | `0.515615` | `0.919732` | `0` |
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `drop_landsat_thermal` | `0.106065` | `0.347463` | `0.472471` | `0` |
| `S7_M03` | `ph_clean` | `drop_s1_seq` | `0.054891` | `0.210079` | `0.447842` | `0` |
| `S7_M03` | `oc_pct_clean` | `drop_s1_seq` | `0.01706` | `0.040697` | `0.260875` | `0` |
| `S7_M03` | `ph_clean` | `drop_s2_seq` | `0.186825` | `0.716595` | `1.412452` | `0` |
| `S7_M03` | `oc_pct_clean` | `drop_s2_seq` | `0.032333` | `0.094824` | `0.477456` | `0` |
| `S7_M03` | `ph_clean` | `drop_ls_seq` | `0.226367` | `0.842985` | `1.347258` | `0` |
| `S7_M03` | `oc_pct_clean` | `drop_ls_seq` | `0.045228` | `0.117092` | `0.851092` | `0` |
| `S7_M03` | `ph_clean` | `drop_ls_thermal` | `0.170257` | `0.538912` | `1.105743` | `0` |
| `S7_M03` | `oc_pct_clean` | `drop_ls_thermal` | `0.036953` | `0.099885` | `0.710778` | `0` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `drop_sentinel1` | `0.090569` | `0.144281` | `0.233054` | `0` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `drop_sentinel2` | `0.097827` | `0.175804` | `0.281537` | `0` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `drop_landsat` | `0.221905` | `0.408577` | `0.513661` | `0` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `drop_landsat_thermal` | `1.216692` | `1.453356` | `1.560297` | `119` |
| `S7_M05` | `ph_clean` | `drop_s1_seq` | `0.049043` | `0.156216` | `0.363782` | `0` |
| `S7_M05` | `oc_pct_clean` | `drop_s1_seq` | `0.012964` | `0.037229` | `0.075651` | `0` |
| `S7_M05` | `ph_clean` | `drop_s2_seq` | `0.095153` | `0.275377` | `0.521217` | `0` |
| `S7_M05` | `oc_pct_clean` | `drop_s2_seq` | `0.016262` | `0.040765` | `0.109201` | `0` |
| `S7_M05` | `ph_clean` | `drop_ls_seq` | `0.107845` | `0.299737` | `0.661505` | `0` |
| `S7_M05` | `oc_pct_clean` | `drop_ls_seq` | `0.026132` | `0.091395` | `0.174717` | `0` |
| `S7_M05` | `ph_clean` | `drop_ls_thermal` | `0.120163` | `0.428526` | `0.753674` | `0` |
| `S7_M05` | `oc_pct_clean` | `drop_ls_thermal` | `0.033965` | `0.121928` | `0.355956` | `0` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `drop_s1_seq` | `0.060508` | `0.18941` | `0.339632` | `0` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `drop_s2_seq` | `0.137804` | `0.335811` | `0.464161` | `0` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `drop_ls_seq` | `0.111996` | `0.309573` | `0.973957` | `0` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `drop_ls_thermal` | `0.123199` | `0.385242` | `0.885772` | `0` |

*(Static-only 44-feature models `S6_D01_ph_clean`, `S6_D01_oc_pct_clean`, and `S5_A10_random_forest_oc_pct_clean` are cleanly marked `n_comparable=0` for satellite dropout in `AGRIFUSION_MODALITY_DROPOUT_SENSITIVITY.csv` — zero fabricated zeros.)*

### Key Scientific Finding — Ridge Thermal Fragility
- **`S1_ridge_oc_pct_clean` (`drop_landsat_thermal`):** median-imputing missing Landsat thermal features causes mean `|Δ| = 1.216692` pp (`p95 = 1.453356` pp, `max = 1.560297` pp) and flips **`119/128`** predictions below `0% OC` (physically implausible!). This directly reinforces keeping `S1_ridge_oc_pct_clean` permanently suppressed as `RESEARCH_ONLY_SUPPRESSED` / `WITHHELD_UNRELIABLE`.
- All active non-research models (`S4_opt_xgboost_ph_clean`, `S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean`) recorded **`0` physical bound flips** across all noise and single-modality dropout tests.
