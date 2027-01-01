# AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture — Final Scientific Evaluation Report

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`
- **Status:** Phase 6 Steps 1–8 & Phase 7 Steps 1–6 Complete (`0` custom research models deployed to production).
- **Authoritative Ridge Retrospective Test MAE:** **`0.2617333881241847`** (`n=1,500`, exposed `2026-12-17`).
- **Confirmatory Benchmark Status:** **PERMANENTLY EVALUATED** (`948` SHC–SLUSI sites across `59` disjoint `50 km` `EPSG:7755` blocks).

## 1. Research Objective
Evaluate whether multimodal satellite observations (Sentinel-1 SAR, Sentinel-2 optical, Landsat 8/9), historical reanalysis weather (ERA5-Land), and terrain covariates (Copernicus DEM + MERIT Hydro) improve spatial generalization for Indian topsoil **pH (`ph_clean`)** and **organic carbon (`oc_pct_clean`)** regression under strict spatial blocking and leakage controls.

## 2. Implemented Research Scope
- **Implemented & Evaluated Custom Models:** `92` saved bundles (`86` single-target + `6` dual-head multitask) = `98` prediction heads (`49` pH + `49` OC) across statistical baselines, Random Forest, XGBoost, modality ablations, 1D Temporal CNN/Transformer/Hybrid models, and multitask architectures.
- **Not Implemented / Not Evaluated:** Crop disease classification (`0` verified georeferenced India pathology labels), Available Nitrogen (N), Phosphorus (P), Potassium (K), Electrical Conductivity (EC), micronutrients, and FTW polygon IoU benchmark (`0` India ground-truth masks).

## 3. Dataset Provenance
- **India Soil Health Card (SHC / SLUSI, Google Research CC0-1.0):** `5,181,660` raw GPS records; `5,124,657` canonical records after removing `57,003` exact duplicate clones.
- **ISRIC WoSIS India:** `9,456` measured observations (`142` sites, `221` profiles, `1,192` ML horizon records), kept strictly separate from SHC and modeled SoilGrids.
- **Satellite, Weather & Terrain (Google Earth Engine project `agrifusion-513805`):** Sentinel-1 `COPERNICUS/S1_GRD_FLOAT` (`sigma0`), Sentinel-2 `COPERNICUS/S2_SR_HARMONIZED`, Landsat 8/9 Collection 2 Level-2 (`LC08/LC09`), ERA5-Land Daily Aggregated (`0.1°`), Copernicus DEM GLO-30, and MERIT Hydro.

## 4. Data Quality Assessment
- Strict deduplication, coordinate QC (district-centroid outlier exclusion), exact-day sampling date filtering (`2023–2024` cycles), and conflicting-lab exclusion reduced `5.18M` SHC rows into `10,000` dev/retrospective samples (`1,156` blocks) and `948` confirmatory samples (`59` blocks).
- Two Bay of Bengal offshore coordinate artifacts (`44.2–57.9 km` offshore, ERA5 ocean-masked) remain in `Cohort_A` (`n=948`) for pre-registration fidelity and are excluded in `Cohort_C` (`n=946`).

## 5. Multimodal Feature Extraction
- `126` approved tabular predictors (`34` weather, `10` terrain, `24` S1, `33` S2, `25` Landsat) + `44`-feature static weather+terrain subset.
- Ragged 1D temporal sequences: S1 (`45d`: `vv_db, vh_db, rvi`), S2 (`45d`: `ndvi, ndmi, bsi`), Landsat (`60d`: `lst_c, ndvi`). Zero 2D spatial image patches exist.

## 6. Spatial Dataset Splitting & 7. Data Leakage Prevention
- `50 km` `EPSG:7755` spatial blocking with `>=10.0 km` geodesic buffer and disjoint `0.1°` ERA5-Land weather cells between confirmatory and 10k research sets (`0` overlapping blocks, `0` cross-set 12-nutrient lab clones, `0` future satellite/weather observations).
- Strict two-stage confirmatory execution: Stage A predictions (`9,480` primary, `33,180` total) frozen & checksum-sealed *before* Stage B protected target access.

## 8. Traditional ML Models & 9. Advanced Temporal DL Models & 10. Multitask Architectures
- Traditional: Median, Mean, Ridge Regression (`S1`), Random Forest (`S2/S4/S5`), XGBoost (`S3/S4/S5`).
- Temporal DL (`Step 6`): Static MLPs (`D01`, `D02`), 1D Temporal CNN, Temporal Transformer, Hybrid CNN-Transformer, and modality-dropout `D05_moddrop15`.
- Multitask (`Step 7`): `M01–M05` + parameter-matched `M03_cap`. `M03` (`54,405` params, `262.5 KB`, `150.21 ms` CPU batch) uses shared 1D Temporal CNN; `M05` (`88,709` params, `405.5 KB`, `106.94 ms` CPU batch) bundles bidirectional cross-task attention + `p=0.15` modality dropout + `+34,304` extra params.

## 11. Model Selection Methodology & 12. Retrospective Evaluation
- Formal Phase 6 Step 8 selection used **development evidence only** (`5-fold spatial CV n=7,000` + `external validation n=1,500`).
- The `1,500`-row retrospective test set was exposed on `2026-12-17` during Streamlit dashboard creation; it is **not** an untouched confirmatory benchmark. Authoritative `S1_ridge_oc_pct_clean` retrospective MAE = **`0.2617333881241847`**.

| model_id | target_name | dev_cv_mae | dev_val_mae_1500 | retro_test_mae_1500 | confirmatory_cohortA_mae_948 | confirmatory_cohortA_block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- |
| S4_opt_xgboost_ph_clean | ph_clean | 0.543265 | 0.518648 | 0.480112 | 0.543347 | 0.729054 |
| S6_D01_ph_clean | ph_clean | 0.570342 | 0.545519 | 0.488652 | 0.561949 | 0.762473 |
| S6_D05_moddrop15_ph_clean | ph_clean | N/A | 0.540521 | 0.503976 | 0.567045 | 0.778523 |
| S7_M03 | ph_clean | 0.579525 | 0.534672 | 0.470312 | 0.618444 | 0.770252 |
| S7_M05 | ph_clean | 0.576112 | 0.548034 | 0.488448 | 0.552206 | 0.757910 |
| S7_M05 | oc_pct_clean | 0.274693 | 0.248365 | 0.227998 | 0.294027 | 0.334727 |
| S6_D01_oc_pct_clean | oc_pct_clean | 0.275123 | 0.243548 | 0.228229 | 0.298750 | 0.337277 |
| S7_M03 | oc_pct_clean | 0.276484 | 0.244493 | 0.225146 | 0.302750 | 0.328902 |
| S1_ridge_oc_pct_clean | oc_pct_clean | 0.295738 | 0.274135 | 0.261733 | 0.324984 | 0.401415 |
| S5_A10_random_forest_oc_pct_clean | oc_pct_clean | 0.277044 | 0.256061 | 0.238250 | 0.330880 | 0.365506 |

## 13. Independent Geographical Confirmatory Evaluation (`Cohort_A, n=948, 59 Blocks`)
### Soil pH (`ph_clean`, pH units)
| Model ID | MAE [95% CI] | MSE | RMSE [95% CI] | R² [95% CI] | Bias | Median AE | P90 AE | P95 AE | pred/obs std | Eq-Blk MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S4_opt_xgboost_ph_clean | 0.543347 [0.462813, 0.687732] | 0.460862 | 0.678868 [0.576911, 0.830093] | 0.601907 [0.257100, 0.700493] | -0.033310 | 0.453105 | 1.119419 | 1.339745 | 0.831335 | 0.729054 |
| S7_M05 | 0.552206 [0.471401, 0.670744] | 0.516743 | 0.718849 [0.622142, 0.870637] | 0.553637 [0.144043, 0.668568] | -0.126301 | 0.449769 | 1.138156 | 1.475343 | 0.996439 | 0.757910 |
| S6_D01_ph_clean | 0.561949 [0.479833, 0.717214] | 0.524301 | 0.724086 [0.618550, 0.894042] | 0.547109 [0.137969, 0.662489] | 0.057394 | 0.443884 | 1.168954 | 1.503204 | 0.811602 | 0.762473 |
| S6_D05_moddrop15_ph_clean | 0.567045 [0.475103, 0.703036] | 0.524216 | 0.724027 [0.617728, 0.870314] | 0.547182 [0.180709, 0.655045] | -0.047660 | 0.456855 | 1.173922 | 1.497191 | 0.922113 | 0.778523 |
| S7_M03 | 0.618444 [0.513106, 0.752632] | 0.633560 | 0.795965 [0.680438, 0.959506] | 0.452730 [0.064867, 0.570865] | -0.051860 | 0.485802 | 1.260737 | 1.638088 | 0.985665 | 0.770252 |

- **Numerical leader:** `S4_opt_xgboost_ph_clean` (not a statistically proven universal winner).

### Soil Organic Carbon (`oc_pct_clean`, %)
| Model ID | MAE [95% CI] | MSE | RMSE [95% CI] | R² [95% CI] | Bias | Median AE | P90 AE | P95 AE | pred/obs std | Eq-Blk MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M05 | 0.294027 [0.187965, 0.543173] | 0.293952 | 0.542173 [0.264693, 0.951628] | 0.164203 [-0.034563, 0.332276] | -0.058823 | 0.167837 | 0.557699 | 0.905584 | 0.388203 | 0.334727 |
| S6_D01_oc_pct_clean | 0.298750 [0.195427, 0.532138] | 0.281170 | 0.530255 [0.265132, 0.905845] | 0.200545 [-0.367120, 0.361779] | -0.042663 | 0.181382 | 0.570096 | 1.059089 | 0.445040 | 0.337277 |
| S7_M03 | 0.302750 [0.203386, 0.509939] | 0.274608 | 0.524030 [0.286989, 0.877332] | 0.219204 [-0.366551, 0.303613] | -0.077828 | 0.183475 | 0.655339 | 0.971171 | 0.473211 | 0.328902 |
| S1_ridge_oc_pct_clean | 0.324984 [0.212927, 0.578780] | 0.318708 | 0.564542 [0.296336, 0.971643] | 0.093814 [-0.347780, 0.185239] | 0.000108 | 0.209129 | 0.586363 | 1.010494 | 0.488456 | 0.401415 |
| S5_A10_random_forest_oc_pct_clean | 0.330880 [0.217005, 0.601475] | 0.316540 | 0.562619 [0.292886, 0.978160] | 0.099977 [-0.321263, 0.182953] | 0.013666 | 0.204696 | 0.592690 | 0.845920 | 0.349682 | 0.365506 |

- `S7_M05` achieved the lowest sample-weighted MAE (`0.294027`); `S7_M03` achieved the lowest RMSE (`0.524030`), highest R² (`0.219204`), and lowest equal-block-weighted MAE (`0.328902`). `S6_D01_oc_pct_clean` remains the formally selected primary OC model. All 5 OC R² 95% CIs include zero.

## 14. Statistical Significance & 15. Bootstrap Confidence Intervals
- Primary family (`P1–P4`): **`0/4` rejected H₀**. Secondary family (`S1, S2a, S2b, S3`): **`0/4` rejected H₀**. Exploratory family (`E1–E5`): **`1/5` rejected H₀** (`E4` sample-weighted only: `p_holm=0.012999` vs equal-block `p_holm=0.191981`).

| holm_family | comp_id | comparison_label | target_name | delta_mae_a_minus_b | ci_95_lower | ci_95_upper | raw_p_signflip | holm_adjusted_p | holm_adjusted_p_bw_perm | holm_adjusted_p_block_wilcoxon | decision_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Primary_Pooled4 | P1 | S4 Opt XGB vs S7 M03 (pH) | ph_clean | -0.075096 | -0.134560 | -0.005347 | 0.055594 | 0.222378 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P2 | S4 Opt XGB vs S6 D01 MLP (pH) | ph_clean | -0.018601 | -0.078786 | 0.039182 | 0.522748 | 1.000000 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P3 | S6 D01 MLP vs S7 M03 (OC) | oc_pct_clean | -0.003999 | -0.036922 | 0.026279 | 0.812919 | 1.000000 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P4 | S6 D01 MLP vs S5 A10 RF (OC) | oc_pct_clean | -0.032130 | -0.096113 | 0.009091 | 0.141986 | 0.425957 | 0.383562 | 0.487125 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S1 | S1 Ridge vs S6 D01 MLP (OC) | oc_pct_clean | 0.026233 | -0.017263 | 0.078550 | 0.255274 | 0.765823 | 0.376762 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2a | S7 M05 vs S7 M03 (pH head) | ph_clean | -0.066238 | -0.166182 | 0.011650 | 0.172083 | 0.688331 | 1.000000 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2b | S7 M05 vs S7 M03 (OC head) | oc_pct_clean | -0.008723 | -0.045334 | 0.037890 | 0.665133 | 0.765823 | 1.000000 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S3 | S6 D05 ModDrop15 vs S4 Opt XGB (pH) | ph_clean | 0.023697 | -0.028799 | 0.070732 | 0.375962 | 0.765823 | 0.614939 | 0.623573 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E1 | Exploratory: S7 M05 vs S6 D01 (OC) | oc_pct_clean | -0.004724 | -0.042122 | 0.035669 | 0.799120 | 1.000000 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E2 | Exploratory: S7 M05 vs S4 Opt XGB (pH) | ph_clean | 0.008858 | -0.104422 | 0.087315 | 0.859714 | 1.000000 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E3 | Exploratory: S7 M03 vs S5 A10 RF (OC) | oc_pct_clean | -0.028130 | -0.097818 | 0.013499 | 0.233677 | 0.701030 | 0.223978 | 0.726208 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E4 | Exploratory: S7 M05 vs S5 A10 RF (OC) | oc_pct_clean | -0.036853 | -0.075725 | -0.013844 | 0.002600 | 0.012999 | 0.191981 | 0.154359 | Statistically Significant (alpha=0.05) |
| Exploratory_Separate5 | E5 | Exploratory: S6 D05 ModDrop15 vs S7 M03 (pH) | ph_clean | -0.051399 | -0.098429 | 0.006418 | 0.113389 | 0.453555 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |

## 16. Geographic Robustness
- `471/948` (`49.68%`) samples occupy 3 blocks; excluding all 3 leaves `475` sites (`54` blocks) and raises pH MAE by `+0.055` to `+0.105` units and OC MAE by `+0.127` to `+0.174` pp. Ranking flips occur under exclusions. Nationwide uniform accuracy is **not** claimed.

| scenario_id | n_samples | n_blocks | model_id | mae | equal_block_weighted_mae | r2 | rank_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_A_all | 948 | 59 | S4_opt_xgboost_ph_clean | 0.543347 | 0.729054 | 0.601907 | 1 |
| Cohort_A_all | 948 | 59 | S7_M05 | 0.552206 | 0.757910 | 0.553637 | 2 |
| Cohort_A_all | 948 | 59 | S6_D01_ph_clean | 0.561949 | 0.762473 | 0.547109 | 3 |
| Cohort_A_all | 948 | 59 | S6_D05_moddrop15_ph_clean | 0.567045 | 0.778523 | 0.547182 | 4 |
| Cohort_A_all | 948 | 59 | S7_M03 | 0.618444 | 0.770252 | 0.452730 | 5 |
| Cohort_C_land | 946 | 57 | S4_opt_xgboost_ph_clean | 0.542717 | 0.725101 | 0.603048 | 1 |
| Cohort_C_land | 946 | 57 | S7_M05 | 0.550501 | 0.736828 | 0.557444 | 2 |
| Cohort_C_land | 946 | 57 | S6_D01_ph_clean | 0.561025 | 0.754184 | 0.549238 | 3 |
| Cohort_C_land | 946 | 57 | S6_D05_moddrop15_ph_clean | 0.566175 | 0.771510 | 0.549435 | 4 |
| Cohort_C_land | 946 | 57 | S7_M03 | 0.616243 | 0.739063 | 0.458054 | 5 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S4_opt_xgboost_ph_clean | 0.586654 | 0.731501 | 0.554994 | 2 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S7_M05 | 0.581219 | 0.742353 | 0.520265 | 1 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S6_D01_ph_clean | 0.590891 | 0.759769 | 0.517842 | 3 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S6_D05_moddrop15_ph_clean | 0.617796 | 0.778869 | 0.494853 | 4 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S7_M03 | 0.670983 | 0.745172 | 0.395847 | 5 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S4_opt_xgboost_ph_clean | 0.570589 | 0.730663 | 0.528998 | 2 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S7_M05 | 0.548230 | 0.739968 | 0.506981 | 1 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S6_D01_ph_clean | 0.603002 | 0.761104 | 0.454295 | 4 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S6_D05_moddrop15_ph_clean | 0.579621 | 0.776289 | 0.478912 | 3 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S7_M03 | 0.615106 | 0.741163 | 0.396062 | 5 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S4_opt_xgboost_ph_clean | 0.527878 | 0.726424 | 0.576513 | 1 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S7_M05 | 0.576042 | 0.743484 | 0.482822 | 4 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S6_D01_ph_clean | 0.554673 | 0.756805 | 0.507026 | 2 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S6_D05_moddrop15_ph_clean | 0.555916 | 0.773840 | 0.521066 | 3 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S7_M03 | 0.599006 | 0.739010 | 0.438193 | 5 |
| Excl_All_Top3_Rem475 | 475 | 54 | S4_opt_xgboost_ph_clean | 0.632399 | 0.738878 | 0.378536 | 1 |
| Excl_All_Top3_Rem475 | 475 | 54 | S7_M05 | 0.640474 | 0.752715 | 0.310294 | 2 |
| Excl_All_Top3_Rem475 | 475 | 54 | S6_D01_ph_clean | 0.666250 | 0.769871 | 0.296028 | 4 |
| Excl_All_Top3_Rem475 | 475 | 54 | S6_D05_moddrop15_ph_clean | 0.652495 | 0.786513 | 0.321295 | 3 |
| Excl_All_Top3_Rem475 | 475 | 54 | S7_M03 | 0.671425 | 0.747520 | 0.256060 | 5 |

## 17. Spatial Residual Autocorrelation (Moran's I)
| scale | target_name | model_id | n | moran_i | expected_i | z_normal_approx | perm_p_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample_level | ph_clean | S4_opt_xgboost_ph_clean | 946 | 0.612710 | -0.001058 | 35.415983 | 0.001000 |
| block_centroid_level | ph_clean | S4_opt_xgboost_ph_clean | 57 | 0.159657 | -0.017857 | 2.592890 | 0.014000 |
| sample_level | ph_clean | S7_M05 | 946 | 0.562539 | -0.001058 | 32.520940 | 0.001000 |
| block_centroid_level | ph_clean | S7_M05 | 57 | 0.190104 | -0.017857 | 3.037606 | 0.004000 |
| sample_level | ph_clean | S6_D01_ph_clean | 946 | 0.617338 | -0.001058 | 35.683012 | 0.001000 |
| block_centroid_level | ph_clean | S6_D01_ph_clean | 57 | 0.241315 | -0.017857 | 3.785636 | 0.001000 |
| sample_level | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.587649 | -0.001058 | 33.969886 | 0.001000 |
| block_centroid_level | ph_clean | S6_D05_moddrop15_ph_clean | 57 | 0.244248 | -0.017857 | 3.828473 | 0.001000 |
| sample_level | ph_clean | S7_M03 | 946 | 0.639167 | -0.001058 | 36.942566 | 0.001000 |
| block_centroid_level | ph_clean | S7_M03 | 57 | 0.250551 | -0.017857 | 3.920540 | 0.001000 |
| sample_level | oc_pct_clean | S7_M05 | 946 | 0.775911 | -0.001058 | 44.833075 | 0.001000 |
| block_centroid_level | oc_pct_clean | S7_M05 | 57 | 0.116331 | -0.017857 | 1.960032 | 0.034000 |
| sample_level | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0.757598 | -0.001058 | 43.776340 | 0.001000 |
| block_centroid_level | oc_pct_clean | S6_D01_oc_pct_clean | 57 | 0.109764 | -0.017857 | 1.864109 | 0.046000 |
| sample_level | oc_pct_clean | S7_M03 | 946 | 0.718191 | -0.001058 | 41.502483 | 0.001000 |
| block_centroid_level | oc_pct_clean | S7_M03 | 57 | 0.116686 | -0.017857 | 1.965226 | 0.039000 |
| sample_level | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0.775605 | -0.001058 | 44.815404 | 0.001000 |
| block_centroid_level | oc_pct_clean | S1_ridge_oc_pct_clean | 57 | 0.164384 | -0.017857 | 2.661924 | 0.011000 |
| sample_level | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0.808619 | -0.001058 | 46.720413 | 0.001000 |
| block_centroid_level | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 57 | 0.174100 | -0.017857 | 2.803843 | 0.011000 |

- Alternative block-centroid `k=8` inverse-distance weights were non-significant (`p=0.092–0.401`).

## 18. Temporal Sensitivity & 19. Missing-Modality Robustness
- Shifted `[d-90, d-1]` weather and Day-0-excluded sequences changed MAE minimally on matched `Cohort_C_946` and `NoDay0Sat_Land_634` (`312` land sites retain Day-0 spectral summaries in 126-predictor models). Temporal p-values are **nominal/unadjusted exploratory**.
- On genuine missing-satellite land sites (`n=27`), dropout-regularized `S6_D05_moddrop15_ph_clean` (`0.725869`) and `S7_M05` (`0.728680`) degraded far less than `S7_M03` (`0.829014`).

## 20. Scientific Limitations
- Dominant-block concentration: 471/948 (49.68%) confirmatory sites lie in 3 of 59 spatial blocks; sample-weighted estimates strongly reflect dense clusters.
- Residual spatial autocorrelation: significant positive Moran's I persists across all 10 heads at primary sample level (pH 0.5625–0.6392, OC 0.7182–0.8086, p=0.001) and block-centroid k=6 NN (p=0.001–0.046), whereas alternative block-centroid k=8 inverse-distance weights were non-significant (p=0.092–0.401).
- Inconclusive primary/secondary hypothesis tests: 0/4 primary and 0/4 secondary Holm-adjusted tests rejected H0; non-significance does NOT prove equivalence.
- Exploratory E4 caveat: S7_M05 vs S5_A10_RF OC rejected H0 under sample weighting (p_holm=0.012999) only; equal-block-weighted p_holm=0.191981 and block-Wilcoxon p_holm=0.154359.
- OC predictability & dispersion collapse: all 5 OC R² 95% CIs include zero; pred_std/obs_std collapses to 0.3497–0.4885, with systematic High-OC underprediction (>0.75% bias -0.2584 to -0.3592; >=1.00% bias -0.8027 to -0.8814) and Low-OC overprediction (<0.40% bias +0.3108 to +0.4445).
- Unclipped Ridge negatives: S1_ridge_oc_pct_clean produced 2 physically impossible negative OC predictions (1 land, 1 offshore, both |z|>5 OOD; range [-0.9625%, -0.8691%]).
- Extreme pH tail bias: Acidic (<6.0) pH overpredicted (+0.1349 to +0.5533) and Alkaline (>7.5) pH underpredicted (-0.5009 to -0.5292).
- Temporal spectral limitation: 312/946 terrestrial sites retain Day-0 single-scene spectral summaries in 126-predictor models; 634 sites are strictly pre-Day-0 across all 126 predictors. Temporal sensitivity p-values are unadjusted nominal/exploratory.
- Two offshore coordinate artifacts (Bay of Bengal, 44.2–57.9 km offshore, ERA5 ocean-masked) remain in Cohort A for strict pre-registration fidelity and are excluded in Cohort C.
- No calibrated field-level prediction intervals: bootstrap CIs measure population metric uncertainty, NOT individual farmer field prediction intervals. Confirmatory labels must not be repurposed for calibration.
- Point-to-polygon covariate gap & training-to-inference schema divergence (sigma0 vs gamma0 SAR, GEE vs Open-Meteo ET0 -0.900 mm/day, MERIT Hydro vs 3x3 km D8 TWI, missing S2/LS sequences).
- No uniform nationwide generalization claim: 20 represented states/UTs include small samples (n=1–16 in several states); 0 custom research models deployed to production.
- Unmodeled scope: Crop Disease Detection, Available N, P, K, EC, Micronutrients, and FTW segmentation benchmark remain Not Evaluated.

## 21. Research Conclusions
Genuine spatial generalization is demonstrated for Soil pH (`S4_opt_xgboost_ph_clean` R² `0.601907`, MAE `0.543347`), whereas Soil Organic Carbon remains experimental with severe dispersion collapse and high-OC underprediction. Clustered confirmatory hypothesis tests (`0/4` primary, `0/4` secondary) remain inconclusive rather than proving model equivalence. Zero custom research models are deployed to production.

## 22. Future Work (Phase 8 & Beyond)
1. Implement Phase 8 training-to-inference feature adapters (weather archive path, ET0 bias guard, MERIT Hydro TWI, SAR `sigma0`/`gamma0` resolution, S2/Landsat sequence store).
2. Perform point-to-polygon spatial support validation on live smallholder fields (`Field 11`, `Field 43`).
3. Collect an **independent** calibration dataset for conformal/quantile field-level prediction intervals (never repurpose the evaluated 948 confirmatory sites).
4. Expand balanced geographic sampling across underrepresented Indian states and collect verified crop pathology / fertilizer-management labels before modeling disease, N, P, K, or EC.
