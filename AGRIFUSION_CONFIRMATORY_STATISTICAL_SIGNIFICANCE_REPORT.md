# AgriFusion Phase 7 Step 5 — Formal Paired Comparisons & Holm-Bonferroni Significance Report

> **Methodological Specification & Null-Test Disclosure:** All primary evaluations use paired `50 km` `EPSG:7755` block resampling (`1,000` registered replicates, `seed=42`, identical block draws across models preserving multiplicity). Because Phase 6's uncentered bootstrap tail (`p_uncentered`) evaluates a distribution centered at the observed effect rather than `H0: ΔMAE = 0`, Step 5 formally computes: (1) **paired block sign-flip permutation (`10,000` reps, primary valid zero-null test)**, (2) **equal-block-weighted block sign-flip permutation**, (3) **centered studentized cluster bootstrap (exact Taylor-linearized cluster-robust SE)**, and (4) **paired block-mean Wilcoxon signed-rank test**. The legacy uncentered bootstrap tail is retained solely as an audit column in `AGRIFUSION_CONFIRMATORY_PAIRED_COMPARISONS.csv`. The `3` registered secondary bundle pairs expand to `4` physical target-head tests because `S7_M05` vs `S7_M03` cannot average pH units with OC percentage points.

- **Dual Independent Holm Verification Max Abs Diff:** `0.000e+00` (`<= 1e-12`).
- **Registered Primary Family (`4` tests, α=0.05, Cohort A `n=948` / `59` blocks):** `0/4` rejected H₀.
- **Registered Secondary Family (`4` head tests from `3` bundle pairs, α=0.05, Cohort A):** `0/4` rejected H₀.
- **Separate Exploratory Family (`5` tests, α=0.05, Cohort A — NOT combined into confirmatory family):** `1/5` rejected H₀.

## 1. Cohort A (`n=948`, `59` Blocks) — Pooled Family Holm-Bonferroni Table
| holm_family | comp_id | comparison_label | target_name | delta_mae_a_minus_b | ci_95_lower | ci_95_upper | raw_p_signflip | holm_alpha_threshold | holm_adjusted_p | holm_adjusted_p_bw_perm | holm_adjusted_p_centered_boot | holm_adjusted_p_block_wilcoxon | decision_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Primary_Pooled4 | P1 | S4 Opt XGB vs S7 M03 (pH) | ph_clean | -0.075096 | -0.134560 | -0.005347 | 0.055594 | 0.012500 | 0.222378 | 1.000000 | 0.267732 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P2 | S4 Opt XGB vs S6 D01 MLP (pH) | ph_clean | -0.018601 | -0.078786 | 0.039182 | 0.522748 | 0.025000 | 1.000000 | 1.000000 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P3 | S6 D01 MLP vs S7 M03 (OC) | oc_pct_clean | -0.003999 | -0.036922 | 0.026279 | 0.812919 | 0.050000 | 1.000000 | 1.000000 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P4 | S6 D01 MLP vs S5 A10 RF (OC) | oc_pct_clean | -0.032130 | -0.096113 | 0.009091 | 0.141986 | 0.016667 | 0.425957 | 0.383562 | 0.611389 | 0.487125 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S1 | S1 Ridge vs S6 D01 MLP (OC) | oc_pct_clean | 0.026233 | -0.017263 | 0.078550 | 0.255274 | 0.016667 | 0.765823 | 0.376762 | 1.000000 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2a | S7 M05 vs S7 M03 (pH head) | ph_clean | -0.066238 | -0.166182 | 0.011650 | 0.172083 | 0.012500 | 0.688331 | 1.000000 | 1.000000 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2b | S7 M05 vs S7 M03 (OC head) | oc_pct_clean | -0.008723 | -0.045334 | 0.037890 | 0.665133 | 0.050000 | 0.765823 | 1.000000 | 1.000000 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S3 | S6 D05 ModDrop15 vs S4 Opt XGB (pH) | ph_clean | 0.023697 | -0.028799 | 0.070732 | 0.375962 | 0.025000 | 0.765823 | 0.614939 | 1.000000 | 0.623573 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E1 | Exploratory: S7 M05 vs S6 D01 (OC) | oc_pct_clean | -0.004724 | -0.042122 | 0.035669 | 0.799120 | 0.025000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E2 | Exploratory: S7 M05 vs S4 Opt XGB (pH) | ph_clean | 0.008858 | -0.104422 | 0.087315 | 0.859714 | 0.050000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E3 | Exploratory: S7 M03 vs S5 A10 RF (OC) | oc_pct_clean | -0.028130 | -0.097818 | 0.013499 | 0.233677 | 0.016667 | 0.701030 | 0.223978 | 0.857143 | 0.726208 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E4 | Exploratory: S7 M05 vs S5 A10 RF (OC) | oc_pct_clean | -0.036853 | -0.075725 | -0.013844 | 0.002600 | 0.010000 | 0.012999 | 0.191981 | 0.234765 | 0.154359 | Statistically Significant (alpha=0.05) |
| Exploratory_Separate5 | E5 | Exploratory: S6 D05 ModDrop15 vs S7 M03 (pH) | ph_clean | -0.051399 | -0.098429 | 0.006418 | 0.113389 | 0.012500 | 0.453555 | 1.000000 | 0.234765 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |

## 2. Cohort A — Per-Target Holm Families (Per Statistical Analysis Plan)
| holm_family | comp_id | target_name | delta_mae_a_minus_b | raw_p_signflip | holm_alpha_threshold | holm_adjusted_p | decision_label |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Primary_PerTarget_pH | P1 | ph_clean | -0.075096 | 0.055594 | 0.025000 | 0.111189 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_PerTarget_pH | P2 | ph_clean | -0.018601 | 0.522748 | 0.050000 | 0.522748 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_PerTarget_OC | P3 | oc_pct_clean | -0.003999 | 0.812919 | 0.050000 | 0.812919 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_PerTarget_OC | P4 | oc_pct_clean | -0.032130 | 0.141986 | 0.025000 | 0.283972 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_PerTarget_pH | S2a | ph_clean | -0.066238 | 0.172083 | 0.025000 | 0.344166 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_PerTarget_pH | S3 | ph_clean | 0.023697 | 0.375962 | 0.050000 | 0.375962 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_PerTarget_OC | S1 | oc_pct_clean | 0.026233 | 0.255274 | 0.025000 | 0.510549 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_PerTarget_OC | S2b | oc_pct_clean | -0.008723 | 0.665133 | 0.050000 | 0.665133 | Statistically Inconclusive (Cannot Reject H0) |

## 3. Cohort A Full Paired Effect Sizes, RMSE Differences & Supplementary Tests
| family_tier | comp_id | target_name | mae_a | mae_b | observed_delta_mae_a_minus_b | pct_error_reduction_b_to_a | paired_ci_95_lower | paired_ci_95_upper | observed_delta_rmse_a_minus_b | observed_bw_delta_mae | raw_p_block_signflip_perm | raw_p_bw_signflip_perm | raw_p_centered_boot_studentized | raw_p_block_wilcoxon | audit_only_legacy_uncentered_boot_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary_family | P1 | ph_clean | 0.543347 | 0.618444 | -0.075096 | 12.142770 | -0.134560 | -0.005347 | -0.117097 | -0.041198 | 0.055594 | 0.458754 | 0.066933 | 0.311811 | 0.039960 |
| primary_family | P2 | ph_clean | 0.543347 | 0.561949 | -0.018601 | 3.310112 | -0.078786 | 0.039182 | -0.045218 | -0.033419 | 0.522748 | 0.487151 | 0.521479 | 0.385385 | 0.519481 |
| primary_family | P3 | oc_pct_clean | 0.298750 | 0.302750 | -0.003999 | 1.321023 | -0.036922 | 0.026279 | 0.006224 | 0.008374 | 0.812919 | 0.493051 | 0.797203 | 0.566207 | 0.813187 |
| primary_family | P4 | oc_pct_clean | 0.298750 | 0.330880 | -0.032130 | 9.710396 | -0.096113 | 0.009091 | -0.032364 | -0.028229 | 0.141986 | 0.095890 | 0.203796 | 0.121781 | 0.151848 |
| secondary_family | S1 | oc_pct_clean | 0.324984 | 0.298750 | 0.026233 | -8.781067 | -0.017263 | 0.078550 | 0.034287 | 0.064138 | 0.255274 | 0.094191 | 0.288711 | 0.319088 | 0.221778 |
| secondary_family | S2a | ph_clean | 0.552206 | 0.618444 | -0.066238 | 10.710391 | -0.166182 | 0.011650 | -0.077116 | -0.012342 | 0.172083 | 0.775322 | 0.287712 | 0.419302 | 0.105894 |
| secondary_family | S2b | oc_pct_clean | 0.294027 | 0.302750 | -0.008723 | 2.881271 | -0.045334 | 0.037890 | 0.018143 | 0.005825 | 0.665133 | 0.657934 | 0.647353 | 0.874057 | 0.597403 |
| secondary_family | S3 | ph_clean | 0.567045 | 0.543347 | 0.023697 | -4.361317 | -0.028799 | 0.070732 | 0.045159 | 0.049469 | 0.375962 | 0.204980 | 0.358641 | 0.155893 | 0.381618 |
| exploratory_family_strictly_separate | E1 | oc_pct_clean | 0.294027 | 0.298750 | -0.004724 | 1.581134 | -0.042122 | 0.035669 | 0.011918 | -0.002549 | 0.799120 | 0.849015 | 0.809191 | 0.885965 | 0.831169 |
| exploratory_family_strictly_separate | E2 | ph_clean | 0.552206 | 0.543347 | 0.008858 | -1.630349 | -0.104422 | 0.087315 | 0.039981 | 0.028856 | 0.859714 | 0.485351 | 0.883117 | 0.623696 | 0.857143 |
| exploratory_family_strictly_separate | E3 | oc_pct_clean | 0.302750 | 0.330880 | -0.028130 | 8.501681 | -0.097818 | 0.013499 | -0.038589 | -0.036604 | 0.233677 | 0.055994 | 0.285714 | 0.181552 | 0.221778 |
| exploratory_family_strictly_separate | E4 | oc_pct_clean | 0.294027 | 0.330880 | -0.036853 | 11.137996 | -0.075725 | -0.013844 | -0.020446 | -0.030778 | 0.002600 | 0.038396 | 0.046953 | 0.030872 | 0.003996 |
| exploratory_family_strictly_separate | E5 | ph_clean | 0.567045 | 0.618444 | -0.051399 | 8.311037 | -0.098429 | 0.006418 | -0.071938 | 0.008271 | 0.113389 | 0.858214 | 0.054945 | 0.762714 | 0.089910 |

## 4. Cohort C Terrestrial Land-Only (`n=946`, `57` Blocks) — Sensitivity Confirmation
| holm_family | comp_id | target_name | delta_mae_a_minus_b | ci_95_lower | ci_95_upper | raw_p_signflip | holm_adjusted_p | holm_adjusted_p_bw_perm | decision_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Primary_Pooled4 | P1 | ph_clean | -0.073527 | -0.130845 | -0.000512 | 0.070393 | 0.281572 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P2 | ph_clean | -0.018308 | -0.075970 | 0.039915 | 0.538146 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P3 | oc_pct_clean | -0.004137 | -0.035875 | 0.028051 | 0.796020 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P4 | oc_pct_clean | -0.032382 | -0.096122 | 0.006167 | 0.145685 | 0.437056 | 0.240376 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S1 | oc_pct_clean | 0.025428 | -0.016246 | 0.077203 | 0.275172 | 0.825517 | 0.630337 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2a | ph_clean | -0.065743 | -0.167916 | 0.013868 | 0.182282 | 0.729127 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2b | oc_pct_clean | -0.008693 | -0.041547 | 0.037841 | 0.673033 | 0.825517 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S3 | ph_clean | 0.023458 | -0.028705 | 0.067550 | 0.376862 | 0.825517 | 0.713629 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E1 | oc_pct_clean | -0.004556 | -0.038920 | 0.032684 | 0.819918 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E2 | ph_clean | 0.007784 | -0.106110 | 0.087500 | 0.873313 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E3 | oc_pct_clean | -0.028246 | -0.098397 | 0.012704 | 0.225077 | 0.675232 | 0.217978 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E4 | oc_pct_clean | -0.036938 | -0.079758 | -0.014235 | 0.004700 | 0.023498 | 0.173483 | Statistically Significant (alpha=0.05) |
| Exploratory_Separate5 | E5 | ph_clean | -0.050069 | -0.100029 | 0.008534 | 0.129887 | 0.519548 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |

## 5. Zero-Imputation Intersection (`n=873`) & Genuine Missing-Modality Land (`n=27`) Paired Checks
### Zero-Imputation Intersection (`n=873`, comparisons involving 126-predictor models)
| comp_id | target_name | n_samples | n_blocks | observed_delta_mae_a_minus_b | paired_ci_95_lower | paired_ci_95_upper | raw_p_block_signflip_perm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | ph_clean | 873 | 55 | -0.082076 | -0.157554 | -0.005154 | 0.071493 |
| P2 | ph_clean | 873 | 55 | -0.010146 | -0.076434 | 0.046141 | 0.722828 |
| S1 | oc_pct_clean | 873 | 55 | 0.021015 | -0.020183 | 0.074199 | 0.391961 |
| S3 | ph_clean | 873 | 55 | 0.026246 | -0.030638 | 0.079938 | 0.386761 |
| E2 | ph_clean | 873 | 55 | 0.005104 | -0.110926 | 0.092187 | 0.917308 |

### Missing-Modality Land Sites (`n=27`, exploratory)
| comp_id | target_name | n_samples | n_blocks | observed_delta_mae_a_minus_b | paired_ci_95_lower | paired_ci_95_upper | raw_p_block_signflip_perm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXPL_INC1 | ph_clean | 27 | 5 | -0.100333 | -0.154571 | 0.024469 | 0.249375 |
| EXPL_INC2 | ph_clean | 27 | 5 | -0.103145 | -0.164585 | 0.022044 | 0.249375 |
| EXPL_INC3 | oc_pct_clean | 27 | 5 | 0.014330 | -0.041475 | 0.037127 | 0.494451 |

## 6. Statistical Interpretation Guardrails
- Failure to reject `H0` (`p_holm >= 0.05`) denotes **statistically inconclusive evidence under 59 geographically clustered blocks**, NOT proof of model equivalence.
- Sample-weighted paired block sign-flip permutations naturally carry higher leverage from the 3 largest blocks (`471/948 = 49.68%`); comparing against `holm_adjusted_p_bw_perm` and `holm_adjusted_p_block_wilcoxon` directly exposes when a numerical edge holds across blocks versus within a few dense clusters.