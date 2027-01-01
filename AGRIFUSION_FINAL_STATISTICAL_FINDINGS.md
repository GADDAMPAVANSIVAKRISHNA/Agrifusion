# AgriFusion — Final Statistical Findings (Phase 7 Steps 5–6)

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`
- **Primary Evaluation Cohort:** `Cohort_A` (`n=948`, `59` disjoint `50 km` `EPSG:7755` blocks; **permanently evaluated** in Step 4).
- **Primary Zero-Null Test:** Paired block sign-flip permutation (`10,000` reps, `seed=42`) with Holm-Bonferroni correction (`α=0.05`).
- **Bootstrap Metric Uncertainty:** `1,000` paired `50 km` block-bootstrap replicates (`0` undefined replicates), cross-checked against `5,000`-rep sensitivity.

## 1. Registered vs Exploratory Summary
- **Primary Family (`P1–P4`, 4 tests):** **`0 / 4` statistically significant** at `α=0.05`.
- **Secondary Family (`S1, S2a, S2b, S3`, 4 physical target-head tests from 3 bundle pairs):** **`0 / 4` statistically significant** at `α=0.05`.
- **Separate Exploratory Family (`E1–E5`, 5 tests):** **`1 / 5` significant under sample weighting only** (`E4`: `S7_M05 − S5_A10_random_forest_oc_pct_clean`, `ΔMAE = -0.036853` pp, raw `p = 0.002600`, Holm sample-weighted `p = 0.012999`, Holm equal-block-weighted `p = 0.191981`, Holm block-Wilcoxon `p = 0.154359`).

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

## 2. Key Distinctions (Mandatory Statistical Interpretation)
- **Numerical improvement vs Statistical significance:** A negative `ΔMAE` indicates Model A achieved lower average error on this specific sample, whereas statistical significance evaluates whether such a difference is unlikely under random block-level sign exchangeability.
- **Statistical vs Practical significance:** Even small statistically significant sample-weighted differences (e.g., `-0.0369` pp OC in `E4`) do not overcome high-OC underprediction or provide calibrated field-level guidance.
- **Inconclusive evidence vs Equivalence:** Failing to reject `H₀` (`p_holm >= 0.05`) means evidence is inconclusive under `59` clustered blocks — it does **NOT** prove two models are equivalent.
- **Bootstrap CI vs Permutation test:** For `P1` (`S4_opt_xgboost − S7_M03`, pH), the 95% percentile block-bootstrap CI `[-0.134560, -0.005347]` narrowly excludes zero while the centered zero-null sign-flip permutation test gives `p_raw = 0.055594`, `p_holm = 0.222378`. The sign-flip procedure assumes paired block-level error differences are symmetric/exchangeable in sign under `H₀: Δ = 0`.
- **Residual Spatial Autocorrelation (Moran's I, Cohort C `n=946`):** Sample-level `k=6` NN row-standardized Moran's I was significant for all 10 heads (`pH: 0.562539–0.639167`, `OC: 0.718191–0.808619`, all `p = 0.001`), confirming spatially clustered errors. Block-centroid `k=6` NN was significant (`p = 0.001–0.046`), whereas alternative block-centroid `k=8` inverse-distance weights were **non-significant** (`p = 0.092–0.401`).
