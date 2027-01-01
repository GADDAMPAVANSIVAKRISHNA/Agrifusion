# AgriFusion Phase 6 Step 6 — Temporal Representation Benefit Report

Paired evaluation contrasting static neural baselines (`D01`, `D02`), satellite sequence-only encoders (`D03`, `D04`), temporal + weather/terrain architectures (`D05`, `D06`, `D07`), full-covariate hybrid (`D08`), and strongest Step 4/5 tree models.

| target | pair_id | comparison_label | mae_a | mae_b | delta_mae_a_minus_b | ae_ci_95_low | ae_ci_95_high | ae_crosses_zero | ae_holm_p | rmse_a | rmse_b | se_holm_p |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | D05_vs_D01 | TCNN+Wx+Ter (D05) vs Static MLP Wx+Ter (D01) | 0.54091 | 0.54552 | -0.00461 | -0.02345 | 0.01586 | True | 1.00000 | 0.71920 | 0.72256 | 1.00000 |
| ph_clean | D06_vs_D01 | Transformer+Wx+Ter (D06) vs Static MLP Wx+Ter (D01) | 0.55158 | 0.54552 | 0.00606 | -0.01148 | 0.02451 | True | 1.00000 | 0.72711 | 0.72256 | 1.00000 |
| ph_clean | D07_vs_D01 | Hybrid+Wx+Ter (D07) vs Static MLP Wx+Ter (D01) | 0.55835 | 0.54552 | 0.01283 | -0.00558 | 0.03310 | True | 1.00000 | 0.73682 | 0.72256 | 1.00000 |
| ph_clean | D08_vs_D02 | Hybrid+Full (D08) vs Full Static MLP (D02) | 0.55910 | 0.55779 | 0.00131 | -0.01629 | 0.01946 | True | 1.00000 | 0.74436 | 0.73331 | 1.00000 |
| ph_clean | D02_vs_D01 | Full Static MLP (D02) vs Wx+Ter MLP (D01) | 0.55779 | 0.54552 | 0.01227 | -0.00878 | 0.03494 | True | 1.00000 | 0.73331 | 0.72256 | 1.00000 |
| ph_clean | D04_vs_D03 | Sat Transformer (D04) vs Sat TCNN (D03) | 0.60530 | 0.62402 | -0.01871 | -0.03675 | -0.00211 | False | 0.56943 | 0.79902 | 0.81412 | 1.00000 |
| ph_clean | D07_vs_D05 | Hybrid (D07) vs TCNN (D05) [Wx+Ter] | 0.55835 | 0.54091 | 0.01744 | -0.00503 | 0.03866 | True | 1.00000 | 0.73682 | 0.71920 | 1.00000 |
| ph_clean | D07_vs_D06 | Hybrid (D07) vs Transformer (D06) [Wx+Ter] | 0.55835 | 0.55158 | 0.00677 | -0.00908 | 0.02195 | True | 1.00000 | 0.73682 | 0.72711 | 1.00000 |
| ph_clean | D08_vs_D07 | Hybrid+Full (D08) vs Hybrid+Wx+Ter (D07) | 0.55910 | 0.55835 | 0.00075 | -0.02057 | 0.01980 | True | 1.00000 | 0.74436 | 0.73682 | 1.00000 |
| ph_clean | SatSeq_vs_SatTab_D03_A07 | Sat TCNN (D03) vs Sat RF (A07) | 0.62402 | 0.61898 | 0.00503 | -0.01431 | 0.02469 | True | 1.00000 | 0.81412 | 0.78844 | 0.35165 |
| ph_clean | SatSeq_vs_SatTab_D04_A07 | Sat Transformer (D04) vs Sat RF (A07) | 0.60530 | 0.61898 | -0.01368 | -0.03602 | 0.00971 | True | 1.00000 | 0.79902 | 0.78844 | 1.00000 |
| ph_clean | BestTemporal_vs_BestTree | Best Temporal (D05) vs Best Tree (XGB_A11) | 0.54091 | 0.51865 | 0.02227 | 0.00002 | 0.04569 | False | 0.72727 | 0.71920 | 0.67840 | 0.02997 |
| ph_clean | BestDL_vs_BestTree | Best DL (D05) vs Best Tree (XGB_A11) | 0.54091 | 0.51865 | 0.02227 | 0.00002 | 0.04569 | False | 0.72727 | 0.71920 | 0.67840 | 0.02997 |
| ph_clean | BestDL_vs_XGB_A11 | Best DL (D05) vs XGB A11 | 0.54091 | 0.51865 | 0.02227 | 0.00002 | 0.04569 | False | 0.72727 | 0.71920 | 0.67840 | 0.02997 |
| ph_clean | BestDL_vs_RF_A10 | Best DL (D05) vs RF A10 | 0.54091 | 0.52032 | 0.02059 | -0.00444 | 0.04664 | True | 1.00000 | 0.71920 | 0.68160 | 0.16783 |
| oc_pct_clean | D05_vs_D01 | TCNN+Wx+Ter (D05) vs Static MLP Wx+Ter (D01) | 0.24468 | 0.24355 | 0.00113 | -0.00332 | 0.00576 | True | 0.61139 | 0.39289 | 0.39137 | 1.00000 |
| oc_pct_clean | D06_vs_D01 | Transformer+Wx+Ter (D06) vs Static MLP Wx+Ter (D01) | 0.24700 | 0.24355 | 0.00346 | -0.00101 | 0.00803 | True | 0.41359 | 0.39077 | 0.39137 | 1.00000 |
| oc_pct_clean | D07_vs_D01 | Hybrid+Wx+Ter (D07) vs Static MLP Wx+Ter (D01) | 0.25661 | 0.24355 | 0.01306 | 0.00766 | 0.01901 | False | 0.02997 | 0.39834 | 0.39137 | 0.69930 |
| oc_pct_clean | D08_vs_D02 | Hybrid+Full (D08) vs Full Static MLP (D02) | 0.24565 | 0.25719 | -0.01154 | -0.01741 | -0.00528 | False | 0.02997 | 0.40304 | 0.39745 | 1.00000 |
| oc_pct_clean | D02_vs_D01 | Full Static MLP (D02) vs Wx+Ter MLP (D01) | 0.25719 | 0.24355 | 0.01364 | 0.00767 | 0.01969 | False | 0.02997 | 0.39745 | 0.39137 | 0.69930 |
| oc_pct_clean | D04_vs_D03 | Sat Transformer (D04) vs Sat TCNN (D03) | 0.27167 | 0.26802 | 0.00365 | -0.00160 | 0.00861 | True | 0.41359 | 0.42738 | 0.41922 | 0.38961 |
| oc_pct_clean | D07_vs_D05 | Hybrid (D07) vs TCNN (D05) [Wx+Ter] | 0.25661 | 0.24468 | 0.01192 | 0.00554 | 0.01879 | False | 0.02997 | 0.39834 | 0.39289 | 1.00000 |
| oc_pct_clean | D07_vs_D06 | Hybrid (D07) vs Transformer (D06) [Wx+Ter] | 0.25661 | 0.24700 | 0.00960 | 0.00420 | 0.01554 | False | 0.02997 | 0.39834 | 0.39077 | 0.83916 |
| oc_pct_clean | D08_vs_D07 | Hybrid+Full (D08) vs Hybrid+Wx+Ter (D07) | 0.24565 | 0.25661 | -0.01095 | -0.01729 | -0.00491 | False | 0.02997 | 0.40304 | 0.39834 | 1.00000 |
| oc_pct_clean | SatSeq_vs_SatTab_D03_A07 | Sat TCNN (D03) vs Sat RF (A07) | 0.26802 | 0.28350 | -0.01548 | -0.02360 | -0.00758 | False | 0.02997 | 0.41922 | 0.42009 | 1.00000 |
| oc_pct_clean | SatSeq_vs_SatTab_D04_A07 | Sat Transformer (D04) vs Sat RF (A07) | 0.27167 | 0.28350 | -0.01183 | -0.02053 | -0.00290 | False | 0.04995 | 0.42738 | 0.42009 | 1.00000 |
| oc_pct_clean | BestTemporal_vs_BestTree | Best Temporal (D05) vs Best Tree (RF_A10) | 0.24468 | 0.25606 | -0.01138 | -0.02188 | -0.00239 | False | 0.04995 | 0.39289 | 0.39538 | 1.00000 |
| oc_pct_clean | BestDL_vs_BestTree | Best DL (D01) vs Best Tree (RF_A10) | 0.24355 | 0.25606 | -0.01251 | -0.02062 | -0.00530 | False | 0.02997 | 0.39137 | 0.39538 | 1.00000 |
| oc_pct_clean | BestDL_vs_XGB_A11 | Best DL (D01) vs XGB A11 | 0.24355 | 0.25764 | -0.01409 | -0.02317 | -0.00543 | False | 0.02997 | 0.39137 | 0.39890 | 1.00000 |
| oc_pct_clean | BestDL_vs_RF_A10 | Best DL (D01) vs RF A10 | 0.24355 | 0.25606 | -0.01251 | -0.02062 | -0.00530 | False | 0.02997 | 0.39137 | 0.39538 | 1.00000 |

## Interpretation Notes
- `D03` and `D04` strictly exclude weather predictors and `ls_lst_c_usable`, isolating satellite-sequence predictive capacity against `RF A07` (82 static satellite features).
- `D05`, `D06`, and `D07` match `D01` on identical `44` static weather + terrain covariates; any improvement measures conditional marginal contribution of S1/S2/Landsat sequences.
- `D08` matches `D02` on identical `126` static covariates.
- `ae_crosses_zero = True` or `ae_holm_p >= 0.05` means superiority is NOT statistically established across the 233 independent 50 km validation blocks after Holm-Bonferroni correction.
