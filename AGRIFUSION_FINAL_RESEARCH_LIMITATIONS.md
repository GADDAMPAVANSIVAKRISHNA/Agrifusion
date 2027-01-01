# AgriFusion — Final Scientific & Technical Research Limitations

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`

1. Dominant-block concentration: 471/948 (49.68%) confirmatory sites lie in 3 of 59 spatial blocks; sample-weighted estimates strongly reflect dense clusters.
2. Residual spatial autocorrelation: significant positive Moran's I persists across all 10 heads at primary sample level (pH 0.5625–0.6392, OC 0.7182–0.8086, p=0.001) and block-centroid k=6 NN (p=0.001–0.046), whereas alternative block-centroid k=8 inverse-distance weights were non-significant (p=0.092–0.401).
3. Inconclusive primary/secondary hypothesis tests: 0/4 primary and 0/4 secondary Holm-adjusted tests rejected H0; non-significance does NOT prove equivalence.
4. Exploratory E4 caveat: S7_M05 vs S5_A10_RF OC rejected H0 under sample weighting (p_holm=0.012999) only; equal-block-weighted p_holm=0.191981 and block-Wilcoxon p_holm=0.154359.
5. OC predictability & dispersion collapse: all 5 OC R² 95% CIs include zero; pred_std/obs_std collapses to 0.3497–0.4885, with systematic High-OC underprediction (>0.75% bias -0.2584 to -0.3592; >=1.00% bias -0.8027 to -0.8814) and Low-OC overprediction (<0.40% bias +0.3108 to +0.4445).
6. Unclipped Ridge negatives: S1_ridge_oc_pct_clean produced 2 physically impossible negative OC predictions (1 land, 1 offshore, both |z|>5 OOD; range [-0.9625%, -0.8691%]).
7. Extreme pH tail bias: Acidic (<6.0) pH overpredicted (+0.1349 to +0.5533) and Alkaline (>7.5) pH underpredicted (-0.5009 to -0.5292).
8. Temporal spectral limitation: 312/946 terrestrial sites retain Day-0 single-scene spectral summaries in 126-predictor models; 634 sites are strictly pre-Day-0 across all 126 predictors. Temporal sensitivity p-values are unadjusted nominal/exploratory.
9. Two offshore coordinate artifacts (Bay of Bengal, 44.2–57.9 km offshore, ERA5 ocean-masked) remain in Cohort A for strict pre-registration fidelity and are excluded in Cohort C.
10. No calibrated field-level prediction intervals: bootstrap CIs measure population metric uncertainty, NOT individual farmer field prediction intervals. Confirmatory labels must not be repurposed for calibration.
11. Point-to-polygon covariate gap & training-to-inference schema divergence (sigma0 vs gamma0 SAR, GEE vs Open-Meteo ET0 -0.900 mm/day, MERIT Hydro vs 3x3 km D8 TWI, missing S2/LS sequences).
12. No uniform nationwide generalization claim: 20 represented states/UTs include small samples (n=1–16 in several states); 0 custom research models deployed to production.
13. Unmodeled scope: Crop Disease Detection, Available N, P, K, EC, Micronutrients, and FTW segmentation benchmark remain Not Evaluated.
