# AgriFusion Final Research Findings — Multimodal AI Across Steps 1–7

## 1. Cross-Architecture Performance Synthesis (`98` Prediction Heads)

| Target | Model Family | # Heads | Best Dev Model ID | Best Dev Val MAE | Best Dev Val R² | Best Retro Test MAE* | Best Retro Test R²* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| oc_pct_clean | baseline | 4 | S1_median_oc_pct_clean | 0.27102 | -0.01925 | 0.25024 | -0.00341 |
| oc_pct_clean | pytorch_multitask | 6 | S7_M02 | 0.24024 | 0.17911 | 0.22160 | 0.11255 |
| oc_pct_clean | pytorch_single | 9 | S6_D01_oc_pct_clean | 0.24355 | 0.18926 | 0.22823 | 0.12910 |
| oc_pct_clean | random_forest | 15 | S5_A10_random_forest_oc_pct_clean | 0.25606 | 0.17254 | 0.23825 | 0.11958 |
| oc_pct_clean | xgboost | 15 | S5_A12_xgboost_oc_pct_clean | 0.25685 | 0.15958 | 0.23815 | 0.12437 |
| ph_clean | baseline | 4 | S1_ridge_ph_clean | 0.58168 | 0.30002 | 0.54271 | 0.41145 |
| ph_clean | pytorch_multitask | 6 | S7_M03_cap | 0.53032 | 0.40063 | 0.48916 | 0.50400 |
| ph_clean | pytorch_single | 9 | S6_D05_moddrop15_ph_clean | 0.54052 | 0.38930 | 0.50398 | 0.47423 |
| ph_clean | random_forest | 15 | S5_A13_random_forest_ph_clean | 0.51885 | 0.43549 | 0.49271 | 0.51497 |
| ph_clean | xgboost | 15 | S4_opt_xgboost_ph_clean | 0.51865 | 0.43678 | 0.48011 | 0.53159 |

## 2. Six Core Empirical & Scientific Findings

1. **Historical Climate (`ERA5-Land`) & Terrain Dominate Continental Soil Signal:**
   In Step 5's 16-configuration modality ablation, `44` historical weather + terrain covariates (`A10`) accounted for nearly the entire predictive ceiling of tree ensembles: `A10 RF` achieved `0.52032` MAE on Soil pH (`0.4314` R²) vs `0.51865` for full `126`-feature tuned XGBoost (`A11`, `0.4368` R²). On Soil Organic Carbon, weather + terrain alone (`RF A10`: `0.25606` MAE, `R² = 0.1725`, bias `+0.00301`) matched or outperformed every full-sensor tree fusion. Physically, Indian soil pH varies strongly along rainfall/aridity leaching gradients (acidic humid northeast/Western Ghats vs alkaline semi-arid Deccan/Indo-Gangetic plains) that coarse climatic water-balance covariates directly trace.

2. **Optical Satellite Data Provides Meaningful Incremental Value for Soil pH While Raw SAR Shows Minimal Benefit:**
   Adding Sentinel-2 and Landsat C2 L2 (`S5_A12`, `102` predictors) consistently improved XGBoost pH accuracy over weather+terrain alone (`0.51932` vs `0.52437` on Dev Val; `0.47484` vs `0.48255` on Retrospective Test). By contrast, removing Sentinel-1 `sigma0` backscatter (`A12` vs `A11`) changed Dev Val pH by only `+0.00067` and *improved* retrospective test MAE (`0.47484` vs `0.48011` pH; `0.23815` vs `0.24047` OC). Satellite-only models (`D03/D04` sequences, `A01–A03`) remained weak (`R² <= 0.22` pH, `<= 0.07` OC) because smallholder crop residues, irrigated canopies, and cloud-composite heterogeneity decouple single-point topsoil pH/OC from surface reflectance without climate context.

3. **Organic Carbon Predictability Ceiling & the Bias–MAE Paradox:**
   Across all `49` OC models, variance explained remains modest (`Dev R² <= 0.1992` in `S7_M01`; `Retro Test R² <= 0.1666` in `S7_M04`). Neural networks (`D01`, `D05`, `M01–M03`) improved validation/test MAE (`0.240–0.245` vs `0.256–0.258` for trees) primarily via Huber L1 loss pulling predictions toward the right-skewed Indian OC median (`~0.50%`), compressing predicted variance (`pred_std = 0.11–0.18%` vs `true_std = 0.364%`) and introducing negative mean bias (`-0.016` to `-0.065` pp). Traditional Random Forest (`RF A10`) retained higher MAE (`0.25606`) but preserved near-zero bias (`+0.00301` pp).

4. **Temporal Sequence Encoders Aid Joint Multitask pH Without Significant Single-Target Margin Over Tuned XGBoost:**
   While Step 6 `D05` Temporal CNN (`0.54091` Dev Val pH MAE) trailed tuned tabular `S4_opt_xgboost` (`0.51865`) on single-target validation, `233`-block paired cluster-bootstrap CIs comparing `Best MT` (`M03_cap` / `M03`) vs `XGB A11` crossed zero after Holm-Bonferroni correction (`delta_mae = +0.0160`, 95% CI `[-0.0037, +0.0366]`, Holm `p = 1.000`). On the `1,500`-row retrospective test set, shared multitask `S7_M03` generalized remarkably well (`0.47031` pH MAE, `0.5341` R²), suggesting shared CNN + static multitask representations regularize effectively against overfitting across unseen blocks — though this observation cannot justify post-hoc promotion without Phase 7 confirmatory data.

5. **Documented Negative Result — Cross-Task Attention Degraded Joint Learning (`M04` & `M02`):**
   Adding gated cross-task attention (`M04`) caused **statistically significant pH degradation** (`-4.56%` transfer vs `D05`; Dev Val MAE worsened from `0.53467` in `M03` to `0.56561` in `M04`, Holm-corrected `p = 0.02997` against both `M03` and parameter-matched control `M03_cap`) and severe pH mean bias (`-0.21160`). Simple parameter-shared representations (`M03`, `M03_cap`, `M01`) consistently outperformed bilinear cross-task attention, confirming that pH and topsoil OC share environmental encoders better than late task-to-task feature modulation under noisy lab labels.

6. **Controlled Modality Dropout (`p=0.15`) Is Essential for Multi-Sensor Robustness:**
   When all satellite streams are masked (`mask_all_satellites`), `M04` loses `+5.23%` (pH) / `+6.72%` (OC) MAE, whereas dropout-trained `M05` limits outage loss to `+1.58%` / `+0.36%` and cuts Landsat-outage pH damage from `+19.34%` to `+1.03%`.

## 3. Complete Step 7 Multitask Summary Table (Development Evidence)

| Exp ID | Target | Params | Dev CV MAE | Dev Val MAE | Dev Val RMSE | Dev Val R² | Dev Val Bias | Transfer % vs ST |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M01 | oc_pct_clean | 14,242 | 0.27169 | 0.24533 | 0.38896 | 0.19923 | -0.02534 | -0.73191 |
| M02 | oc_pct_clean | 48,546 | 0.26852 | 0.24024 | 0.39381 | 0.17911 | -0.06500 | 1.35784 |
| M03 | oc_pct_clean | 54,405 | 0.27648 | 0.24449 | 0.39217 | 0.18592 | -0.04862 | 0.07770 |
| M03_cap | oc_pct_clean | 88,857 | 0.27106 | 0.24720 | 0.40129 | 0.14762 | -0.03357 | -1.02844 |
| M04 | oc_pct_clean | 88,709 | 0.27589 | 0.24859 | 0.39642 | 0.16818 | -0.02773 | -1.59763 |
| M05 | oc_pct_clean | 88,709 | 0.27469 | 0.24836 | 0.39573 | 0.17108 | -0.03622 | -1.50443 |
| M01 | ph_clean | 14,242 | 0.57055 | 0.54591 | 0.72527 | 0.35626 | -0.10459 | -0.07196 |
| M02 | ph_clean | 48,546 | 0.56396 | 0.56168 | 0.75232 | 0.30736 | -0.03518 | -2.96160 |
| M03 | ph_clean | 54,405 | 0.57952 | 0.53467 | 0.70134 | 0.39804 | -0.03274 | 1.15392 |
| M03_cap | ph_clean | 88,857 | 0.58410 | 0.53032 | 0.69983 | 0.40063 | 0.00129 | 1.95852 |
| M04 | ph_clean | 88,709 | 0.58501 | 0.56561 | 0.73711 | 0.33507 | -0.21160 | -4.56477 |
| M05 | ph_clean | 88,709 | 0.57611 | 0.54803 | 0.72379 | 0.35889 | -0.06805 | -1.31643 |
