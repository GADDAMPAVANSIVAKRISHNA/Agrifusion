# AgriFusion — Final Viva Questions & Answers (B.Tech Project Review)

**Q1. Why didn't you report Precision, Recall, F1-score, or a Confusion Matrix for Soil pH and Organic Carbon?**
Because Soil pH (e.g., `6.45`) and Soil Organic Carbon (e.g., `0.72%`) are **continuous numbers (regression)**, not discrete class labels (like Healthy/Diseased). Regression uses MAE, MSE, RMSE, R², and Bias. Reporting classification accuracy or F1 for regression would be scientifically invalid. For crop disease detection, zero labeled Indian field records exist in our repository, so it is honestly marked **Not Evaluated**.

**Q2. What is the difference between your retrospective test set (`n=1,500`) and your confirmatory dataset (`n=948`)?**
The `1,500`-row retrospective test set was already evaluated once on `2026-12-17` during dashboard integration before final Step 8 selection, so it could no longer be called an untouched holdout. In Phase 7 we extracted `948` completely separate SHC–SLUSI sites across `59` disjoint `50 km` spatial blocks (with `>=10 km` buffer and zero shared weather cells) and froze all predictions *before* reading the labels. That `948`-site dataset is now permanently evaluated too.

**Q3. Why can XGBoost (`MAE 0.5433`) outperform a more complex Deep Learning model like `M03` (`MAE 0.6184`) on Soil pH?**
Soil pH varies strongly with tabular climate and terrain gradients (rainfall leaching, temperature, elevation). Gradient boosted trees (`XGBoost`) naturally excel on structured tabular features with `~7,000` training samples and strong regularization, whereas neural networks require much more data to beat trees on tabular signals and can be more sensitive to geographic domain shift.

**Q4. Why do you say "no statistically significant difference" instead of "the models are equal"?**
Failing to reject the null hypothesis (`p_holm >= 0.05`) only means our `59` clustered spatial blocks did not give enough statistical evidence to prove one model beats another — it is **inconclusive**, not proof of equivalence.

**Q5. Why does statistical significance matter when one model has a lower MAE number?**
A model can look slightly better on a single sample purely by chance or because it scored well on 2–3 dense clusters. Here, `471/948` (`49.68%`) samples sit in just 3 blocks! Using paired block sign-flip permutation tests with Holm-Bonferroni correction controls false positives and prevents overclaiming.

**Q6. Explain your `E4` exploratory finding (`M05` vs Random Forest on OC).**
Numerically `M05` beat Random Forest by `0.0369` percentage points (`p_holm = 0.012999` sample-weighted). However, when we gave every `50 km` block equal weight, `p_holm` rose to `0.191981` (not significant). That proves the gain came mainly from dense blocks rather than uniformly across India.

**Q7. Why is Soil Organic Carbon performance weaker and labeled "experimental"?**
All five OC models have wide R² 95% confidence intervals that cross zero, compress prediction variance (`pred_std / obs_std = 0.35–0.49`), overpredict low OC (`<0.40%`), and strongly underpredict high OC (`>0.75%` and `>=1.00%`). Satellite reflectance and coarse climate data alone struggle to capture local manure, crop residue, and management practices that drive topsoil carbon.

**Q8. Are your 95% bootstrap confidence intervals prediction intervals for an individual farmer's field?**
No. They measure uncertainty in the **population metric** (like average MAE across 59 blocks). Individual field-level prediction intervals require a separate, frozen conformal/quantile calibration dataset in future work.

**Q9. What is Moran's I and why is it important here?**
Moran's I measures whether nearby locations have similar prediction errors (spatial autocorrelation). Our sample-level Moran's I (`0.56–0.64` for pH, `0.72–0.81` for OC, `p=0.001`) shows errors cluster spatially, proving why random train/test splits would leak information and why `50 km` spatial blocking was essential.

**Q10. Are your custom `M03` and `M05` models 2D image CNNs?**
No. They use **1D temporal CNNs (`Conv1d`)** over irregular time series of satellite summaries (Sentinel-1 `vv/vh/rvi`, Sentinel-2 `ndvi/ndmi/bsi`, Landsat `lst/ndvi`) plus a static weather+terrain MLP branch.

**Q11. Why haven't you deployed the custom AI/ML models into live OpenFarm field predictions yet?**
Several engineering and scientific gates remain blocked: training used GEE `sigma0` SAR, MERIT Hydro TWI, and GEE ERA5-Land, while live OpenFarm uses Planetary Computer `gamma0` Lee-filtered SAR, local `3x3 km` D8 TWI, and Open-Meteo (with `-0.900 mm/day` ET0 offset). We also lack point-to-polygon validation and calibrated field-level uncertainty intervals. Phase 8 handles those adapters safely.

**Q12. What was the `0.271733` vs `0.261733` Ridge Regression discrepancy?**
All frozen CSV, JSON, and Markdown files across Phase 6 Step 8 and Phase 7 Steps 1–4 always stored the exact authoritative value **`0.2617333881241847`**. The digit `0.271733` was purely a transcription typo in a conversational summary message and was audited in Step 5.
