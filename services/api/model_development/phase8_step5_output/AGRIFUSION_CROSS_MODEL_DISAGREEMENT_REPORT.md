# Cross-Model Disagreement Diagnostics Report (`n=128` Dev Fixtures)

**Strict rule:** NEVER averages models into an unauthorized ensemble and NEVER treats spread across correlated models as calibrated prediction-interval coverage!

## 1. Soil pH (`5` Active Models)
- Median range: `0.423519` pH | p90: `0.952368` pH | p95: `1.015624` pH | Max: `1.484315` pH | Bound conflicts: `0`.

| Model Pair | Mean `|Δ|` | Max `|Δ|` |
|---|---:|---:|
| `S4_opt_xgboost_ph_clean__vs__S6_D01_ph_clean` | `0.28574` | `1.484315` |
| `S4_opt_xgboost_ph_clean__vs__S6_D05_moddrop15_ph_clean` | `0.268074` | `1.204503` |
| `S4_opt_xgboost_ph_clean__vs__S7_M03` | `0.28877` | `1.173` |
| `S4_opt_xgboost_ph_clean__vs__S7_M05` | `0.269449` | `1.21652` |
| `S6_D01_ph_clean__vs__S6_D05_moddrop15_ph_clean` | `0.232896` | `1.088759` |
| `S6_D01_ph_clean__vs__S7_M03` | `0.230101` | `1.378409` |
| `S6_D01_ph_clean__vs__S7_M05` | `0.213556` | `0.860542` |
| `S6_D05_moddrop15_ph_clean__vs__S7_M03` | `0.214715` | `0.989847` |
| `S6_D05_moddrop15_ph_clean__vs__S7_M05` | `0.181461` | `0.980724` |
| `S7_M03__vs__S7_M05` | `0.186845` | `1.025263` |

## 2. Organic Carbon (`3` Active Models — Separated from Research-Only Baselines)
- Median range: `0.063931` % OC | p90: `0.147985` % OC | p95: `0.241066` % OC | Max: `0.643405` % OC | Bound conflicts: `0`.

| Model Pair | Mean `|Δ|` | Max `|Δ|` |
|---|---:|---:|
| `S6_D01_oc_pct_clean__vs__S7_M03` | `0.060667` | `0.54231` |
| `S6_D01_oc_pct_clean__vs__S7_M05` | `0.0535` | `0.263374` |
| `S7_M03__vs__S7_M05` | `0.054105` | `0.643405` |

## 3. Separate Research-Only OC Reference Deviations (Diagnostic Context Only)
- `S5_A10_random_forest_oc_pct_clean`: mean `|Δ|` vs active OC median = `0.072311` pp, p95 = `0.213851` pp, max = `0.406102` pp, negative predictions in `n=128` = `0`.
- `S1_ridge_oc_pct_clean`: mean `|Δ|` vs active OC median = `0.132781` pp, p95 = `0.365236` pp, max = `0.5513` pp, negative predictions in `n=128` = `0`.
