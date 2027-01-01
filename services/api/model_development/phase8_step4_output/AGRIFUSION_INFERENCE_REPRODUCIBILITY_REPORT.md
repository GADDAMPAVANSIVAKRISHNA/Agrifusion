# Numerical Reproducibility & Parity Report (`n=128` Authorized Dev Fixtures)

**NOTE:** Measures software execution reproducibility ONLY — **NOT** predictive accuracy against soil laboratory measurements. Individual predictions remain strictly in `private/dev_128_predictions_private.parquet`.

| Model ID | Target | Runtime | Max `|Δ|` vs Ref | Step 8 `val0` `|Δ|` | Repeat `|Δ|` | `bs1` vs `bs64` | Tol Pass | Implausible | Suppressed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `python311_tabular` | `0.0` | `0.0` | `0.0` | `0.0` | `128/128` | `0` | `0` |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | `python314_torch` | `9.51e-08` | `5.09e-08` | `0.0` | `1.192e-07` | `128/128` | `0` | `0` |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | `python311_tabular` | `0.0` | `0.0` | `0.0` | `0.0` | `128/128` | `0` | `128` |
| `S7_M03` | `ph_clean` | `python314_torch` | `0.0` | `8.91e-08` | `0.0` | `3.888e-07` | `128/128` | `0` | `0` |
| `S7_M03` | `oc_pct_clean` | `python314_torch` | `0.0` | `4.94e-08` | `0.0` | `3.888e-07` | `128/128` | `0` | `0` |
| `S6_D01_ph_clean` | `ph_clean` | `python314_torch` | `3.668e-07` | `6.06e-08` | `0.0` | `9.537e-07` | `128/128` | `0` | `0` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `python311_tabular` | `0.0` | `3.99e-08` | `0.0` | `0.0` | `128/128` | `0` | `128` |
| `S7_M05` | `ph_clean` | `python314_torch` | `0.0` | `6.48e-08` | `0.0` | `3.888e-07` | `128/128` | `0` | `0` |
| `S7_M05` | `oc_pct_clean` | `python314_torch` | `0.0` | `0.0` | `0.0` | `3.888e-07` | `128/128` | `0` | `0` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `python314_torch` | `4.311e-07` | `1.998e-07` | `0.0` | `4.768e-07` | `128/128` | `0` | `0` |

- **Total Inference Executions:** **`5629`**
- **All Heads Pass Predeclared Tolerance & Step 8 `val0` Reload:** **`True`**
- **Non-Finite Outputs:** **`0`**
- **Physically Implausible Outputs:** **`0`**
- **Policy-Suppressed Outputs (incl. research-only Ridge & RF):** **`256`**
