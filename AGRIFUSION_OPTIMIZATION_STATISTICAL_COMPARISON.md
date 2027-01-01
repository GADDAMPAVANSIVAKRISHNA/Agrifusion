# AgriFusion Phase 6 Step 4: Paired Spatial Block-Bootstrap Statistical Comparisons

**Method:** Paired absolute-error (`|r_A| - |r_B|`) and squared-error (`r_A² - r_B²`) differences across `1,500` identical external validation records grouped into **`233` `EPSG:7755` `50 km` spatial blocks**, with `1,000` cluster-bootstrap replicates (`seed = 42`).  
**Convention:** Negative difference (`A - B < 0`) favors **Model A**. Comparisons conducted after tuning among multiple configurations should be interpreted as exploratory inference under spatial dependence.

---

## 1. Paired Absolute Error (MAE) Comparisons

| Target | Comparison (`A - B`) | Records (`Blocks`) | `A` Lower-AE Wins / `B` Wins / Ties | Observed MAE Diff (`A - B`) | 90% Block-Bootstrap CI (`p05, p95`) | 95% Block-Bootstrap CI (`p025, p975`) | Crosses Zero? | Exploratory Interpretation |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- | :--- |
| `ph_clean` | **Opt RF − Untuned RF** | 1,500 (`233`) | `289 / 274 / 937` | `-6.51e-18` | `[-5.12e-17, +3.66e-17]` | `[-6.09e-17, +4.71e-17]` | **Yes** | Identical hyperparameters (`idx=0`); `n_jobs=8` vs `-1` IEEE float noise only. |
| `ph_clean` | **Opt XGB − Untuned XGB** | 1,500 (`233`) | `792 / 708 / 0` | `-0.011016` | `[-0.018931, -0.001833]` | `[-0.020157, -0.000604]` | **No** | Tuning yielded consistent reduction in validation MAE over untuned XGBoost. |
| `ph_clean` | **Opt XGB − Opt RF** | 1,500 (`233`) | `772 / 728 / 0` | `-0.002698` | `[-0.012433, +0.007630]` | `[-0.014079, +0.009893]` | **Yes** | **No statistically supported superiority** between Opt XGB and Opt RF. |
| `ph_clean` | **Opt XGB − Ridge Baseline** | 1,500 (`233`) | `859 / 641 / 0` | `-0.063034` | `[-0.082489, -0.044513]` | `[-0.085926, -0.040267]` | **No** | Substantial, spatially consistent improvement over linear Ridge baseline. |
| `oc_pct_clean` | **Opt RF − Untuned RF** | 1,500 (`233`) | `655 / 845 / 0` | `-0.000957` | `[-0.007919, +0.004698]` | `[-0.009052, +0.005833]` | **Yes** | Small mean gain comes from smoother tail control; untuned wins more low-error points. |
| `oc_pct_clean` | **Opt XGB − Untuned XGB** | 1,500 (`233`) | `770 / 730 / 0` | `-0.007225` | `[-0.011454, -0.002912]` | `[-0.012539, -0.001533]` | **No** | Regularized Opt XGBoost consistently outperformed untuned XGBoost on validation. |
| `oc_pct_clean` | **Opt XGB − Opt RF** | 1,500 (`233`) | `813 / 687 / 0` | `-0.002144` | `[-0.006356, +0.002337]` | `[-0.007381, +0.003542]` | **Yes** | **No statistically supported superiority** between Opt XGB and Opt RF. |
| `oc_pct_clean` | **Opt XGB − Median Baseline** | 1,500 (`233`) | `803 / 697 / 0` | `-0.013382` | `[-0.026254, -0.000952]` | `[-0.029267, +0.002097]` | **Yes (95% CI)** / No (90%) | Modest OC MAE edge over Median baseline narrows across spatial clusters (`95%` crosses zero). |

---

## 2. Paired Squared Error (MSE) Comparisons (`95%` CI)

| Target | Comparison (`A - B`) | Observed MSE Diff (`A - B`) | `95%` Block-Bootstrap CI | Crosses Zero? |
| :--- | :--- | ---: | :--- | :--- |
| `ph_clean` | Opt RF − Untuned RF | `-3.16e-17` | `[-9.09e-17, +2.64e-17]` | **Yes** |
| `ph_clean` | Opt XGB − Untuned XGB | `-0.011091` | `[-0.026709, +0.005531]` | **Yes** |
| `ph_clean` | Opt XGB − Opt RF | `-0.006755` | `[-0.024786, +0.012268]` | **Yes** |
| `ph_clean` | Opt XGB − Ridge | `-0.111750` | `[-0.155732, -0.072615]` | **No** |
| `oc_pct_clean` | Opt RF − Untuned RF | `-0.005041` | `[-0.018294, +0.004560]` | **Yes** |
| `oc_pct_clean` | Opt XGB − Untuned XGB | `-0.006717` | `[-0.014587, +0.001844]` | **Yes** |
| `oc_pct_clean` | Opt XGB − Opt RF | `+0.001388` | `[-0.004802, +0.009101]` | **Yes** |
| `oc_pct_clean` | Opt XGB − Median | `-0.033440` | `[-0.062161, -0.009987]` | **No** |

---

## 3. Limitations & Statistical Caution

1. **Spatial Block Dependence & Post-Selection Inference:** Although `EPSG:7755` `50 km` block bootstrap accounts for within-block correlation, residual spatial autocorrelation (`Moran's I = 0.091–0.248` across neighboring blocks) means blocks are not strictly independent. Furthermore, confidence intervals on post-tuning models are exploratory rather than strict frequentist confirmation.
2. **Untuned vs Optimized Tie:** Neither target yields statistically significant separation between Optimized Random Forest and Optimized XGBoost. Both model families remain viable candidates for Step 5 modality ablation.
