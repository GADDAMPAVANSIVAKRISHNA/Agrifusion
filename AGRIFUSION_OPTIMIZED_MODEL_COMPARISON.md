# AgriFusion Phase 6 Step 4: Eight-Model & Untuned-vs-Optimized Comparison

**Scope:** Identical `1,500`-row external validation partition (`233` `EPSG:7755` `50 km` spatial blocks, seed `42`). Independent `1,500`-row test partition remains locked (`0` test predictions generated).

---

## 1. Soil pH (`ph_clean`, pH units) — Eight-Model Comparison

| Algorithm | Validation MAE | Validation RMSE | Validation R² | Mean Bias (Pred − True) | Median AE | MAE Improvement vs Untuned Counterpart |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Mean Baseline | `0.804820` | `0.971443` | `-0.154900` | `-0.355772` | `0.707500` | — |
| Median Baseline | `0.705625` | `0.907206` | `-0.007212` | `-0.076767` | `0.600000` | — |
| Linear Regression | `0.582962` | `0.757593` | `0.297605` | `-0.152616` | `0.466487` | — |
| Ridge Regression (`α=1.0`) | `0.581682` | `0.756291` | `0.300017` | `-0.154434` | `0.469286` | — |
| Untuned Random Forest | `0.521346` | `0.683360` | `0.428509` | `-0.131301` | `0.423617` | — |
| Untuned XGBoost | `0.529664` | `0.686525` | `0.423204` | `-0.092297` | `0.420917` | — |
| **Optimized Random Forest (`idx=0`)** | `0.521346` | `0.683360` | `0.428509` | `-0.131301` | `0.423617` | `0.00%` (untuned config won CV) |
| **Optimized XGBoost (`idx=13`)** | **`0.518648`** | **`0.678400`** | **`0.436776`** | `-0.097969` | **`0.410132`** | **`+2.08%` MAE / `+1.18%` RMSE / `+0.013573` R²** |

- **Strongest Baseline Comparison (pH):** Optimized XGBoost improves validation MAE by **`+10.84%`** (`-0.063034` pH), RMSE by **`+10.30%`**, and R² by **`+0.136759`** relative to Ridge Regression (`0.581682`).
- **Between Optimized Models (pH):** Optimized XGBoost (`0.518648`) is `+0.52%` lower in MAE (`-0.002698` pH) than Optimized Random Forest (`0.521346`), **but spatial block-bootstrap CIs cross zero (`p05=-0.012433, p95=+0.007630`) — neither model is statistically superior.**

---

## 2. Soil Organic Carbon (`oc_pct_clean`, percentage points) — Eight-Model Comparison

| Algorithm | Validation MAE | Validation RMSE | Validation R² | Mean Bias (Pred − True) | Median AE | MAE Improvement vs Untuned Counterpart |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Mean Baseline | `0.307966` | `0.439307` | `-0.021516` | `+0.063756` | `0.254558` | — |
| Median Baseline | `0.271018` | `0.438819` | `-0.019247` | `-0.060301` | `0.190500` | — |
| Linear Regression | `0.275208` | `0.409792` | `0.111135` | `+0.012062` | `0.203876` | — |
| Ridge Regression (`α=1.0`) | `0.274135` | `0.409557` | `0.112156` | `+0.011921` | `0.203077` | — |
| Untuned Random Forest | `0.260737` | `0.403454` | `0.138419` | `+0.015323` | `0.184684` | — |
| Untuned XGBoost | `0.264861` | `0.407234` | `0.122199` | `-0.001193` | `0.183184` | — |
| **Optimized Random Forest (`idx=8`)** | `0.259780` | **`0.397158`** | **`0.165101`** | `+0.007291` | `0.189193` | **`+0.37%` MAE / `+1.56%` RMSE / `+0.026682` R²** |
| **Optimized XGBoost (`idx=1`)** | **`0.257636`** | `0.398901` | `0.157753` | `-0.002964` | **`0.179717`** | **`+2.73%` MAE / `+2.05%` RMSE / `+0.035554` R²** |

- **Strongest Baseline Comparison (OC):** Optimized XGBoost improves validation MAE by **`+4.94%`** (`-0.013382` percentage points) vs Median Baseline (`0.271018`) and **`+6.02%`** vs Ridge (`0.274135`). Optimized RF achieves the best RMSE (`0.397158`) and R² (`0.165101`) while cutting RF training time `16.6x` (`5.75s` vs `95.65s`).
- **Between Optimized Models (OC):** Optimized XGBoost (`0.257636`) is `+0.83%` lower in MAE than Optimized RF (`0.259780`), **but both 90% and 95% block-bootstrap intervals cross zero — no statistically established superiority is claimed.**

---

## 3. Tuning CV vs External Validation Summary (Addressing Selection Optimism)

| Target | Model | Tuning Mean Fold CV MAE | Bounded Nested XGB CV MAE (Selection Optimism) | External Validation MAE | Train MAE | Interpretation |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `ph_clean` | Optimized RF (`idx=0`) | `0.561772` | — *(ref untuned selected)* | `0.521346` | `0.227652` | Zero tuning gain over Step 2 ref; large spatial variation across folds (`std 0.0255`). |
| `ph_clean` | Optimized XGB (`idx=13`) | `0.543265` | `0.545734` (`+0.002469` optimism) | `0.518648` | `0.030233` | Modest tuning gain held on validation (`-0.0110`), though deep trees (`depth=8`) fit train tightly. |
| `oc_pct_clean` | Optimized RF (`idx=8`) | `0.277903` | — | `0.259780` | `0.239537` | Heavy regularization (`leaf=20, depth=12`) shrinks train-val gap to `0.0202`. |
| `oc_pct_clean` | Optimized XGB (`idx=1`) | `0.277313` | `0.279117` (`+0.001803` optimism) | `0.257636` | `0.195546` | Slow LR + high L2 (`lr=0.01, λ=10`) improves CV, RMSE, and validation MAE simultaneously. |
