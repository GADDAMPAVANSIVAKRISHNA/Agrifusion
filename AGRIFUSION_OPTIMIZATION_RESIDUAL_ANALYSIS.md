# AgriFusion Phase 6 Step 4: Residual, Overfitting & Stability Analysis

**Dataset:** `7,000` Training rows (`5` spatial CV folds) and `1,500` External Validation rows (`233` `EPSG:7755` `50 km` spatial blocks). Zero records were clipped or removed.

---

## 1. Overfitting & Generalization Gap Diagnostics

| Target & Model | Train MAE (`7,000`) | Train R² | Tuning CV MAE (`OOF`) | External Validation MAE (`1,500`) | External Validation R² | Train-to-Validation MAE Gap | Assessment |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `ph_clean` Untuned RF / Opt RF (`idx=0`) | `0.227652` | `0.916219` | `0.561772` | `0.521346` | `0.428509` | `+0.293694` | Persistent generalization gap driven by regional pH shift. |
| `ph_clean` Opt XGBoost (`idx=13`, `depth=8`) | `0.030233` | `0.998296` | `0.543265` | `0.518648` | `0.436776` | `+0.488415` | Very high in-sample flexibility; generalizes slightly better than untuned `depth=5`, yet relies on strong training fit. |
| `oc_pct_clean` Untuned RF | `0.136117` | — | `0.281337` | `0.260737` | `0.138419` | `+0.124620` | Unregularized `min_leaf=3` overfits local training OC variation. |
| `oc_pct_clean` **Opt RF (`idx=8`, `depth=12, leaf=20`)** | `0.239537` | `0.293544` | `0.277903` | `0.259780` | `0.165101` | **`+0.020243`** | **Strongest overfitting reduction:** gap narrowed by `83.8%` with better RMSE & R². |
| `oc_pct_clean` **Opt XGBoost (`idx=1`, `lr=0.01, λ=10`)** | `0.195546` | `0.641535` | `0.277313` | `0.257636` | `0.157753` | `+0.062090` | Regularization shrinks train-val gap by `52.3%` vs untuned XGBoost (`0.130103`). |

---

## 2. Complete vs Partial Modality Performance (External Validation)

| Target | Model | Complete Subset (`n=1,446`) MAE | Partial Subset (`n=54`) MAE | Difference |
| :--- | :--- | ---: | ---: | :--- |
| `ph_clean` | Optimized RF | `0.514243` | `0.711547` | `+0.197304` higher MAE on cloud/orbit-gapped plots |
| `ph_clean` | Optimized XGBoost | `0.511183` | `0.718547` | `+0.207364` higher MAE on partial-modality plots |
| `oc_pct_clean` | Optimized RF | `0.261113` | `0.224082` | Partial subset skewed toward regions with lower raw OC |
| `oc_pct_clean` | Optimized XGBoost | `0.258278` | `0.240444` | `-0.017833` on partial subset |

---

## 3. Target-Range Regression Toward the Mean & Tail Biases

- **Organic Carbon (`oc_pct_clean`):** Both optimized models exhibit systematic mean-reversion tail bias:
  - **Low OC (`<= 0.30%`, `n=371`):** Overprediction bias of **`+0.295559`** (Opt RF) and **`+0.275176`** (Opt XGBoost) percentage points.
  - **High OC (`>= 1.00%`, `n=164`):** Substantial underprediction bias of **`-0.794446`** (Opt RF) and **`-0.775299`** (Opt XGBoost) percentage points.
- **Soil pH (`ph_clean`):**
  - **Acidic Soils (`pH < 5.5`, `n=79`):** Overprediction bias of **`+1.222568`** (Opt RF) and **`+1.089497`** (Opt XGBoost) pH units.
  - **Alkaline Soils (`pH > 8.0`, `n=289`):** Underprediction bias of **`-0.747334`** (Opt RF) and **`-0.679241`** (Opt XGBoost) pH units.

---

## 4. Regional Performance & Spatial Residual Autocorrelation (`50 km` Blocks)

- **State Error Concentration (Worst 5 Validation States by MAE):**
  - `ph_clean` (Opt XGBoost): `Goa (1.5460)`, `Ladakh (1.1873)`, `Tamil Nadu (0.7773)`, `Bihar (0.7461)`, `Andhra Pradesh (0.7226)`.
  - `oc_pct_clean` (Opt XGBoost): `Jammu & Kashmir (1.0439)`, `Himachal Pradesh (1.0128)`, `Goa (0.8432)`, `Uttarakhand (0.5896)`, `Arunachal Pradesh (0.5378)`.
  - Mountain/hilly high-OC states (`J&K`, `Himachal`, `Uttarakhand`, `NE`) and sparse coastal acidic pockets (`Goa`, `Assam`) account for the largest prediction errors.
- **Residual Spatial Autocorrelation (`k=8` Nearest 50 km Block Moran's I):**
  - `ph_clean`: `0.2484` (Opt RF) vs **`0.1990`** (Opt XGBoost) — positive spatial clustering remains unexplained by current remote-sensing predictors (e.g., parent rock mineralogy & unrecorded lab reagent).
  - `oc_pct_clean`: `0.1217` (Opt RF) vs **`0.0907`** (Opt XGBoost) — lower residual spatial clustering, confirming most OC variance is plot-scale soil management & right-skew noise rather than macro-climatic bias alone.
