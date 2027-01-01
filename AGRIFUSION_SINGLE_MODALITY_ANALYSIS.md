# AgriFusion Phase 6 Step 5 — Single-Modality Predictive Analysis

**Evaluation Scope:** Identical `7,000` training / `1,500` external validation rows (`233` `EPSG:7755` `50 km` spatial blocks; test set locked). Step 1 Simple & Linear baselines (`126` full predictors for Linear/Ridge) are shown for reference.

## 1. Single-Modality Ranking (`A01`–`A05`) vs Step 1 Baselines & Full Fusion (`A11`)

### Target: `ph_clean` (`pH units`)
- Step 1 References (`n=1,500`): Mean MAE `0.804820`, Median MAE `0.705625`, Linear MAE `0.582962`, Ridge MAE `0.581682`.

| Exp | Modality | Algorithm | Predictors | Val MAE | Val RMSE | Val R² | CV Mean MAE (±SD) | vs Median MAE | vs Ridge MAE | Beats Median? |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| `A11` | Full multimodal fusion | `xgboost` | 126 | `0.518648` | `0.678400` | `0.436776` | `0.543265 ± 0.021330` | `+26.50%` | `+10.84%` | Yes |
| `A11` | Full multimodal fusion | `random_forest` | 126 | `0.521346` | `0.683360` | `0.428509` | `0.561772 ± 0.025485` | `+26.12%` | `+10.37%` | Yes |
| `A04` | Historical weather only | `random_forest` | 34 | `0.532414` | `0.693409` | `0.411579` | `0.534567 ± 0.028424` | `+24.55%` | `+8.47%` | Yes |
| `A04` | Historical weather only | `xgboost` | 34 | `0.532999` | `0.697335` | `0.404897` | `0.535889 ± 0.022392` | `+24.46%` | `+8.37%` | Yes |
| `A03` | Landsat only | `random_forest` | 25 | `0.625665` | `0.799280` | `0.218179` | `0.696122 ± 0.021054` | `+11.33%` | `-7.56%` | Yes |
| `A03` | Landsat only | `xgboost` | 25 | `0.641358` | `0.824482` | `0.168099` | `0.689949 ± 0.018091` | `+9.11%` | `-10.26%` | Yes |
| `A02` | Sentinel-2 only | `xgboost` | 33 | `0.666997` | `0.868856` | `0.076142` | `0.750326 ± 0.021248` | `+5.47%` | `-14.67%` | Yes |
| `A02` | Sentinel-2 only | `random_forest` | 33 | `0.669120` | `0.848469` | `0.118988` | `0.748485 ± 0.023481` | `+5.17%` | `-15.03%` | Yes |
| `A05` | Terrain only | `random_forest` | 10 | `0.696029` | `0.872654` | `0.068049` | `0.772164 ± 0.049241` | `+1.36%` | `-19.66%` | Yes |
| `A05` | Terrain only | `xgboost` | 10 | `0.719941` | `0.910819` | `-0.015251` | `0.797715 ± 0.048807` | `-2.03%` | `-23.77%` | **No** |
| `A01` | Sentinel-1 only | `random_forest` | 24 | `0.767554` | `0.932705` | `-0.064629` | `0.855431 ± 0.032452` | `-8.78%` | `-31.95%` | **No** |
| `A01` | Sentinel-1 only | `xgboost` | 24 | `0.777774` | `0.955410` | `-0.117093` | `0.882349 ± 0.028542` | `-10.22%` | `-33.71%` | **No** |

- **`random_forest` Single-Modality Winners:** Best MAE: **`A04` (Historical weather only, `0.532414`)**; Best RMSE: `A04` (`0.693409`); Best R²: `A04` (`0.411579`). Poor performers failing to beat Median (`0.705625`): `['A01']`.
- **`xgboost` Single-Modality Winners:** Best MAE: **`A04` (Historical weather only, `0.532999`)**; Best RMSE: `A04` (`0.697335`); Best R²: `A04` (`0.404897`). Poor performers failing to beat Median (`0.705625`): `['A01', 'A05']`.

### Target: `oc_pct_clean` (`percentage points`)
- Step 1 References (`n=1,500`): Mean MAE `0.307966`, Median MAE `0.271018`, Linear MAE `0.275208`, Ridge MAE `0.274135`.

| Exp | Modality | Algorithm | Predictors | Val MAE | Val RMSE | Val R² | CV Mean MAE (±SD) | vs Median MAE | vs Ridge MAE | Beats Median? |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| `A04` | Historical weather only | `random_forest` | 34 | `0.257379` | `0.400035` | `0.152960` | `0.278007 ± 0.017124` | `+5.03%` | `+6.11%` | Yes |
| `A11` | Full multimodal fusion | `xgboost` | 126 | `0.257636` | `0.398901` | `0.157753` | `0.277313 ± 0.017728` | `+4.94%` | `+6.02%` | Yes |
| `A04` | Historical weather only | `xgboost` | 34 | `0.259397` | `0.404860` | `0.132404` | `0.276378 ± 0.015846` | `+4.29%` | `+5.38%` | Yes |
| `A11` | Full multimodal fusion | `random_forest` | 126 | `0.259780` | `0.397158` | `0.165101` | `0.277903 ± 0.017862` | `+4.15%` | `+5.24%` | Yes |
| `A05` | Terrain only | `xgboost` | 10 | `0.276367` | `0.414252` | `0.091684` | `0.291463 ± 0.018917` | `-1.97%` | `-0.81%` | **No** |
| `A05` | Terrain only | `random_forest` | 10 | `0.276416` | `0.410175` | `0.109472` | `0.288890 ± 0.019064` | `-1.99%` | `-0.83%` | **No** |
| `A03` | Landsat only | `xgboost` | 25 | `0.284145` | `0.423568` | `0.050368` | `0.297231 ± 0.014892` | `-4.84%` | `-3.65%` | **No** |
| `A03` | Landsat only | `random_forest` | 25 | `0.284794` | `0.422253` | `0.056255` | `0.296311 ± 0.012454` | `-5.08%` | `-3.89%` | **No** |
| `A02` | Sentinel-2 only | `random_forest` | 33 | `0.293341` | `0.428550` | `0.027899` | `0.305143 ± 0.009134` | `-8.24%` | `-7.01%` | **No** |
| `A02` | Sentinel-2 only | `xgboost` | 33 | `0.294680` | `0.432220` | `0.011180` | `0.305876 ± 0.009216` | `-8.73%` | `-7.49%` | **No** |
| `A01` | Sentinel-1 only | `random_forest` | 24 | `0.301699` | `0.434945` | `-0.001331` | `0.314559 ± 0.009461` | `-11.32%` | `-10.05%` | **No** |
| `A01` | Sentinel-1 only | `xgboost` | 24 | `0.303134` | `0.439544` | `-0.022616` | `0.317478 ± 0.010369` | `-11.85%` | `-10.58%` | **No** |

- **`random_forest` Single-Modality Winners:** Best MAE: **`A04` (Historical weather only, `0.257379`)**; Best RMSE: `A04` (`0.400035`); Best R²: `A04` (`0.152960`). Poor performers failing to beat Median (`0.271018`): `['A01', 'A02', 'A03', 'A05']`.
- **`xgboost` Single-Modality Winners:** Best MAE: **`A04` (Historical weather only, `0.259397`)**; Best RMSE: `A04` (`0.404860`); Best R²: `A04` (`0.132404`). Poor performers failing to beat Median (`0.271018`): `['A01', 'A02', 'A03', 'A05']`.

## 2. Scientific Interpretation (Correlation ≠ Soil Causation)
- Historical ERA5-Land climate windows (`A04`) encode regional agro-climatic moisture/temperature regimes strongly associated with weathered tropical vs semi-arid Indian soil pH and organic matter accumulation (~11 km grid), explaining higher single-modality R² than instantaneous SAR or optical spectra alone.
- Sentinel-1 SAR (`A01`) alone reflects canopy/surface roughness and transient topsoil moisture across mixed cropping calendars rather than direct mineral chemistry, yielding negative held-out R² (`R² < 0`) and failing to beat the constant Median baseline on both targets.
- Optical sensors (`A02` Sentinel-2, `A03` Landsat) carry stronger indirect vegetation/bare-soil cues than SAR, yet individually trail ERA5-Land weather alone and show sensor-specific gaps when crop cover masks topsoil.
