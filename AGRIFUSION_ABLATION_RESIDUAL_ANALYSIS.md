# AgriFusion Phase 6 Step 5 — Regional, Regime, Temporal & Spatial Residual Analysis

## 1. Spatial Residual Autocorrelation (`k=8` Nearest `50 km` Blocks Moran's I)

| Target | Config | RF Moran's I | XGBoost Moran's I |
| :--- | :--- | ---: | ---: |
| `ph_clean` | `A01` (A01 S1) | `0.5021` | `0.4816` |
| `ph_clean` | `A02` (A02 S2) | `0.3955` | `0.3546` |
| `ph_clean` | `A03` (A03 LS) | `0.2968` | `0.2524` |
| `ph_clean` | `A04` (A04 Wx) | `0.2426` | `0.2026` |
| `ph_clean` | `A05` (A05 Ter) | `0.4952` | `0.4716` |
| `ph_clean` | `A07` (A07 Sat) | `0.3141` | `0.2705` |
| `ph_clean` | `A08` (A08 Sat+Wx) | `0.2640` | `0.2107` |
| `ph_clean` | `A09` (A09 Sat+Ter) | `0.3513` | `0.3113` |
| `ph_clean` | `A10` (A10 Wx+Ter) | `0.2447` | `0.2027` |
| `ph_clean` | `A11` (A11 Full) | `0.2484` | `0.1990` |
| `ph_clean` | `A12` (A12 -S1) | `0.2460` | `0.1982` |
| `ph_clean` | `A13` (A13 -S2) | `0.2471` | `0.1808` |
| `ph_clean` | `A14` (A14 -LS) | `0.2539` | `0.2137` |
| `oc_pct_clean` | `A01` (A01 S1) | `0.2185` | `0.2163` |
| `oc_pct_clean` | `A02` (A02 S2) | `0.1934` | `0.1807` |
| `oc_pct_clean` | `A03` (A03 LS) | `0.1751` | `0.1598` |
| `oc_pct_clean` | `A04` (A04 Wx) | `0.1065` | `0.0679` |
| `oc_pct_clean` | `A05` (A05 Ter) | `0.1774` | `0.1716` |
| `oc_pct_clean` | `A07` (A07 Sat) | `0.1835` | `0.1640` |
| `oc_pct_clean` | `A08` (A08 Sat+Wx) | `0.1098` | `0.0891` |
| `oc_pct_clean` | `A09` (A09 Sat+Ter) | `0.1565` | `0.1429` |
| `oc_pct_clean` | `A10` (A10 Wx+Ter) | `0.1073` | `0.0809` |
| `oc_pct_clean` | `A11` (A11 Full) | `0.1217` | `0.0907` |
| `oc_pct_clean` | `A12` (A12 -S1) | `0.1144` | `0.0872` |
| `oc_pct_clean` | `A13` (A13 -S2) | `0.1164` | `0.0858` |
| `oc_pct_clean` | `A14` (A14 -LS) | `0.1174` | `0.0875` |

## 2. Target Tail Regime Regression-to-Mean Biases (`A02` vs `A04` vs `A07` vs `A10` vs `A11`)

| Target | Algo | Regime | `n` | `A02 S2` Bias (MAE) | `A04 Wx` Bias (MAE) | `A07 Sat` Bias (MAE) | `A10 Wx+Ter` Bias (MAE) | `A11 Full` Bias (MAE) |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `ph_clean` | `random_forest` | `acidic_lt_5.5` | 79 | `+1.508` (`1.508`) | `+1.208` (`1.211`) | `+1.400` (`1.400`) | `+1.214` (`1.215`) | `+1.223` (`1.226`) |
| `ph_clean` | `random_forest` | `neutral_5.5_to_8.0` | 1132 | `-0.182` (`0.506`) | `-0.059` (`0.435`) | `-0.146` (`0.476`) | `-0.054` (`0.414`) | `-0.069` (`0.411`) |
| `ph_clean` | `random_forest` | `alkaline_gt_8.0` | 289 | `-1.071` (`1.078`) | `-0.711` (`0.728`) | `-0.958` (`0.966`) | `-0.733` (`0.747`) | `-0.747` (`0.762`) |
| `ph_clean` | `xgboost` | `acidic_lt_5.5` | 79 | `+1.468` (`1.468`) | `+1.104` (`1.125`) | `+1.383` (`1.383`) | `+1.100` (`1.103`) | `+1.089` (`1.093`) |
| `ph_clean` | `xgboost` | `neutral_5.5_to_8.0` | 1132 | `-0.159` (`0.524`) | `-0.039` (`0.451`) | `-0.108` (`0.489`) | `-0.013` (`0.433`) | `-0.032` (`0.432`) |
| `ph_clean` | `xgboost` | `alkaline_gt_8.0` | 289 | `-0.998` (`1.009`) | `-0.672` (`0.693`) | `-0.888` (`0.897`) | `-0.713` (`0.724`) | `-0.679` (`0.703`) |
| `oc_pct_clean` | `random_forest` | `low_oc_le_0.30` | 371 | `+0.365` (`0.365`) | `+0.287` (`0.287`) | `+0.343` (`0.343`) | `+0.286` (`0.286`) | `+0.296` (`0.296`) |
| `oc_pct_clean` | `random_forest` | `mid_oc_0.30_to_1.00` | 965 | `+0.084` (`0.169`) | `+0.033` (`0.151`) | `+0.071` (`0.165`) | `+0.029` (`0.153`) | `+0.033` (`0.155`) |
| `oc_pct_clean` | `random_forest` | `high_oc_ge_1.00` | 164 | `-0.861` (`0.861`) | `-0.816` (`0.818`) | `-0.849` (`0.850`) | `-0.789` (`0.793`) | `-0.794` (`0.798`) |
| `oc_pct_clean` | `xgboost` | `low_oc_le_0.30` | 371 | `+0.355` (`0.355`) | `+0.276` (`0.276`) | `+0.325` (`0.325`) | `+0.276` (`0.277`) | `+0.275` (`0.276`) |
| `oc_pct_clean` | `xgboost` | `mid_oc_0.30_to_1.00` | 965 | `+0.075` (`0.173`) | `+0.029` (`0.159`) | `+0.062` (`0.171`) | `+0.021` (`0.162`) | `+0.021` (`0.160`) |
| `oc_pct_clean` | `xgboost` | `high_oc_ge_1.00` | 164 | `-0.869` (`0.872`) | `-0.792` (`0.809`) | `-0.852` (`0.853`) | `-0.764` (`0.786`) | `-0.775` (`0.791`) |

## 3. Agroclimatic Region MAE (`XGBoost`, Validation `n=1,500`)

| Target | Agroclimatic Region | `n` | `A02 S2` | `A04 Wx` | `A07 Sat` | `A10 Wx+Ter` | `A11 Full` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ph_clean` | Central Plateau & Hills | 232 | `0.4924` | `0.4679` | `0.4711` | `0.4565` | `0.4441` |
| `ph_clean` | East Coast & Eastern Plateau | 13 | `0.6525` | `0.8166` | `0.5811` | `0.8236` | `0.6952` |
| `ph_clean` | East Coast & Southern Plains | 93 | `0.8708` | `0.7914` | `0.8595` | `0.7934` | `0.7773` |
| `ph_clean` | Eastern Himalayas | 40 | `0.8879` | `0.3529` | `0.7066` | `0.3221` | `0.3766` |
| `ph_clean` | Eastern Plateau & Hills | 118 | `0.6522` | `0.6339` | `0.6394` | `0.5664` | `0.5634` |
| `ph_clean` | Gujarat Plains & Arid West | 41 | `0.4392` | `0.4449` | `0.4610` | `0.4882` | `0.4417` |
| `ph_clean` | Middle Gangetic Plains | 8 | `0.5817` | `0.8538` | `0.5470` | `0.7478` | `0.7461` |
| `ph_clean` | Southern & Western Plateau | 179 | `0.8020` | `0.6615` | `0.7629` | `0.6042` | `0.6202` |
| `ph_clean` | Southern Plateau & East Coast | 160 | `0.9208` | `0.6717` | `0.8040` | `0.7088` | `0.7226` |
| `ph_clean` | Trans-Gangetic Plains | 6 | `0.8776` | `0.8011` | `0.7165` | `0.6738` | `0.5823` |
| `ph_clean` | Upper & Middle Gangetic Plains | 171 | `0.4235` | `0.3070` | `0.4008` | `0.3069` | `0.3201` |
| `ph_clean` | West Coast Plains | 6 | `1.6416` | `0.6709` | `1.7377` | `1.2567` | `1.5460` |
| `ph_clean` | Western Arid & Semi-Arid | 175 | `0.6216` | `0.3624` | `0.5479` | `0.3650` | `0.3573` |
| `ph_clean` | Western Himalayas | 16 | `0.5287` | `0.6179` | `0.5750` | `0.6328` | `0.5526` |
| `ph_clean` | Western Plateau & Hills | 237 | `0.6676` | `0.5439` | `0.5824` | `0.5383` | `0.5029` |
| `oc_pct_clean` | Central Plateau & Hills | 232 | `0.2477` | `0.2377` | `0.2438` | `0.2427` | `0.2431` |
| `oc_pct_clean` | East Coast & Eastern Plateau | 13 | `0.3315` | `0.2737` | `0.2953` | `0.2655` | `0.2818` |
| `oc_pct_clean` | East Coast & Southern Plains | 93 | `0.3004` | `0.2488` | `0.2721` | `0.2557` | `0.2502` |
| `oc_pct_clean` | Eastern Himalayas | 40 | `0.4343` | `0.4888` | `0.4799` | `0.4787` | `0.4551` |
| `oc_pct_clean` | Eastern Plateau & Hills | 118 | `0.2439` | `0.1778` | `0.2371` | `0.1828` | `0.1942` |
| `oc_pct_clean` | Gujarat Plains & Arid West | 41 | `0.1987` | `0.1977` | `0.1996` | `0.1822` | `0.1709` |
| `oc_pct_clean` | Middle Gangetic Plains | 8 | `0.2417` | `0.2250` | `0.1593` | `0.1965` | `0.1855` |
| `oc_pct_clean` | Southern & Western Plateau | 179 | `0.3912` | `0.3528` | `0.3961` | `0.3333` | `0.3393` |
| `oc_pct_clean` | Southern Plateau & East Coast | 160 | `0.3455` | `0.3473` | `0.3318` | `0.3513` | `0.3440` |
| `oc_pct_clean` | Trans-Gangetic Plains | 6 | `0.1658` | `0.1529` | `0.2126` | `0.1502` | `0.1865` |
| `oc_pct_clean` | Upper & Middle Gangetic Plains | 171 | `0.2304` | `0.1312` | `0.1962` | `0.1415` | `0.1404` |
| `oc_pct_clean` | West Coast Plains | 6 | `0.3419` | `1.1084` | `0.3629` | `1.0757` | `0.8432` |
| `oc_pct_clean` | Western Arid & Semi-Arid | 175 | `0.1964` | `0.1494` | `0.1779` | `0.1487` | `0.1492` |
| `oc_pct_clean` | Western Himalayas | 16 | `0.8205` | `0.7947` | `0.7695` | `0.8230` | `0.7845` |
| `oc_pct_clean` | Western Plateau & Hills | 237 | `0.3333` | `0.2879` | `0.3227` | `0.2823` | `0.2868` |

## 4. Temporal Validation Periods (`2023` vs `2024 Pre-June 6` vs `2024 Post-June 6`)

| Target | Algo | Period | `n` | `A04 Wx` MAE | `A07 Sat` MAE | `A10 Wx+Ter` MAE | `A11 Full` MAE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `ph_clean` | `random_forest` | `2023` | 157 | `0.6273` | `0.6247` | `0.6094` | `0.5958` |
| `ph_clean` | `random_forest` | `2024_pre_june6` | 892 | `0.5254` | `0.6442` | `0.5073` | `0.5154` |
| `ph_clean` | `random_forest` | `2024_ge_june6` | 451 | `0.5133` | `0.5671` | `0.5150` | `0.5072` |
| `ph_clean` | `xgboost` | `2023` | 157 | `0.6082` | `0.6722` | `0.6255` | `0.5936` |
| `ph_clean` | `xgboost` | `2024_pre_june6` | 892 | `0.5304` | `0.6257` | `0.5054` | `0.5105` |
| `ph_clean` | `xgboost` | `2024_ge_june6` | 451 | `0.5120` | `0.5739` | `0.5266` | `0.5087` |
| `oc_pct_clean` | `random_forest` | `2023` | 157 | `0.2686` | `0.2862` | `0.2820` | `0.2818` |
| `oc_pct_clean` | `random_forest` | `2024_pre_june6` | 892 | `0.2466` | `0.2814` | `0.2427` | `0.2474` |
| `oc_pct_clean` | `random_forest` | `2024_ge_june6` | 451 | `0.2748` | `0.2868` | `0.2734` | `0.2766` |
| `oc_pct_clean` | `xgboost` | `2023` | 157 | `0.2834` | `0.2841` | `0.2930` | `0.2831` |
| `oc_pct_clean` | `xgboost` | `2024_pre_june6` | 892 | `0.2522` | `0.2785` | `0.2481` | `0.2455` |
| `oc_pct_clean` | `xgboost` | `2024_ge_june6` | 451 | `0.2653` | `0.2928` | `0.2670` | `0.2727` |

## 5. Worst-Error States (`n >= 10` for Stability vs Small-Sample Flagging, XGBoost `A11` vs `A04`/`A07`)

| Target | State | `n` | Small `n<20` Caution | `A04 Wx` MAE | `A07 Sat` MAE | `A11 Full` MAE |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: |
| `ph_clean` | Goa | 6 | Yes | `0.6709` | `1.7377` | `1.5460` |
| `ph_clean` | Ladakh | 1 | Yes | `1.4968` | `0.8064` | `1.1873` |
| `ph_clean` | Tamil Nadu | 93 | No | `0.7914` | `0.8595` | `0.7773` |
| `ph_clean` | Bihar | 8 | Yes | `0.8538` | `0.5470` | `0.7461` |
| `ph_clean` | Andhra Pradesh | 160 | No | `0.6717` | `0.8040` | `0.7226` |
| `ph_clean` | Odisha | 13 | Yes | `0.8166` | `0.5811` | `0.6952` |
| `ph_clean` | Karnataka | 179 | No | `0.6615` | `0.7629` | `0.6202` |
| `ph_clean` | Jammu And Kashmir | 5 | Yes | `0.6560` | `0.4225` | `0.5954` |
| `oc_pct_clean` | Jammu And Kashmir | 5 | Yes | `1.0191` | `1.2624` | `1.0439` |
| `oc_pct_clean` | Himachal Pradesh | 2 | Yes | `1.0403` | `1.2110` | `1.0128` |
| `oc_pct_clean` | Goa | 6 | Yes | `1.1084` | `0.3629` | `0.8432` |
| `oc_pct_clean` | Uttarakhand | 9 | Yes | `0.6154` | `0.3976` | `0.5896` |
| `oc_pct_clean` | Arunachal Pradesh | 26 | No | `0.5390` | `0.5587` | `0.5378` |
| `oc_pct_clean` | Tripura | 2 | Yes | `0.5126` | `0.4901` | `0.4666` |
| `oc_pct_clean` | Andhra Pradesh | 160 | No | `0.3473` | `0.3318` | `0.3440` |
| `oc_pct_clean` | Karnataka | 179 | No | `0.3528` | `0.3961` | `0.3393` |
