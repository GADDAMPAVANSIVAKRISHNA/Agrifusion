# AgriFusion Confirmatory Frozen Preprocessing Audit (Step 3)

- **Generated (UTC):** `2026-12-19T04:53:44.636047+00:00`
- **Guardrail Status:** Strictly `transform()` only using frozen Phase 6 `.joblib` and `preprocessor_meta.json` artifacts inside active runtime tripwires blocking `.fit()`, `.fit_transform()`, `.partial_fit()`, `.predict()`, and `nn.Module.forward()`. Zero confirmatory labels accessed.

## Model-by-Model Frozen Preprocessing Audit (`8` Selected Models)

| Model ID | Runtime | Raw -> Transformed Dim | Imputer / Scaler | OHE / Indicators | Missing Values Imputed | Native NaNs Preserved | Target Transform |
|---|---|---|---:|---:|---:|---:|---|
| `S4_opt_xgboost_ph_clean` | `python311_tabular` | `126 -> 130` | None (OneHotEncoder only) | 5 OHE; 0 ind (native NaN) | `0` rows (`0` cells) | `976` | Direct original unit (no y-scaling) |
| `S6_D01_oc_pct_clean` | `python314_torch` | `44 -> 48` | static_transformer.joblib (Imputer + StandardScaler) | 5 OHE; 0 active ind (0 train NaN) | `2` rows (`66` cells) | `0` | z-scored train stats (`preprocessor_meta.json`) |
| `S5_A10_random_forest_oc_pct_clean` | `python311_tabular` | `44 -> 48` | SimpleImputer(median, standalone == pipeline) | 5 OHE; 0 active ind (0 train NaN) | `2` rows (`66` cells) | `0` | Direct original unit (no y-scaling) |
| `S7_M03` | `python314_torch` | `44 -> 48` | static_transformer.joblib (Imputer + StandardScaler) | 5 OHE; 0 active ind (0 train NaN) | `2` rows (`66` cells) | `0` | z-scored train stats (`preprocessor_meta.json`) |
| `S6_D01_ph_clean` | `python314_torch` | `44 -> 48` | static_transformer.joblib (Imputer + StandardScaler) | 5 OHE; 0 active ind (0 train NaN) | `2` rows (`66` cells) | `0` | z-scored train stats (`preprocessor_meta.json`) |
| `S1_ridge_oc_pct_clean` | `python311_tabular` | `126 -> 208` | Isolated Pipeline ColumnTransformer (Imputer + StandardScaler) | 5 OHE; 78 active ind | `75` rows (`976` cells) | `0` | Direct original unit (no y-scaling) |
| `S7_M05` | `python314_torch` | `44 -> 48` | static_transformer.joblib (Imputer + StandardScaler) | 5 OHE; 0 active ind (0 train NaN) | `2` rows (`66` cells) | `0` | z-scored train stats (`preprocessor_meta.json`) |
| `S6_D05_moddrop15_ph_clean` | `python314_torch` | `44 -> 48` | static_transformer.joblib (Imputer + StandardScaler) | 5 OHE; 0 active ind (0 train NaN) | `2` rows (`66` cells) | `0` | z-scored train stats (`preprocessor_meta.json`) |

## Critical Preprocessing Findings
- **`S1_ridge_oc_pct_clean` Isolation:** Preprocessing was embedded inside an sklearn `Pipeline` (`oc_pct_clean_ridge_model.joblib`). Step 3 isolated `pipe.named_steps['preprocessor']` (`ColumnTransformer` -> `948 × 208`) WITHOUT invoking `pipe.predict()` or touching `Ridge.coef_`. Its `SimpleImputer(add_indicator=True)` carries **`78` active missingness indicators** observed during 7,000-row training alongside `125` standardized numeric features and `5` OHE categories.
- **`S5_A10_random_forest_oc_pct_clean` Standalone == Pipeline Parity:** `A10_oc_pct_clean_random_forest_preprocessor.joblib` and `pipe.named_steps['preprocessor']` agree with **`0.0`** max absolute difference across all `948 × 48` values.
- **`66` vs `68` Imputed Static Cells on Offshore Points:** The `2` offshore Bay of Bengal rows have `NaN` across `33` ERA5 variables, while `wx_90d_heat_days_gt35c` defaults to integer `0` when ERA5-Land is unavailable (`batch_extractor.py` convention). Hence `2 × 33 = 66` static cells are silently training-median imputed on `D01`, `M03`, `M05`, `D05`, `A10`, and `S1_ridge` (even though zero real weather exists there). `SimpleImputer(add_indicator=True)` on static Wx+Ter columns produces **`0` indicator columns** because training had `0` missing static rows.
- **Cross-Runtime Check (`static_transformer.joblib`):** Pickled under `sklearn 1.9.0` (matching Python `3.14.5` cleanly with zero warnings); verified across Python `3.11.9` (`sklearn 1.9.1`) -> **`0.0`** max absolute difference across all `948 × 48` transformed values.
