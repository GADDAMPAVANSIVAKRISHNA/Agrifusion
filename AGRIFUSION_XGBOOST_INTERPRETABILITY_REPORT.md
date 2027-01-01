# AgriFusion XGBoost interpretability report

## Gain, weight and cover

Gain, weight and cover importance tables are available in `AGRIFUSION_XGBOOST_FEATURE_IMPORTANCE.csv`. Feature names are preserved from the 208-column transformed matrix.

## Interpretation limitations

- Gain and weight reflect tree splits, not causal effects.
- Continuous and correlated features can be split repeatedly.
- Categorical one-hot columns are source-grouped only in reporting when available.
- SHAP was not generated because it was not required and the local primary result is already complete.
- Modality ablation remains a separate experiment.
