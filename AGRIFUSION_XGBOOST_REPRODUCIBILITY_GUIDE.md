# AgriFusion XGBoost reproducibility guide

## Environment

Use Python 3.11.9 and XGBoost 3.2.0. The CPU model config uses `tree_method="hist"` and `device="cpu"`.

## Run

`& 'C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe' services/api/model_development/xgboost_models.py`

## Outputs

The runner writes:

- native XGBoost JSON models,
- validation and OOF prediction Parquet files,
- CV and validation metrics,
- gain, weight and cover feature importance,
- experiment and artifact manifests,
- actual/predicted and residual charts.
