# AgriFusion baseline reproducibility guide

## Environment

Use the Python 3.11 interpreter outside the production API container:

`C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe`

Record package versions from `python -m pip freeze` or the experiment manifest.

## Run

From `C:\OpenFarm\OpenFarm`, run:

`& 'C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe' services/api/model_development/baselines.py`

## Scope

The runner loads only training and validation rows. It does not generate test predictions or test metrics.

## Outputs

Outputs are written to `services/api/model_development/phase6_step1_output/`:

- validation and out-of-fold prediction Parquet files,
- Joblib models,
- CSV metric summaries,
- experiment and artifact manifests,
- PNG/SVG residual and actual-predicted charts.
