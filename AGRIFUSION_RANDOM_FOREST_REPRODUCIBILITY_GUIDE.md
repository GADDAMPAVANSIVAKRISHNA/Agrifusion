# AgriFusion Random Forest reproducibility guide

## Environment

Use Python 3.11.9 with NumPy 2.4.6, pandas 3.1.2, PyArrow 26.0.1, SciPy 1.17.1, scikit-learn 1.9.1 and Joblib 1.6.0.

## Run

`& 'C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe' services/api/model_development/random_forest.py`

The runner reads only the training and validation split assignments. It does not create test predictions or test metrics.

## Fixed configuration

- 300 trees.
- Squared-error criterion.
- Maximum depth 20.
- Minimum split 5.
- Minimum leaf 3.
- Max features 0.7.
- Bootstrap enabled.
- Seed 42.
- 126 predictors.

## Outputs

The output directory contains:

- two Joblib Random Forest models,
- validation and OOF prediction Parquet files,
- CV and validation metric CSV files,
- impurity and permutation importance CSV files,
- experiment and artifact manifests,
- PNG/SVG charts,
- provenance and checksum files.
