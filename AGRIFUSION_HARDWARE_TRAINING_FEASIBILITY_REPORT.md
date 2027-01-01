# AgriFusion hardware and training feasibility

## Measured local resources

- Platform: Windows 11 AMD64.
- Logical CPUs: 16.
- Physical CPUs: 8.
- RAM: 13.86 GB.
- Free disk: 201.37 GB.
- PyTorch: 2.15.0 CPU build.
- CUDA: unavailable.
- Device count: 0.
- NVIDIA SMI: unavailable.
- XGBoost: not installed in the current Python 3.14 host environment.

These are measured facts, not future estimates.

## Feasibility

### Random Forest

Feasible on CPU. Limit initial trees and parallelism to memory. Use the 126-column matrix, preserve missingness, and run only inside spatial CV. A first benchmark should use the 7,000-row training partition and 1,500-row validation partition.

### XGBoost

Feasible after installing a compatible XGBoost build. Native missing-value support is possible, but its availability is not assumed in the current environment. Avoid model training until the package is installed and the selected Python environment is validated.

### Linear/Ridge

Feasible immediately on CPU. It is the first interpretable spatially evaluated baseline.

### Small PyTorch models

Feasible on CPU with small temporal dimensions and small batch sizes. CPU-only operation will be slow for repeated hyperparameter searches.

### Temporal Transformer / 1D CNN

The numerical sequence interface is suitable for a temporal Transformer or 1D CNN. CPU training is feasible for one or two small development runs, not broad GPU-style search. A GPU is recommended for repeated hyperparameter tuning.

### Spatial CNN

Not feasible or scientifically supported. The sequences contain point observations only and genuine spatial image patches are unavailable.
