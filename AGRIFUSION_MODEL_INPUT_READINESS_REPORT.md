# AgriFusion model input readiness

## Tabular interface

- Source: 10,000-row fused Parquet.
- Default final predictor count: 126.
- Master split: 7,000 train, 1,500 validation, 1,500 test.
- Missing values are retained, not fabricated.
- One categorical field (`ter_landform_class`) is configured for training-only one-hot encoding.
- 125 numeric features were available in the preprocessing smoke test.

The input interface loaded all target views and preserved master split assignments.

## Baseline interfaces

- Mean and median references: ready.
- Linear/Ridge: ready.
- Random Forest: ready as a future CPU baseline.
- XGBoost: package not currently installed; implementation is ready only after environment validation.

## Sequence interface

- 10,000 aligned sequence rows.
- S1: 9,903 available, 3 features, variable length.
- S2: 9,879 available, 3 features, variable length.
- Landsat: 9,895 available, 2 features, variable length.
- Padding, availability, time offsets and target masks are documented.
- No genuine spatial image patches are available.

Temporal Transformer and 1D temporal CNN interfaces are feasible. Spatial CNN and Transformer-CNN image components are not ready.
