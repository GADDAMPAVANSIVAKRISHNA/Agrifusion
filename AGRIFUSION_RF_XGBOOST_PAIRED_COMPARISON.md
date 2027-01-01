# AgriFusion Random Forest versus XGBoost paired comparison

## Soil pH

- Identical validation records: 1,500.
- RF lower absolute error: 780.
- XGBoost lower absolute error: 720.
- Mean absolute-error difference (XGBoost minus RF): +0.008318 pH units.
- Block-bootstrap mean difference: +0.003114 pH units.
- 5th percentile: -0.009239.
- 95th percentile: +0.015708.

The interval crosses zero. This is not evidence of statistically significant XGBoost superiority.

## Organic carbon

- Identical validation records: 1,500.
- RF lower absolute error: 789.
- XGBoost lower absolute error: 711.
- Mean absolute-error difference (XGBoost minus RF): +0.004124 percentage points.
- Block-bootstrap mean difference: +0.002521 percentage points.
- 5th percentile: -0.005632.
- 95th percentile: +0.010439.

The interval crosses zero. XGBoost does not show a supported paired superiority over Random Forest.
