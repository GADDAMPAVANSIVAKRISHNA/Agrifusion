# AgriFusion Phase 6 Step 1 residual analysis

## Validation residual summary

| Target | Algorithm | Residual mean | Residual median | Residual std | Negative / positive residuals |
|---|---|---:|---:|---:|---:|
| pH | Mean | -0.355772 | -0.479004 | 0.904253 | 1077 / 423 |
| pH | Median | -0.076767 | -0.200000 | 0.904253 | 889 / 560 |
| pH | Linear | -0.152616 | -0.154359 | 0.742309 | 888 / 612 |
| pH | Ridge | -0.154434 | -0.152463 | 0.740602 | 886 / 614 |
| OC (%) | Mean | 0.063756 | 0.174558 | 0.434801 | 424 / 1076 |
| OC (%) | Median | -0.060301 | 0.050500 | 0.434801 | 624 / 876 |
| OC (%) | Linear | 0.012062 | 0.094095 | 0.409751 | 553 / 947 |
| OC (%) | Ridge | 0.011921 | 0.092324 | 0.409520 | 543 / 957 |

## Findings

- Mean pH and median pH show clear systematic underprediction across the validation target mean.
- Linear/Ridge pH residual bias is reduced compared with mean/median, but still negative.
- OC mean overpredicts the validation mean by 0.063756 percentage points; median underpredicts by 0.060301.
- Linear/Ridge OC residual bias is close to zero, but residual tails remain large due to the maximum and minimum target range.
- Linear and Ridge predictions should not be interpreted causally or clipped without a separate policy.

## Linear stability

| Target | Algorithm | Transformed features | Rank | Rank deficient | Max absolute coefficient |
|---|---|---:|---:|---|---:|
| pH | Linear | 208 | 130 | Yes | 231.602369 |
| pH | Ridge | 208 | 130 | Yes | 1.150444 |
| OC | Linear | 208 | 130 | Yes | 100.515177 |
| OC | Ridge | 208 | 130 | Yes | 0.357907 |

The transformed matrix is rank deficient. Ridge substantially reduces extreme coefficient magnitudes.

## Spatial residual dependence

A descriptive Pearson correlation of each validation residual with the mean residual of its up to ten nearest validation neighbours was calculated. Linear/Ridge values are lower than mean/median baselines:

- pH Linear 0.460, Ridge 0.462.
- OC Linear 0.496, Ridge 0.497.

This is not a formal Moran-I statistic and must not be interpreted as complete spatial independence.
