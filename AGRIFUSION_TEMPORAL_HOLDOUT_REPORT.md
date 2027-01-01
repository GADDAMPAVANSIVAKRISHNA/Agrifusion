# AgriFusion temporal holdout report

## Available sampling period

- Minimum sample date: 2023-04-15.
- Maximum sample date: 2024-09-26.
- Unique sampling dates: 385.
- The dataset represents only 2023-2024 and cannot establish multi-year or long-term temporal generalization.

## Chronological holdout

A latest-date tail holdout is assigned at or after `2024-06-06`, covering 2,422 records. This is an additional temporal experiment, not a replacement for the primary spatial test set.

The combined primary test and temporal holdout contains 417 records. Spatial and temporal holdout strategies are therefore reported separately.

## Coverage and caveats

- The candidate selection is concentrated in 2024 March-July, with 2023 April-September sparse.
- Satellite and weather availability must be audited separately by target and partition.
- The cutoff remains prespecified and will not be changed based on model performance.
- No future satellite acquisition, weather observation or sequence item is included.
- Long-term temporal extrapolation remains scientifically unsupported.

## Regional generalization experiment

Two agroclimatic groups are reserved for an exploratory regional holdout:

- Western Himalayas.
- Island Humid Tropics.

The regional holdout contains 570 records. It is not the primary test partition and will not be tuned or modified from model performance.
