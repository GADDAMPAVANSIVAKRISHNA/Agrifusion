# AgriFusion Phase 5 Step 5 split distribution report

## Primary split

The primary split is reproducible under seed `42` and uses whole `EPSG:7755` 50 km blocks:

| Split | Records | Unique locations | 50 km blocks | States | Districts | Complete | Partial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 7,000 | 7,000 | 690 | 29 | 593 | 6,823 | 177 |
| Validation | 1,500 | 1,500 | 233 | 23 | 273 | 1,446 | 54 |
| Test | 1,500 | 1,500 | 233 | 23 | 266 | 1,444 | 56 |

All 10,000 location groups are unique in the source; no repeated location group is intentionally split across primary partitions.

## Block-size evaluation

| Block size | Train | Validation | Test | Block counts train/validation/test |
|---|---:|---:|---:|---|
| 25 km | 7,000 | 1,500 | 1,500 | 1,809 / 809 / 809 |
| 50 km | 7,000 | 1,500 | 1,500 | 690 / 233 / 233 |
| 100 km | 7,000 | 1,500 | 1,500 | 202 / 72 / 71 |

The 50 km strategy is selected as the initial balance between the sparse 25 km blocks and the coarser 100 km blocks.

## Target split counts

| Target | Eligible | Train | Validation | Test | Complete | Partial |
|---|---:|---:|---:|---:|---:|---:|
| pH | 10,000 | 7,000 | 1,500 | 1,500 | 9,713 | 287 |
| Organic carbon | 10,000 | 7,000 | 1,500 | 1,500 | 9,713 | 287 |
| Available nitrogen | 8,422 | 5,849 | 1,311 | 1,262 | 8,138 | 284 |
| EC | 9,985 | 6,989 | 1,498 | 1,498 | 9,700 | 285 |
| Available phosphorus | 9,919 | 6,927 | 1,497 | 1,495 | 9,632 | 287 |
| Available potassium | 9,924 | 6,930 | 1,497 | 1,497 | 9,637 | 287 |

P and K remain separate assessment targets and are not approved default baselines.

## Primary target distributions

| Target | Train median | Validation median | Test median | Train mean | Validation mean | Test mean |
|---|---:|---:|---:|---:|---:|---:|
| pH | 7.20 | 7.30 | 7.24 | 6.921 | 7.177 | 7.107 |
| OC (%) | 0.5105 | 0.480 | 0.510 | 0.635 | 0.526 | 0.608 |
| Available N (kg/ha) | 231.0 | 222.0 | 209.0 | 262.924 | 221.421 | 227.015 |
| EC (dS/m) | 0.30 | 0.28 | 0.30 | 0.538 | 0.470 | 0.514 |

Natural geographic differences remain visible: training covers 29 states and 593 districts, while validation and test have 23 states and 273/266 districts. The test set was not rebalanced or rewritten to improve target statistics.

The detailed 18-target/split quantile table is stored in `services/api/data/features/stage_10000_splits_v1.0.0/split_distribution.json`.
