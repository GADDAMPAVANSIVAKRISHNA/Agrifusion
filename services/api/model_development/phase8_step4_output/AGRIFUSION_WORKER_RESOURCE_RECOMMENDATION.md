# Real Model Latency, Memory Benchmark & Worker Budget Recommendation

## Latency & Throughput (`n=128` Dev Fixtures)
| Model ID | Runtime | Cold 1-Row (ms) | Warm Median (ms) | Warm p95 (ms) | `bs=64` (ms) | Throughput (rows/s) |
|---|---|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `python311_tabular` | `3.63` | `2.195` | `3.619` | `9.57` | `13375.1` |
| `S6_D01_oc_pct_clean` | `python314_torch` | `1.001` | `1.001` | `1.43` | `1.373` | `93226.5` |
| `S5_A10_random_forest_oc_pct_clean` | `python311_tabular` | `23.985` | `27.899` | `34.844` | `65.809` | `1945.0` |
| `S7_M03` | `python314_torch` | `7.569` | `6.684` | `9.154` | `34.016` | `3762.9` |
| `S6_D01_ph_clean` | `python314_torch` | `0.796` | `0.767` | `1.013` | `1.439` | `88950.7` |
| `S1_ridge_oc_pct_clean` | `python311_tabular` | `0.417` | `0.28` | `0.447` | `0.633` | `202211.7` |
| `S7_M05` | `python314_torch` | `8.29` | `8.405` | `9.05` | `40.435` | `3165.6` |
| `S6_D05_moddrop15_ph_clean` | `python314_torch` | `6.804` | `6.607` | `10.118` | `33.847` | `3781.7` |

## OS Process Peak Working-Set Memory (`peak_wset` on Windows)
| Model ID | Runtime | Isolation Mode | Start RSS (MiB) | After Load (MiB) | **Peak RSS (MiB)** |
|---|---|---|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `python311_tabular` | `fresh_py311_subprocess` | `152.34` | `181.22` | **`269.63`** |
| `S6_D01_oc_pct_clean` | `python314_torch` | `py314_in_process_lru1` | `410.38` | `411.69` | **`420.43`** |
| `S5_A10_random_forest_oc_pct_clean` | `python311_tabular` | `fresh_py311_subprocess` | `152.03` | `181.45` | **`181.52`** |
| `S7_M03` | `python314_torch` | `py314_in_process_lru1` | `421.71` | `426.6` | **`430.31`** |
| `S6_D01_ph_clean` | `python314_torch` | `py314_in_process_lru1` | `424.55` | `424.43` | **`430.31`** |
| `S1_ridge_oc_pct_clean` | `python311_tabular` | `fresh_py311_subprocess` | `152.41` | `175.94` | **`175.98`** |
| `S7_M05` | `python314_torch` | `py314_in_process_lru1` | `428.91` | `428.73` | **`431.27`** |
| `S6_D05_moddrop15_ph_clean` | `python314_torch` | `py314_in_process_lru1` | `428.84` | `425.42` | **`431.27`** |
| `COLOAD_D01_pH_plus_D01_OC` | `python314_torch` | `py314_coload_lru2` | `426.19` | `426.19` | **`431.27`** |

- **Observed Process Peaks:** Py3.14 overall coordinator peak = **`431.27 MiB`**; Py3.11 max subprocess peak = **`269.63 MiB`**. Co-loaded `D01 pH + D01 OC` batch run = `3335.89 ms`.

## Budget Assessment (`1.0 / 1.5 / 2.0 / 3.0 GiB`)
| Budget | Verdict | Notes |
|---|---|---|
| `1.0 GiB` | Tight / Risky | Leaves limited headroom once Python+PyTorch+feature adapter+batch buffers combine |
| **`1.5 GiB`** | **Feasible for single-runtime concurrency=1 (observed peaks `431.27` / `269.63` MiB)** | Provisional; NOT container-enforced yet — test inside actual Linux cgroup before prod |
| **`2.0 GiB`** | **Recommended initial container budget (conservative safety headroom)** | Covers OS page cache, spike allocations, and adapter + PyTorch or tabular runtime comfortably |
| `3.0 GiB` | Unnecessary for concurrency=1 | Only warranted if co-hosting both PyTorch + XGBoost in a single container |

- **Recommended Settings:** `concurrency = 1`, `cpu = 1.0`, `batch_size = 64`, lazy LRU cache (`max_cached = 1`), separate `py314_torch` & `py311_tabular` runtime isolation until unified Linux image is benchmarked.
