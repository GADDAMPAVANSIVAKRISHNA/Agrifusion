# AgriFusion — Final Runtime Performance & Resource Benchmark Report

## 1. Live HTTP Endpoint Latency Probes (Step 8, 3 Consecutive Requests, `ms`)
| Endpoint | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) |
|---|---:|---:|---:|---:|
| `http://localhost:3000/en` (Next.js SSR) | `479.24` | `262.74` | `158.51` | `262.74` |
| `http://localhost:8000/healthz` (FastAPI) | `29.08` | `23.11` | `21.90` | `23.11` |
| `http://localhost:8000/openapi.json` (`81` paths) | `105.48` | `20.02` | `22.69` | `22.69` |
| `http://localhost:8501/_stcore/health` (Streamlit) | `2063.85` | `2045.95` | `2046.51` | `2046.51` |

> Streamlit's ~2.05 s latency reflects Windows `localhost` IPv6-to-IPv4 fallback timeout in Python `urllib` rather than CPU saturation.

## 2. Isolated AI Worker Container Benchmarks (`openfarm-ai-soil-inference-1`, `mem_limit: 2048 MiB`, `1.0` CPU)
- **Import Overhead (`torch + xgboost + sklearn`):** `13.136 s` (one-time container startup).
- **Worker Boot + Registry + SHA-256 Startup:** `5.22 s`.
- **Single-Row Cold vs Warm (`S6_D01_ph_clean`):** Cold load `4,071.081 ms` (total `4,285.814 ms`); warm `38.307 ms`.
- **Live E2E Peak RSS (Step 6):** `548.80 MiB` (`26.8%` of the `2,048 MiB` hard cap — **~1.5 GiB headroom**).
- **Batch (`n=128` dev fixtures) Per-Model Benchmarks (`AGRIFUSION_AI_WORKER_RESOURCE_BENCHMARK.csv`):**

| Model ID | Target | Rows | Load (ms) | Cold 128 (ms) | Warm 128 (ms) | Throughput (rows/s) | Max Abs Diff vs Step 4 | Repeat Diff | Peak RSS (MiB) | Non-Finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | 128 | 5030.972 | 5292.802 | 61.148 | 2093.3 | 0.0 | 0.0 | 498.86 | 0 |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | 128 | 881.827 | 1375.72 | 93.014 | 1376.1 | 8.94e-08 | 0.0 | 514.51 | 0 |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | 128 | 333.267 | 408.125 | 74.815 | 1710.9 | 0.0 | 0.0 | 516.8 | 0 |
| `S7_M03` | `ph_clean` | 128 | 270.555 | 512.862 | 198.514 | 644.8 | 2.592e-07 | 0.0 | 527.77 | 0 |
| `S7_M03` | `oc_pct_clean` | 128 | 270.555 | 512.862 | 198.514 | 644.8 | 1.318e-07 | 0.0 | 527.77 | 0 |
| `S6_D01_ph_clean` | `ph_clean` | 128 | 185.369 | 217.496 | 30.353 | 4217.0 | 4.768e-07 | 0.0 | 527.77 | 0 |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | 128 | 53.104 | 155.623 | 61.088 | 2095.3 | 0.0 | 0.0 | 527.98 | 0 |
| `S7_M05` | `ph_clean` | 128 | 259.079 | 453.798 | 192.579 | 664.7 | 2.592e-07 | 0.0 | 528.91 | 0 |
| `S7_M05` | `oc_pct_clean` | 128 | 259.079 | 453.798 | 192.579 | 664.7 | 1.318e-07 | 0.0 | 528.91 | 0 |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | 128 | 232.002 | 426.917 | 197.532 | 648.0 | 4.768e-07 | 0.0 | 529.14 | 0 |
