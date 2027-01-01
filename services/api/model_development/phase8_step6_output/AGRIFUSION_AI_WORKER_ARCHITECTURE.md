# Dedicated AI Soil Inference Worker Architecture (`Option D`)

- **Service:** `ai-soil-inference` (Compose override `docker-compose.ai-inference.yml`, `profiles: ["ai-inference"]`).
- **Redis Queue:** `ai_soil_inference` (plain JSON list `RPUSH`/`BLPOP`, zero conflict with Celery `default,celery` or `ml` queues).
- **Concurrency & Limits:** `concurrency=1`, `cpus=1.0`, `mem_limit=2g`, `MAX_CACHED_MODELS=1` (bounded LRU).
- **Security Hardening:** Non-root `uid=10001 gid=10001`, `read_only: true` (`EROFS` verified), `/tmp` tmpfs (`noexec,nosuid`), `cap_drop: [ALL]`, `no-new-privileges:true`, zero exposed ports, zero `.env` / `test` / `confirmatory` / `phase7_step4_output` mounts.
- **Startup & Per-Job Controls:** SHA-256 checksum verification before deserialization, `weights_only=True` + `strict=True` + `eval()` + `inference_mode()` on PyTorch bundles, cooperative Redis cancel keys, `SET NX EX` duplicate lock, `ThreadPoolExecutor` timeout guard, structured JSON logs with blocked credential/coordinate keys.

## Real Container Benchmark (`python:3.11.18`, `torch 2.10.0+cpu`, `1 CPU`, `bs=64`)
| Model ID | Target | Load (ms) | Cold 128 (ms) | Warm 128 (ms) | Throughput (rows/s) | Max `|Δ|` vs Step 4 | Repeat `|Δ|` | RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | `5030.972` | `5292.802` | `61.148` | `2093.3` | `0.0` | `0.0` | `498.86` |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | `881.827` | `1375.72` | `93.014` | `1376.1` | `8.94e-08` | `0.0` | `514.51` |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | `333.267` | `408.125` | `74.815` | `1710.9` | `0.0` | `0.0` | `516.8` |
| `S7_M03` | `ph_clean` | `270.555` | `512.862` | `198.514` | `644.8` | `2.592e-07` | `0.0` | `527.77` |
| `S7_M03` | `oc_pct_clean` | `270.555` | `512.862` | `198.514` | `644.8` | `1.318e-07` | `0.0` | `527.77` |
| `S6_D01_ph_clean` | `ph_clean` | `185.369` | `217.496` | `30.353` | `4217.0` | `4.768e-07` | `0.0` | `527.77` |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `53.104` | `155.623` | `61.088` | `2095.3` | `0.0` | `0.0` | `527.98` |
| `S7_M05` | `ph_clean` | `259.079` | `453.798` | `192.579` | `664.7` | `2.592e-07` | `0.0` | `528.91` |
| `S7_M05` | `oc_pct_clean` | `259.079` | `453.798` | `192.579` | `664.7` | `1.318e-07` | `0.0` | `528.91` |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | `232.002` | `426.917` | `197.532` | `648.0` | `4.768e-07` | `0.0` | `529.14` |

## Honest Packaging Notes (Deferred Hardening)
1. Linux PyPI `xgboost==3.2.0` transitively installed unused `nvidia-nccl-cu12-2.32.7` (~337 MB wheel); CUDA is never used (`CPU`-only execution).
2. Container `scikit-learn==1.9.0` emitted `InconsistentVersionWarning` unpickling RF/Ridge from `1.9.1`, though measured numerical parity was **`0.0` exact match**. Aligning to `1.9.1` eliminates the warning in future image rebuilds.
3. **Rollback Strategy:** Stop/remove worker via `docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference stop ai-soil-inference`; existing 8 OpenFarm services remain unaffected (`POST` degrades cleanly). Schema rollback: `alembic downgrade 0019` (drops only the 2 new isolated AI tables).
