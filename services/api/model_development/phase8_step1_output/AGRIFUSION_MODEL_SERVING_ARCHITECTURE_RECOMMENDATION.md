# Model Serving Architecture Recommendation (Gate 11)

- **Diagram:** [proposed_01_future_integration_architecture.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase8_step1_output/diagrams/proposed_01_future_integration_architecture.png)
- **Host/Docker Budget:** `16` CPUs, `6.699 GiB` Docker RAM (`~1.59 GiB` currently used by 8 healthy services), `185.0 GB` free disk.

## Options Comparison
| Option | Disruption | Runtime Parity | Memory | Verdict |
| --- | --- | --- | --- | --- |
| **A. Load directly in `openfarm-api`** | High (bloats slim Py3.12 API) | Poor (no sklearn/xgb/torch) | High | **Reject** |
| **B. Separate isolated inference microservice** | Low | Exact pinned versions | Medium (`~0.8–1.2 GiB`) | Good |
| **C. Extend `openfarm-ml-processor`** | Medium (conflicts `torch 2.6` vs `2.15`, missing sklearn/xgb) | Poor | High | **Reject** |
| **D. Dedicated CPU inference worker + Redis queue** | **Lowest** | **Exact pinned versions** | **Low (`1.5 GiB` cap, async)** | **RECOMMENDED (with B optional for sync)** |

- **Recommended Runtime Split:** Keep tabular (`S4_opt_xgboost`, `S5_A10_RF`) in Python `3.11.9`-compatible pinned container (`sklearn 1.9.1`, `xgboost 3.2.0`, `joblib 1.6.0`) and PyTorch (`S6_D01`, `S7_M03`, `S7_M05`, `S6_D05_moddrop15`) in Python `3.14`/CPU PyTorch container — or validate ONNX exports later. Mount frozen artifacts read-only and verify SHA-256 at startup.
