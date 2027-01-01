# Python Runtime Compatibility & Architecture Recommendation

Verified local runtimes (zero global package modifications):
- **`python314_torch`:** Python `3.14.5`, `numpy 2.5.1`, `pandas 3.0.5`, `scikit-learn 1.9.0`, `scipy 1.18.1`, `joblib 1.5.3`, `pyarrow 25.0.1`, `torch 2.15.0+cpu`, `psutil 7.2.2` → serves `5` PyTorch bundles (`7` heads).
- **`python311_tabular`:** Python `3.11.9`, `numpy 2.4.6`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `scipy 1.17.1`, `joblib 1.6.0`, `pyarrow 26.0.1`, `xgboost 3.2.0`, `psutil 7.2.2` → serves `3` tabular bundles (`3` heads).

## Option Comparison
| Option | Verdict | Rationale |
|---|---|---|
| Option A — Single unified runtime | Deferred | Cannot force exact `sklearn 1.9.0` vs `1.9.1` & `torch 2.15` + `xgboost 3.2` without testing a fresh Linux container build & re-verifying parity |
| **Option B — Two isolated runtimes behind one interface** | **SELECTED (Step 4)** | Exact training-time library parity (`max_diff` <= `1e-6`/`1e-5`), zero weight conversion, clean OS memory isolation via subprocess routing |
| Option C — Separate subprocess per model family | Subsumed into Option B | Tabular models run in clean Py3.11 subprocesses; PyTorch models use bounded LRU cache (`max_cached=1`) |

Pinned snapshots: `worker_prototype/requirements-py314-torch.txt`, `worker_prototype/requirements-py311-tabular.txt`.
