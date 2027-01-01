# AgriFusion Phase 6 Step 4: Optimization Resource & Budget Report

---

## 1. Controlled Optimization Hardware & Software Environment

- **Python:** `3.11.9` (`C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe`)
- **Libraries:** `scikit-learn 1.9.1`, `xgboost 3.2.0` (`tree_method="hist"`, `device="cpu"`), `numpy 2.4.6`, `pandas 3.1.2`, `pyarrow 26.0.1`, `scipy 1.17.1`, `joblib 1.6.0`, `matplotlib 3.11.2`, `psutil 7.2.2` (`optuna` not installed; reproducible bounded random sampling implemented in `hyperopt_search.py`).
- **Hardware:** `8` physical / `16` logical CPU cores, `13.86 GB` total host RAM (`1.48 GB` initially free under Docker), `201.18 GB` free disk, no GPU/CUDA, `$0` cloud cost.
- **CPU/RAM Safeguard:** Capped `n_jobs=8` with sequential execution and per-fold `gc.collect()` to eliminate memory thrashing.

---

## 2. Search Budget & Actual Measured Cost

| Target | Algorithm | Candidates (`Succeeded / Attempted`) | Spatial Folds (`Fits`) | Total Search Runtime | Min / Max Candidate Time | Peak Process RSS | Final 7k Model Train / Pred Time | Artifact Size |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `ph_clean` | Random Forest | `20 / 20` (`0` failed) | `5` (`100` fits) | `2,628.06s` (`43.80 min`) | `20.69s` / `771.45s` | `377.41 MB` | `25.68s` / `0.224s` | `16,218,741` B (`.joblib`) |
| `ph_clean` | XGBoost | `20 / 20` (`0` failed) | `5` (`100` fits) | `548.03s` (`9.13 min`) | `5.34s` / `133.27s` | `335.84 MB` | `27.14s` / `0.015s` | `8,121,554` B (`.json`) |
| `oc_pct_clean` | Random Forest | `20 / 20` (`0` failed) | `5` (`100` fits) | `2,280.68s` (`38.01 min`) | `15.71s` / `347.23s` | `511.43 MB` | `5.75s` / `0.123s` | `765,104` B (`.joblib`) |
| `oc_pct_clean` | XGBoost | `20 / 20` (`0` failed) | `5` (`100` fits) | `410.46s` (`6.84 min`) | `8.08s` / `48.72s` | `401.80 MB` | `10.35s` / `0.017s` | `2,639,055` B (`.json`) |
| **Main Search Total** | **RF + XGBoost** | **`80 / 80` (`0` failed)** | **`5` (`400` fits)** | **`5,867.23s` (`97.79 min`)** | `5.34s` / `771.45s` | **`511.43 MB`** | **`68.92s` combined** | `27.74 MB` (`4` models) |

- **Additional Bounded Nested Spatial CV (`5 outer × 4 inner`):**
  - `ph_clean | xgboost` (`5` outer × `4` inner × `5`-cand pool + `5` outer refits = `105` fits) + `oc_pct_clean | xgboost` (`5 × 4 × 6 + 5 = 125` fits) completed cleanly inside `task-2412`.
- **Checkpointing Efficiency:** The `6` previously checkpointed `ph_clean | random_forest` candidates (`0..5`, including the `771.45s` candidate `5`) resumed cleanly from `search_results_checkpoint.csv` with `0s` recomputation overhead.
- **Cost-Efficiency Highlight:** Regularized `oc_pct_clean` Optimized Random Forest (`150` trees, `depth=12`, `max_samples=0.6`, `min_leaf=20`) reduced final training time **`16.6x`** (`5.75s` vs Step 2's `95.65s`) and shrunk serialized `.joblib` size from Step 2 while reducing validation RMSE and raising R².
