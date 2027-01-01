# AgriFusion Phase 6 Step 5 — Computational Resource & Budget Report

- **Environment:** Host Python `3.11.9`, `scikit-learn 1.9.1`, `xgboost 3.2.0`, `numpy 2.4.6`, `pandas 3.1.2`, `pyarrow 26.0.1`, `scipy 1.17.1`, `n_jobs=8`, CPU `tree_method='hist'` (`$0` cloud cost).
- **Execution Efficiency:** Planned `64` `(target × algo × config)` cells fulfilled via **`52` unique newly trained configurations** (`260` CV fits + `52` full fits = `312` new model fits) + **`4` reused Step 4 reference configs (`A11`, `0` redundant fits)** + **`8` canonical hash-deduplicated aliases (`A15 -> A09`, `A16 -> A08`, `0` redundant fits)**.
- **Measured Wall-Clock Runtime (New Fits):** `4844.06s` compute sum (`94.69s` end-to-end suite time including I/O & reload verification).
- **Peak Memory & Disk Storage:** Peak RSS across runs `<= 519.90 MB`; `phase6_step5_output/models/` = `328.91 MB`; `predictions/` = `10.46 MB` (`16` prior Step 1–4 models untouched).

| Experiment (`A01..A14` Unique) | Raw Preds | RF CV+Fit Time (s) | XGB CV+Fit Time (s) | Combined Peak RSS (MB) | Combined Artifact Size (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `A01` (A01 S1) | 24 | `38.8` | `36.9` | `449.9` | `22.76` |
| `A02` (A02 S2) | 33 | `46.1` | `46.8` | `448.5` | `24.18` |
| `A03` (A03 LS) | 25 | `31.5` | `38.0` | `481.0` | `24.71` |
| `A04` (A04 Wx) | 34 | `42.6` | `41.0` | `497.0` | `23.82` |
| `A05` (A05 Ter) | 10 | `15.5` | `16.0` | `486.7` | `23.55` |
| `A06` (A06 S2+LS) | 58 | `72.6` | `90.6` | `514.0` | `25.95` |
| `A07` (A07 Sat) | 82 | `110.5` | `1234.6` | `519.9` | `26.66` |
| `A08` (A08 Sat+Wx) | 116 | `154.5` | `1513.4` | `506.2` | `26.34` |
| `A09` (A09 Sat+Ter) | 92 | `120.8` | `184.3` | `515.4` | `27.12` |
| `A10` (A10 Wx+Ter) | 44 | `57.9` | `58.0` | `512.4` | `25.05` |
| `A12` (A12 -S1) | 102 | `132.8` | `175.9` | `482.3` | `26.13` |
| `A13` (A13 -S2) | 93 | `119.0` | `156.1` | `454.8` | `26.37` |
| `A14` (A14 -LS) | 101 | `129.2` | `176.6` | `455.7` | `26.18` |
