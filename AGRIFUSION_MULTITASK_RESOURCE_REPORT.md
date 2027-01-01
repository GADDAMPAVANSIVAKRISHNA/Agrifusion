# AgriFusion Phase 6 Step 7 — Compute, Runtime, Memory & Reload Resource Report

- **Device:** CPU-only (`PyTorch 2.15.0+cpu`, `torch_num_threads=4`, `0` GPU/CUDA)
- **Main Matrix Compute Runtime (`6` joint configs = `30` CV + `6` dev fits):** `5051.92s` (`84.20 min`)
- **Peak RSS Memory:** `692.20 MB`
- **Max Model Reload Numerical Difference:** `0.00e+00`

| experiment_id | param_count | cv_median_best_epoch | cv_seconds | train_seconds | predict_seconds | artifact_bytes | peak_rss_bytes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M01 | 14242 | 33 | 104.1164 | 28.0435 | 0.0694 | 79739 | 692199424 |
| M02 | 48546 | 33 | 256.5393 | 63.6877 | 0.2545 | 226069 | 461553664 |
| M03 | 54405 | 15 | 403.1169 | 84.3217 | 0.9862 | 268841 | 522584064 |
| M03_cap | 88857 | 14 | 352.9201 | 63.0628 | 0.9565 | 406317 | 536186880 |
| M04 | 88709 | 16 | 503.7261 | 102.2295 | 1.1799 | 415261 | 533061632 |
| M05 | 88709 | 15 | 3008.5086 | 81.6512 | 1.0448 | 415261 | 534544384 |
