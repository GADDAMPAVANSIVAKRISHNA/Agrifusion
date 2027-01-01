# Future Option D CPU Inference Worker Compatibility

- **Approved Architecture (Design Only — Not Created in Step 2):** Dedicated isolated CPU worker consuming Redis queue `ai_soil_inference`.
- **Dual-Environment Package Split Confirmed:**
  - `python314_torch` (`numpy 2.5.1`, `pandas 3.0.5`, `sklearn 1.9.0`, `torch 2.15.0+cpu`, `ee 1.7.53`, `rasterio 1.5.2`) handles **all GEE extraction + Tier 1/2 PyTorch preprocessors** (`D01`, `M03`, `M05`, `D05_moddrop15`), but lacks `xgboost`.
  - `python311_tabular` (`numpy 2.4.6`, `pandas 3.1.2`, `sklearn 1.9.1`, `xgboost 3.2.0`, `joblib 1.6.0`) handles **Tier 1 XGBoost (`S4_opt_xgboost_ph_clean`) + Tier 3 RF/Ridge preprocessors**, but lacks `ee`/`torch`.
  - **Implication for Option D Dockerfile (future step):** Pin a single tested Python 3.11 or 3.12 container image bundling `earthengine-api`, `scikit-learn==1.9.1`, `xgboost==3.2.0`, `joblib==1.6.0`, and CPU `torch`, OR split extraction (`ee`) from tabular/torch inference cleanly. Re-verify `0.0` (or `<=1e-6`) preprocessor parity inside the target Linux image before serving!
- **Security & Isolation:** Read-only model mount, startup SHA-256 verification, strict `no_fit_no_predict_firewall` during feature prep, zero raw GPS in logs/filenames.
- **Unverified:** Complete worker RSS with loaded models, Redis round-trip latency, concurrent throughput, and container memory cap (`1.5 GiB` remains an initial engineering budget only).
