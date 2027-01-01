# Missing-Modality Inference Handling Report

- `n=128` dev validation fixtures include real missing Sentinel-1, Sentinel-2, Landsat, missing thermal (`ls_lst_c_usable`), long truncated S2 (`>32`), and short sequence examples.
- Zero NaN crashes across all `8` bundles (`total_non_finite_outputs = 0`).
- XGBoost routes missing predictors through native NaN branches; RF/Ridge/PyTorch apply frozen train-fold median + binary missingness indicators; sequence models use explicit `pad_mask`, `channel_mask`, and learned missing-modality embeddings.
- Missing required `weather` or `terrain` marks output `MISSING_REQUIRED_MODALITY` and sets `display_eligible = False`.
