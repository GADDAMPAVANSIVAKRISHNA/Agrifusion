# Secure Frozen Model Loading Report

| Model ID | Runtime | Load (ms) | Prep (ms) | `weights_only=True` | Deserialization Kind |
|---|---|---:|---:|---:|---|
| `S4_opt_xgboost_ph_clean` | `python311_tabular` | `823.482` | `194.985` | `False` | `xgboost_native_json` |
| `S6_D01_oc_pct_clean` | `python314_torch` | `42.124` | `40.803` | `True` | `pytorch_state_dict_weights_only` |
| `S5_A10_random_forest_oc_pct_clean` | `python311_tabular` | `514.33` | `195.749` | `False` | `sklearn_joblib_trusted_local` |
| `S7_M03` | `python314_torch` | `82.002` | `79.585` | `True` | `pytorch_state_dict_weights_only` |
| `S6_D01_ph_clean` | `python314_torch` | `39.087` | `44.686` | `True` | `pytorch_state_dict_weights_only` |
| `S1_ridge_oc_pct_clean` | `python311_tabular` | `317.262` | `213.644` | `False` | `sklearn_joblib_trusted_local` |
| `S7_M05` | `python314_torch` | `103.029` | `80.938` | `True` | `pytorch_state_dict_weights_only` |
| `S6_D05_moddrop15_ph_clean` | `python314_torch` | `75.821` | `77.812` | `True` | `pytorch_state_dict_weights_only` |

- **PyTorch (`5` bundles):** `torch.load(..., map_location="cpu", weights_only=True)`, `load_state_dict(..., strict=True)`, `model.eval()`, `requires_grad_(False)`, `torch.inference_mode()`, parameter-count verification, and BN/buffer SHA-256 immutability verified. Companion `static_transformer.joblib` uses SHA-256-verified trusted local deserialization.
- **XGBoost (`S4_opt_xgboost_ph_clean`):** Native safe JSON format + SHA-256 verification.
- **Random Forest & Ridge:** Legacy pickle/joblib executed strictly inside isolated Py3.11 subprocess after SHA-256 verification (trust boundary explicitly documented).
