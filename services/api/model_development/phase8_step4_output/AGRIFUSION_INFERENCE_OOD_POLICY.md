# Inference OOD Policy Report

- Reuses frozen Step 2 `train`-only (`n=7,000`) envelope without refitting.
- Authoritative baseline from Step 3 Corrective Addendum: **`151/1,500` (`10.07%`)** validation rows flagged (`10` multi-flag rows; `0` outside India bbox; NOT the superseded `345` estimate).
- Engine slices the envelope to each model's actual required predictors (`req_cols`: `44` static vs `126` full tabular) before calling `evaluate_ood_sample()`, preventing false-positive `EXCESSIVE_MISSINGNESS` (`82/126 = 65.08%`) flags on 44-feature models (an issue caught during initial Step 4 verification that falsely flagged `128/128` rows on static/sequence models before the fix).
- Sequence-only missing modalities (`sentinel1`, `sentinel2`, `landsat`) are tracked separately via `sequence_records` availability masks for `S7_M03`, `S7_M05`, and `S6_D05_moddrop15_ph_clean`.
- Engine computes **real geographic bbox check** via `validate_location()` whenever coordinates are supplied (never hardcoded `True`).
- OOD-flagged counts in `n=128` fixtures per model: `{'S4_opt_xgboost_ph_clean': 21, 'S6_D01_oc_pct_clean': 1, 'S5_A10_random_forest_oc_pct_clean': 1, 'S7_M03': 1, 'S6_D01_ph_clean': 1, 'S1_ridge_oc_pct_clean': 21, 'S7_M05': 1, 'S6_D05_moddrop15_ph_clean': 1}`.
- `calibrated_confidence_pct` is always `None`; OOD flags are provisional diagnostics only.
