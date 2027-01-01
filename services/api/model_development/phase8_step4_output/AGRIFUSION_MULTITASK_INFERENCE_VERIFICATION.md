# Multitask Inference Verification (`S7_M03` & `S7_M05`)

- Both dual-head models verified separately per head (`ph_clean` and `oc_pct_clean`) against original `multitask_runner.predict_multitask_bundle`.
- Head ordering strictly keyed by dict (`"ph_norm"` → `target_mean/std["ph_clean"]`, `"oc_norm"` → `target_mean/std["oc_pct_clean"]`) — heads cannot be accidentally swapped.
- Neither model uses arbitrary ensembling or target-to-head leakage.
- See exact per-head parity rows in `AGRIFUSION_INFERENCE_NUMERICAL_PARITY.csv`.
