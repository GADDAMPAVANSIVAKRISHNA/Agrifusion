# AgriFusion Phase 6 Step 5 — Ablation Reproducibility Guide

## Exact Commands (`Windows PowerShell`, Host Python `3.11.9`)
```powershell
Set-Location C:\OpenFarm\OpenFarm\services\api
# 1. Regenerate 126-predictor catalog & A01-A16 experiment config
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m model_development.ablation_schema
# 2. Execute A01-A16 experiments cleanly (resumable via checkpoint, reuses Step 4 A11, deduplicates A15/A16)
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m model_development.ablation_runner --n-jobs 8
# 3. Run statistical comparisons, stress tests, compatibility audits, charts, reports & checksums
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m model_development.ablation_reports
```

- **Random Seed:** `42` everywhere (`sklearn`, `xgboost`, cluster bootstrap `np.random.default_rng(42)`).
- **Test Set Lock:** `load_train_and_validation_partitions()` filters strictly to `primary_split IN ('train', 'validation')`; locked `1,500`-row test split is never touched.
