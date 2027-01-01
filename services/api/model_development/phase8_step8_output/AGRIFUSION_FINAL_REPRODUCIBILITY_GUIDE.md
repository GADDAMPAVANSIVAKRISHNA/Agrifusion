# AgriFusion — Final Reproducibility & Integrity Guide

## 1. Frozen Artifacts & SHA-256 Checksum Suites
AgriFusion seals every research and engineering phase with SHA-256 manifests (`16` historical suites = **`668/668` unique-per-suite; `673` raw entries; `bad=0, missing=0`**, plus Step 8's own `AGRIFUSION_PHASE_8_STEP_8_CHECKSUMS.json`):
- Phase 6 Step 8 (`AGRIFUSION_FINAL_MODEL_CHECKSUMS.json`, `37`)
- Phase 7 Steps 1–6 (`26`, `44`, `56`, `66`, `71`, `70`) + Step 4 Private Predictions (`28`)
- Phase 8 Steps 1–7 (`34`, `46`, `51`, `47`, `42`, `19`, `11`)
- Selected 8 Model Bundles unique files (`20` unique files; `25` raw entries counting `5` dual-head shared references)

## 2. Reproducing Key Verification Checks (Read-Only, Zero Retraining)
```powershell
# 1. Host Python 3.14 regression tests (Step 4, Step 5, Step 6)
python -m pytest services/api/model_development/phase8_step4_output/tests services/api/model_development/phase8_step5_output/tests services/api/model_development/phase8_step6_output/tests

# 2. Host Python 3.11 tabular regression tests
C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe -m unittest discover -s services/api/model_development/phase8_step4_output/tests -p "test_*.py"

# 3. AI worker container numerical parity self-test (no DB writes)
docker exec openfarm-ai-soil-inference-1 python /app/worker.py --selftest

# 4. Regenerate Step 8 architecture diagram & 10-head MAE chart
python services/api/model_development/phase8_step8_visuals.py
```

## 3. Data Split & Seed Guarantees
- **Random Seed:** `42` across all Phase 5/6 splitting, baseline, tree, and primary DL runs (`101`, `202` for seed-stability controls).
- **Spatial Blocking:** `50 km` grid in **EPSG:7755** (`India NSF LCC`).
- **Immutability Rule:** `Dev_Train_7000` / `Dev_Val_1500` drive selection; `Retro_Test_1500` (`2026-12-17`) and `Confirmatory Cohort A` (`n=948`, Phase 7 Step 4) are **permanently evaluated** historical benchmarks.

## 4. Rollback Safety
- Previous `openfarm-web` Docker image is retained locally as `openfarm-web-phase8-step6:latest`.
- Original `model_evaluation/app.py` (v1) remains preserved untouched alongside `app_v2.py`.
