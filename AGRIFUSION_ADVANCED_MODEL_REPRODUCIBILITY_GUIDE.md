# AgriFusion Phase 6 Step 6 — Reproducibility Guide

1. Python environment: `C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe` (`torch 2.15.0+cpu`). Existing Python 3.11.9 sklearn/XGBoost environment and Docker `api` container remain untouched.
2. Sequence Audit: `python -m model_development.temporal_audit`
3. Full D01-D08 Matrix: `python -m model_development.temporal_runner --mode run-all --threads 4 --max-epochs 60 --patience 10 --seed 42`
4. Multi-seed & Stress Tests: `python -m model_development.temporal_runner --mode run-extras --threads 4`
5. Analysis, Charts & Reports: `python -m model_development.temporal_analysis`
6. Automated Unit & Contract Tests: `pytest` / `python -m unittest tests/test_phase6_step6_temporal.py -v`
