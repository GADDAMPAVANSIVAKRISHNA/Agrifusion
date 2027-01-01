# AgriFusion Phase 6 Step 7 — Reproducibility Guide

1. Python ML environment: `C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe` (`torch 2.15.0+cpu`, `threads=4`).
2. Joint M01-M05 (+M03_cap) Training: `python -m model_development.multitask_runner --mode run-all --threads 4 --max-epochs 60 --patience 10 --seed 42`
3. Seeds, Stress Tests, Attention Audit & Loss Diagnostic: `python -m model_development.multitask_runner --mode run-extras --threads 4`
4. Statistical Analysis, Charts & Reports: `python -m model_development.multitask_analysis`
5. Automated Tests: `python -m unittest services/api/tests/test_phase6_step7_multitask.py -v`
