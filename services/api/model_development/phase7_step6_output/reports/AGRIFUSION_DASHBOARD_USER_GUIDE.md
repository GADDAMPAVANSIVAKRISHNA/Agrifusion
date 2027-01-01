# AgriFusion Evaluation Dashboard (v2.0) — User Guide

## 1. Quick Start (Windows PowerShell)
```powershell
cd C:\OpenFarm\OpenFarm
.\start_model_performance_dashboard.ps1
```
Open **`http://localhost:8501`** (or click **Model Performance** in the OpenFarm web app at `http://localhost:3000`).

To launch the original preserved v1 dashboard (with live single-sample testing on the retrospective set):
```powershell
.\start_model_performance_dashboard.ps1 -LegacyV1
```

## 2. Dashboard Sections
1. **Overview:** Project counts (`92` bundles / `98` heads / `948` confirmatory sites / `59` blocks / `20` states), best pH/OC scores, formal Step 8 selections, and scientific governance notices.
2. **Model Performance:** Filter by stage, target, cohort, weighting (`sample_weighted` vs `equal_block_weighted`), model family, and individual model. Zero live inference is run.
3. **Statistical Significance:** Primary (`0/4`), Secondary (`0/4`), and Exploratory (`1/5` sample-weighted only) paired comparisons with Holm-Bonferroni p-values and interactive forest plots.
4. **Geographic Robustness:** Dominant-block exclusions, 57-block LOBO summary, and aggregate state counts across 20 states/UTs (zero GPS coordinates exposed).
5. **Residual & Uncertainty Analysis:** Moran's I spatial autocorrelation, high-OC underprediction, Low-OC overprediction, pH tail bias, Ridge negative audit, and 1k vs 5k bootstrap stability.
6. **Multitask Architecture:** `M03` vs `M05` 1D Temporal CNN comparison, architecture diagrams, separate physical head results, and `n=27` missing-satellite land performance.
7. **Temporal Sensitivity:** Matched-denominator comparisons (`946`, `634`, `312`) with explicit nominal/unadjusted p-value labeling.
8. **Classification & Deferred Tasks:** Honest **Not Evaluated** audit for crop disease, N, P, K, EC, micronutrients, and FTW segmentation.
9. **Research Documentation:** Approved aggregate downloads only (PDF, MD, CSV, JSON) — no private raw predictions or laboratory files.
