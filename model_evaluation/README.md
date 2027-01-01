# AgriFusion – Complete Model Evaluation & Streamlit Dashboard

Isolated held-out evaluation suite and interactive Streamlit dashboard (`model_evaluation/`) for **AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture**.

## Scientific Principles

- **Untouched Held-Out Test Split (`n=1,500`)**: Evaluates all trained models exclusively on `primary_split == "test"` across `233` spatially disjoint 50 km EPSG:7755 blocks (`0` overlap with `7,000` train and `1,500` validation samples; `0` duplicate `sample_uid`).
- **Zero Retraining / Zero Leakage**: Loads exact saved checkpoints and training-fitted preprocessors without refitting or replacing existing weights.
- **No Fabricated Metrics**: Crop Disease Detection (Classification), Available N, P, K, EC, Micronutrients, and Field Boundary Segmentation (pretrained inference-only FTW) are explicitly labeled **`Not Evaluated`** with exact ground-truth / artifact audit reasons.

## Directory Layout

- `config.py` — Paths, environment configuration (`AGRIFUSION_WEB_URL`, `MODEL_PERFORMANCE_URL`), region maps, and unavailable task definitions.
- `dataset_loader.py` — Split integrity verifier (`train=7000`, `val=1500`, `test=1500`), sequence loader, and regional/completeness subgroup tagging.
- `model_loader.py` — Discovers saved models across Phase 6 Steps 1–7 and reloads PyTorch checkpoints cleanly.
- `evaluate_tabular.py` — Evaluates Python 3.11.9 sklearn/XGBoost pipelines (`Steps 1–5`) on held-out test rows and serves single-sample live tabular inference.
- `evaluate.py` — Master evaluator orchestrating `evaluate_tabular.py` + native Python 3.14.5 PyTorch (`Steps 6–7`), producing unified CSV/JSON/Parquet deliverables.
- `classification_metrics.py` & `regression_metrics.py` — Exact evaluation metric & residual/subgroup calculations.
- `visualization.py` & `report_generator.py` — Generates PNG diagnostic plots, Markdown report, and multi-page academic PDF report.
- `app.py` — Responsive Streamlit performance dashboard (`AgriFusion – AI/ML Model Performance & Evaluation Dashboard`).
- `tests/` — Pytest verification suite for leakage prevention, metric correctness, missing-model handling, and deliverable integrity.

## Running Evaluation & Dashboard

### 1. Re-run Held-Out Evaluation & Generate Reports

```powershell
Set-Location C:\OpenFarm\OpenFarm
$env:PYTHONPATH = "C:\OpenFarm\OpenFarm;C:\OpenFarm\OpenFarm\services\api"
C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe -m model_evaluation.evaluate
C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe -c "from model_evaluation.visualization import generate_all_plots; from model_evaluation.report_generator import generate_all_reports; generate_all_plots(); generate_all_reports()"
```

### 2. Launch Streamlit Dashboard (`http://localhost:8501`)

```powershell
Set-Location C:\OpenFarm\OpenFarm\model_evaluation
C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe -m streamlit run app.py --server.port 8501 --server.headless true
```

Optional environment variables:
- `AGRIFUSION_WEB_URL` (default `http://localhost:3000`): target URL for the "Back to AgriFusion App" sidebar button.
- `NEXT_PUBLIC_MODEL_PERFORMANCE_URL` (configured in `apps/web`): target URL opened by the frontend "Model Performance" button (`http://localhost:8501` in development).
