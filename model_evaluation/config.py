"""Configuration and domain metadata for AgriFusion model evaluation."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
API_DIR = PROJECT_ROOT / "services" / "api"
MODEL_DEV_DIR = API_DIR / "model_development"

RESULTS_DIR = EVAL_DIR / "results"
REPORTS_DIR = EVAL_DIR / "reports"
PLOTS_DIR = EVAL_DIR / "plots"

FUSED_DATA_PATH = API_DIR / "data" / "features" / "stage_10000_fusion_v1.0.0" / "agrifusion_fused_10000_v1.0.0.parquet"
SEQUENCES_SPLIT_PATH = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
MASTER_SPLIT_PATH = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
PREDICTOR_SCHEMA_PATH = PROJECT_ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
MODALITY_MAPPING_PATH = PROJECT_ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json"
TARGET_MATRIX_PATH = PROJECT_ROOT / "AGRIFUSION_FINAL_TARGET_READINESS_MATRIX.json"
FINAL_MODEL_REGISTRY_PATH = PROJECT_ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json"

TEST_EXPOSURE_NOTICE = (
    "Retrospective Held-Out Evaluation (n=1,500, 233 disjoint 50 km blocks): "
    "This partition was first evaluated on 2026-12-17 during the Model Evaluation & Streamlit "
    "integration without retraining. Formal Phase 6 Step 8 model selection relies strictly on "
    "development evidence (5-fold Spatial CV n=7,000 and External Validation n=1,500); retrospective "
    "test scores cannot serve as a fresh unbiased post-selection benchmark."
)

STEP1_OUT = MODEL_DEV_DIR / "phase6_step1_output"
STEP2_OUT = MODEL_DEV_DIR / "phase6_step2_output"
STEP3_OUT = MODEL_DEV_DIR / "phase6_step3_output"
STEP4_OUT = MODEL_DEV_DIR / "phase6_step4_output"
STEP5_OUT = MODEL_DEV_DIR / "phase6_step5_output"
STEP6_OUT = MODEL_DEV_DIR / "phase6_step6_output"
STEP7_OUT = MODEL_DEV_DIR / "phase6_step7_output"

# Configurable external URLs (default to local dev ports only when unset)
AGRIFUSION_WEB_URL = os.environ.get("AGRIFUSION_WEB_URL", "http://localhost:3000")
MODEL_PERFORMANCE_URL = os.environ.get("MODEL_PERFORMANCE_URL", "http://localhost:8501")

# Isolated Python executables preserved on host without mixing packages
PYTHON311_DEFAULT = Path(r"C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe")
PYTHON314_DEFAULT = Path(r"C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe")


def resolve_python311() -> str | None:
    """Locate the Python 3.11 interpreter used for Steps 1-5 sklearn/xgboost bundles."""
    env_override = os.environ.get("AGRIFUSION_PYTHON311")
    if env_override and Path(env_override).exists():
        return env_override
    if PYTHON311_DEFAULT.exists():
        return str(PYTHON311_DEFAULT)
    return shutil.which("python3.11")


def resolve_python314() -> str:
    """Locate the Python 3.14 interpreter running PyTorch/Streamlit."""
    env_override = os.environ.get("AGRIFUSION_PYTHON314")
    if env_override and Path(env_override).exists():
        return env_override
    if PYTHON314_DEFAULT.exists():
        return str(PYTHON314_DEFAULT)
    return os.environ.get("PYTHON_EXE", "python")


EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 7000,
    "validation": 1500,
    "test": 1500,
}

TARGET_LABELS: dict[str, str] = {
    "ph_clean": "Soil pH",
    "oc_pct_clean": "Soil Organic Carbon (%)",
}

TARGET_UNITS: dict[str, str] = {
    "ph_clean": "pH units",
    "oc_pct_clean": "% (percentage points)",
}

TARGET_CLINICAL_TOLERANCE: dict[str, float] = {
    "ph_clean": 0.50,        # +/- 0.5 pH unit agronomy screening tolerance
    "oc_pct_clean": 0.25,    # +/- 0.25 percentage point OC screening tolerance
}

# Exact state -> agroclimatic macro-region grouping for regional subgroup evaluation
STATE_TO_REGION: dict[str, str] = {
    "HARYANA": "North / Indo-Gangetic Plain",
    "PUNJAB": "North / Indo-Gangetic Plain",
    "UTTAR PRADESH": "North / Indo-Gangetic Plain",
    "BIHAR": "East / Lower Gangetic",
    "WEST BENGAL": "East / Lower Gangetic",
    "ODISHA": "East / Lower Gangetic",
    "JHARKHAND": "East / Lower Gangetic",
    "ASSAM": "North-East",
    "MANIPUR": "North-East",
    "MIZORAM": "North-East",
    "TRIPURA": "North-East",
    "NAGALAND": "North-East",
    "ARUNACHAL PRADESH": "North-East",
    "MEGHALAYA": "North-East",
    "SIKKIM": "North-East",
    "GUJARAT": "West",
    "RAJASTHAN": "West",
    "MAHARASHTRA": "West / Deccan",
    "GOA": "West / Deccan",
    "MADHYA PRADESH": "Central",
    "CHHATTISGARH": "Central",
    "ANDHRA PRADESH": "South",
    "TELANGANA": "South",
    "KARNATAKA": "South",
    "TAMIL NADU": "South",
    "KERALA": "South",
    "HIMACHAL PRADESH": "Himalayan",
    "UTTARAKHAND": "Himalayan",
    "JAMMU AND KASHMIR": "Himalayan",
    "LADAKH": "Himalayan",
    "DELHI": "North / Indo-Gangetic Plain",
    "PUDUCHERRY": "South",
}

UNAVAILABLE_TASKS: list[dict[str, Any]] = [
    {
        "task_id": "crop_disease_detection",
        "task_name": "Crop Disease Detection (Classification)",
        "task_type": "Classification",
        "status": "Not Evaluated",
        "trained_models": 0,
        "test_samples_available": 0,
        "reason": (
            "No crop disease classification model weights or georeferenced India crop disease "
            "ground-truth field labels exist in AgriFusion/OpenFarm (0 verified field disease labels; "
            "NDVI/NDWI/NDMI stress proxies cannot isolate pathology from drought or nutrient deficiency)."
        ),
        "recommended_next_step": (
            "Collect georeferenced multi-class crop pathology labels in India and fine-tune/evaluate a dedicated classifier."
        ),
    },
    {
        "task_id": "avail_n_prediction",
        "task_name": "Available Nitrogen (N, kg/ha)",
        "task_type": "Regression",
        "status": "Not Evaluated",
        "trained_models": 0,
        "test_samples_available": 1262,
        "reason": (
            "Although 8,422 SHC samples (5,849 train / 1,311 val / 1,262 test) exist, Phase 5/6 readiness "
            "assessment deferred N modeling (only pH and Organic Carbon were trained in Phase 6 Steps 1-7)."
        ),
        "recommended_next_step": "Train & validate dedicated regression models on avail_n_kg_ha_clean before test scoring.",
    },
    {
        "task_id": "ec_prediction",
        "task_name": "Electrical Conductivity (EC, dS/m)",
        "task_type": "Regression",
        "status": "Not Evaluated",
        "trained_models": 0,
        "test_samples_available": 1498,
        "reason": (
            "9,985 SHC samples (6,989 train / 1,498 val / 1,498 test) exist, but salinity/EC targets were "
            "deferred from Phase 6 model training; zero saved EC model artifacts exist."
        ),
        "recommended_next_step": "Train dedicated EC baseline and multimodal models before evaluating.",
    },
    {
        "task_id": "p_k_micronutrients",
        "task_name": "Phosphorus (P), Potassium (K) & Micronutrients (S, Zn, Fe, Cu, Mn, B)",
        "task_type": "Regression",
        "status": "Not Evaluated",
        "trained_models": 0,
        "test_samples_available": 1497,
        "reason": (
            "No trained models exist; SHC P/K & micronutrients are blocked from direct satellite-only regression "
            "without prior fertilization history, lab method harmonization, or field amendment ground truth."
        ),
        "recommended_next_step": "Add management/fertilizer metadata before modeling immobile/fertilizer-driven nutrients.",
    },
    {
        "task_id": "ftw_field_boundary_segmentation",
        "task_name": "Field Boundary Segmentation (FTW Pretrained U-Net / EfficientNet)",
        "task_type": "Semantic Segmentation (Inference-Only Pretrained)",
        "status": "Not Evaluated",
        "trained_models": 1,
        "test_samples_available": 0,
        "reason": (
            "OpenFarm ml-processor runs an upstream pretrained Fields of The World (ftw-tools) binary model "
            "on bi-temporal Sentinel-2 chips in production. Zero labeled ground-truth polygon masks for India "
            "fields exist in the repository to compute held-out IoU/F1."
        ),
        "recommended_next_step": "Annotate held-out Indian smallholder field polygons to benchmark FTW boundary IoU/Dice.",
    },
]

THEME_PALETTE = {
    "primary": "#1B5E20",
    "accent": "#2E7D32",
    "emerald": "#16A34A",
    "amber": "#D97706",
    "slate": "#475569",
    "bg_card": "#FFFFFF",
    "bg_page": "#F6FAF6",
    "danger": "#B91C1C",
}
