"""Isolated, non-production AgriFusion unified multimodal inference engine (Phase 8 Step 4).

Connects `agrifusion_feature_adapter` with the 8 frozen Phase 6 Step 8 selected
model bundles (10 prediction heads) via verified dual runtimes (Option B:
`python314_torch` + `python311_tabular` subprocess routing).

NO HTTP endpoints, NO production Redis jobs, NO DB writes, NO retraining,
NO production serving authorization.
"""

ENGINE_NAME = "agrifusion_inference_engine"
ENGINE_VERSION = "1.0.0"
JOB_CONTRACT_VERSION = "8.4.0-v1"
OUTPUT_CONTRACT_VERSION = "8.4.0-v1"
DEFAULT_PY311_EXE = r"C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe"

__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "JOB_CONTRACT_VERSION",
    "OUTPUT_CONTRACT_VERSION",
    "DEFAULT_PY311_EXE",
]
