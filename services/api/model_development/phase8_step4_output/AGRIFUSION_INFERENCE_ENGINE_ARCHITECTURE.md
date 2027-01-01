# Unified Inference Engine Architecture (`agrifusion_inference_engine/`)

Modules: `__init__.py`, `__main__.py`, `cli.py`, `registry.py`, `security.py`, `lifecycle.py`, `policy.py`, `executors.py`, `tabular_worker_py311.py`, `engine.py`, `worker_prototype.py`.
Diagram: `diagrams/diag_01_unified_inference_architecture.{png,svg}`.

Connects directly to `agrifusion_feature_adapter/` without altering sealed Step 2 files or production backend routes.
