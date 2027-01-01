"""AgriFusion Reliability & Uncertainty-Assessment Layer (Phase 8 Step 5).

Isolated wrapper around the sealed `agrifusion_inference_engine` package.
Strictly distinguishes engineering reliability diagnostics from calibrated
scientific prediction uncertainty (Gate 10 remains BLOCKED — no untouched
calibration pool exists). Zero production serving authorization.
"""

from __future__ import annotations

RELIABILITY_VERSION = "1.0.0"
RELIABILITY_CONTRACT_VERSION = "8.5.0-v1"
CALIBRATION_FRAMEWORK_VERSION = "1.0.0-synthetic-verified-only"

__all__ = [
    "RELIABILITY_VERSION",
    "RELIABILITY_CONTRACT_VERSION",
    "CALIBRATION_FRAMEWORK_VERSION",
]
