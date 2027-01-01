"""Isolated, non-production AgriFusion multimodal feature adapter package (Phase 8 Step 2).

Strictly feature-engineering, temporal sequence reconstruction, frozen
preprocessing (transform-only), missing-modality diagnostics, OOD screening,
and numerical parity verification.

NEVER loads or executes predictive model weights, NEVER runs .fit()/.predict(),
NEVER imports production FastAPI routes or Redis queues, and NEVER modifies
existing datasets, database records, or sealed Phase 6-7 / Phase 8 Step 1 files.
"""

from __future__ import annotations

ADAPTER_PACKAGE_NAME = "agrifusion_feature_adapter"
ADAPTER_VERSION = "1.0.0"
FEATURE_CONTRACT_VERSION = "8.2.0-v1"
SCHEMA_VERSION = "1.0.0"

__all__ = [
    "ADAPTER_PACKAGE_NAME",
    "ADAPTER_VERSION",
    "FEATURE_CONTRACT_VERSION",
    "SCHEMA_VERSION",
]
