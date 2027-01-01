"""Strict RFC-8259 JSON provenance generation with privacy redaction (Stage 2A)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import ADAPTER_PACKAGE_NAME, ADAPTER_VERSION, FEATURE_CONTRACT_VERSION, SCHEMA_VERSION


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_feature_provenance(
    *,
    request_id: str,
    location_hash: str,
    extraction_method: str,
    data_sources: dict[str, str],
    reference_date: str,
    reference_date_mode: str,
    observation_dates: dict[str, Any],
    qc_status: dict[str, Any],
    missingness_status: dict[str, Any],
    artifact_checksums: dict[str, str] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble privacy-safe provenance metadata (zero raw GPS or sample_uid)."""
    return {
        "adapter_package": ADAPTER_PACKAGE_NAME,
        "adapter_version": ADAPTER_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "location_hash_sha256_prefix24": location_hash,
        "extraction_method": extraction_method,
        "data_sources": data_sources,
        "reference_date": str(reference_date)[:10],
        "reference_date_mode": reference_date_mode,
        "observation_dates": observation_dates,
        "quality_control_status": qc_status,
        "missingness_status": missingness_status,
        "artifact_checksums": artifact_checksums or {},
        "privacy_redacted": True,
        "contains_raw_gps": False,
        "contains_predictions": False,
        "notes": notes or [],
    }


def write_strict_json(path: Path, payload: Any) -> str:
    """Serialize strict RFC-8259 JSON (rejecting NaN/Infinity) and return SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
