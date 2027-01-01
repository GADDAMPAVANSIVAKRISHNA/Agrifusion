"""Centralized secure frozen model artifact validator & loader guardrails (Stage 4B)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from .registry import REPO_ROOT, get_model_entry

ALLOWED_EXTENSIONS = frozenset({".pt", ".json", ".joblib"})


class ArtifactSecurityError(SecurityError if False else RuntimeError):
    """Raised when artifact path, symlink, extension, registration, or SHA-256 fails checks."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_safe_registered_path(
    rel_or_abs: str | Path,
    expected_sha256: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Resolve canonical path, forbid symlink/traversal escapes, validate extension & SHA-256."""
    raw = str(rel_or_abs)
    if ".." in Path(raw).parts:
        raise ArtifactSecurityError(f"Path traversal rejected: {raw!r}")
    root_real = repo_root.resolve()
    candidate = (repo_root / raw) if not Path(raw).is_absolute() else Path(raw)

    # Check symlink escape explicitly
    if candidate.is_symlink():
        raise ArtifactSecurityError(f"Symlink artifact rejected: {raw!r}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root_real)
    except ValueError as exc:
        raise ArtifactSecurityError(f"Artifact escapes repository root: {raw!r}") from exc

    if not resolved.is_file():
        raise ArtifactSecurityError(f"Artifact file missing: {raw!r}")
    if resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ArtifactSecurityError(f"Disallowed artifact extension {resolved.suffix!r}: {raw!r}")

    if not expected_sha256 or len(expected_sha256) != 64:
        raise ArtifactSecurityError(f"Invalid expected SHA-256 for {raw!r}")
    actual_sha = sha256_file(resolved)
    if actual_sha != expected_sha256:
        raise ArtifactSecurityError(
            f"SHA-256 integrity mismatch for {raw!r}: expected={expected_sha256[:16]}... got={actual_sha[:16]}..."
        )
    return resolved


def validate_model_bundle(
    registry: dict[str, Any],
    model_id: str,
    *,
    repo_root: Path = REPO_ROOT,
    allowed_runtime_id: str | None = None,
) -> dict[str, Any]:
    """Verify registration, runtime compatibility, canonical paths, symlinks & ALL SHA-256 hashes."""
    try:
        entry = get_model_entry(registry, model_id)
    except KeyError as exc:
        raise ArtifactSecurityError(f"Unregistered model rejected: {model_id!r}") from exc

    if allowed_runtime_id and entry["runtime_id"] != allowed_runtime_id:
        raise ArtifactSecurityError(
            f"Runtime mismatch for {model_id}: required={entry['runtime_id']}, active={allowed_runtime_id}"
        )

    verified_paths: dict[str, str] = {}
    art_p = resolve_safe_registered_path(entry["artifact_path"], entry["artifact_sha256"], repo_root=repo_root)
    verified_paths["artifact"] = str(art_p)

    prep_p = resolve_safe_registered_path(entry["preprocessor_path"], entry["preprocessor_sha256"], repo_root=repo_root)
    verified_paths["preprocessor"] = str(prep_p)

    if entry.get("static_transformer_path"):
        st_p = resolve_safe_registered_path(
            entry["static_transformer_path"], entry["static_transformer_sha256"], repo_root=repo_root
        )
        verified_paths["static_transformer"] = str(st_p)

    # Also verify every companion file listed in bundle_files
    for bf in entry.get("bundle_files", []):
        resolve_safe_registered_path(bf["path"], bf["sha256"], repo_root=repo_root)

    return {"entry": entry, "verified_paths": verified_paths, "integrity_verified": True}


def assert_file_permissions_read_only_safe(path: Path) -> bool:
    """Confirm artifact exists and is readable without modifying it."""
    return path.is_file() and os.access(path, os.R_OK)
