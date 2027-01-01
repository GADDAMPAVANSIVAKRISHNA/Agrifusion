"""Non-predictive out-of-distribution (OOD) diagnostics (Stage 2D).

Strictly derived from authorized `primary_split == 'train'` (`n=7,000`) feature envelopes.
NEVER uses confirmatory labels, NEVER produces calibrated confidence percentages, and
explicitly marks all thresholds as `provisional_dev_derived`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .contracts import physical_bounds_for_feature

DEFAULT_Z_THRESHOLD = 5.0


def fit_dev_train_envelope(
    train_df: pd.DataFrame,
    predictor_columns: list[str],
    modality_map: dict[str, str],
) -> dict[str, Any]:
    """Compute frozen development-train (`primary_split == 'train'`) reference envelope ONLY."""
    if "primary_split" in train_df.columns:
        unique_splits = set(train_df["primary_split"].dropna().astype(str).unique())
        if unique_splits - {"train"}:
            raise ValueError(f"OOD envelope MUST use train split ONLY, got splits={sorted(unique_splits)}")

    stats: dict[str, dict[str, Any]] = {}
    for col in predictor_columns:
        mod = modality_map[col]
        if col == "ter_landform_class":
            cats = sorted(train_df[col].dropna().astype(str).unique().tolist())
            stats[col] = {
                "type": "categorical",
                "modality": mod,
                "seen_categories": cats,
                "train_missing_pct": round(float(train_df[col].isna().mean() * 100.0), 3),
            }
            continue
        arr = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
        ok = arr[np.isfinite(arr)]
        p_lo, p_hi = physical_bounds_for_feature(col, mod)
        if len(ok) == 0:
            stats[col] = {
                "type": "numeric",
                "modality": mod,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
                "p01": None,
                "p99": None,
                "phys_min": p_lo,
                "phys_max": p_hi,
                "train_missing_pct": 100.0,
            }
            continue
        stats[col] = {
            "type": "numeric",
            "modality": mod,
            "min": round(float(np.min(ok)), 6),
            "max": round(float(np.max(ok)), 6),
            "mean": round(float(np.mean(ok)), 6),
            "std": round(float(np.std(ok, ddof=1)), 6) if len(ok) > 1 else 0.0,
            "p01": round(float(np.percentile(ok, 1)), 6),
            "p99": round(float(np.percentile(ok, 99)), 6),
            "phys_min": p_lo,
            "phys_max": p_hi,
            "train_missing_pct": round(float((1.0 - len(ok) / len(arr)) * 100.0), 3),
        }
    return {
        "envelope_version": "1.0.0",
        "source_split": "train_only",
        "n_train_rows": int(len(train_df)),
        "z_threshold": DEFAULT_Z_THRESHOLD,
        "threshold_validation_status": "provisional_dev_derived_not_calibrated_confidence",
        "predictor_count": len(predictor_columns),
        "features": stats,
    }


def evaluate_ood_sample(
    predictors: dict[str, Any],
    envelope: dict[str, Any],
    *,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    in_india_bbox: bool = True,
    wx_days_90d: int | None = None,
) -> dict[str, Any]:
    """Run non-predictive OOD checks for one assembled predictor dict."""
    feats = envelope["features"]
    missing_cols: list[str] = []
    range_exceed: list[str] = []
    phys_invalid: list[str] = []
    extreme_z: list[dict[str, Any]] = []
    unseen_cats: list[str] = []
    max_abs_z = 0.0

    for col, spec in feats.items():
        val = predictors.get(col)
        if spec["type"] == "categorical":
            if val is None or (isinstance(val, float) and math.isnan(val)):
                missing_cols.append(col)
            elif str(val) not in spec["seen_categories"]:
                unseen_cats.append(f"{col}={val}")
            continue

        try:
            fv = float(val) if val is not None else float("nan")
        except (TypeError, ValueError):
            fv = float("nan")
        if not math.isfinite(fv):
            missing_cols.append(col)
            continue

        p_lo, p_hi = spec.get("phys_min"), spec.get("phys_max")
        if (p_lo is not None and fv < p_lo) or (p_hi is not None and fv > p_hi):
            phys_invalid.append(col)

        t_min, t_max = spec.get("min"), spec.get("max")
        if (t_min is not None and fv < t_min) or (t_max is not None and fv > t_max):
            range_exceed.append(col)

        t_mean, t_std = spec.get("mean"), spec.get("std")
        if t_mean is not None and t_std is not None and t_std > 1e-9:
            az = abs(fv - t_mean) / t_std
            max_abs_z = max(max_abs_z, az)
            if az > z_threshold:
                extreme_z.append({"feature": col, "abs_z": round(az, 3)})

    miss_pct = round((len(missing_cols) / max(1, len(feats))) * 100.0, 2)
    flags: list[str] = []
    if phys_invalid:
        flags.append("PHYSICAL_RANGE_VIOLATION")
    if extreme_z:
        flags.append(f"EXTREME_Z_GT_{z_threshold:g}")
    if range_exceed:
        flags.append("OUTSIDE_TRAIN_ENVELOPE")
    if unseen_cats:
        flags.append("UNSEEN_CATEGORY")
    if miss_pct >= 50.0:
        flags.append("EXCESSIVE_MISSINGNESS")
    if not in_india_bbox:
        flags.append("GEOGRAPHIC_EXTRAPOLATION")
    if wx_days_90d is not None and wx_days_90d < 90:
        flags.append("UNSUPPORTED_TEMPORAL_COVERAGE")

    return {
        "is_ood_flagged": len(flags) > 0,
        "flags": flags,
        "max_abs_z": round(max_abs_z, 3),
        "extreme_z_count": len(extreme_z),
        "extreme_z_features": sorted(extreme_z, key=lambda x: -x["abs_z"])[:10],
        "range_exceed_count": len(range_exceed),
        "physical_violation_count": len(phys_invalid),
        "physical_violations": phys_invalid,
        "unseen_categories": unseen_cats,
        "missing_count": len(missing_cols),
        "missing_pct": miss_pct,
        "threshold_status": "provisional_dev_derived_not_calibrated_confidence",
        "calibrated_confidence_pct": None,  # Explicitly unavailable — never fabricated
    }
