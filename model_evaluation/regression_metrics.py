"""Regression evaluation metrics, residual diagnostics, and subgroup breakdown."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    *,
    tolerance: float | None = None,
) -> dict[str, float | int | None]:
    """Compute complete regression metrics on true vs predicted continuous values.

    Raises ValueError if inputs are empty, mismatched in length, or non-finite.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        raise ValueError(f"Mismatched prediction shape: y_true={yt.shape}, y_pred={yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot compute regression metrics on empty arrays.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Non-finite values found in y_true or y_pred.")

    residual = yp - yt  # predicted - actual (positive = over-prediction)
    abs_err = np.abs(residual)
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))

    # Pearson correlation only defined when both vectors have positive variance
    if float(np.std(yt)) > 1e-12 and float(np.std(yp)) > 1e-12:
        pearson_r, _ = stats.pearsonr(yt, yp)
        pearson_val: float | None = float(pearson_r)
    else:
        pearson_val = None

    q75, q25 = np.percentile(abs_err, [75, 25])
    within_tol = float(np.mean(abs_err <= tolerance) * 100.0) if tolerance is not None else None

    return {
        "n_samples": int(len(yt)),
        "r2": r2,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "median_ae": float(np.median(abs_err)),
        "mean_bias_pred_minus_true": float(np.mean(residual)),
        "std_residual": float(np.std(residual, ddof=1)) if len(yt) > 1 else 0.0,
        "max_abs_error": float(np.max(abs_err)),
        "iqr_abs_error": float(q75 - q25),
        "p90_abs_error": float(np.percentile(abs_err, 90)),
        "p95_abs_error": float(np.percentile(abs_err, 95)),
        "pearson_r": pearson_val,
        "within_tolerance_pct": within_tol,
        "y_true_mean": float(np.mean(yt)),
        "y_true_std": float(np.std(yt, ddof=1)) if len(yt) > 1 else 0.0,
        "y_pred_mean": float(np.mean(yp)),
        "y_pred_std": float(np.std(yp, ddof=1)) if len(yp) > 1 else 0.0,
    }


def compute_subgroup_breakdown(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    group_col: str,
    tolerance: float | None = None,
) -> list[dict[str, Any]]:
    """Compute held-out regression metrics stratified by a categorical metadata column."""
    if group_col not in test_meta.columns:
        return []
    rows: list[dict[str, Any]] = []
    values = test_meta[group_col].fillna("Unknown").astype(str)
    for grp, idx in test_meta.groupby(values).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        if len(pos) < 5:
            continue
        m = compute_regression_metrics(y_true[pos], y_pred[pos], tolerance=tolerance)
        m["group_col"] = group_col
        m["group_value"] = str(grp)
        rows.append(m)
    rows.sort(key=lambda r: r["n_samples"], reverse=True)
    return rows


def compute_residual_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Summarize residual distribution quantiles and normality/skewness statistics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    res = yp - yt
    abs_err = np.abs(res)
    return {
        "n_samples": int(len(res)),
        "mean_residual": float(np.mean(res)),
        "std_residual": float(np.std(res, ddof=1)) if len(res) > 1 else 0.0,
        "median_residual": float(np.median(res)),
        "min_residual": float(np.min(res)),
        "q05_residual": float(np.quantile(res, 0.05)),
        "q25_residual": float(np.quantile(res, 0.25)),
        "q75_residual": float(np.quantile(res, 0.75)),
        "q95_residual": float(np.quantile(res, 0.95)),
        "max_residual": float(np.max(res)),
        "skewness": float(stats.skew(res)) if len(res) > 2 else 0.0,
        "kurtosis_excess": float(stats.kurtosis(res)) if len(res) > 3 else 0.0,
        "p90_abs_error": float(np.quantile(abs_err, 0.90)),
        "p95_abs_error": float(np.quantile(abs_err, 0.95)),
        "p99_abs_error": float(np.quantile(abs_err, 0.99)),
    }
