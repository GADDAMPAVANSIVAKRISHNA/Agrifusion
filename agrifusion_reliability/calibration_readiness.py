"""Split & Mondrian spatial-block conformal calibration framework (Stage 5B).

IMPORTANT SCIENTIFIC INTEGRITY RULE:
- NO untouched real calibration dataset currently exists for AgriFusion!
  (`948` confirmatory labels are PERMANENTLY EVALUATED and MUST NOT be repurposed;
   `1,500` retrospective test labels were exposed on `2026-12-17`.)
- Real runtime status is ALWAYS `CALIBRATION_UNAVAILABLE_BLOCKED` (Gate 10 = BLOCKED).
- Mathematical functions here are verified STRICTLY on synthetic labeled arrays
  explicitly tagged `SYNTHETIC_FRAMEWORK_TEST_ONLY`!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import CALIBRATION_FRAMEWORK_VERSION
from .contracts import CalibrationStatus


def compute_split_conformal_quantile(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    *,
    alpha: float = 0.10,
    scale_cal: np.ndarray | None = None,
) -> float:
    """Finite-sample split conformal quantile ceil((n + 1) * (1 - alpha)) / n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    y = np.asarray(y_cal, dtype=np.float64)
    yh = np.asarray(yhat_cal, dtype=np.float64)
    if len(y) != len(yh) or len(y) < 1:
        raise ValueError("Calibration arrays must be non-empty and equal length")
    scores = np.abs(y - yh)
    if scale_cal is not None:
        sc = np.maximum(np.asarray(scale_cal, dtype=np.float64), 1e-6)
        scores = scores / sc
    n = len(scores)
    q_rank = math.ceil((n + 1) * (1.0 - alpha))
    if q_rank > n:
        return float("inf")
    return float(np.sort(scores)[q_rank - 1])


def compute_spatial_block_conformal_quantile(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    block_ids: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Conservative block-level conformal quantile (max/mean-block-exchangeable scoring)."""
    y = np.asarray(y_cal, dtype=np.float64)
    yh = np.asarray(yhat_cal, dtype=np.float64)
    blks = np.asarray(block_ids)
    uniq = sorted(set(blks.tolist()))
    if len(uniq) < 2:
        raise ValueError("Need at least 2 disjoint spatial blocks for block-level conformal scoring")
    # One score per block: 90th-percentile within-block abs residual (resistant to single outlier)
    block_q90 = np.array([np.percentile(np.abs(y[blks == b] - yh[blks == b]), 90) for b in uniq], dtype=np.float64)
    # Pooled finite-sample quantile over block scores
    n_b = len(uniq)
    rank = math.ceil((n_b + 1) * (1.0 - alpha))
    q_val = float("inf") if rank > n_b else float(np.sort(block_q90)[rank - 1])
    return {
        "n_blocks": n_b,
        "alpha": alpha,
        "nominal_coverage": round(1.0 - alpha, 4),
        "block_q90_conformal_radius": q_val,
        "note": "Block-exchangeable conservative radius (only valid across truly exchangeable held-out spatial blocks).",
    }


def predict_conformal_interval(
    yhat: np.ndarray,
    q_hat: float,
    *,
    physical_bounds: tuple[float, float] | None = None,
    scale: np.ndarray | None = None,
    provenance_tag: str,
) -> dict[str, Any]:
    """Construct prediction intervals; requires explicit provenance tag."""
    if provenance_tag not in {CalibrationStatus.SYNTHETIC_FRAMEWORK_TEST_ONLY.value, "REAL_INDEPENDENT_CALIBRATION_APPROVED"}:
        raise ValueError(f"Unsupported provenance_tag: {provenance_tag}")
    yh = np.asarray(yhat, dtype=np.float64)
    half = q_hat * np.ones_like(yh) if scale is None else q_hat * np.maximum(np.asarray(scale, dtype=np.float64), 1e-6)
    lo = yh - half
    hi = yh + half
    if physical_bounds is not None:
        lo = np.maximum(lo, physical_bounds[0])
        hi = np.minimum(hi, physical_bounds[1])
    return {
        "provenance_tag": provenance_tag,
        "lower": lo,
        "upper": hi,
        "mean_width": float(np.mean(hi - lo)),
    }


def evaluate_empirical_coverage(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    target_coverage: float = 0.90,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    covered = (y >= lo) & (y <= hi)
    cov = float(np.mean(covered))
    w = hi - lo
    return {
        "n": int(len(y)),
        "target_coverage": target_coverage,
        "empirical_coverage": round(cov, 4),
        "coverage_gap": round(cov - target_coverage, 4),
        "mean_interval_width": round(float(np.mean(w)), 4),
        "median_interval_width": round(float(np.median(w)), 4),
    }


def compute_real_calibration_status() -> dict[str, Any]:
    """Authoritative Gate 10 status for AgriFusion (NO real calibration pool exists)."""
    return {
        "framework_version": CALIBRATION_FRAMEWORK_VERSION,
        "status": CalibrationStatus.CALIBRATION_UNAVAILABLE_BLOCKED.value,
        "gate_10_status": "BLOCKED",
        "untouched_real_calibration_pool_available": False,
        "calibrated_prediction_interval_available": False,
        "calibrated_confidence_pct_available": False,
        "reasons": [
            "Phase 6 retrospective test set (n=1,500) was exposed on 2026-12-17 and cannot serve as untouched calibration.",
            "Phase 7 confirmatory cohort (n=948, 59 blocks) is permanently evaluated and MUST NOT be repurposed.",
            "No independent prospective field-level soil laboratory dataset exists yet.",
        ],
        "prohibited_shortcuts": [
            "Do NOT fit conformal quantiles on 7,000 train rows (in-sample bias).",
            "Do NOT reuse 948 confirmatory residuals to calibrate field intervals.",
            "Do NOT present Phase 7 bootstrap metric CIs as individual field prediction intervals.",
            "Do NOT convert OOD z-scores or cross-model std into % confidence.",
        ],
    }


def compute_required_calibration_sample_size(
    *,
    target_coverage: float = 0.90,
    half_width_ci: float = 0.05,
    z_crit: float = 1.96,
    intraclass_corr_icc: float = 0.15,
    samples_per_block: int = 5,
) -> dict[str, Any]:
    """Binomial normal-approx + cluster design-effect sample size for conformal coverage precision."""
    n_iid = math.ceil((z_crit ** 2) * target_coverage * (1.0 - target_coverage) / (half_width_ci ** 2))
    deff = 1.0 + (samples_per_block - 1) * intraclass_corr_icc
    n_clustered = math.ceil(n_iid * deff)
    n_blocks = math.ceil(n_clustered / max(1, samples_per_block))
    return {
        "target_coverage": target_coverage,
        "coverage_ci_half_width": half_width_ci,
        "n_iid_required": n_iid,
        "assumed_icc": intraclass_corr_icc,
        "samples_per_block": samples_per_block,
        "design_effect": round(deff, 3),
        "n_clustered_samples_required": n_clustered,
        "n_independent_blocks_required": n_blocks,
    }


def run_synthetic_conformal_self_test(seed: int = 2026) -> dict[str, Any]:
    """Verify split & spatial-block conformal code STRICTLY on synthetic data."""
    rng = np.random.default_rng(seed)
    n_blocks_cal, n_blocks_eval, per_blk = 40, 40, 10
    # Synthetic exchangeable blocks with random block effect + heteroscedastic noise
    def _gen(n_b: int):
        blks = np.repeat(np.arange(n_b), per_blk)
        b_eff = rng.normal(0.0, 0.25, size=n_b)[blks]
        x = rng.normal(0.0, 1.0, size=n_b * per_blk)
        yhat = 6.5 + 0.4 * x
        y = yhat + b_eff + rng.normal(0.0, 0.35 + 0.1 * np.abs(x), size=len(x))
        return y, yhat, blks

    y_cal, yh_cal, b_cal = _gen(n_blocks_cal)
    y_ev, yh_ev, _ = _gen(n_blocks_eval)
    q90 = compute_split_conformal_quantile(y_cal, yh_cal, alpha=0.10)
    iv = predict_conformal_interval(
        yh_ev, q90, physical_bounds=(0.0, 14.0),
        provenance_tag=CalibrationStatus.SYNTHETIC_FRAMEWORK_TEST_ONLY.value,
    )
    cov_split = evaluate_empirical_coverage(y_ev, iv["lower"], iv["upper"], target_coverage=0.90)
    blk_res = compute_spatial_block_conformal_quantile(y_cal, yh_cal, b_cal, alpha=0.10)
    iv_b = predict_conformal_interval(
        yh_ev, blk_res["block_q90_conformal_radius"], physical_bounds=(0.0, 14.0),
        provenance_tag=CalibrationStatus.SYNTHETIC_FRAMEWORK_TEST_ONLY.value,
    )
    cov_blk = evaluate_empirical_coverage(y_ev, iv_b["lower"], iv_b["upper"], target_coverage=0.90)
    return {
        "provenance_tag": CalibrationStatus.SYNTHETIC_FRAMEWORK_TEST_ONLY.value,
        "real_data_used": False,
        "split_conformal_q90": round(q90, 4),
        "split_eval": cov_split,
        "block_conformal_q90": round(blk_res["block_q90_conformal_radius"], 4),
        "block_eval": cov_blk,
        "note": "Software correctness self-test ONLY — does NOT provide real AgriFusion prediction intervals!",
    }
