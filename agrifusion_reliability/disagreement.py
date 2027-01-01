"""Cross-model disagreement diagnostics across compatible frozen models (Stage 5B).

Explicitly NEVER averages predictions into an unauthorized ensemble and NEVER
conflates disagreement spread with calibrated prediction-interval coverage!
For `oc_pct_clean`, active non-research candidates (`S6_D01`, `S7_M03`, `S7_M05`)
are summarized SEPARATELY from research-only baselines (`S5_A10_RF`, `S1_ridge`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

TARGET_ACTIVE_MODELS: dict[str, tuple[str, ...]] = {
    "ph_clean": (
        "S4_opt_xgboost_ph_clean",
        "S6_D01_ph_clean",
        "S6_D05_moddrop15_ph_clean",
        "S7_M03",
        "S7_M05",
    ),
    "oc_pct_clean": (
        "S6_D01_oc_pct_clean",
        "S7_M03",
        "S7_M05",
    ),
}

TARGET_RESEARCH_ONLY_REFS: dict[str, tuple[str, ...]] = {
    "ph_clean": (),
    "oc_pct_clean": (
        "S5_A10_random_forest_oc_pct_clean",
        "S1_ridge_oc_pct_clean",
    ),
}


def compute_sample_disagreement(
    preds_by_model: dict[str, float | None],
    *,
    target: str,
    include_research_only_separately: bool = True,
) -> dict[str, Any]:
    """Compute spread diagnostics across compatible models for ONE sample (zero ensembling)."""
    active_ids = TARGET_ACTIVE_MODELS[target]
    vals = [float(preds_by_model[m]) for m in active_ids if m in preds_by_model and preds_by_model[m] is not None and np.isfinite(float(preds_by_model[m]))]
    lo, hi = (0.0, 14.0) if target == "ph_clean" else (0.0, 30.0)

    if len(vals) < 2:
        out: dict[str, Any] = {
            "target": target,
            "n_active_models": len(vals),
            "active_model_ids": [m for m in active_ids if m in preds_by_model],
            "disagreement_std": None,
            "disagreement_range": None,
            "disagreement_iqr": None,
            "pairwise_max_diff": None,
            "physical_bound_conflict": False,
            "interpretation_note": "Insufficient compatible models (<2) to assess cross-model disagreement.",
        }
    else:
        arr = np.asarray(vals, dtype=np.float64)
        q25, q75 = np.percentile(arr, [25, 75])
        n_bad = int(((arr < lo) | (arr > hi)).sum())
        out = {
            "target": target,
            "n_active_models": len(vals),
            "active_model_ids": [m for m in active_ids if m in preds_by_model],
            "disagreement_std": round(float(np.std(arr, ddof=1)), 6),
            "disagreement_range": round(float(np.max(arr) - np.min(arr)), 6),
            "disagreement_iqr": round(float(q75 - q25), 6),
            "pairwise_max_diff": round(float(np.max(arr) - np.min(arr)), 6),
            "physical_bound_conflict": 0 < n_bad < len(vals),
            "interpretation_note": (
                "Inter-model spread ONLY — NOT a calibrated prediction interval "
                "(all models share correlated SHC/satellite errors and spatial autocorrelation)."
            ),
        }

    if include_research_only_separately:
        ref_ids = TARGET_RESEARCH_ONLY_REFS[target]
        ref_vals = [float(preds_by_model[m]) for m in ref_ids if m in preds_by_model and preds_by_model[m] is not None and np.isfinite(float(preds_by_model[m]))]
        if ref_vals and vals:
            out["research_only_comparison_ids"] = [m for m in ref_ids if m in preds_by_model]
            out["max_gap_to_research_only_ref"] = round(float(max(abs(rv - av) for rv in ref_vals for av in vals)), 6)
            out["research_only_physical_violation"] = any(rv < lo or rv > hi for rv in ref_vals)
        else:
            out["research_only_comparison_ids"] = []
            out["max_gap_to_research_only_ref"] = None
            out["research_only_physical_violation"] = False
    return out


def summarize_batch_disagreement(
    matrix_by_model: dict[str, np.ndarray],
    *,
    target: str,
) -> dict[str, Any]:
    """Summarize cross-model disagreement across a dev batch (target-free)."""
    active_ids = [m for m in TARGET_ACTIVE_MODELS[target] if m in matrix_by_model]
    n = len(matrix_by_model[active_ids[0]])
    stds, rngs, iqrs = [], [], []
    conflicts = 0
    for i in range(n):
        row = {m: float(matrix_by_model[m][i]) for m in matrix_by_model}
        d = compute_sample_disagreement(row, target=target)
        if d["disagreement_std"] is not None:
            stds.append(d["disagreement_std"])
            rngs.append(d["disagreement_range"])
            iqrs.append(d["disagreement_iqr"])
        if d["physical_bound_conflict"]:
            conflicts += 1
    ra = np.asarray(rngs, dtype=np.float64)
    sa = np.asarray(stds, dtype=np.float64)
    ia = np.asarray(iqrs, dtype=np.float64)
    return {
        "target": target,
        "active_model_ids": active_ids,
        "n_samples": n,
        "range_mean": round(float(np.mean(ra)), 6),
        "range_median": round(float(np.median(ra)), 6),
        "range_p90": round(float(np.percentile(ra, 90)), 6),
        "range_p95": round(float(np.percentile(ra, 95)), 6),
        "range_max": round(float(np.max(ra)), 6),
        "std_median": round(float(np.median(sa)), 6),
        "std_p95": round(float(np.percentile(sa, 95)), 6),
        "iqr_median": round(float(np.median(ia)), 6),
        "physical_bound_conflict_count": conflicts,
        "all_pair_max_abs_diff": {
            f"{a}__vs__{b}": round(float(np.max(np.abs(matrix_by_model[a] - matrix_by_model[b]))), 6)
            for idx, a in enumerate(active_ids)
            for b in active_ids[idx + 1 :]
        },
        "all_pair_mean_abs_diff": {
            f"{a}__vs__{b}": round(float(np.mean(np.abs(matrix_by_model[a] - matrix_by_model[b]))), 6)
            for idx, a in enumerate(active_ids)
            for b in active_ids[idx + 1 :]
        },
    }
