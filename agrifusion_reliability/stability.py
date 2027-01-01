"""Prediction perturbation stability & missing-modality dropout diagnostics (Stage 5B).

Operates strictly on frozen predictions generated from controlled input perturbations.
Zero target labels accessed, zero parameter updates, zero synthetic confidence %.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pandas as pd

from agrifusion_feature_adapter.contracts import physical_bounds_for_feature
from agrifusion_feature_adapter.sequence_builder import safe_json_list


def apply_numeric_noise_perturbation(
    df: pd.DataFrame,
    cols: list[str],
    modality_map: dict[str, str],
    train_stds: dict[str, float],
    *,
    sigma_frac: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply bounded Gaussian jitter (sigma_frac * train_std) to finite continuous inputs.

    Respects missing values (NaN stays NaN) and physical bounds from contracts.py.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in cols:
        if col == "ter_landform_class":
            continue
        sd = float(train_stds.get(col) or 0.0)
        if sd <= 1e-12:
            continue
        arr = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        mask = np.isfinite(arr)
        if not mask.any():
            continue
        noise = rng.normal(loc=0.0, scale=sigma_frac * sd, size=int(mask.sum()))
        cand = arr[mask] + noise
        p_lo, p_hi = physical_bounds_for_feature(col, modality_map[col])
        if p_lo is not None:
            cand = np.maximum(cand, p_lo)
        if p_hi is not None:
            cand = np.minimum(cand, p_hi)
        arr[mask] = cand
        out[col] = arr
    return out


def drop_tabular_modality(
    df: pd.DataFrame,
    cols: list[str],
    modality_map: dict[str, str],
    drop_modality: str,
) -> pd.DataFrame:
    """Set all columns belonging to one modality (e.g., sentinel1, sentinel2, landsat) to NaN."""
    out = df.copy()
    for col in cols:
        if modality_map.get(col) == drop_modality:
            out[col] = np.nan
    return out


def drop_sequence_modality(
    seq_records: list[dict[str, Any]],
    sensor: str,
) -> list[dict[str, Any]]:
    """Return deep copy of sequence_records with one satellite sensor completely ablated."""
    out: list[dict[str, Any]] = []
    for rec in seq_records:
        cp = copy.deepcopy(rec)
        cp[f"{sensor}_temporal_seq_json"] = "[]"
        cp[f"{sensor}_observation_count"] = 0
        cp[f"{sensor}_availability_mask"] = 0
        cp[f"{sensor}_padding_mask_json"] = "[]"
        cp[f"{sensor}_time_offset_days_json"] = "[]"
        out.append(cp)
    return out


def drop_landsat_thermal_only(
    df: pd.DataFrame,
    seq_records: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]] | None]:
    """Null out Landsat thermal (`lst_c`) channels & tabular thermal features only."""
    out_df = df.copy()
    for col in list(out_df.columns):
        if col.startswith("ls_") and ("lst" in col or "thermal" in col or "temp" in col):
            out_df[col] = np.nan
    if seq_records is None:
        return out_df, None
    out_seqs: list[dict[str, Any]] = []
    for rec in seq_records:
        cp = copy.deepcopy(rec)
        items = safe_json_list(cp.get("ls_temporal_seq_json"))
        new_items = []
        for it in items:
            if isinstance(it, dict):
                nit = dict(it)
                nit["lst_c"] = None
                new_items.append(nit)
        cp["ls_temporal_seq_json"] = json.dumps(new_items, separators=(",", ":"))
        out_seqs.append(cp)
    return out_df, out_seqs


def summarize_stability_deltas(
    base_preds: np.ndarray,
    pert_preds: np.ndarray,
    *,
    target: str,
) -> dict[str, Any]:
    """Quantify prediction sensitivity between baseline & perturbed executions."""
    b = np.asarray(base_preds, dtype=np.float64)
    p = np.asarray(pert_preds, dtype=np.float64)
    ok = np.isfinite(b) & np.isfinite(p)
    if not ok.any():
        return {
            "n_comparable": 0, "mean_abs_delta": None, "median_abs_delta": None,
            "p95_abs_delta": None, "max_abs_delta": None, "signed_mean_delta": None,
            "n_changed_gt_1e_6": 0, "n_bound_flips": 0,
        }
    diff = p[ok] - b[ok]
    ad = np.abs(diff)
    lo, hi = (0.0, 14.0) if target == "ph_clean" else (0.0, 30.0)
    b_bad = (b[ok] < lo) | (b[ok] > hi)
    p_bad = (p[ok] < lo) | (p[ok] > hi)
    return {
        "n_comparable": int(ok.sum()),
        "mean_abs_delta": round(float(np.mean(ad)), 6),
        "median_abs_delta": round(float(np.median(ad)), 6),
        "p95_abs_delta": round(float(np.percentile(ad, 95)), 6),
        "max_abs_delta": round(float(np.max(ad)), 6),
        "signed_mean_delta": round(float(np.mean(diff)), 6),
        "n_changed_gt_1e_6": int((ad > 1e-6).sum()),
        "n_bound_flips": int((b_bad != p_bad).sum()),
    }
