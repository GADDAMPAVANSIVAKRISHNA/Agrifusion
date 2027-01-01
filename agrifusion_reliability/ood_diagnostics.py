"""Multi-method OOD diagnostics & target-free covariate shift audit (Stage 5B).

Combines:
1. Univariate `train`-only rules (`|z|>5`, `min/max`, `p01–p99`, physical bounds, unseen category)
2. Regularized Mahalanobis distance vs `train` `p99`
3. SVD-PCA reconstruction error vs `train` `p99`
4. Real geographic advisory bbox check (`validate_location` when coords provided)
5. Exact two-sample Kolmogorov-Smirnov (KS), PSI, and Standardized Mean Difference (SMD)
   for `train` vs `validation` covariate shift analysis (ZERO labels!).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .contracts import DEFAULT_POLICY_RULES


def evaluate_multimethod_ood(
    row_dict: dict[str, Any],
    profile: dict[str, Any],
    *,
    in_india_bbox: bool = True,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one predictor dict strictly against a matching model-scoped train profile."""
    r = rules or DEFAULT_POLICY_RULES
    z_thr = float(r["univariate_z_threshold"])
    feats = profile["features"]
    mv = profile["multivariate"]

    missing_cols: list[str] = []
    phys_invalid: list[str] = []
    range_exceed: list[str] = []
    p01_p99_exceed: list[str] = []
    extreme_z: list[str] = []
    unseen_cats: list[str] = []
    max_abs_z = 0.0

    for col, spec in feats.items():
        val = row_dict.get(col)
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
        p01, p99 = spec.get("p01"), spec.get("p99")
        if (p01 is not None and fv < p01) or (p99 is not None and fv > p99):
            p01_p99_exceed.append(col)
        t_mu, t_sd = spec.get("mean"), spec.get("std")
        if t_mu is not None and t_sd is not None and t_sd > 1e-9:
            az = abs(fv - t_mu) / t_sd
            max_abs_z = max(max_abs_z, az)
            if az > z_thr:
                extreme_z.append(col)

    # Multivariate Mahalanobis distance & SVD-PCA reconstruction error
    mv_cols = mv["numeric_cols_used"]
    z_vec = np.zeros(len(mv_cols), dtype=np.float64)
    for j, col in enumerate(mv_cols):
        val = row_dict.get(col)
        try:
            fv = float(val) if val is not None else float("nan")
        except (TypeError, ValueError):
            fv = float("nan")
        if not math.isfinite(fv):
            fv = float(mv["medians"][j])
        z_vec[j] = np.clip((fv - float(mv["means"][j])) / float(mv["stds"][j]), -8.0, 8.0)

    prec = np.asarray(mv["precision_matrix"], dtype=np.float64)
    comps = np.asarray(mv["pca_components"], dtype=np.float64)
    mahal = float(math.sqrt(max(0.0, float(z_vec @ prec @ z_vec))))
    recon = (z_vec @ comps.T) @ comps
    pca_err = float(math.sqrt(float(np.mean((z_vec - recon) ** 2))))

    mahal_thr = float(mv["mahalanobis_quantiles"]["p99"])
    pca_thr = float(mv["pca_recon_quantiles"]["p99"])
    mahal_exceeds = mahal > max(mahal_thr, 1e-6)
    pca_exceeds = pca_err > max(pca_thr, 1e-6)
    miss_pct = round(len(missing_cols) / max(1, len(feats)) * 100.0, 2)

    flags: list[str] = []
    if phys_invalid:
        flags.append("PHYSICAL_RANGE_VIOLATION")
    if extreme_z:
        flags.append("OUT_OF_DISTRIBUTION_UNIVARIATE")
    if range_exceed:
        flags.append("OUTSIDE_TRAIN_ENVELOPE")
    if unseen_cats:
        flags.append("UNSEEN_CATEGORY")
    if mahal_exceeds:
        flags.append("OUT_OF_DISTRIBUTION_MULTIVARIATE")
    if pca_exceeds:
        flags.append("OUT_OF_DISTRIBUTION_PCA_RECON")
    if miss_pct >= float(r["excessive_missing_pct"]):
        flags.append("EXCESSIVE_MISSINGNESS")
    if not in_india_bbox:
        flags.append("GEOGRAPHIC_EXTRAPOLATION")

    return {
        "profile_id": profile["profile_id"],
        "is_ood_flagged": len(flags) > 0,
        "flags": flags,
        "max_abs_z": round(max_abs_z, 4),
        "extreme_z_count": len(extreme_z),
        "range_exceed_count": len(range_exceed),
        "p01_p99_exceed_count": len(p01_p99_exceed),
        "physical_violation_count": len(phys_invalid),
        "mahalanobis_dist": round(mahal, 4),
        "mahalanobis_p99_threshold": round(mahal_thr, 4),
        "mahalanobis_exceeds_p99": mahal_exceeds,
        "pca_recon_error": round(pca_err, 4),
        "pca_recon_p99_threshold": round(pca_thr, 4),
        "pca_recon_exceeds_p99": pca_exceeds,
        "missing_count": len(missing_cols),
        "missing_pct": miss_pct,
        "threshold_status": "provisional_dev_derived_not_calibrated_confidence",
        "calibrated_confidence_pct": None,
    }


def compute_ks_2samp(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sample KS statistic in pure NumPy (no SciPy dependency required)."""
    sa = np.sort(a)
    sb = np.sort(b)
    na, nb = len(sa), len(sb)
    if na == 0 or nb == 0:
        return float("nan")
    grid = np.sort(np.concatenate([sa, sb]))
    cdf_a = np.searchsorted(sa, grid, side="right") / na
    cdf_b = np.searchsorted(sb, grid, side="right") / nb
    return float(np.max(np.abs(cdf_a - cdf_b)))


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index using train quantile bin edges with Laplace smoothing."""
    if len(ref) < 20 or len(cur) < 20:
        return float("nan")
    edges = np.unique(np.percentile(ref, np.linspace(0, 100, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    c_ref, _ = np.histogram(ref, bins=edges)
    c_cur, _ = np.histogram(cur, bins=edges)
    eps = 1e-4
    p_ref = np.clip(c_ref / max(1, c_ref.sum()), eps, 1.0)
    p_cur = np.clip(c_cur / max(1, c_cur.sum()), eps, 1.0)
    p_ref /= p_ref.sum()
    p_cur /= p_cur.sum()
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def compute_covariate_shift_table(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    predictor_columns: list[str],
    modality_map: dict[str, str],
    *,
    rules: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compute target-free train-vs-validation KS, PSI, SMD & missingness shift table."""
    r = rules or DEFAULT_POLICY_RULES
    rows: list[dict[str, Any]] = []
    for col in predictor_columns:
        mod = modality_map[col]
        t_miss = float(train_df[col].isna().mean() * 100.0)
        v_miss = float(val_df[col].isna().mean() * 100.0)
        if col == "ter_landform_class":
            tr_vc = train_df[col].dropna().astype(str).value_counts(normalize=True)
            va_vc = val_df[col].dropna().astype(str).value_counts(normalize=True)
            cats = sorted(set(tr_vc.index) | set(va_vc.index))
            eps = 1e-4
            p_r = np.array([max(eps, float(tr_vc.get(c, 0.0))) for c in cats])
            p_v = np.array([max(eps, float(va_vc.get(c, 0.0))) for c in cats])
            p_r /= p_r.sum()
            p_v /= p_v.sum()
            psi = float(np.sum((p_v - p_r) * np.log(p_v / p_r)))
            unseen = sorted(set(va_vc.index) - set(tr_vc.index))
            rows.append({
                "feature": col, "modality": mod, "feature_type": "categorical",
                "train_missing_pct": round(t_miss, 3), "val_missing_pct": round(v_miss, 3),
                "missing_delta_pp": round(v_miss - t_miss, 3),
                "ks_stat": None, "psi": round(psi, 5), "smd": None,
                "shift_level": "MAJOR" if psi >= r["psi_thresholds"]["major_shift"] or unseen else ("MINOR" if psi >= r["psi_thresholds"]["minor_shift"] else "STABLE"),
                "unseen_val_categories": ",".join(unseen) if unseen else "",
            })
            continue
        ta = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
        va = pd.to_numeric(val_df[col], errors="coerce").to_numpy(dtype=np.float64)
        ta = ta[np.isfinite(ta)]
        va = va[np.isfinite(va)]
        ks = compute_ks_2samp(ta, va)
        psi = compute_psi(ta, va)
        pool_sd = math.sqrt(0.5 * (float(np.var(ta, ddof=1)) + float(np.var(va, ddof=1)))) if len(ta) > 1 and len(va) > 1 else 0.0
        smd = abs(float(np.mean(va)) - float(np.mean(ta))) / pool_sd if pool_sd > 1e-9 else 0.0
        if psi >= r["psi_thresholds"]["major_shift"] or ks >= r["ks_thresholds"]["major_shift"] or smd >= r["smd_thresholds"]["major_shift"]:
            lvl = "MAJOR"
        elif psi >= r["psi_thresholds"]["minor_shift"] or ks >= r["ks_thresholds"]["minor_shift"] or smd >= r["smd_thresholds"]["minor_shift"]:
            lvl = "MINOR"
        else:
            lvl = "STABLE"
        rows.append({
            "feature": col, "modality": mod, "feature_type": "numeric",
            "train_missing_pct": round(t_miss, 3), "val_missing_pct": round(v_miss, 3),
            "missing_delta_pp": round(v_miss - t_miss, 3),
            "ks_stat": round(ks, 5), "psi": round(psi, 5), "smd": round(smd, 5),
            "shift_level": lvl, "unseen_val_categories": "",
        })
    return rows
