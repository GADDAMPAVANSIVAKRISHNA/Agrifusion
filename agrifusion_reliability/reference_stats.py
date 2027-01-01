"""Pure-NumPy train-only (`n=7,000`, target-free) reference distribution builder (Stage 5B).

Uses Ledoit-Wolf-style shrinkage regularized covariance + SVD-based PCA
reconstruction-error baselines. Strictly target-free and zero sklearn fitting.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from agrifusion_feature_adapter.contracts import physical_bounds_for_feature
from agrifusion_feature_adapter.sequence_builder import SENSOR_CAPS, safe_json_list

TARGET_COLUMNS_DROP = {
    "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
    "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
    "ec_ds_m_clean", "s_mg_kg_standardized", "zn_mg_kg_standardized",
    "fe_mg_kg_standardized", "cu_mg_kg_standardized", "mn_mg_kg_standardized",
    "b_mg_kg_standardized", "lab_vec_12_hash",
}


def _assert_train_only(df: pd.DataFrame) -> None:
    if "primary_split" in df.columns:
        splits = set(df["primary_split"].dropna().astype(str).unique())
        if splits - {"train"}:
            raise ValueError(f"Reference profile MUST use train split ONLY, got {sorted(splits)}")
    leaked = sorted(c for c in df.columns if c in TARGET_COLUMNS_DROP)
    if leaked:
        raise ValueError(f"Target columns MUST be dropped before building reference stats: {leaked}")


def _regularized_mahalanobis_sq(Z: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Compute squared Mahalanobis distance (Z @ precision * Z).sum(axis=1)."""
    return np.maximum(0.0, np.sum((Z @ precision) * Z, axis=1))


def build_train_reference_profile(
    train_df: pd.DataFrame,
    predictor_columns: list[str],
    modality_map: dict[str, str],
    *,
    profile_id: str,
    shrinkage_alpha: float = 0.15,
    pca_var_target: float = 0.90,
    pca_max_components: int = 12,
) -> dict[str, Any]:
    """Compute target-free univariate + multivariate + PCA train-only reference statistics."""
    _assert_train_only(train_df)
    n_rows = int(len(train_df))
    feat_stats: dict[str, dict[str, Any]] = {}
    num_cols: list[str] = []
    medians: list[float] = []
    means: list[float] = []
    stds: list[float] = []
    kept_cols_mv: list[str] = []

    for col in predictor_columns:
        mod = modality_map[col]
        if col == "ter_landform_class":
            s_cat = train_df[col].dropna().astype(str)
            vc = s_cat.value_counts(normalize=True).to_dict()
            feat_stats[col] = {
                "type": "categorical",
                "modality": mod,
                "seen_categories": sorted(vc.keys()),
                "category_probs": {k: round(float(v), 6) for k, v in sorted(vc.items())},
                "train_missing_pct": round(float(train_df[col].isna().mean() * 100.0), 3),
            }
            continue

        arr = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
        ok = arr[np.isfinite(arr)]
        p_lo, p_hi = physical_bounds_for_feature(col, mod)
        if len(ok) == 0:
            feat_stats[col] = {
                "type": "numeric",
                "modality": mod,
                "min": None, "max": None, "mean": None, "std": None,
                "median": None, "iqr": None, "p01": None, "p05": None, "p95": None, "p99": None,
                "phys_min": p_lo, "phys_max": p_hi, "train_missing_pct": 100.0,
            }
            continue

        q01, q05, q25, q50, q75, q95, q99 = np.percentile(ok, [1, 5, 25, 50, 75, 95, 99])
        mu = float(np.mean(ok))
        sd = float(np.std(ok, ddof=1)) if len(ok) > 1 else 0.0
        feat_stats[col] = {
            "type": "numeric",
            "modality": mod,
            "min": round(float(np.min(ok)), 6),
            "max": round(float(np.max(ok)), 6),
            "mean": round(mu, 6),
            "std": round(sd, 6),
            "median": round(float(q50), 6),
            "iqr": round(float(q75 - q25), 6),
            "p01": round(float(q01), 6),
            "p05": round(float(q05), 6),
            "p95": round(float(q95), 6),
            "p99": round(float(q99), 6),
            "phys_min": p_lo,
            "phys_max": p_hi,
            "train_missing_pct": round(float((1.0 - len(ok) / n_rows) * 100.0), 3),
        }
        num_cols.append(col)
        if sd > 1e-8:
            kept_cols_mv.append(col)
            medians.append(float(q50))
            means.append(mu)
            stds.append(sd)

    # Build standardized complete/median-imputed matrix strictly for multivariate distance baselines
    X = np.zeros((n_rows, len(kept_cols_mv)), dtype=np.float64)
    for j, col in enumerate(kept_cols_mv):
        arr = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, medians[j])
        X[:, j] = (arr - means[j]) / stds[j]

    # Clip extreme tails at ±8 solely when estimating robust covariance matrix
    X_cov = np.clip(X, -8.0, 8.0)
    d = X_cov.shape[1]
    sample_cov = np.cov(X_cov, rowvar=False) if d > 1 else np.array([[1.0]])
    # Diagonal target shrinkage (guaranteed positive definite even for collinear spectral bands)
    reg_cov = (1.0 - shrinkage_alpha) * sample_cov + shrinkage_alpha * np.eye(d, dtype=np.float64)
    precision = np.linalg.pinv(reg_cov, rcond=1e-6)
    mahal_train = np.sqrt(_regularized_mahalanobis_sq(X_cov, precision))

    # SVD-based PCA reconstruction error baseline
    _, svals, vt = np.linalg.svd(X_cov, full_matrices=False)
    eigvals = (svals ** 2) / max(1, n_rows - 1)
    cum_var = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-12)
    k_pca = int(np.searchsorted(cum_var, pca_var_target) + 1)
    k_pca = max(2, min(k_pca, pca_max_components, max(2, d - 1)))
    components = vt[:k_pca, :]  # (k, d)
    recon = (X_cov @ components.T) @ components
    recon_err_train = np.sqrt(np.mean((X_cov - recon) ** 2, axis=1))

    # Baseline missingness per row
    miss_counts = np.zeros(n_rows, dtype=np.int32)
    for col in predictor_columns:
        miss_counts += train_df[col].isna().to_numpy(dtype=np.int32)
    miss_pct_train = (miss_counts / max(1, len(predictor_columns))) * 100.0

    # Modality presence baselines
    mod_groups: dict[str, list[str]] = {}
    for col in predictor_columns:
        mod_groups.setdefault(modality_map[col], []).append(col)
    mod_missing_pct: dict[str, float] = {}
    for mod, cols in sorted(mod_groups.items()):
        all_miss = train_df[cols].isna().all(axis=1).mean() * 100.0
        mod_missing_pct[mod] = round(float(all_miss), 3)

    return {
        "profile_id": profile_id,
        "source_split": "train_only",
        "target_free": True,
        "n_train_rows": n_rows,
        "predictor_count": len(predictor_columns),
        "threshold_status": "provisional_dev_derived_not_calibrated_confidence",
        "features": feat_stats,
        "modality_all_missing_train_pct": mod_missing_pct,
        "row_missing_pct_quantiles": {
            "median": round(float(np.percentile(miss_pct_train, 50)), 3),
            "p95": round(float(np.percentile(miss_pct_train, 95)), 3),
            "p99": round(float(np.percentile(miss_pct_train, 99)), 3),
            "max": round(float(np.max(miss_pct_train)), 3),
        },
        "multivariate": {
            "method": "regularized_mahalanobis_and_svd_pca_recon",
            "shrinkage_alpha": shrinkage_alpha,
            "numeric_cols_used": kept_cols_mv,
            "medians": [round(v, 8) for v in medians],
            "means": [round(v, 8) for v in means],
            "stds": [round(v, 8) for v in stds],
            "mahalanobis_quantiles": {
                "p50": round(float(np.percentile(mahal_train, 50)), 6),
                "p90": round(float(np.percentile(mahal_train, 90)), 6),
                "p95": round(float(np.percentile(mahal_train, 95)), 6),
                "p99": round(float(np.percentile(mahal_train, 99)), 6),
                "p995": round(float(np.percentile(mahal_train, 99.5)), 6),
                "max": round(float(np.max(mahal_train)), 6),
            },
            "pca_k": k_pca,
            "pca_explained_variance_ratio": round(float(cum_var[k_pca - 1]), 6),
            "pca_recon_quantiles": {
                "p50": round(float(np.percentile(recon_err_train, 50)), 6),
                "p90": round(float(np.percentile(recon_err_train, 90)), 6),
                "p95": round(float(np.percentile(recon_err_train, 95)), 6),
                "p99": round(float(np.percentile(recon_err_train, 99)), 6),
                "p995": round(float(np.percentile(recon_err_train, 99.5)), 6),
                "max": round(float(np.max(recon_err_train)), 6),
            },
            "precision_matrix": precision.tolist(),
            "pca_components": components.tolist(),
        },
    }


def build_temporal_train_baseline(train_seq_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize train-only temporal sequence counts, truncation & observation-age baselines."""
    _assert_train_only(train_seq_df)
    n = int(len(train_seq_df))
    out: dict[str, Any] = {"source_split": "train_only", "n_train_rows": n, "sensors": {}}
    for sensor, cap in SENSOR_CAPS.items():
        seq_col = f"{sensor}_temporal_seq_json"
        off_col = f"{sensor}_time_offset_days_json"
        lengths = []
        truncated = 0
        min_ages = []
        for s_raw, o_raw in zip(train_seq_df[seq_col], train_seq_df[off_col]):
            seq = safe_json_list(s_raw)
            offs = [float(x) for x in safe_json_list(o_raw) if x is not None]
            lengths.append(len(seq))
            if len(seq) > cap:
                truncated += 1
            if offs:
                min_ages.append(min(offs))
        la = np.asarray(lengths, dtype=np.float64)
        ma = np.asarray(min_ages, dtype=np.float64) if min_ages else np.array([math.nan])
        out["sensors"][sensor] = {
            "cap": cap,
            "missing_pct": round(float((la == 0).mean() * 100.0), 3),
            "truncated_pct": round(float((truncated / max(1, n)) * 100.0), 3),
            "length_quantiles": {
                "p05": round(float(np.percentile(la, 5)), 2),
                "p50": round(float(np.percentile(la, 50)), 2),
                "p95": round(float(np.percentile(la, 95)), 2),
                "max": int(np.max(la)),
            },
            "latest_obs_age_days_quantiles": {
                "p50": round(float(np.nanpercentile(ma, 50)), 2),
                "p90": round(float(np.nanpercentile(ma, 90)), 2),
                "p99": round(float(np.nanpercentile(ma, 99)), 2),
            },
        }
    return out
