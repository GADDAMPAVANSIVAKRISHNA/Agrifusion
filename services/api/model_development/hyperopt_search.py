"""Phase 6 Step 4: Controlled, leakage-safe spatial-CV hyperparameter search.

Strictly operates inside the 7,000-row training partition (`primary_split == "train"`)
across the five locked EPSG:7755 50 km spatial CV folds (`cv_fold` 0..4).
Never touches `primary_split == "test"`, and never fits preprocessing on
external validation or full-dataset statistics.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from model_development.metrics import regression_metrics

ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED_DEFAULT = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER_DEFAULT = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
SCHEMA_DEFAULT = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
STEP4_OUTPUT_DEFAULT = ROOT / "services/api/model_development/phase6_step4_output"

SEED = 42
APPROVED_TARGETS: dict[str, str] = {
    "ph_clean": "pH units",
    "oc_pct_clean": "percentage points",
}
PROHIBITED_PREDICTOR_COLS = frozenset({
    "sample_uid",
    "location_group_id",
    "spatial_block_25km_id",
    "spatial_block_50km_id",
    "spatial_block_100km_id",
    "latitude",
    "longitude",
    "sample_date",
    "sampling_date",
    "primary_split",
    "cv_fold",
    "ph_clean",
    "oc_pct_clean",
    "soc_g_kg_standardized",
    "avail_n_kg_ha_clean",
    "avail_p_kg_ha_clean",
    "avail_k_kg_ha_clean",
    "ec_ds_m_clean",
})

RF_UNTUNED_REF: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 3,
    "max_features": 0.7,
    "bootstrap": True,
    "max_samples": 1.0,
}

XGB_UNTUNED_REF: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 5,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "gamma": 0.0,
}

RF_SPACE: dict[str, list[Any]] = {
    "n_estimators": [150, 300, 500],
    "max_depth": [8, 12, 16, 20, 30, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 3, 5, 10, 20],
    "max_features": [0.3, 0.5, 0.7, 1.0],
    "bootstrap": [True],
    "max_samples": [0.6, 0.8, 1.0],
}

XGB_SPACE: dict[str, list[Any]] = {
    "n_estimators": [200, 350, 500, 750],
    "learning_rate": [0.01, 0.025, 0.05, 0.1],
    "max_depth": [3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10, 20],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.8, 1.0],
    "reg_alpha": [0.0, 0.01, 0.1, 1.0],
    "reg_lambda": [0.5, 1.0, 3.0, 10.0],
    "gamma": [0.0, 0.1, 0.5, 1.0],
}

CHECKPOINT_COLUMNS = [
    "candidate_key",
    "target",
    "algorithm",
    "candidate_index",
    "status",
    "error",
    "runtime_seconds",
    "peak_rss_bytes",
    "mean_fold_mae",
    "mean_fold_rmse",
    "mean_fold_r2",
    "fold_mae_std",
    "pooled_mae",
    "pooled_rmse",
    "pooled_r2",
    "pooled_bias",
    "parameters_json",
    "fold_metrics_json",
]


def canonical_candidate_key(target: str, algorithm: str, params: dict[str, Any]) -> str:
    """Create deterministic key matching Step 4 checkpoint convention."""
    return f"{target}|{algorithm}|{json.dumps(params, sort_keys=True)}"


def validate_predictors_leakage_free(predictors: list[str], available_cols: set[str]) -> list[str]:
    """Enforce strict predictor allowlist and reject targets/IDs/coordinates."""
    leaks = sorted(set(predictors) & PROHIBITED_PREDICTOR_COLS)
    if leaks:
        raise ValueError(f"Prohibited leakage predictors detected: {leaks}")
    missing = sorted(set(predictors) - available_cols)
    if missing:
        raise ValueError(f"Approved predictors missing from frame: {missing}")
    return list(predictors)


def load_training_partition_only(
    target: str,
    fused_path: Path = FUSED_DEFAULT,
    master_path: Path = MASTER_DEFAULT,
    schema_path: Path = SCHEMA_DEFAULT,
) -> tuple[pd.DataFrame, list[str]]:
    """Load ONLY `primary_split == 'train'` rows with verified spatial/location groups.

    Raises explicitly if target is unapproved or predictors violate allowlist.
    Never returns validation or locked test rows.
    """
    if target not in APPROVED_TARGETS:
        raise ValueError(f"Target '{target}' is not approved for Phase 6 Step 4 optimization.")

    predictors = json.loads(schema_path.read_text(encoding="utf-8"))["approved_predictors"]
    fused = pq.read_table(fused_path).to_pandas()
    master = pq.read_table(master_path).to_pandas()
    split_cols = ["sample_uid", "primary_split", "cv_fold", "location_group_id", "spatial_block_50km_id"]
    fused_clean = fused.drop(columns=[c for c in split_cols[1:] if c in fused.columns])
    merged = fused_clean.merge(master[split_cols], on="sample_uid", how="inner", validate="one_to_one")
    train = merged.loc[(merged["primary_split"] == "train") & merged[target].notna()].copy()
    validate_predictors_leakage_free(predictors, set(train.columns))
    if len(train) == 0:
        raise RuntimeError(f"No training rows found for target '{target}'")
    return train.reset_index(drop=True), list(predictors)


def load_train_and_validation_partitions(
    target: str,
    fused_path: Path = FUSED_DEFAULT,
    master_path: Path = MASTER_DEFAULT,
    schema_path: Path = SCHEMA_DEFAULT,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load train and external validation partitions; test rows stay strictly excluded."""
    if target not in APPROVED_TARGETS:
        raise ValueError(f"Target '{target}' is not approved for Phase 6 Step 4.")
    predictors = json.loads(schema_path.read_text(encoding="utf-8"))["approved_predictors"]
    fused = pq.read_table(fused_path).to_pandas()
    master = pq.read_table(master_path).to_pandas()
    split_cols = ["sample_uid", "primary_split", "cv_fold", "location_group_id", "spatial_block_50km_id"]
    fused_clean = fused.drop(columns=[c for c in split_cols[1:] if c in fused.columns])
    merged = fused_clean.merge(master[split_cols], on="sample_uid", how="inner", validate="one_to_one")
    eligible = merged.loc[merged["primary_split"].isin(["train", "validation"]) & merged[target].notna()].copy()
    validate_predictors_leakage_free(predictors, set(eligible.columns))
    train = eligible.loc[eligible["primary_split"] == "train"].reset_index(drop=True)
    validation = eligible.loc[eligible["primary_split"] == "validation"].reset_index(drop=True)
    return train, validation, list(predictors)


def verify_fold_spatial_isolation(fold_train: pd.DataFrame, fold_valid: pd.DataFrame) -> None:
    """Assert zero spatial block, location group, or sample UID leakage across a CV fold."""
    if set(fold_train["sample_uid"]) & set(fold_valid["sample_uid"]):
        raise AssertionError("Sample UID overlap between fold train and fold validation!")
    if set(fold_train["location_group_id"]) & set(fold_valid["location_group_id"]):
        raise AssertionError("Location group overlap between fold train and fold validation!")
    if set(fold_train["spatial_block_50km_id"]) & set(fold_valid["spatial_block_50km_id"]):
        raise AssertionError("Spatial 50km block overlap between fold train and fold validation!")


def select_non_constant_columns(predictors: list[str], fit_frame: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Identify non-constant numeric and categorical predictors using fit_frame ONLY."""
    active_numeric: list[str] = []
    active_categorical: list[str] = []
    dropped_constant: list[str] = []
    for col in predictors:
        nunique = int(fit_frame[col].nunique(dropna=True))
        if nunique <= 1 and fit_frame[col].isna().sum() == 0:
            dropped_constant.append(col)
            continue
        if nunique == 0:
            dropped_constant.append(col)
            continue
        if pd.api.types.is_numeric_dtype(fit_frame[col]):
            active_numeric.append(col)
        else:
            active_categorical.append(col)
    return active_numeric, active_categorical, dropped_constant


def build_rf_pipeline(
    predictors: list[str],
    fit_frame: pd.DataFrame,
    params: dict[str, Any],
    *,
    n_jobs: int = 8,
    seed: int = SEED,
) -> tuple[Pipeline, list[str], list[str], list[str]]:
    """Construct leakage-safe Random Forest pipeline fitted on fit_frame schema only."""
    numeric, categorical, dropped = select_non_constant_columns(predictors, fit_frame)
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True))])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers: list[tuple[str, Any, list[str]]] = [("numeric", num_pipe, numeric)]
    if categorical:
        transformers.append(("categorical", cat_pipe, categorical))
    pre = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)

    max_samples = params.get("max_samples", 1.0)
    rf = RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        criterion="squared_error",
        max_depth=None if params["max_depth"] is None else int(params["max_depth"]),
        min_samples_split=int(params["min_samples_split"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=params["max_features"],
        bootstrap=bool(params.get("bootstrap", True)),
        max_samples=None if max_samples in (None, 1.0) else float(max_samples),
        random_state=seed,
        n_jobs=n_jobs,
    )
    return Pipeline([("preprocessor", pre), ("model", rf)]), numeric, categorical, dropped


def prepare_xgb_preprocessor_and_matrices(
    predictors: list[str],
    fit_frame: pd.DataFrame,
    frames_to_transform: list[pd.DataFrame],
) -> tuple[dict[str, Any], list[np.ndarray], list[str], list[str]]:
    """Fit categorical OHE + constant-col selector on fit_frame ONLY; preserve native NaNs."""
    numeric, categorical, dropped = select_non_constant_columns(predictors, fit_frame)
    encoder: OneHotEncoder | None = None
    if categorical:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(fit_frame[categorical].fillna("__missing__"))

    arrays: list[np.ndarray] = []
    for frame in frames_to_transform:
        num_arr = frame[numeric].to_numpy(dtype=np.float32)
        if encoder is not None:
            cat_arr = encoder.transform(frame[categorical].fillna("__missing__"))
            arrays.append(np.column_stack((num_arr, cat_arr)).astype(np.float32))
        else:
            arrays.append(num_arr.astype(np.float32))

    feature_names = list(numeric)
    if encoder is not None:
        feature_names.extend(encoder.get_feature_names_out(categorical).tolist())

    prep_bundle = {
        "predictors_input": list(predictors),
        "numeric_cols": numeric,
        "categorical_cols": categorical,
        "dropped_constant_cols": dropped,
        "encoder": encoder,
        "feature_names": feature_names,
    }
    return prep_bundle, arrays, feature_names, dropped


def transform_with_xgb_preprocessor(prep_bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    """Transform an unseen frame using an already-fitted training XGBoost preprocessor."""
    numeric = prep_bundle["numeric_cols"]
    categorical = prep_bundle["categorical_cols"]
    encoder = prep_bundle["encoder"]
    num_arr = frame[numeric].to_numpy(dtype=np.float32)
    if encoder is not None:
        cat_arr = encoder.transform(frame[categorical].fillna("__missing__"))
        return np.column_stack((num_arr, cat_arr)).astype(np.float32)
    return num_arr.astype(np.float32)


def build_xgb_regressor(params: dict[str, Any], *, n_jobs: int = 8, seed: int = SEED) -> xgb.XGBRegressor:
    """Build CPU hist XGBRegressor from candidate parameter dict."""
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_child_weight=int(params["min_child_weight"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        gamma=float(params["gamma"]),
        tree_method="hist",
        device="cpu",
        random_state=seed,
        n_jobs=n_jobs,
    )


def _is_valid_candidate_budget_pair(algorithm: str, params: dict[str, Any]) -> bool:
    """Apply documented physics/compute feasibility constraints without changing bounds."""
    if algorithm == "xgboost":
        # Documented constraint: tiny learning rate 0.01 requires >= 350 trees to avoid severe underfitting
        if float(params["learning_rate"]) <= 0.01 and int(params["n_estimators"]) < 350:
            return False
        # Avoid simultaneous slowest combination (depth=8 + 750 trees + lr=0.01) on 1.5 GB headroom laptop
        if int(params["n_estimators"]) >= 750 and int(params["max_depth"]) >= 8:
            return False
        return True
    if algorithm == "random_forest":
        # Avoid memory-heavy dense max_features=1.0 + 500 unpruned full-sample trees
        if (
            int(params["n_estimators"]) >= 500
            and float(params["max_features"]) >= 1.0
            and float(params["max_samples"]) >= 1.0
            and params["max_depth"] in (None, 30)
            and int(params["min_samples_leaf"]) <= 3
        ):
            return False
        return True
    return True


def generate_candidate_list(
    target: str,
    algorithm: str,
    *,
    n_candidates: int = 20,
    seed: int = SEED,
    existing_checkpoint_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic list of unique candidate configs with index 0 = untuned ref."""
    if n_candidates < 1:
        raise ValueError("n_candidates must be >= 1")
    space = RF_SPACE if algorithm == "random_forest" else XGB_SPACE
    ref = dict(RF_UNTUNED_REF if algorithm == "random_forest" else XGB_UNTUNED_REF)

    candidates: list[dict[str, Any]] = [ref]
    seen_keys = {canonical_candidate_key(target, algorithm, ref)}

    # Preserve previously checkpointed configurations in exact order so resumed searches share identical indices
    if existing_checkpoint_rows:
        ordered_ckpt = sorted(
            [r for r in existing_checkpoint_rows if r.get("target") == target and r.get("algorithm") == algorithm],
            key=lambda r: int(r["candidate_index"]),
        )
        for row in ordered_ckpt:
            p = json.loads(row["parameters_json"])
            ck = canonical_candidate_key(target, algorithm, p)
            if ck not in seen_keys:
                seen_keys.add(ck)
                candidates.append(p)

    # Independent per-(target, algorithm) deterministic RNG so order is unaffected by sibling runs
    offset = {"ph_clean": 0, "oc_pct_clean": 100}.get(target, 200) + (0 if algorithm == "random_forest" else 50)
    rng = random.Random(seed + offset)
    keys_sorted = sorted(space.keys())
    attempts = 0
    while len(candidates) < n_candidates and attempts < 5000:
        attempts += 1
        sampled = {k: rng.choice(space[k]) for k in keys_sorted}
        if not _is_valid_candidate_budget_pair(algorithm, sampled):
            continue
        ck = canonical_candidate_key(target, algorithm, sampled)
        if ck not in seen_keys:
            seen_keys.add(ck)
            candidates.append(sampled)

    return candidates[:n_candidates]


def evaluate_spatial_cv_candidate(
    train_df: pd.DataFrame,
    predictors: list[str],
    target: str,
    algorithm: str,
    params: dict[str, Any],
    *,
    n_jobs: int = 8,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run 5-fold EPSG:7755 spatial CV inside training partition only."""
    t0 = time.perf_counter()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss

    folds = sorted(train_df["cv_fold"].dropna().astype(int).unique().tolist())
    oof_true: list[float] = []
    oof_pred: list[float] = []
    fold_rows: list[dict[str, Any]] = []

    for f in folds:
        f_train = train_df.loc[train_df["cv_fold"] != f]
        f_valid = train_df.loc[train_df["cv_fold"] == f]
        verify_fold_spatial_isolation(f_train, f_valid)

        if algorithm == "random_forest":
            model, _, _, _ = build_rf_pipeline(predictors, f_train, params, n_jobs=n_jobs, seed=seed)
            model.fit(f_train[predictors], f_train[target])
            pred = model.predict(f_valid[predictors])
        elif algorithm == "xgboost":
            _, (X_tr, X_va), _, _ = prepare_xgb_preprocessor_and_matrices(predictors, f_train, [f_train, f_valid])
            model = build_xgb_regressor(params, n_jobs=n_jobs, seed=seed)
            model.fit(X_tr, f_train[target])
            pred = model.predict(X_va)
            del X_tr, X_va
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        true = f_valid[target].to_numpy(dtype=float)
        m = regression_metrics(true, pred)
        fold_rows.append({
            "fold": int(f),
            "mae": m["mae"],
            "mean_bias_pred_minus_true": m["mean_bias_pred_minus_true"],
            "median_absolute_error": m["median_absolute_error"],
            "r2": m["r2"],
            "rmse": m["rmse"],
            "train_records": int(len(f_train)),
            "validation_records": int(len(f_valid)),
        })
        oof_true.extend(true.tolist())
        oof_pred.extend(np.asarray(pred, dtype=float).tolist())
        peak_rss = max(peak_rss, proc.memory_info().rss)
        del model
        gc.collect()

    pooled = regression_metrics(oof_true, oof_pred)
    elapsed = time.perf_counter() - t0
    return {
        "status": "success",
        "error": "",
        "runtime_seconds": float(elapsed),
        "peak_rss_bytes": int(peak_rss),
        "mean_fold_mae": float(np.mean([r["mae"] for r in fold_rows])),
        "mean_fold_rmse": float(np.mean([r["rmse"] for r in fold_rows])),
        "mean_fold_r2": float(np.mean([r["r2"] for r in fold_rows])),
        "fold_mae_std": float(np.std([r["mae"] for r in fold_rows], ddof=0)),
        "pooled_mae": float(pooled["mae"]),
        "pooled_rmse": float(pooled["rmse"]),
        "pooled_r2": float(pooled["r2"]),
        "pooled_bias": float(pooled["mean_bias_pred_minus_true"]),
        "pooled_median_ae": float(pooled["median_absolute_error"]),
        "fold_metrics": fold_rows,
    }


def select_best_candidate_row(rows: list[dict[str, Any]], tie_tol: float = 1e-4) -> dict[str, Any]:
    """Select best successful candidate by lowest mean_fold_mae with complexity tie-break."""
    ok = [r for r in rows if r.get("status") == "success" and np.isfinite(float(r["mean_fold_mae"]))]
    if not ok:
        raise RuntimeError("No successful candidates available for selection!")
    best_mae = min(float(r["mean_fold_mae"]) for r in ok)
    near_best = [r for r in ok if float(r["mean_fold_mae"]) <= best_mae + tie_tol]

    def _complexity_key(r: dict[str, Any]) -> tuple[Any, ...]:
        p = json.loads(r["parameters_json"]) if isinstance(r.get("parameters_json"), str) else r.get("parameters", {})
        depth = 999 if p.get("max_depth") is None else int(p.get("max_depth"))
        # Within tie_tol (1e-4), prefer smaller n_estimators, shallower depth, and faster runtime
        return (
            round(float(r["mean_fold_mae"]), 5) if float(r["mean_fold_mae"]) - best_mae > tie_tol else 0.0,
            int(p.get("n_estimators", 999)),
            depth,
            float(r.get("runtime_seconds", 9999.0)),
        )

    near_best.sort(key=_complexity_key)
    return near_best[0]


def run_bounded_nested_xgb_cv(
    train_df: pd.DataFrame,
    predictors: list[str],
    target: str,
    candidate_pool: list[dict[str, Any]],
    *,
    n_jobs: int = 8,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run bounded 5 outer x 4 inner spatial CV across top XGBoost configs to estimate optimism bias."""
    folds = sorted(train_df["cv_fold"].dropna().astype(int).unique().tolist())
    outer_true: list[float] = []
    outer_pred: list[float] = []
    outer_details: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for outer_f in folds:
        outer_tr = train_df.loc[train_df["cv_fold"] != outer_f].copy()
        outer_va = train_df.loc[train_df["cv_fold"] == outer_f].copy()
        verify_fold_spatial_isolation(outer_tr, outer_va)

        inner_folds = sorted(outer_tr["cv_fold"].dropna().astype(int).unique().tolist())
        inner_best_mae = float("inf")
        inner_best_params = candidate_pool[0]

        for cand in candidate_pool:
            fmaes = []
            for inf in inner_folds:
                itr = outer_tr.loc[outer_tr["cv_fold"] != inf]
                iva = outer_tr.loc[outer_tr["cv_fold"] == inf]
                verify_fold_spatial_isolation(itr, iva)
                _, (X_tr, X_va), _, _ = prepare_xgb_preprocessor_and_matrices(predictors, itr, [itr, iva])
                m = build_xgb_regressor(cand, n_jobs=n_jobs, seed=seed)
                m.fit(X_tr, itr[target])
                p = m.predict(X_va)
                fmaes.append(regression_metrics(iva[target].to_numpy(float), p)["mae"])
                del X_tr, X_va, m
            cmae = float(np.mean(fmaes))
            if cmae < inner_best_mae:
                inner_best_mae = cmae
                inner_best_params = cand

        # Refit chosen config on outer_tr and evaluate on strictly untouched outer_va
        _, (Xo_tr, Xo_va), _, _ = prepare_xgb_preprocessor_and_matrices(predictors, outer_tr, [outer_tr, outer_va])
        om = build_xgb_regressor(inner_best_params, n_jobs=n_jobs, seed=seed)
        om.fit(Xo_tr, outer_tr[target])
        opred = om.predict(Xo_va)
        otrue = outer_va[target].to_numpy(dtype=float)
        omet = regression_metrics(otrue, opred)
        outer_true.extend(otrue.tolist())
        outer_pred.extend(np.asarray(opred, dtype=float).tolist())
        outer_details.append({
            "outer_fold": int(outer_f),
            "inner_best_mae": inner_best_mae,
            "outer_mae": omet["mae"],
            "outer_rmse": omet["rmse"],
            "outer_r2": omet["r2"],
            "selected_params": inner_best_params,
        })
        del Xo_tr, Xo_va, om
        gc.collect()

    nested_pooled = regression_metrics(outer_true, outer_pred)
    return {
        "target": target,
        "algorithm": "xgboost",
        "outer_folds": len(folds),
        "inner_folds_per_outer": len(folds) - 1,
        "pool_size": len(candidate_pool),
        "total_inner_and_outer_fits": len(folds) * (len(folds) - 1) * len(candidate_pool) + len(folds),
        "nested_pooled_mae": float(nested_pooled["mae"]),
        "nested_pooled_rmse": float(nested_pooled["rmse"]),
        "nested_pooled_r2": float(nested_pooled["r2"]),
        "nested_mean_fold_mae": float(np.mean([d["outer_mae"] for d in outer_details])),
        "outer_fold_details": outer_details,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def save_checkpoint_and_logs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Persist resumable search checkpoint CSV and human-readable candidate log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=CHECKPOINT_COLUMNS)
    df.to_csv(output_dir / "search_results_checkpoint.csv", index=False)
    df.to_csv(output_dir / "candidate_search_log.csv", index=False)


def run_controlled_search(
    *,
    targets: list[str],
    algorithms: list[str],
    n_candidates: int = 20,
    n_jobs: int = 8,
    output_dir: Path = STEP4_OUTPUT_DEFAULT,
    run_nested_xgb: bool = True,
) -> dict[str, Any]:
    """Execute checkpointed spatial CV optimization strictly on 7,000-row training data."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "search_results_checkpoint.csv"
    existing_rows: list[dict[str, Any]] = []
    if ckpt_path.exists():
        ckpt_df = pd.read_csv(ckpt_path)
        for col in ("error", "parameters_json", "fold_metrics_json"):
            if col in ckpt_df.columns:
                ckpt_df[col] = ckpt_df[col].fillna("")
        existing_rows = ckpt_df.to_dict(orient="records")

    by_key: dict[str, dict[str, Any]] = {str(r["candidate_key"]): r for r in existing_rows}
    all_records = list(existing_rows)

    for target in targets:
        train_df, predictors = load_training_partition_only(target)
        for algo in algorithms:
            cands = generate_candidate_list(
                target,
                algo,
                n_candidates=n_candidates,
                seed=SEED,
                existing_checkpoint_rows=existing_rows,
            )
            print(f"\n=== SEARCH {target} | {algo} (candidates={len(cands)}) ===", flush=True)
            for idx, params in enumerate(cands):
                ckey = canonical_candidate_key(target, algo, params)
                prev = by_key.get(ckey)
                if prev and prev.get("status") == "success":
                    prev["candidate_index"] = idx
                    print(f"  [RESUME {idx+1}/{len(cands)}] mae={float(prev['mean_fold_mae']):.6f}", flush=True)
                    continue

                try:
                    res = evaluate_spatial_cv_candidate(
                        train_df, predictors, target, algo, params, n_jobs=n_jobs, seed=SEED
                    )
                    row = {
                        "candidate_key": ckey,
                        "target": target,
                        "algorithm": algo,
                        "candidate_index": idx,
                        "status": res["status"],
                        "error": "",
                        "runtime_seconds": res["runtime_seconds"],
                        "peak_rss_bytes": res["peak_rss_bytes"],
                        "mean_fold_mae": res["mean_fold_mae"],
                        "mean_fold_rmse": res["mean_fold_rmse"],
                        "mean_fold_r2": res["mean_fold_r2"],
                        "fold_mae_std": res["fold_mae_std"],
                        "pooled_mae": res["pooled_mae"],
                        "pooled_rmse": res["pooled_rmse"],
                        "pooled_r2": res["pooled_r2"],
                        "pooled_bias": res["pooled_bias"],
                        "parameters_json": json.dumps(params, sort_keys=True),
                        "fold_metrics_json": json.dumps(res["fold_metrics"]),
                    }
                    print(
                        f"  [{idx+1}/{len(cands)}] mae={res['mean_fold_mae']:.6f} rmse={res['mean_fold_rmse']:.6f} "
                        f"r2={res['mean_fold_r2']:.6f} time={res['runtime_seconds']:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    row = {
                        "candidate_key": ckey,
                        "target": target,
                        "algorithm": algo,
                        "candidate_index": idx,
                        "status": "failed",
                        "error": str(exc)[:300],
                        "runtime_seconds": 0.0,
                        "peak_rss_bytes": int(psutil.Process().memory_info().rss),
                        "mean_fold_mae": float("nan"),
                        "mean_fold_rmse": float("nan"),
                        "mean_fold_r2": float("nan"),
                        "fold_mae_std": float("nan"),
                        "pooled_mae": float("nan"),
                        "pooled_rmse": float("nan"),
                        "pooled_r2": float("nan"),
                        "pooled_bias": float("nan"),
                        "parameters_json": json.dumps(params, sort_keys=True),
                        "fold_metrics_json": "[]",
                    }
                    print(f"  [{idx+1}/{len(cands)}] FAILED: {exc}", flush=True)

                by_key[ckey] = row
                all_records = sorted(
                    list(by_key.values()),
                    key=lambda r: (str(r["target"]), str(r["algorithm"]), int(r["candidate_index"])),
                )
                save_checkpoint_and_logs(all_records, output_dir)

    # Summarize winners & preserve/merge prior target-algo selections + bounded nested CV
    best_path_root = ROOT / "AGRIFUSION_BEST_HYPERPARAMETERS.json"
    if best_path_root.exists():
        best_summary: dict[str, Any] = json.loads(best_path_root.read_text(encoding="utf-8"))
        best_summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        best_summary.setdefault("selections", {})
    else:
        best_summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "selections": {}}
    for target in targets:
        for algo in algorithms:
            sub = [r for r in all_records if r["target"] == target and r["algorithm"] == algo]
            winner = select_best_candidate_row(sub)
            ref_row = next((r for r in sub if int(r["candidate_index"]) == 0), winner)
            key = f"{target}|{algo}"
            best_summary["selections"][key] = {
                "target": target,
                "algorithm": algo,
                "candidates_attempted": len(sub),
                "candidates_succeeded": sum(1 for r in sub if r["status"] == "success"),
                "candidates_failed": sum(1 for r in sub if r["status"] != "success"),
                "selection_criterion": "lowest mean 5-fold spatial CV MAE (tie tolerance 1e-4 preferring simpler/faster)",
                "best_candidate_index": int(winner["candidate_index"]),
                "best_parameters": json.loads(winner["parameters_json"]),
                "best_mean_fold_mae": float(winner["mean_fold_mae"]),
                "best_pooled_mae": float(winner["pooled_mae"]),
                "best_mean_fold_rmse": float(winner["mean_fold_rmse"]),
                "best_mean_fold_r2": float(winner["mean_fold_r2"]),
                "best_fold_mae_std": float(winner["fold_mae_std"]),
                "untuned_ref_candidate_index": int(ref_row["candidate_index"]),
                "untuned_ref_parameters": json.loads(ref_row["parameters_json"]),
                "untuned_ref_mean_fold_mae": float(ref_row["mean_fold_mae"]),
                "selected_same_as_untuned_ref": int(winner["candidate_index"]) == 0,
            }

    if run_nested_xgb and "xgboost" in algorithms:
        nested_results: dict[str, Any] = {}
        for target in targets:
            train_df, predictors = load_training_partition_only(target)
            sub_xgb = [r for r in all_records if r["target"] == target and r["algorithm"] == "xgboost" and r["status"] == "success"]
            sub_xgb.sort(key=lambda r: float(r["mean_fold_mae"]))
            pool_params: list[dict[str, Any]] = []
            seen_p: set[str] = set()
            for r in ([next(x for x in sub_xgb if int(x["candidate_index"]) == 0)] + sub_xgb[:5]):
                pk = r["parameters_json"]
                if pk not in seen_p:
                    seen_p.add(pk)
                    pool_params.append(json.loads(pk))
            print(f"\n=== BOUNDED NESTED SPATIAL CV {target} | xgboost (pool={len(pool_params)}) ===", flush=True)
            nested_res = run_bounded_nested_xgb_cv(train_df, predictors, target, pool_params, n_jobs=n_jobs, seed=SEED)
            tun_mae = best_summary["selections"][f"{target}|xgboost"]["best_mean_fold_mae"]
            nested_res["tuning_mean_fold_mae"] = tun_mae
            nested_res["optimism_bias_nested_minus_tuning"] = float(nested_res["nested_mean_fold_mae"] - tun_mae)
            nested_results[target] = nested_res
            print(f"  nested_mae={nested_res['nested_mean_fold_mae']:.6f} vs tuning={tun_mae:.6f} (optimism={nested_res['optimism_bias_nested_minus_tuning']:+.6f})", flush=True)
        best_summary["nested_cv_xgb_optimism_check"] = nested_results

    (output_dir / "AGRIFUSION_BEST_HYPERPARAMETERS.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
    (ROOT / "AGRIFUSION_BEST_HYPERPARAMETERS.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
    return best_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="all", choices=["all", "ph_clean", "oc_pct_clean"])
    parser.add_argument("--algo", default="all", choices=["all", "random_forest", "xgboost"])
    parser.add_argument("--n-candidates", type=int, default=20)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--skip-nested-xgb", action="store_true")
    args = parser.parse_args()

    targets = ["ph_clean", "oc_pct_clean"] if args.target == "all" else [args.target]
    algos = ["xgboost", "random_forest"] if args.algo == "all" else [args.algo]
    summary = run_controlled_search(
        targets=targets,
        algorithms=algos,
        n_candidates=args.n_candidates,
        n_jobs=args.n_jobs,
        run_nested_xgb=not args.skip_nested_xgb,
    )
    print("\nCompleted search selections:", json.dumps(summary["selections"], indent=2))


if __name__ == "__main__":
    main()
