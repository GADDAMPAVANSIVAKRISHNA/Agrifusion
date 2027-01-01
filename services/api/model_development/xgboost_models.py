"""Phase 6 Step 3 CPU XGBoost baselines for pH and organic carbon."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
import xgboost as xgb
from sklearn.preprocessing import OneHotEncoder

from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
SCHEMA = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
RF_METRICS = ROOT / "AGRIFUSION_RANDOM_FOREST_METRICS.csv"
OUTPUT = ROOT / "services/api/model_development/phase6_step3_output"
SEED = 42
TARGETS = {"ph_clean": "pH units", "oc_pct_clean": "percentage points"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def regression_metrics(y_true, y_pred):
    residual = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias_pred_minus_true": float(np.mean(residual)),
        "median_absolute_error": float(np.median(np.abs(residual))),
    }


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def modality(feature):
    if feature.startswith("s1_"):
        return "Sentinel-1 radar"
    if feature.startswith("s2_"):
        return "Sentinel-2 optical"
    if feature.startswith("ls_"):
        return "Landsat optical/thermal"
    if feature.startswith("wx_"):
        return "Historical weather"
    if feature.startswith("ter_"):
        return "Terrain"
    return "Other"


def prepare_xgb_inputs(predictors, fit_frame, transform_frames):
    """Fit one-hot encoding on training frames only and preserve numeric NaNs."""
    numeric = [
        column for column in predictors
        if column in fit_frame.columns and pd.api.types.is_numeric_dtype(fit_frame[column])
    ]
    categorical = [
        column for column in predictors
        if column in fit_frame.columns and column not in numeric
    ]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if categorical:
        categorical_fit = fit_frame[categorical].fillna("__missing__")
        encoder.fit(categorical_fit)
    else:
        encoder = None

    transformed = []
    for frame in transform_frames:
        numeric_part = frame[numeric].to_numpy(dtype=np.float32)
        if encoder is not None:
            categorical_part = encoder.transform(frame[categorical].fillna("__missing__"))
            transformed.append(np.column_stack((numeric_part, categorical_part)).astype(np.float32))
        else:
            transformed.append(numeric_part)
    names = numeric + (
        list(encoder.get_feature_names_out(categorical).tolist()) if encoder is not None else []
    )
    return transformed, names


def build_xgb():
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        gamma=0.0,
        tree_method="hist",
        device="cpu",
        random_state=SEED,
        n_jobs=-1,
    )


def save_chart(target, actual, predicted, kind):
    residual = np.asarray(predicted) - np.asarray(actual)
    unit = TARGETS[target]
    chart_dir = OUTPUT / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    if kind == "actual_vs_predicted":
        fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
        ax.scatter(actual, predicted, s=12, alpha=0.45)
        lo = min(np.min(actual), np.min(predicted))
        hi = max(np.max(actual), np.max(predicted))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_xlabel(f"Actual {target} ({unit})")
        ax.set_ylabel(f"Predicted {target} ({unit})")
        ax.set_title("XGBoost: Actual vs Predicted - Validation")
    elif kind == "residual_histogram":
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.hist(residual, bins=40)
        ax.axvline(0.0, color="k", linestyle="--")
        ax.set_xlabel(f"Residual ({unit})")
        ax.set_ylabel("Count")
        ax.set_title("XGBoost: Residual Distribution - Validation")
    else:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.scatter(predicted, residual, s=12, alpha=0.45)
        ax.axhline(0.0, color="k", linestyle="--")
        ax.set_xlabel(f"Predicted {target} ({unit})")
        ax.set_ylabel(f"Residual ({unit})")
        ax.set_title("XGBoost: Residual vs Predicted - Validation")
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(chart_dir / f"{target}_xgboost_{kind}.{extension}")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "charts").mkdir(parents=True, exist_ok=True)
    predictors = json.loads(SCHEMA.read_text(encoding="utf-8"))["approved_predictors"]
    fused = pq.read_table(FUSED).to_pandas()
    master = pq.read_table(MASTER).to_pandas()
    split_ids = master[["sample_uid", "primary_split", "cv_fold", "location_group_id", "spatial_block_50km_id"]]
    frame = fused.merge(split_ids, on="sample_uid", how="inner", validate="one_to_one")

    cv_rows = []
    validation_rows = []
    oof_rows = []
    experiment_rows = []
    artifact_rows = []
    importance_rows = []
    process = psutil.Process()
    process_peak_rss = process.memory_info().rss

    for target, unit in TARGETS.items():
        eligible = frame.loc[frame[target].notna()].copy()
        train = eligible.loc[eligible["primary_split"] == "train"].copy()
        validation = eligible.loc[eligible["primary_split"] == "validation"].copy()
        if len(train) != 7000 or len(validation) != 1500:
            raise RuntimeError(f"Unexpected split: {target} train={len(train)} validation={len(validation)}")

        cv_true = []
        cv_pred = []
        cv_ids = []
        cv_folds = []
        fold_metrics = []
        start = time.perf_counter()

        for fold in sorted(train["cv_fold"].dropna().astype(int).unique()):
            fold_train = train.loc[train["cv_fold"] != fold]
            fold_valid = train.loc[train["cv_fold"] == fold]
            (fold_train_x, fold_valid_x), feature_names = prepare_xgb_inputs(
                predictors,
                fold_train,
                [fold_train, fold_valid],
            )
            model = build_xgb()
            model.fit(fold_train_x, fold_train[target])
            pred = model.predict(fold_valid_x)
            true = fold_valid[target].to_numpy()
            row = regression_metrics(true, pred)
            row.update({
                "target": target,
                "algorithm": "xgboost",
                "fold": int(fold),
                "train_records": len(fold_train),
                "validation_records": len(fold_valid),
                "predictor_count": len(predictors),
            })
            cv_rows.append(row)
            fold_metrics.append(row)
            cv_true.extend(true.tolist())
            cv_pred.extend(pred.tolist())
            cv_ids.extend(fold_valid["sample_uid"].astype(str).tolist())
            cv_folds.extend([int(fold)] * len(fold_valid))
            process_peak_rss = max(process_peak_rss, process.memory_info().rss)

        oof_metrics = regression_metrics(cv_true, cv_pred)
        oof_metrics.update({
            "target": target,
            "algorithm": "xgboost",
            "split": "spatial_cv_out_of_fold",
            "train_records": len(train),
            "validation_records": len(cv_true),
            "predictor_count": len(predictors),
            "cv_mae_mean": float(np.mean([r["mae"] for r in fold_metrics])),
            "cv_rmse_mean": float(np.mean([r["rmse"] for r in fold_metrics])),
            "cv_r2_mean": float(np.mean([r["r2"] for r in fold_metrics])),
            "cv_bias_mean": float(np.mean([r["mean_bias_pred_minus_true"] for r in fold_metrics])),
            "cv_mae_std": float(np.std([r["mae"] for r in fold_metrics], ddof=0)),
            "cv_rmse_std": float(np.std([r["rmse"] for r in fold_metrics], ddof=0)),
            "cv_r2_std": float(np.std([r["r2"] for r in fold_metrics], ddof=0)),
        })
        cv_rows.append(oof_metrics)

        oof_frame = pd.DataFrame({
            "sample_uid": cv_ids,
            "target": target,
            "target_value": cv_true,
            "predicted_value": cv_pred,
            "residual_predicted_minus_true": np.asarray(cv_pred) - np.asarray(cv_true),
            "algorithm": "xgboost",
            "cv_fold": cv_folds,
            "split": "spatial_cv_out_of_fold",
        })
        oof_path = OUTPUT / f"{target}_xgboost_oof_predictions.parquet"
        pq.write_table(pa.Table.from_pandas(oof_frame, preserve_index=False), oof_path, compression="zstd")

        final_model = build_xgb()
        (train_x, validation_x), feature_names = prepare_xgb_inputs(
            predictors,
            train,
            [train, validation],
        )
        final_model.fit(train_x, train[target])
        try:
            final_model.get_booster().feature_names = feature_names
        except Exception:
            pass
        elapsed = time.perf_counter() - start
        val_pred = final_model.predict(validation_x)
        val_true = validation[target].to_numpy()
        val_metrics = regression_metrics(val_true, val_pred)
        val_metrics.update({
            "target": target,
            "algorithm": "xgboost",
            "split": "validation",
            "train_records": len(train),
            "validation_records": len(validation),
            "predictor_count": len(predictors),
            "training_seconds": elapsed,
        })
        validation_rows.append(val_metrics)

        val_frame = pd.DataFrame({
            "sample_uid": validation["sample_uid"].astype(str),
            "target": target,
            "target_value": val_true,
            "predicted_value": val_pred,
            "residual_predicted_minus_true": val_pred - val_true,
            "algorithm": "xgboost",
            "split": "validation",
        })
        val_path = OUTPUT / f"{target}_xgboost_validation_predictions.parquet"
        pq.write_table(pa.Table.from_pandas(val_frame, preserve_index=False), val_path, compression="zstd")

        model_path = OUTPUT / f"{target}_xgboost_model.json"
        final_model.save_model(model_path)
        reloaded = xgb.XGBRegressor()
        reloaded.load_model(model_path)
        reload_pred = reloaded.predict(validation_x)
        reload_error = float(np.max(np.abs(reload_pred - val_pred)))

        gain = final_model.get_booster().get_score(importance_type="gain")
        weight = final_model.get_booster().get_score(importance_type="weight")
        cover = final_model.get_booster().get_score(importance_type="cover")
        for feature in sorted(set(gain) | set(weight) | set(cover)):
            importance_rows.append({
                "target": target,
                "feature": feature,
                "modality": modality(feature),
                "gain": float(gain.get(feature, 0.0)),
                "weight": float(weight.get(feature, 0.0)),
                "cover": float(cover.get(feature, 0.0)),
            })

        artifact_rows.append({
            "target": target,
            "algorithm": "xgboost",
            "model_path": str(model_path),
            "validation_prediction_path": str(val_path),
            "oof_prediction_path": str(oof_path),
            "target_unit": unit,
            "dataset_version": "1.0.0",
            "split_version": "1.0.0",
            "predictor_schema_version": "6.0.0",
            "predictor_count": len(predictors),
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "gamma": 0,
            "tree_method": "hist",
            "device": "cpu",
            "seed": SEED,
            "training_seconds": elapsed,
            "artifact_size_bytes": model_path.stat().st_size,
            "artifact_sha256": sha256(model_path),
            "reload_max_abs_prediction_error": reload_error,
        })

        experiment_rows.append({
            "experiment_id": f"phase6_step3_{target}_xgboost",
            "target": target,
            "algorithm": "xgboost",
            "dataset_version": "1.0.0",
            "split_version": "1.0.0",
            "predictor_schema_version": "6.0.0",
            "predictor_count": len(predictors),
            "training_records": len(train),
            "validation_records": len(validation),
            "seed": SEED,
            "training_seconds": elapsed,
            "validation_metrics": val_metrics,
            "spatial_cv": fold_metrics,
            "artifact_path": str(model_path),
            "artifact_sha256": sha256(model_path),
        })

        save_chart(target, val_true, val_pred, "actual_vs_predicted")
        save_chart(target, val_true, val_pred, "residual_histogram")
        save_chart(target, val_true, val_pred, "residual_vs_predicted")

    pd.DataFrame(cv_rows).to_csv(OUTPUT / "AGRIFUSION_XGBOOST_CV_RESULTS.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(OUTPUT / "AGRIFUSION_XGBOOST_METRICS.csv", index=False)
    pd.DataFrame(artifact_rows).to_json(OUTPUT / "AGRIFUSION_XGBOOST_ARTIFACT_MANIFEST.json", orient="records", indent=2)
    pd.DataFrame(artifact_rows).to_csv(OUTPUT / "AGRIFUSION_XGBOOST_ARTIFACT_MANIFEST.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(OUTPUT / "AGRIFUSION_XGBOOST_FEATURE_IMPORTANCE.csv", index=False)

    manifest = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 6 Step 3",
        "python": sys.version,
        "xgboost": xgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "joblib": joblib.__version__,
        "platform": platform.platform(),
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "process_peak_rss_bytes": process_peak_rss,
        "independent_test_predictions_generated": False,
        "independent_test_metrics_generated": False,
        "experiments": experiment_rows,
    }
    (OUTPUT / "AGRIFUSION_XGBOOST_EXPERIMENT_MANIFEST.json").write_text(
        json.dumps(json_safe(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(json_safe(main()), indent=2, sort_keys=True))
