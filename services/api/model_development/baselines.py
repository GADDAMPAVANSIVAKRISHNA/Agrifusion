"""Phase 6 Step 1 mean, median, linear and Ridge baseline development."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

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
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset import TARGET_UNITS, load_approved_target
from metrics import regression_metrics


ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
PREDICTOR_SCHEMA = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
OUTPUT = ROOT / "services/api/model_development/phase6_step1_output"
SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_preprocessor(predictors: list[str], train_frame: pd.DataFrame, linear: bool) -> tuple[ColumnTransformer, list[str]]:
    numeric = [c for c in predictors if c in train_frame.columns and pd.api.types.is_numeric_dtype(train_frame[c])]
    categorical = [c for c in predictors if c in train_frame.columns and c not in numeric]

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if linear:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, numeric + categorical


def build_algorithm(name: str, preprocessor: ColumnTransformer) -> Pipeline:
    if name == "mean":
        return Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
    if name == "median":
        return Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="median"))])
    if name == "linear":
        return Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())])
    if name == "ridge":
        return Pipeline([("preprocessor", preprocessor), ("model", Ridge(alpha=1.0))])
    raise ValueError(name)


def evaluate_predictions(y_true, y_pred) -> dict[str, float]:
    return regression_metrics(y_true, y_pred)


def transformed_feature_count(pipeline: Pipeline, X: pd.DataFrame) -> int:
    preprocessor = pipeline.named_steps["preprocessor"]
    return int(preprocessor.transform(X.iloc[:1]).shape[1])


def save_chart(actual, predicted, target: str, algorithm: str, kind: str) -> tuple[Path, Path]:
    chart_dir = OUTPUT / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    residual = np.asarray(predicted) - np.asarray(actual)
    if kind == "actual_vs_predicted":
        fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
        ax.scatter(actual, predicted, s=12, alpha=0.45)
        lo = min(np.min(actual), np.min(predicted))
        hi = max(np.max(actual), np.max(predicted))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_xlabel(f"Actual {target} ({TARGET_UNITS[target]})")
        ax.set_ylabel(f"Predicted {target} ({TARGET_UNITS[target]})")
        ax.set_title(f"{algorithm}: Actual vs Predicted - Validation")
    elif kind == "residual_histogram":
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.hist(residual, bins=40)
        ax.axvline(0.0, color="k", linestyle="--")
        ax.set_xlabel(f"Prediction residual ({TARGET_UNITS[target]})")
        ax.set_ylabel("Count")
        ax.set_title(f"{algorithm}: Residual Distribution - Validation")
    else:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.scatter(predicted, residual, s=12, alpha=0.45)
        ax.axhline(0.0, color="k", linestyle="--")
        ax.set_xlabel(f"Predicted {target} ({TARGET_UNITS[target]})")
        ax.set_ylabel(f"Residual ({TARGET_UNITS[target]})")
        ax.set_title(f"{algorithm}: Residual vs Predicted - Validation")
    fig.tight_layout()
    png = chart_dir / f"{target}_{algorithm}_{kind}.png"
    svg = chart_dir / f"{target}_{algorithm}_{kind}.svg"
    fig.savefig(png)
    fig.savefig(svg)
    plt.close(fig)
    return png, svg


def main() -> dict[str, object]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "charts").mkdir(parents=True, exist_ok=True)
    schema = json.loads(PREDICTOR_SCHEMA.read_text(encoding="utf-8"))
    predictors = list(schema["approved_predictors"])

    cv_results: list[dict[str, object]] = []
    validation_rows: list[dict[str, object]] = []
    oof_rows: list[dict[str, object]] = []
    experiment_rows: list[dict[str, object]] = []
    artifact_rows: list[dict[str, object]] = []
    resource_start = psutil.Process().memory_info().rss

    for target in ("ph_clean", "oc_pct_clean"):
        train, validation = load_approved_target(FUSED, MASTER, target, predictors)

        for algorithm in ("mean", "median", "linear", "ridge"):
            linear = algorithm in ("linear", "ridge")
            preprocessor, _ = make_preprocessor(predictors, train, linear)

            fold_metrics: list[dict[str, float]] = []
            oof_true: list[float] = []
            oof_pred: list[float] = []
            oof_ids: list[str] = []
            oof_folds: list[int] = []
            start = time.perf_counter()

            for fold in sorted(train["cv_fold"].dropna().unique()):
                fold_train = train.loc[train["cv_fold"] != fold]
                fold_valid = train.loc[train["cv_fold"] == fold]
                if len(fold_train) == 0 or len(fold_valid) == 0:
                    continue
                fold_preprocessor, _ = make_preprocessor(predictors, fold_train, linear)
                pipe = build_algorithm(algorithm, fold_preprocessor)
                pipe.fit(fold_train[predictors], fold_train[target])
                pred = pipe.predict(fold_valid[predictors])
                true = fold_valid[target].to_numpy()
                metrics = evaluate_predictions(true, pred)
                metrics.update({
                    "target": target,
                    "algorithm": algorithm,
                    "fold": int(fold),
                    "train_records": len(fold_train),
                    "validation_records": len(fold_valid),
                    "predictor_count": len(predictors),
                })
                cv_results.append(metrics)
                fold_metrics.append(metrics)
                oof_true.extend(true.tolist())
                oof_pred.extend(pred.tolist())
                oof_ids.extend(fold_valid["sample_uid"].astype(str).tolist())
                oof_folds.extend([int(fold)] * len(fold_valid))

            preprocessor, _ = make_preprocessor(predictors, train, linear)
            final_pipe = build_algorithm(algorithm, preprocessor)
            final_pipe.fit(train[predictors], train[target])
            val_pred = final_pipe.predict(validation[predictors])
            val_true = validation[target].to_numpy()
            val_metrics = evaluate_predictions(val_true, val_pred)
            elapsed = time.perf_counter() - start

            val_metrics.update({
                "target": target,
                "algorithm": algorithm,
                "split": "validation",
                "train_records": len(train),
                "validation_records": len(validation),
                "predictor_count": len(predictors),
                "training_seconds": elapsed,
            })
            validation_rows.append(val_metrics)

            fold_values = {
                metric: float(np.mean([row[metric] for row in fold_metrics]))
                for metric in ("mae", "rmse", "r2", "mean_bias_pred_minus_true", "median_absolute_error")
            }
            fold_stds = {
                f"{metric}_std": float(np.std([row[metric] for row in fold_metrics]))
                for metric in ("mae", "rmse", "r2", "mean_bias_pred_minus_true", "median_absolute_error")
            }
            oof_metrics = evaluate_predictions(oof_true, oof_pred)
            oof_metrics.update({
                "target": target,
                "algorithm": algorithm,
                "split": "spatial_cv_out_of_fold",
                "train_records": len(train),
                "validation_records": len(oof_true),
                "predictor_count": len(predictors),
                "cv_mae_mean": fold_values["mae"],
                "cv_rmse_mean": fold_values["rmse"],
                "cv_r2_mean": fold_values["r2"],
                "cv_bias_mean": fold_values["mean_bias_pred_minus_true"],
                **fold_stds,
            })
            cv_results.append(oof_metrics)

            prediction_frame = pd.DataFrame({
                "sample_uid": validation["sample_uid"].astype(str),
                "target": target,
                "target_value": val_true,
                "predicted_value": val_pred,
                "residual_predicted_minus_true": val_pred - val_true,
                "algorithm": algorithm,
                "split": "validation",
            })
            prediction_path = OUTPUT / f"{target}_{algorithm}_validation_predictions.parquet"
            pq.write_table(pa.Table.from_pandas(prediction_frame, preserve_index=False), prediction_path, compression="zstd")

            oof_frame = pd.DataFrame({
                "sample_uid": oof_ids,
                "target": target,
                "target_value": oof_true,
                "predicted_value": oof_pred,
                "residual_predicted_minus_true": np.asarray(oof_pred) - np.asarray(oof_true),
                "algorithm": algorithm,
                "cv_fold": oof_folds,
                "split": "spatial_cv_out_of_fold",
            })
            oof_path = OUTPUT / f"{target}_{algorithm}_oof_predictions.parquet"
            pq.write_table(pa.Table.from_pandas(oof_frame, preserve_index=False), oof_path, compression="zstd")

            model_path = OUTPUT / f"{target}_{algorithm}_model.joblib"
            joblib.dump(final_pipe, model_path)
            reloaded = joblib.load(model_path)
            reloaded_pred = reloaded.predict(validation[predictors])
            reload_max_abs_error = float(np.max(np.abs(reloaded_pred - val_pred)))

            transformed_dim = transformed_feature_count(final_pipe, train)
            model_artifact_size = model_path.stat().st_size
            artifact_rows.append({
                "target": target,
                "algorithm": algorithm,
                "model_path": str(model_path),
                "prediction_path": str(prediction_path),
                "oof_prediction_path": str(oof_path),
                "target_unit": TARGET_UNITS[target],
                "dataset_version": "1.0.0",
                "split_version": "1.0.0",
                "seed": SEED,
                "ridge_alpha": 1.0 if algorithm == "ridge" else None,
                "transformed_feature_count": transformed_dim,
                "artifact_size_bytes": model_artifact_size,
                "artifact_sha256": sha256(model_path),
                "reload_max_abs_prediction_error": reload_max_abs_error,
            })

            experiment_rows.append({
                "experiment_id": f"phase6_step1_{target}_{algorithm}",
                "target": target,
                "algorithm": algorithm,
                "dataset_version": "1.0.0",
                "split_version": "1.0.0",
                "predictor_schema_version": "6.0.0",
                "predictor_count": len(predictors),
                "training_records": len(train),
                "validation_records": len(validation),
                "transformed_feature_count": transformed_dim,
                "seed": SEED,
                "training_seconds": elapsed,
                "artifact_path": str(model_path),
                "artifact_sha256": sha256(model_path),
                "validation_metrics": val_metrics,
                "spatial_cv": fold_metrics,
            })

            save_chart(val_true, val_pred, target, algorithm, "actual_vs_predicted")
            save_chart(val_true, val_pred, target, algorithm, "residual_histogram")
            save_chart(val_true, val_pred, target, algorithm, "residual_vs_predicted")

    experiment_manifest = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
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
        "independent_test_predictions_generated": False,
        "independent_test_metrics_generated": False,
        "experiments": experiment_rows,
    }
    (OUTPUT / "AGRIFUSION_BASELINE_EXPERIMENT_MANIFEST.json").write_text(
        json.dumps(experiment_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pd.DataFrame(cv_results).to_csv(OUTPUT / "AGRIFUSION_BASELINE_CV_RESULTS.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(OUTPUT / "AGRIFUSION_BASELINE_METRICS.csv", index=False)
    pd.DataFrame(artifact_rows).to_csv(OUTPUT / "AGRIFUSION_BASELINE_MODEL_ARTIFACT_MANIFEST.csv", index=False)
    pd.DataFrame(artifact_rows).to_json(
        OUTPUT / "AGRIFUSION_BASELINE_MODEL_ARTIFACT_MANIFEST.json",
        orient="records",
        indent=2,
    )

    comparison = []
    for target in ("ph_clean", "oc_pct_clean"):
        target_rows = [row for row in validation_rows if row["target"] == target]
        comparison.append({
            "target": target,
            "unit": TARGET_UNITS[target],
            "algorithms": target_rows,
            "strongest_by_validation_mae": min(target_rows, key=lambda row: row["mae"])["algorithm"],
        })
    (OUTPUT / "AGRIFUSION_BASELINE_MODEL_COMPARISON.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return experiment_manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
