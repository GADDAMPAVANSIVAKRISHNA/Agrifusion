"""Phase 6 Step 2 reproducible Random Forest training for pH and OC."""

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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
SCHEMA = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
BASELINE_METRICS = ROOT / "AGRIFUSION_BASELINE_METRICS.csv"
OUTPUT = ROOT / "services/api/model_development/phase6_step2_output"
SEED = 42
TARGETS = {"ph_clean": "pH scale", "oc_pct_clean": "percent organic carbon"}


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y_true, y_pred):
    residual = np.asarray(y_pred) - np.asarray(y_true)
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias_pred_minus_true": float(np.mean(residual)),
        "median_absolute_error": float(np.median(np.abs(residual))),
    }


def build_pipeline(predictors, train_frame, target):
    numeric = [c for c in predictors if c in train_frame.columns and pd.api.types.is_numeric_dtype(train_frame[c])]
    categorical = [c for c in predictors if c in train_frame.columns and c not in numeric]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ])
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
    forest = RandomForestRegressor(
        n_estimators=300,
        criterion="squared_error",
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features=0.7,
        bootstrap=True,
        random_state=SEED,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", forest)]), numeric, categorical


def modality_for_feature(feature):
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


def save_validation_chart(target, algorithm, y_true, y_pred, kind):
    chart_dir = OUTPUT / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    residual = np.asarray(y_pred) - np.asarray(y_true)
    unit = TARGETS[target]
    if kind == "actual_vs_predicted":
        fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
        ax.scatter(y_true, y_pred, s=12, alpha=0.45)
        lo = min(np.min(y_true), np.min(y_pred))
        hi = max(np.max(y_true), np.max(y_pred))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_xlabel(f"Actual {target} ({unit})")
        ax.set_ylabel(f"Predicted {target} ({unit})")
        ax.set_title("Random Forest: Actual vs Predicted - Validation")
    elif kind == "residual_histogram":
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.hist(residual, bins=40)
        ax.axvline(0.0, color="k", linestyle="--")
        ax.set_xlabel(f"Residual ({unit})")
        ax.set_ylabel("Count")
        ax.set_title("Random Forest: Residual Distribution - Validation")
    else:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.scatter(y_pred, residual, s=12, alpha=0.45)
        ax.axhline(0.0, color="k", linestyle="--")
        ax.set_xlabel(f"Predicted {target} ({unit})")
        ax.set_ylabel(f"Residual ({unit})")
        ax.set_title("Random Forest: Residual vs Predicted - Validation")
    fig.tight_layout()
    png = chart_dir / f"{target}_random_forest_{kind}.png"
    svg = chart_dir / f"{target}_random_forest_{kind}.svg"
    fig.savefig(png)
    fig.savefig(svg)
    plt.close(fig)
    return png, svg


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "charts").mkdir(parents=True, exist_ok=True)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    predictors = list(schema["approved_predictors"])
    fused = pq.read_table(FUSED).to_pandas()
    master = pq.read_table(MASTER).to_pandas()
    split_ids = master[["sample_uid", "primary_split", "cv_fold", "location_group_id", "spatial_block_50km_id"]]
    frame = fused.merge(split_ids, on="sample_uid", how="inner", validate="one_to_one")
    frame = frame.loc[frame["primary_split"].isin(["train", "validation"])].copy()

    cv_rows = []
    validation_rows = []
    oof_rows = []
    experiment_rows = []
    artifact_rows = []
    impurity_rows = []
    permutation_rows = []
    process = psutil.Process()
    process_max_rss = process.memory_info().rss

    for target, unit in TARGETS.items():
        eligible = frame.loc[frame[target].notna()].copy()
        train = eligible.loc[eligible["primary_split"] == "train"].copy()
        validation = eligible.loc[eligible["primary_split"] == "validation"].copy()
        if len(train) != 7000 or len(validation) != 1500:
            raise RuntimeError(f"Unexpected target split: train={len(train)}, validation={len(validation)}")

        cv_true = []
        cv_pred = []
        cv_sample_ids = []
        cv_fold_ids = []
        fold_metrics = []
        started = time.perf_counter()
        training_start_rss = process.memory_info().rss

        for fold in sorted(train["cv_fold"].dropna().astype(int).unique()):
            fold_train = train.loc[train["cv_fold"] != fold]
            fold_valid = train.loc[train["cv_fold"] == fold]
            pipe, _, _ = build_pipeline(predictors, fold_train, target)
            pipe.fit(fold_train[predictors], fold_train[target])
            pred = pipe.predict(fold_valid[predictors])
            true = fold_valid[target].to_numpy()
            row = metrics(true, pred)
            row.update({
                "target": target,
                "algorithm": "random_forest",
                "fold": fold,
                "train_records": len(fold_train),
                "validation_records": len(fold_valid),
                "predictor_count": len(predictors),
            })
            cv_rows.append(row)
            fold_metrics.append(row)
            cv_true.extend(true.tolist())
            cv_pred.extend(pred.tolist())
            cv_sample_ids.extend(fold_valid["sample_uid"].astype(str).tolist())
            cv_fold_ids.extend([fold] * len(fold_valid))
            process_max_rss = max(process_max_rss, process.memory_info().rss)

        oof_metrics = metrics(cv_true, cv_pred)
        oof_metrics.update({
            "target": target,
            "algorithm": "random_forest",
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
            "sample_uid": cv_sample_ids,
            "target": target,
            "target_value": cv_true,
            "predicted_value": cv_pred,
            "residual_predicted_minus_true": np.asarray(cv_pred) - np.asarray(cv_true),
            "algorithm": "random_forest",
            "cv_fold": cv_fold_ids,
            "split": "spatial_cv_out_of_fold",
        })
        oof_path = OUTPUT / f"{target}_random_forest_oof_predictions.parquet"
        pq.write_table(pa.Table.from_pandas(oof_frame, preserve_index=False), oof_path, compression="zstd")

        final_pipe, _, _ = build_pipeline(predictors, train, target)
        final_pipe.fit(train[predictors], train[target])
        val_pred = final_pipe.predict(validation[predictors])
        val_true = validation[target].to_numpy()
        val_metrics = metrics(val_true, val_pred)
        elapsed = time.perf_counter() - started
        val_metrics.update({
            "target": target,
            "algorithm": "random_forest",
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
            "algorithm": "random_forest",
            "split": "validation",
        })
        val_path = OUTPUT / f"{target}_random_forest_validation_predictions.parquet"
        pq.write_table(pa.Table.from_pandas(val_frame, preserve_index=False), val_path, compression="zstd")

        model_path = OUTPUT / f"{target}_random_forest_model.joblib"
        joblib.dump(final_pipe, model_path)
        reloaded = joblib.load(model_path)
        reload_pred = reloaded.predict(validation[predictors])
        reload_error = float(np.max(np.abs(reload_pred - val_pred)))

        transformed = final_pipe.named_steps["preprocessor"].transform(train[predictors].iloc[:1])
        transformed_dim = int(transformed.shape[1])
        forest = final_pipe.named_steps["model"]
        depths = np.asarray([estimator.tree_.max_depth for estimator in forest.estimators_])
        leaf_counts = np.asarray([estimator.get_n_leaves() for estimator in forest.estimators_])
        artifact_rows.append({
            "target": target,
            "algorithm": "random_forest",
            "model_path": str(model_path),
            "validation_prediction_path": str(val_path),
            "oof_prediction_path": str(oof_path),
            "target_unit": unit,
            "dataset_version": "1.0.0",
            "split_version": "1.0.0",
            "predictor_schema_version": "6.0.0",
            "seed": SEED,
            "n_estimators": forest.n_estimators,
            "criterion": forest.criterion,
            "max_depth": forest.max_depth,
            "min_samples_split": forest.min_samples_split,
            "min_samples_leaf": forest.min_samples_leaf,
            "max_features": forest.max_features,
            "bootstrap": forest.bootstrap,
            "n_jobs": forest.n_jobs,
            "transformed_feature_count": transformed_dim,
            "tree_depth_mean": float(depths.mean()),
            "tree_depth_median": float(np.median(depths)),
            "tree_depth_max": float(depths.max()),
            "leaf_count_mean": float(leaf_counts.mean()),
            "leaf_count_median": float(np.median(leaf_counts)),
            "training_seconds": elapsed,
            "peak_rss_delta_bytes": max(0, process.memory_info().rss - training_start_rss),
            "artifact_size_bytes": model_path.stat().st_size,
            "artifact_sha256": sha256(model_path),
            "reload_max_abs_prediction_error": reload_error,
        })

        experiment_rows.append({
            "experiment_id": f"phase6_step2_{target}_random_forest",
            "target": target,
            "algorithm": "random_forest",
            "dataset_version": "1.0.0",
            "split_version": "1.0.0",
            "predictor_schema_version": "6.0.0",
            "predictor_count": len(predictors),
            "training_records": len(train),
            "validation_records": len(validation),
            "transformed_feature_count": transformed_dim,
            "seed": SEED,
            "hyperparameters": {
                "n_estimators": 300,
                "criterion": "squared_error",
                "max_depth": 20,
                "min_samples_split": 5,
                "min_samples_leaf": 3,
                "max_features": 0.7,
                "bootstrap": True,
                "n_jobs": -1,
            },
            "training_seconds": elapsed,
            "validation_metrics": val_metrics,
            "spatial_cv": fold_metrics,
            "artifact_path": str(model_path),
            "artifact_sha256": sha256(model_path),
        })

        transformed_names = final_pipe.named_steps["preprocessor"].get_feature_names_out()
        impurity = final_pipe.named_steps["model"].feature_importances_
        transformed_rows = []
        for name, importance in sorted(zip(transformed_names, impurity), key=lambda item: item[1], reverse=True):
            base = str(name).split("__")[-1]
            transformed_rows.append({
                "target": target,
                "method": "impurity",
                "feature": base,
                "modality": modality_for_feature(base),
                "importance": float(importance),
            })
        impurity_rows.extend(transformed_rows)

        perm = permutation_importance(
            final_pipe,
            validation[predictors],
            validation[target],
            n_repeats=3,
            random_state=SEED,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        for index in np.argsort(perm.importances_mean)[::-1]:
            feature = predictors[index]
            permutation_rows.append({
                "target": target,
                "method": "permutation_mae",
                "feature": feature,
                "modality": modality_for_feature(feature),
                "importance_mean": float(perm.importances_mean[index]),
                "importance_std": float(perm.importances_std[index]),
            })

        save_validation_chart(target, "random_forest", val_true, val_pred, "actual_vs_predicted")
        save_validation_chart(target, "random_forest", val_true, val_pred, "residual_histogram")
        save_validation_chart(target, "random_forest", val_true, val_pred, "residual_vs_predicted")

    pd.DataFrame(cv_rows).to_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_CV_RESULTS.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_METRICS.csv", index=False)
    pd.DataFrame(artifact_rows).to_json(
        OUTPUT / "AGRIFUSION_RANDOM_FOREST_ARTIFACT_MANIFEST.json",
        orient="records",
        indent=2,
    )
    pd.DataFrame(artifact_rows).to_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_ARTIFACT_MANIFEST.csv", index=False)
    pd.DataFrame(impurity_rows).to_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_FEATURE_IMPORTANCE.csv", index=False)
    pd.DataFrame(permutation_rows).to_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_PERMUTATION_IMPORTANCE.csv", index=False)

    experiment_manifest = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 6 Step 2",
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
        "process_peak_rss_bytes": max(process_max_rss, process.memory_info().rss),
        "independent_test_predictions_generated": False,
        "independent_test_metrics_generated": False,
        "experiments": experiment_rows,
    }
    (OUTPUT / "AGRIFUSION_RANDOM_FOREST_EXPERIMENT_MANIFEST.json").write_text(
        json.dumps(json_safe(experiment_manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if BASELINE_METRICS.exists():
        baseline = pd.read_csv(BASELINE_METRICS)
    else:
        baseline = pd.DataFrame()
    comparison = []
    for target in ("ph_clean", "oc_pct_clean"):
        rf_validation = [r for r in validation_rows if r["target"] == target][0]
        target_baseline = baseline[baseline["target"] == target] if not baseline.empty else pd.DataFrame()
        rows = []
        if not target_baseline.empty:
            for _, row in target_baseline.iterrows():
                rows.append({
                    "algorithm": row["algorithm"],
                    "mae": float(row["mae"]),
                    "rmse": float(row["rmse"]),
                    "r2": float(row["r2"]),
                    "mean_bias_pred_minus_true": float(row["mean_bias_pred_minus_true"]),
                })
        rows.append({
            "algorithm": "random_forest",
            "mae": rf_validation["mae"],
            "rmse": rf_validation["rmse"],
            "r2": rf_validation["r2"],
            "mean_bias_pred_minus_true": rf_validation["mean_bias_pred_minus_true"],
        })
        comparison.append({
            "target": target,
            "unit": TARGETS[target],
            "validation_algorithms": rows,
            "random_forest": rf_validation,
        })
    (OUTPUT / "AGRIFUSION_RANDOM_FOREST_MODEL_COMPARISON.json").write_text(
        json.dumps(json_safe(comparison), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return experiment_manifest


if __name__ == "__main__":
    print(json.dumps(json_safe(main()), indent=2, sort_keys=True))
