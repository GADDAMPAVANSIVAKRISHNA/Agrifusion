"""Generate Random Forest comparison, residual and modality charts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
STEP1 = ROOT / "AGRIFUSION_BASELINE_METRICS.csv"
OUTPUT = ROOT / "services/api/model_development/phase6_step2_output"
CHARTS = OUTPUT / "charts"

BASELINE = {
    "ph_clean": {
        "mean": {"mae": 0.8048198187428574, "rmse": 0.9714433375825063, "r2": -0.1549001386897717, "bias": -0.3557715047619054},
        "median": {"mae": 0.7056246666666666, "rmse": 0.9072056095505583, "r2": -0.007212110877184097, "bias": -0.07676733333333312},
        "linear": {"mae": 0.5829619130877511, "rmse": 0.7575930732223571, "r2": 0.29760489602793605, "bias": -0.1526156124721798},
        "ridge": {"mae": 0.5816819325072013, "rmse": 0.7562909787765978, "r2": 0.30001726973061327, "bias": -0.15443383584924686},
    },
    "oc_pct_clean": {
        "mean": {"mae": 0.30796589104761907, "rmse": 0.4393072565346197, "r2": -0.021515745744872472, "bias": 0.06375643809523818},
        "median": {"mae": 0.27101753333333334, "rmse": 0.43881910729441426, "r2": -0.019246832214753873, "bias": -0.06030113333333338},
        "linear": {"mae": 0.27520761324110665, "rmse": 0.4097922789898733, "r2": 0.11113490096030054, "bias": 0.012061845471686155},
        "ridge": {"mae": 0.27413469088192094, "rmse": 0.40955683428310946, "r2": 0.11215599615016814, "bias": 0.011921336650787552},
    },
}
UNITS = {"ph_clean": "pH units", "oc_pct_clean": "percentage points"}


def regression_metrics(y_true, y_pred):
    residual = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias_pred_minus_true": float(np.mean(residual)),
    }


def improve(baseline, random_forest):
    return (baseline - random_forest) / baseline * 100.0 if baseline != 0 else None


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    rf_metrics = pd.read_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_METRICS.csv")
    cv_results = pd.read_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_CV_RESULTS.csv")
    artifact = pd.read_json(OUTPUT / "AGRIFUSION_RANDOM_FOREST_ARTIFACT_MANIFEST.json")
    fused = pq.read_table(FUSED).to_pandas()
    master = pq.read_table(MASTER).to_pandas()
    predictor_schema = json.loads((ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json").read_text(encoding="utf-8"))
    predictors = predictor_schema["approved_predictors"]

    comparison = []
    for target in ("ph_clean", "oc_pct_clean"):
        rf = rf_metrics[rf_metrics["target"] == target].iloc[0]
        algorithms = []
        for name in ("mean", "median", "linear", "ridge"):
            row = dict(BASELINE[target][name])
            row["algorithm"] = name
            algorithms.append(row)
        algorithms.append({
            "algorithm": "random_forest",
            "mae": rf["mae"],
            "rmse": rf["rmse"],
            "r2": rf["r2"],
            "bias": rf["mean_bias_pred_minus_true"],
        })
        row = {
            "target": target,
            "unit": UNITS[target],
            "algorithms": algorithms,
        }
        for baseline_name in ("mean", "median", "linear", "ridge"):
            baseline = BASELINE[target][baseline_name]
            row[f"mae_improvement_vs_{baseline_name}_pct"] = improve(baseline["mae"], rf["mae"])
            row[f"rmse_improvement_vs_{baseline_name}_pct"] = improve(baseline["rmse"], rf["rmse"])
            row[f"r2_change_vs_{baseline_name}"] = rf["r2"] - baseline["r2"]
        comparison.append(row)
    (OUTPUT / "AGRIFUSION_RANDOM_FOREST_COMPARISON_ACTUAL.csv").write_text(
        pd.DataFrame([
            {
                "target": item["target"],
                "unit": item["unit"],
                "algorithm": algo["algorithm"],
                "mae": algo["mae"],
                "rmse": algo["rmse"],
                "r2": algo["r2"],
                "mean_bias_pred_minus_true": algo["bias"],
            }
            for item in comparison
            for algo in item["algorithms"]
        ]).to_csv(index=False),
        encoding="utf-8",
    )
    (OUTPUT / "AGRIFUSION_RANDOM_FOREST_COMPARISON_ACTUAL.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Training and validation diagnostics are generated for RF only.
    split_ids = master[["sample_uid", "primary_split", "location_group_id", "spatial_block_50km_id",
                        "state_name", "district_name", "agroclimatic_region", "completeness_tier",
                        "latitude", "longitude"]]
    training_validation_rows = []
    residual_rows = []
    for target in ("ph_clean", "oc_pct_clean"):
        artifact_row = artifact[artifact["target"] == target].iloc[0]
        model = joblib.load(artifact_row["model_path"])
        data = fused.merge(split_ids, on="sample_uid", how="inner", validate="one_to_one")
        eligible = data[data[target].notna()]
        for split in ("train", "validation"):
            sub = eligible[eligible["primary_split"] == split]
            pred = model.predict(sub[predictors])
            true = sub[target].to_numpy()
            metric = regression_metrics(true, pred)
            training_validation_rows.append({
                "target": target,
                "algorithm": "random_forest",
                "split": split,
                "records": len(sub),
                **metric,
            })

            prediction = pd.DataFrame({
                "sample_uid": sub["sample_uid"].astype(str),
                "target_value": true,
                "predicted_value": pred,
                "residual_predicted_minus_true": pred - true,
                "target": target,
                "algorithm": "random_forest",
                "split": split,
            })
            prediction_path = OUTPUT / f"{target}_random_forest_{split}_diagnostic_predictions.parquet"
            prediction.to_parquet(prediction_path, engine="pyarrow", compression="zstd", index=False)

        val_pred = pq.read_table(OUTPUT / f"{target}_random_forest_validation_predictions.parquet").to_pandas()
        val_meta = val_pred.merge(
            split_ids,
            on="sample_uid",
            how="left",
            validate="one_to_one",
        )
        residual_rows.append({
            "target": target,
            "algorithm": "random_forest",
            "records": len(val_meta),
            "residual_mean": float(val_meta["residual_predicted_minus_true"].mean()),
            "residual_median": float(val_meta["residual_predicted_minus_true"].median()),
            "residual_std": float(val_meta["residual_predicted_minus_true"].std()),
            "negative_residual_count": int((val_meta["residual_predicted_minus_true"] < 0).sum()),
            "positive_residual_count": int((val_meta["residual_predicted_minus_true"] > 0).sum()),
        })

        for state, sub in val_meta.groupby("state_name"):
            if len(sub) >= 20:
                regional = regression_metrics(sub["target_value"], sub["predicted_value"])
                residual_rows.append({
                    "target": target,
                    "algorithm": "random_forest",
                    "records": len(sub),
                    "region_type": "state",
                    "region": state,
                    **regional,
                })

    pd.DataFrame(training_validation_rows).to_csv(
        OUTPUT / "AGRIFUSION_RANDOM_FOREST_TRAINING_VALIDATION_GAPS.csv",
        index=False,
    )
    pd.DataFrame(residual_rows).to_csv(
        OUTPUT / "AGRIFUSION_RANDOM_FOREST_RESIDUAL_SUMMARY.csv",
        index=False,
    )

    # Five-algorithm comparison charts.
    CHARTS.mkdir(parents=True, exist_ok=True)
    for target in ("ph_clean", "oc_pct_clean"):
        comparison_row = [x for x in comparison if x["target"] == target][0]
        names = [x["algorithm"] for x in comparison_row["algorithms"]]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=180)
        for ax, metric, title in zip(
            axes,
            ("mae", "rmse", "r2"),
            ("MAE", "RMSE", "R2"),
        ):
            values = [x[metric] for x in comparison_row["algorithms"]]
            ax.bar(names, values)
            ax.set_title(f"{target}: {title}")
            ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        for suffix, fmt in ((".png", "png"), (".svg", "svg")):
            fig.savefig(CHARTS / f"{target}_five_algorithm_comparison{suffix}", format=fmt)
        plt.close(fig)

    # Impurity/modality top charts.
    importance = pd.read_csv(OUTPUT / "AGRIFUSION_RANDOM_FOREST_FEATURE_IMPORTANCE.csv")
    for target in ("ph_clean", "oc_pct_clean"):
        sub = importance[(importance["target"] == target) & (importance["method"] == "impurity")].head(20)
        fig, ax = plt.subplots(figsize=(10, 7), dpi=180)
        ax.barh(sub["feature"].iloc[::-1], sub["importance"].iloc[::-1])
        ax.set_title(f"{target}: Random Forest Top 20 Impurity Importance")
        ax.set_xlabel("Impurity importance")
        fig.tight_layout()
        fig.savefig(CHARTS / f"{target}_random_forest_top20_impurity.png")
        fig.savefig(CHARTS / f"{target}_random_forest_top20_impurity.svg")
        plt.close(fig)
        modality = sub.groupby("modality")["importance"].sum().sort_values()
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.barh(modality.index, modality.values)
        ax.set_title(f"{target}: Top-20 Predictor Modality Importance")
        fig.tight_layout()
        fig.savefig(CHARTS / f"{target}_random_forest_modality_importance.png")
        fig.savefig(CHARTS / f"{target}_random_forest_modality_importance.svg")
        plt.close(fig)


if __name__ == "__main__":
    main()
