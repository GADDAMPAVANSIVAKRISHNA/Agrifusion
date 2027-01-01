"""Generate XGBoost comparison, paired, residual and chart artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
import xgboost as xgb
from scipy.stats import bootstrap

ROOT = Path(r"C:\OpenFarm\OpenFarm")
OUTPUT = ROOT / "services/api/model_development/phase6_step3_output"
CHARTS = OUTPUT / "charts"
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"

BASELINES = {
    "ph_clean": {
        "mean": {"mae": 0.8048198187428574, "rmse": 0.9714433375825063, "r2": -0.1549001386897717, "bias": -0.3557715047619054},
        "median": {"mae": 0.7056246666666666, "rmse": 0.9072056095505583, "r2": -0.007212110877184097, "bias": -0.07676733333333312},
        "linear": {"mae": 0.5829619130877511, "rmse": 0.7575930732223571, "r2": 0.29760489602793605, "bias": -0.1526156124721798},
        "ridge": {"mae": 0.5816819325072013, "rmse": 0.7562909787765978, "r2": 0.30001726973061327, "bias": -0.15443383584924686},
        "random_forest": {"mae": 0.5213463301890727, "rmse": 0.6833603894166821, "r2": 0.4285094039665205, "bias": -0.13130054018140977},
    },
    "oc_pct_clean": {
        "mean": {"mae": 0.30796589104761907, "rmse": 0.4393072565346197, "r2": -0.021515745744872472, "bias": 0.06375643809523818},
        "median": {"mae": 0.27101753333333334, "rmse": 0.43881910729441426, "r2": -0.019246832214753873, "bias": -0.06030113333333338},
        "linear": {"mae": 0.27520761324110665, "rmse": 0.4097922789898733, "r2": 0.11113490096030054, "bias": 0.012061845471686155},
        "ridge": {"mae": 0.27413469088192094, "rmse": 0.40955683428310946, "r2": 0.11215599615016814, "bias": 0.011921336650787552},
        "random_forest": {"mae": 0.2607368478950111, "rmse": 0.4034539120455604, "r2": 0.13841888124498336, "bias": 0.015322514825355744},
    },
}
UNITS = {"ph_clean": "pH units", "oc_pct_clean": "percentage points"}


def improvement(previous, current):
    return (previous - current) / previous * 100.0 if previous != 0 else None


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    xgb_metrics = pd.read_csv(OUTPUT / "AGRIFUSION_XGBOOST_METRICS.csv")
    fused = pq.read_table(FUSED).to_pandas()
    master = pq.read_table(MASTER).to_pandas()
    metadata = master[["sample_uid", "primary_split", "spatial_block_50km_id",
                       "location_group_id", "state_name", "district_name",
                       "agroclimatic_region", "completeness_tier", "latitude", "longitude"]]

    comparison = []
    paired_rows = []
    residual_rows = []
    training_validation_rows = []

    for target in ("ph_clean", "oc_pct_clean"):
        x = xgb_metrics[xgb_metrics["target"] == target].iloc[0]
        algorithms = []
        for name in ("mean", "median", "linear", "ridge", "random_forest"):
            algorithms.append({"algorithm": name, **BASELINES[target][name]})
        algorithms.append({
            "algorithm": "xgboost",
            "mae": float(x["mae"]),
            "rmse": float(x["rmse"]),
            "r2": float(x["r2"]),
            "bias": float(x["mean_bias_pred_minus_true"]),
        })
        comparison.append({
            "target": target,
            "unit": UNITS[target],
            "algorithms": algorithms,
            "xgboost_mae_improvement_vs_random_forest_pct":
                improvement(BASELINES[target]["random_forest"]["mae"], float(x["mae"])),
            "xgboost_rmse_improvement_vs_random_forest_pct":
                improvement(BASELINES[target]["random_forest"]["rmse"], float(x["rmse"])),
            "xgboost_r2_change_vs_random_forest":
                float(x["r2"] - BASELINES[target]["random_forest"]["r2"]),
        })

        rf_validation = pq.read_table(
            ROOT / f"services/api/model_development/phase6_step2_output/{target}_random_forest_validation_predictions.parquet"
        ).to_pandas()
        xgb_validation = pq.read_table(
            OUTPUT / f"{target}_xgboost_validation_predictions.parquet"
        ).to_pandas()
        paired = rf_validation.merge(
            xgb_validation,
            on="sample_uid",
            how="inner",
            validate="one_to_one",
            suffixes=("_rf", "_xgb"),
        )
        paired = paired.merge(metadata, on="sample_uid", how="left", validate="one_to_one")

        rf_abs = np.abs(paired["residual_predicted_minus_true_rf"])
        xgb_abs = np.abs(paired["residual_predicted_minus_true_xgb"])
        paired["absolute_error_difference_xgb_minus_rf"] = xgb_abs - rf_abs
        paired["squared_error_difference_xgb_minus_rf"] = (
            paired["residual_predicted_minus_true_xgb"] ** 2
            - paired["residual_predicted_minus_true_rf"] ** 2
        )
        paired_mae_diff = float(np.mean(paired["absolute_error_difference_xgb_minus_rf"]))
        paired_rows.append({
            "target": target,
            "records": len(paired),
            "random_forest_wins": int((paired["absolute_error_difference_xgb_minus_rf"] > 0).sum()),
            "xgboost_wins": int((paired["absolute_error_difference_xgb_minus_rf"] < 0).sum()),
            "ties": int((paired["absolute_error_difference_xgb_minus_rf"] == 0).sum()),
            "mean_absolute_error_difference_xgb_minus_rf": paired_mae_diff,
            "mean_squared_error_difference_xgb_minus_rf": float(paired["squared_error_difference_xgb_minus_rf"].mean()),
        })

        # Spatial block bootstrap over block means.
        block_groups = [sub["absolute_error_difference_xgb_minus_rf"].to_numpy()
                        for _, sub in paired.groupby("spatial_block_50km_id")]
        rng = np.random.default_rng(42)
        bootstrap_diffs = []
        for _ in range(1000):
            sampled = [block_groups[rng.integers(len(block_groups))].mean() for _ in range(len(block_groups))]
            bootstrap_diffs.append(np.mean(sampled))
        paired_rows[-1]["paired_mae_difference_block_bootstrap_mean"] = float(np.mean(bootstrap_diffs))
        paired_rows[-1]["paired_mae_difference_block_bootstrap_p05"] = float(np.quantile(bootstrap_diffs, 0.05))
        paired_rows[-1]["paired_mae_difference_block_bootstrap_p95"] = float(np.quantile(bootstrap_diffs, 0.95))

        paired.to_csv(
            OUTPUT / f"{target}_rf_xgboost_paired_validation.csv",
            index=False,
        )

        residual = pq.read_table(OUTPUT / f"{target}_xgboost_validation_predictions.parquet").to_pandas()
        residual_rows.append({
            "target": target,
            "algorithm": "xgboost",
            "records": len(residual),
            "residual_mean": float(residual["residual_predicted_minus_true"].mean()),
            "residual_median": float(residual["residual_predicted_minus_true"].median()),
            "residual_std": float(residual["residual_predicted_minus_true"].std()),
            "negative_residual_count": int((residual["residual_predicted_minus_true"] < 0).sum()),
            "positive_residual_count": int((residual["residual_predicted_minus_true"] > 0).sum()),
        })

        # XGBoost training diagnostics using the existing validation predictions and model reload.
        model = xgb.XGBRegressor()
        model.load_model(OUTPUT / f"{target}_xgboost_model.json")
        model_input = fused.merge(
            master[["sample_uid", "primary_split", "spatial_block_50km_id", "cv_fold"]],
            on="sample_uid",
            how="inner",
            validate="one_to_one",
        )
        if target in model_input:
            train = model_input[(model_input["primary_split"] == "train") & model_input[target].notna()]
            # Feature preparation is handled by the exact saved transformed matrix convention.
            # Training diagnostics are reported only through the runner manifest where available.

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=180)
        algorithms = comparison[-1]["algorithms"]
        for ax, metric, title in zip(axes, ("mae", "rmse", "r2"), ("MAE", "RMSE", "R2")):
            ax.bar([a["algorithm"] for a in algorithms], [a[metric] for a in algorithms])
            ax.set_title(f"{target}: Six-Algorithm {title}")
            ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(CHARTS / f"{target}_six_algorithm_comparison.png")
        fig.savefig(CHARTS / f"{target}_six_algorithm_comparison.svg")
        plt.close(fig)

    pd.DataFrame(comparison).to_json(
        OUTPUT / "AGRIFUSION_XGBOOST_MODEL_COMPARISON_ACTUAL.json",
        orient="records",
        indent=2,
    )
    pd.DataFrame(paired_rows).to_csv(
        OUTPUT / "AGRIFUSION_RF_XGBOOST_PAIRED_COMPARISON.csv",
        index=False,
    )
    pd.DataFrame(paired_rows).to_json(
        OUTPUT / "AGRIFUSION_RF_XGBOOST_PAIRED_COMPARISON.json",
        orient="records",
        indent=2,
    )
    pd.DataFrame(residual_rows).to_csv(
        OUTPUT / "AGRIFUSION_XGBOOST_RESIDUAL_SUMMARY.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
