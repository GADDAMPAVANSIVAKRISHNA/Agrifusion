"""Generate XGBoost training/validation gaps and residual charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost_models import prepare_xgb_inputs


ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
SCHEMA = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
OUTPUT = ROOT / "services/api/model_development/phase6_step3_output"
CHARTS = OUTPUT / "charts"


def metrics(y_true, y_pred):
    residual = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias_pred_minus_true": float(np.mean(residual)),
    }


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    predictors = json.loads(SCHEMA.read_text(encoding="utf-8"))["approved_predictors"]
    fused = pq.read_table(FUSED).to_pandas()
    master = pq.read_table(MASTER).to_pandas()
    frame = fused.merge(
        master[["sample_uid", "primary_split", "spatial_block_50km_id", "cv_fold"]],
        on="sample_uid",
        how="inner",
        validate="one_to_one",
    )
    gaps = []
    residuals = []

    for target in ("ph_clean", "oc_pct_clean"):
        eligible = frame[frame[target].notna()]
        train = eligible[eligible["primary_split"] == "train"]
        validation = eligible[eligible["primary_split"] == "validation"]
        (train_x, validation_x), _ = prepare_xgb_inputs(predictors, train, [train, validation])
        model = xgb.XGBRegressor()
        model.load_model(OUTPUT / f"{target}_xgboost_model.json")
        train_pred = model.predict(train_x)
        val_pred = model.predict(validation_x)
        train_metrics = metrics(train[target].to_numpy(), train_pred)
        val_metrics = metrics(validation[target].to_numpy(), val_pred)
        gaps.append({
            "target": target,
            "algorithm": "xgboost",
            "train_records": len(train),
            "validation_records": len(validation),
            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "validation_mae": val_metrics["mae"],
            "validation_rmse": val_metrics["rmse"],
            "validation_r2": val_metrics["r2"],
            "mae_gap_validation_minus_training": val_metrics["mae"] - train_metrics["mae"],
            "rmse_gap_validation_minus_training": val_metrics["rmse"] - train_metrics["rmse"],
        })
        residual = val_pred - validation[target].to_numpy()
        residuals.append({
            "target": target,
            "algorithm": "xgboost",
            "records": len(validation),
            "residual_mean": float(residual.mean()),
            "residual_median": float(np.median(residual)),
            "residual_std": float(residual.std()),
            "negative_residual_count": int((residual < 0).sum()),
            "positive_residual_count": int((residual > 0).sum()),
        })

    pd.DataFrame(gaps).to_csv(
        OUTPUT / "AGRIFUSION_XGBOOST_TRAINING_VALIDATION_GAPS.csv",
        index=False,
    )
    pd.DataFrame(residuals).to_csv(
        OUTPUT / "AGRIFUSION_XGBOOST_RESIDUAL_SUMMARY.csv",
        index=False,
    )

    for target in ("ph_clean", "oc_pct_clean"):
        gap = [g for g in gaps if g["target"] == target][0]
        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        ax.bar(
            ["Training MAE", "Validation MAE", "Training RMSE", "Validation RMSE"],
            [gap["train_mae"], gap["validation_mae"], gap["train_rmse"], gap["validation_rmse"]],
        )
        ax.set_title(f"{target}: XGBoost Training vs Validation")
        fig.tight_layout()
        fig.savefig(CHARTS / f"{target}_xgboost_training_validation_gap.png")
        fig.savefig(CHARTS / f"{target}_xgboost_training_validation_gap.svg")
        plt.close(fig)


if __name__ == "__main__":
    main()
