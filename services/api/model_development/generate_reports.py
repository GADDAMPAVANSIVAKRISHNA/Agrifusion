"""Generate Phase 6 Step 1 residual, regional and comparison reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
OUTPUT = ROOT / "services/api/model_development/phase6_step1_output"


def metrics(y_true, y_pred):
    residual = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias_pred_minus_true": float(np.mean(residual)),
    }


def unit_xyz(df):
    lat = np.radians(df["latitude"].to_numpy(dtype=float))
    lon = np.radians(df["longitude"].to_numpy(dtype=float))
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def main():
    fused = pq.read_table(FUSED).to_pandas()
    validation_metrics = pd.read_csv(OUTPUT / "AGRIFUSION_BASELINE_METRICS.csv")
    residual_rows = []
    regional_rows = []
    spatial_rows = []

    for target in ("ph_clean", "oc_pct_clean"):
        for algorithm in ("mean", "median", "linear", "ridge"):
            pred_path = OUTPUT / f"{target}_{algorithm}_validation_predictions.parquet"
            pred = pq.read_table(pred_path).to_pandas()
            with_metadata = pred.merge(
                fused[["sample_uid", "state_name", "district_name", "agroclimatic_region",
                       "latitude", "longitude", "completeness_tier"]],
                on="sample_uid",
                how="left",
                validate="one_to_one",
            )
            residual_rows.append({
                "target": target,
                "algorithm": algorithm,
                "validation_records": len(with_metadata),
                "residual_mean": float(with_metadata["residual_predicted_minus_true"].mean()),
                "residual_median": float(with_metadata["residual_predicted_minus_true"].median()),
                "residual_std": float(with_metadata["residual_predicted_minus_true"].std()),
                "minimum_residual": float(with_metadata["residual_predicted_minus_true"].min()),
                "maximum_residual": float(with_metadata["residual_predicted_minus_true"].max()),
                "negative_residual_count": int((with_metadata["residual_predicted_minus_true"] < 0).sum()),
                "positive_residual_count": int((with_metadata["residual_predicted_minus_true"] > 0).sum()),
            })

            for tier in ("complete_all_5", "partial"):
                sub = with_metadata[with_metadata["completeness_tier"] == tier]
                if len(sub) >= 10:
                    regional_rows.append({
                        "target": target,
                        "algorithm": algorithm,
                        "group_type": "modality",
                        "group": tier,
                        "records": len(sub),
                        **metrics(sub["target_value"], sub["predicted_value"]),
                    })

            for state, sub in with_metadata.groupby("state_name"):
                if len(sub) >= 20:
                    regional_rows.append({
                        "target": target,
                        "algorithm": algorithm,
                        "group_type": "state",
                        "group": state,
                        "records": len(sub),
                        **metrics(sub["target_value"], sub["predicted_value"]),
                    })

            if len(with_metadata) >= 20:
                xyz = unit_xyz(with_metadata)
                residual = with_metadata["residual_predicted_minus_true"].to_numpy()
                tree = cKDTree(xyz)
                _, neighbours = tree.query(xyz, k=min(11, len(with_metadata)))
                neighbour_residuals = []
                for index, row in enumerate(neighbours):
                    values = [residual[int(j)] for j in row[1:] if int(j) != index]
                    neighbour_residuals.append(float(np.mean(values)) if values else np.nan)
                valid = ~np.isnan(neighbour_residuals)
                residual_correlation = float(np.corrcoef(residual[valid], np.asarray(neighbour_residuals)[valid])[0, 1]) if valid.sum() >= 2 else None
                spatial_rows.append({
                    "target": target,
                    "algorithm": algorithm,
                    "validation_records": len(with_metadata),
                    "k_nearest_residual_mean_correlation": residual_correlation,
                    "method": "Pearson correlation of point residual with mean of up to 10 nearest validation residuals",
                    "interpretation": "Descriptive spatial residual dependence; not a Moran-I estimate",
                })

    pd.DataFrame(residual_rows).to_csv(OUTPUT / "AGRIFUSION_BASELINE_RESIDUAL_SUMMARY.csv", index=False)
    pd.DataFrame(regional_rows).to_csv(OUTPUT / "AGRIFUSION_BASELINE_REGIONAL_RESULTS.csv", index=False)
    pd.DataFrame(spatial_rows).to_csv(OUTPUT / "AGRIFUSION_BASELINE_RESIDUAL_SPATIAL_CORRELATION.csv", index=False)

    chart_dir = OUTPUT / "charts"
    for target in ("ph_clean", "oc_pct_clean"):
        sub = validation_metrics[validation_metrics["target"] == target]
        algorithms = sub["algorithm"].tolist()
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=180)
        for ax, metric, title in zip(axes, ("mae", "rmse", "r2"), ("MAE", "RMSE", "R2")):
            ax.bar(algorithms, sub[metric].tolist())
            ax.set_title(f"{target}: Validation {title}")
            ax.set_ylabel(title)
            ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        png = chart_dir / f"{target}_baseline_comparison.png"
        svg = chart_dir / f"{target}_baseline_comparison.svg"
        fig.savefig(png)
        fig.savefig(svg)
        plt.close(fig)

    report = {
        "report_version": "1.0.0",
        "independent_test_touched": False,
        "validation_only": True,
        "residual_summary": residual_rows,
        "regional_and_modality_results": regional_rows,
        "spatial_residual_correlation": spatial_rows,
    }
    (OUTPUT / "AGRIFUSION_BASELINE_RESIDUAL_ANALYSIS.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
