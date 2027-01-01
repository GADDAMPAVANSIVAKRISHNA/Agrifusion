"""Phase 6 Step 4: Train 4 frozen optimized models, compare 8 models, run
spatial block-bootstrap comparisons, residual diagnostics, charts, and manifests.

Strictly preserves locked test partition (never loaded or predicted) and
preserves all 12 previous trained model artifacts unchanged.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from sklearn.metrics import mean_absolute_error

from model_development.hyperopt_search import (
    APPROVED_TARGETS,
    FUSED_DEFAULT,
    MASTER_DEFAULT,
    SCHEMA_DEFAULT,
    SEED,
    STEP4_OUTPUT_DEFAULT,
    build_rf_pipeline,
    build_xgb_regressor,
    load_train_and_validation_partitions,
    prepare_xgb_preprocessor_and_matrices,
    transform_with_xgb_preprocessor,
    verify_fold_spatial_isolation,
)
from model_development.metrics import regression_metrics

ROOT = Path(r"C:\OpenFarm\OpenFarm")
STEP1_OUT = ROOT / "services/api/model_development/phase6_step1_output"
STEP2_OUT = ROOT / "services/api/model_development/phase6_step2_output"
STEP3_OUT = ROOT / "services/api/model_development/phase6_step3_output"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def improvement_pct(orig: float, opt: float) -> float:
    return ((orig - opt) / orig) * 100.0 if orig != 0 else 0.0


def spatial_block_bootstrap_diff(
    df: pd.DataFrame,
    err_a: np.ndarray,
    err_b: np.ndarray,
    *,
    n_replicates: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Paired spatial block bootstrap of (err_a - err_b) over 50km EPSG:7755 blocks."""
    diff = np.asarray(err_a, dtype=float) - np.asarray(err_b, dtype=float)
    tmp = pd.DataFrame({"block": df["spatial_block_50km_id"].values, "diff": diff})
    blocks = [grp["diff"].to_numpy() for _, grp in tmp.groupby("block")]
    n_blocks = len(blocks)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_replicates, dtype=float)
    for r in range(n_replicates):
        idxs = rng.integers(0, n_blocks, size=n_blocks)
        sampled = np.concatenate([blocks[i] for i in idxs])
        boot_means[r] = float(np.mean(sampled))
    return {
        "observed_mean_diff": float(np.mean(diff)),
        "bootstrap_mean": float(np.mean(boot_means)),
        "p025": float(np.quantile(boot_means, 0.025)),
        "p05": float(np.quantile(boot_means, 0.05)),
        "p95": float(np.quantile(boot_means, 0.95)),
        "p975": float(np.quantile(boot_means, 0.975)),
        "n_blocks": int(n_blocks),
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "crosses_zero_90": bool(np.quantile(boot_means, 0.05) <= 0.0 <= np.quantile(boot_means, 0.95)),
        "crosses_zero_95": bool(np.quantile(boot_means, 0.025) <= 0.0 <= np.quantile(boot_means, 0.975)),
    }


def _block_residual_moran_i(df_with_res: pd.DataFrame) -> float | None:
    """Compute inverse-distance Moran's I across block mean residuals using k=8 nearest blocks."""
    if "latitude" not in df_with_res.columns or "longitude" not in df_with_res.columns:
        return None
    blk = (
        df_with_res.groupby("spatial_block_50km_id", as_index=False)
        .agg(lat=("latitude", "mean"), lon=("longitude", "mean"), r=("residual_predicted_minus_true", "mean"))
    )
    n = len(blk)
    if n < 10:
        return None
    coords = np.radians(blk[["lat", "lon"]].to_numpy(dtype=float))
    z = blk["r"].to_numpy(dtype=float) - float(blk["r"].mean())
    denom = float(np.sum(z * z))
    if denom <= 1e-12:
        return 0.0
    # Euclidean degree-scaled distance in km for fast weights matrix
    xy = blk[["lon", "lat"]].to_numpy(dtype=float) * np.array([102.0, 111.0])
    dmat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        nn = np.argsort(dmat[i])[1:9]
        dists = np.maximum(dmat[i, nn], 1.0)
        W[i, nn] = 1.0 / dists
    s0 = float(np.sum(W))
    if s0 <= 0:
        return None
    num = float(z @ W @ z)
    return float((n / s0) * (num / denom))


def _load_step1_to_3_metrics() -> dict[str, dict[str, dict[str, float]]]:
    """Load untouched validation metrics from Step 1, Step 2, and Step 3 CSVs."""
    b_df = pd.read_csv(ROOT / "AGRIFUSION_BASELINE_METRICS.csv")
    rf_df = pd.read_csv(ROOT / "AGRIFUSION_RANDOM_FOREST_METRICS.csv")
    x_df = pd.read_csv(ROOT / "AGRIFUSION_XGBOOST_METRICS.csv")
    out: dict[str, dict[str, dict[str, float]]] = {"ph_clean": {}, "oc_pct_clean": {}}
    for _, r in b_df.iterrows():
        out[r["target"]][f"{r['algorithm']}"] = {
            "mae": float(r["mae"]),
            "rmse": float(r["rmse"]),
            "r2": float(r["r2"]),
            "bias": float(r["mean_bias_pred_minus_true"]),
            "median_ae": float(r["median_absolute_error"]),
        }
    for _, r in rf_df.iterrows():
        out[r["target"]]["untuned_random_forest"] = {
            "mae": float(r["mae"]),
            "rmse": float(r["rmse"]),
            "r2": float(r["r2"]),
            "bias": float(r["mean_bias_pred_minus_true"]),
            "median_ae": float(r["median_absolute_error"]),
        }
    for _, r in x_df.iterrows():
        out[r["target"]]["untuned_xgboost"] = {
            "mae": float(r["mae"]),
            "rmse": float(r["rmse"]),
            "r2": float(r["r2"]),
            "bias": float(r["mean_bias_pred_minus_true"]),
            "median_ae": float(r["median_absolute_error"]),
        }
    return out


def _fit_oof_for_selected(
    train_df: pd.DataFrame,
    predictors: list[str],
    target: str,
    algorithm: str,
    params: dict[str, Any],
    *,
    n_jobs: int = 8,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Refit selected config across the 5 spatial folds cleanly to capture OOF predictions."""
    folds = sorted(train_df["cv_fold"].dropna().astype(int).unique().tolist())
    oof_rows_df = []
    cv_summary_rows = []
    all_true, all_pred = [], []

    for f in folds:
        f_tr = train_df.loc[train_df["cv_fold"] != f]
        f_va = train_df.loc[train_df["cv_fold"] == f]
        verify_fold_spatial_isolation(f_tr, f_va)
        if algorithm == "random_forest":
            pipe, _, _, _ = build_rf_pipeline(predictors, f_tr, params, n_jobs=n_jobs, seed=SEED)
            pipe.fit(f_tr[predictors], f_tr[target])
            pred = pipe.predict(f_va[predictors])
            del pipe
        else:
            _, (X_tr, X_va), _, _ = prepare_xgb_preprocessor_and_matrices(predictors, f_tr, [f_tr, f_va])
            m = build_xgb_regressor(params, n_jobs=n_jobs, seed=SEED)
            m.fit(X_tr, f_tr[target])
            pred = m.predict(X_va)
            del m, X_tr, X_va

        true = f_va[target].to_numpy(dtype=float)
        met = regression_metrics(true, pred)
        met.update({
            "target": target,
            "algorithm": f"optimized_{algorithm}",
            "fold": int(f),
            "train_records": int(len(f_tr)),
            "validation_records": int(len(f_va)),
            "predictor_count": len(predictors),
            "split": "spatial_cv_fold",
        })
        cv_summary_rows.append(met)
        all_true.extend(true.tolist())
        all_pred.extend(np.asarray(pred, dtype=float).tolist())
        oof_rows_df.append(pd.DataFrame({
            "sample_uid": f_va["sample_uid"].astype(str).tolist(),
            "target": target,
            "target_value": true,
            "predicted_value": np.asarray(pred, dtype=float),
            "residual_predicted_minus_true": np.asarray(pred, dtype=float) - true,
            "algorithm": f"optimized_{algorithm}",
            "cv_fold": int(f),
            "split": "spatial_cv_out_of_fold",
        }))
        gc.collect()

    pooled = regression_metrics(all_true, all_pred)
    pooled.update({
        "target": target,
        "algorithm": f"optimized_{algorithm}",
        "fold": np.nan,
        "train_records": int(len(train_df)),
        "validation_records": int(len(all_true)),
        "predictor_count": len(predictors),
        "split": "spatial_cv_out_of_fold_tuning_estimate",
        "cv_mae_mean": float(np.mean([r["mae"] for r in cv_summary_rows])),
        "cv_rmse_mean": float(np.mean([r["rmse"] for r in cv_summary_rows])),
        "cv_r2_mean": float(np.mean([r["r2"] for r in cv_summary_rows])),
        "cv_bias_mean": float(np.mean([r["mean_bias_pred_minus_true"] for r in cv_summary_rows])),
        "cv_mae_std": float(np.std([r["mae"] for r in cv_summary_rows], ddof=0)),
        "cv_rmse_std": float(np.std([r["rmse"] for r in cv_summary_rows], ddof=0)),
        "cv_r2_std": float(np.std([r["r2"] for r in cv_summary_rows], ddof=0)),
    })
    cv_summary_rows.append(pooled)
    return cv_summary_rows, pd.concat(oof_rows_df, ignore_index=True)


def generate_all_charts(
    *,
    ckpt_df: pd.DataFrame,
    best_json: dict[str, Any],
    eight_model_df: pd.DataFrame,
    opt_cv_df: pd.DataFrame,
    opt_val_preds: dict[tuple[str, str], pd.DataFrame],
    opt_metrics_df: pd.DataFrame,
    paired_rows: list[dict[str, Any]],
    chart_dir: Path,
) -> list[dict[str, str]]:
    """Create research-quality PNG + SVG charts for all Step 4 analyses."""
    chart_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, str]] = []

    def _save(fig: plt.Figure, stem: str) -> None:
        fig.tight_layout()
        png = chart_dir / f"{stem}.png"
        svg = chart_dir / f"{stem}.svg"
        fig.savefig(png, dpi=180)
        fig.savefig(svg)
        plt.close(fig)
        generated.append({"name": stem, "png": str(png.relative_to(ROOT)), "svg": str(svg.relative_to(ROOT))})

    # 1. Search Convergence & Candidate Distribution (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=180)
    for ax, (target, algo) in zip(
        axes.flat,
        [("ph_clean", "random_forest"), ("ph_clean", "xgboost"), ("oc_pct_clean", "random_forest"), ("oc_pct_clean", "xgboost")],
    ):
        sub = ckpt_df[(ckpt_df["target"] == target) & (ckpt_df["algorithm"] == algo) & (ckpt_df["status"] == "success")].sort_values("candidate_index")
        if not sub.empty:
            cum_best = np.minimum.accumulate(sub["mean_fold_mae"].to_numpy())
            ax.plot(sub["candidate_index"], sub["mean_fold_mae"], "o-", alpha=0.55, label="Candidate Tuning CV MAE")
            ax.plot(sub["candidate_index"], cum_best, "r--", linewidth=2, label="Running Best Tuning CV MAE")
            ax.axhline(float(sub[sub["candidate_index"] == 0]["mean_fold_mae"].iloc[0]), color="gray", linestyle=":", label="Untuned Ref (Idx 0)")
            ax.set_title(f"{target} | {algo} (5-Fold Spatial CV Tuning)")
            ax.set_xlabel("Candidate Index")
            ax.set_ylabel(f"Mean Fold MAE ({APPROVED_TARGETS[target]})")
            ax.legend(fontsize=8)
    _save(fig, "search_convergence_tuning_cv")

    # 2. Candidate MAE Distributions & Top Candidates
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
    for ax, target in zip(axes, ("ph_clean", "oc_pct_clean")):
        rf_maes = ckpt_df[(ckpt_df["target"] == target) & (ckpt_df["algorithm"] == "random_forest") & (ckpt_df["status"] == "success")]["mean_fold_mae"]
        xg_maes = ckpt_df[(ckpt_df["target"] == target) & (ckpt_df["algorithm"] == "xgboost") & (ckpt_df["status"] == "success")]["mean_fold_mae"]
        ax.boxplot([rf_maes, xg_maes], tick_labels=["Random Forest (20)", "XGBoost (20)"])
        ax.set_title(f"{target}: Candidate Tuning MAE Distribution (Train CV)")
        ax.set_ylabel(f"Mean Spatial CV MAE ({APPROVED_TARGETS[target]})")
    _save(fig, "candidate_mae_distributions")

    # Top 8 candidates per target-algo
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=180)
    for ax, (target, algo) in zip(
        axes.flat,
        [("ph_clean", "random_forest"), ("ph_clean", "xgboost"), ("oc_pct_clean", "random_forest"), ("oc_pct_clean", "xgboost")],
    ):
        top = ckpt_df[(ckpt_df["target"] == target) & (ckpt_df["algorithm"] == algo) & (ckpt_df["status"] == "success")].sort_values("mean_fold_mae").head(8)
        labels = [f"cand_{int(i)}" + ("*" if int(i) == 0 else "") for i in top["candidate_index"]]
        ax.barh(labels[::-1], top["mean_fold_mae"].to_numpy()[::-1], xerr=top["fold_mae_std"].to_numpy()[::-1], capsize=3)
        ax.set_title(f"Top 8 Candidates: {target} | {algo} (*=Untuned)")
        ax.set_xlabel("Tuning CV MAE +/- SD")
    _save(fig, "top_candidate_configurations")

    # 3. Eight-Model Validation Comparison (MAE, RMSE, R2) + Opt vs Untuned
    for target in ("ph_clean", "oc_pct_clean"):
        sub = eight_model_df[eight_model_df["target"] == target]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=180)
        for ax, mcol, title in zip(axes, ("mae", "rmse", "r2"), ("Validation MAE", "Validation RMSE", "Validation R2")):
            bars = ax.bar(sub["algorithm_label"], sub[mcol])
            ax.set_title(f"{target}: 8-Model {title} (n=1,500)")
            ax.tick_params(axis="x", rotation=32)
            for b in bars[-2:]:
                b.set_hatch("//")
        _save(fig, f"{target}_eight_model_comparison")

        # Opt vs Untuned direct 4-bar comparison
        sub4 = sub[sub["algorithm"].isin(["untuned_random_forest", "optimized_random_forest", "untuned_xgboost", "optimized_xgboost"])]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=180)
        for ax, mcol, title in zip(axes, ("mae", "rmse", "r2"), ("MAE", "RMSE", "R2")):
            ax.bar(sub4["algorithm_label"], sub4[mcol])
            ax.set_title(f"{target}: Untuned vs Optimized {title} (Validation)")
            ax.tick_params(axis="x", rotation=20)
        _save(fig, f"{target}_untuned_vs_optimized")

    # 4. Spatial CV Fold Performance (4 optimized models across folds 0..4)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
    for ax, target in zip(axes, ("ph_clean", "oc_pct_clean")):
        for algo, lbl in (("optimized_random_forest", "Optimized RF"), ("optimized_xgboost", "Optimized XGB")):
            fsub = opt_cv_df[(opt_cv_df["target"] == target) & (opt_cv_df["algorithm"] == algo) & (opt_cv_df["fold"].notna())].sort_values("fold")
            ax.plot(fsub["fold"], fsub["mae"], "o-", label=lbl)
        ax.set_title(f"{target}: 5-Fold Spatial CV Tuning MAE by Fold")
        ax.set_xlabel("Spatial CV Fold")
        ax.set_ylabel(f"MAE ({APPROVED_TARGETS[target]})")
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.legend()
    _save(fig, "spatial_cv_fold_performance")

    # 5. Actual vs Predicted & Residual Distributions (External Validation)
    for (target, algo), vdf in opt_val_preds.items():
        yt = vdf["target_value"].to_numpy()
        yp = vdf["predicted_value"].to_numpy()
        res = yp - yt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=180)
        axes[0].scatter(yt, yp, s=12, alpha=0.45)
        lo, hi = min(float(np.min(yt)), float(np.min(yp))), max(float(np.max(yt)), float(np.max(yp)))
        axes[0].plot([lo, hi], [lo, hi], "k--", lw=1)
        axes[0].set_title(f"Optimized {algo} ({target}): Actual vs Predicted - Validation")
        axes[0].set_xlabel(f"Actual ({APPROVED_TARGETS[target]})")
        axes[0].set_ylabel(f"Predicted ({APPROVED_TARGETS[target]})")
        axes[1].hist(res, bins=40)
        axes[1].axvline(0.0, color="k", linestyle="--")
        axes[1].set_title(f"Optimized {algo} ({target}): Residuals - Validation")
        axes[1].set_xlabel(f"Residual Pred - True ({APPROVED_TARGETS[target]})")
        axes[1].set_ylabel("Count")
        _save(fig, f"{target}_{algo}_optimized_val_diagnostics")

    # 6. Training vs Validation Error Gaps (4 optimized models)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=180)
    labels = [f"{r['target']}\n{r['algorithm'].replace('optimized_', 'Opt ')}" for _, r in opt_metrics_df.iterrows()]
    x = np.arange(len(labels))
    w = 0.27
    ax.bar(x - w, opt_metrics_df["train_mae"], width=w, label="Train MAE (7,000)")
    ax.bar(x, opt_metrics_df["tuning_cv_mean_mae"], width=w, label="Tuning CV MAE (OOF)")
    ax.bar(x + w, opt_metrics_df["mae"], width=w, label="Validation MAE (1,500)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MAE (Target Units)")
    ax.set_title("Overfitting Check: Train vs Tuning CV vs External Validation MAE")
    ax.legend()
    _save(fig, "train_cv_validation_mae_gaps")

    # 7. Paired Block Bootstrap Confidence Intervals
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=180)
    for ax, target in zip(axes, ("ph_clean", "oc_pct_clean")):
        psub = [r for r in paired_rows if r["target"] == target]
        ylabs = [r["comparison_label"] for r in psub]
        means = [r["observed_mae_diff_a_minus_b"] for r in psub]
        lo95 = [r["observed_mae_diff_a_minus_b"] - r["bootstrap_p025"] for r in psub]
        hi95 = [r["bootstrap_p975"] - r["observed_mae_diff_a_minus_b"] for r in psub]
        ax.errorbar(means, np.arange(len(psub)), xerr=[lo95, hi95], fmt="o", capsize=4)
        ax.axvline(0.0, color="r", linestyle="--")
        ax.set_yticks(np.arange(len(psub)))
        ax.set_yticklabels(ylabs, fontsize=8)
        ax.set_title(f"{target}: Paired MAE Diff (A - B) 95% Block-Bootstrap CI")
        ax.set_xlabel(f"MAE Diff ({APPROVED_TARGETS[target]})")
    _save(fig, "paired_block_bootstrap_cis")

    # 8. Performance vs Computational Cost (CV Runtime vs Tuning MAE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
    for ax, target in zip(axes, ("ph_clean", "oc_pct_clean")):
        for algo, mk in (("random_forest", "o"), ("xgboost", "^")):
            sub = ckpt_df[(ckpt_df["target"] == target) & (ckpt_df["algorithm"] == algo) & (ckpt_df["status"] == "success")]
            ax.scatter(sub["runtime_seconds"], sub["mean_fold_mae"], marker=mk, alpha=0.75, label=algo)
        ax.set_title(f"{target}: 5-Fold Search Cost vs Tuning CV MAE")
        ax.set_xlabel("5-Fold Search Runtime (s)")
        ax.set_ylabel(f"Mean Fold MAE ({APPROVED_TARGETS[target]})")
        ax.legend()
    _save(fig, "performance_vs_compute_cost")

    return generated


def main() -> None:
    out = STEP4_OUTPUT_DEFAULT
    out.mkdir(parents=True, exist_ok=True)
    best_json = json.loads((ROOT / "AGRIFUSION_BEST_HYPERPARAMETERS.json").read_text(encoding="utf-8"))
    ckpt_df = pd.read_csv(out / "search_results_checkpoint.csv")

    # Export ranked RF and XGBoost search tables cleanly to workspace root
    rf_search = ckpt_df[ckpt_df["algorithm"] == "random_forest"].sort_values(["target", "mean_fold_mae", "runtime_seconds"]).copy()
    xgb_search = ckpt_df[ckpt_df["algorithm"] == "xgboost"].sort_values(["target", "mean_fold_mae", "runtime_seconds"]).copy()
    rf_search.to_csv(ROOT / "AGRIFUSION_RANDOM_FOREST_SEARCH_RESULTS.csv", index=False)
    xgb_search.to_csv(ROOT / "AGRIFUSION_XGBOOST_SEARCH_RESULTS.csv", index=False)

    opt_metrics_rows: list[dict[str, Any]] = []
    opt_cv_frames: list[pd.DataFrame] = []
    opt_val_preds: dict[tuple[str, str], pd.DataFrame] = {}
    artifact_rows: list[dict[str, Any]] = []
    experiment_rows: list[dict[str, Any]] = []
    residual_details: list[dict[str, Any]] = []

    fused = pq.read_table(FUSED_DEFAULT).to_pandas()
    master = pq.read_table(MASTER_DEFAULT).to_pandas()
    val_meta = master[["sample_uid", "spatial_block_50km_id", "location_group_id", "state_name", "agroclimatic_region", "completeness_tier", "latitude", "longitude"]].merge(
        fused[["sample_uid", "sampling_season"]] if "sampling_season" in fused.columns else fused[["sample_uid"]],
        on="sample_uid",
        how="left",
    )

    proc = psutil.Process()
    for target, unit in APPROVED_TARGETS.items():
        train_df, val_df, predictors = load_train_and_validation_partitions(target)
        assert len(train_df) == 7000 and len(val_df) == 1500
        # Explicitly verify validation & train remain disjoint in sample_uid and spatial blocks
        assert len(set(train_df["sample_uid"]) & set(val_df["sample_uid"])) == 0
        assert len(set(train_df["spatial_block_50km_id"]) & set(val_df["spatial_block_50km_id"])) == 0

        for algo in ("random_forest", "xgboost"):
            sel = best_json["selections"][f"{target}|{algo}"]
            params = sel["best_parameters"]

            # 1. Recompute clean OOF predictions for the frozen selected candidate
            cv_rows, oof_df = _fit_oof_for_selected(train_df, predictors, target, algo, params, n_jobs=8)
            opt_cv_frames.append(pd.DataFrame(cv_rows))
            oof_path = out / f"{target}_{algo}_optimized_oof_predictions.parquet"
            pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")

            # 2. Fit frozen selected configuration on ALL 7,000 training records (training preprocessing ONLY)
            t0 = time.perf_counter()
            if algo == "random_forest":
                model, num_c, cat_c, dropped = build_rf_pipeline(predictors, train_df, params, n_jobs=8, seed=SEED)
                model.fit(train_df[predictors], train_df[target])
                train_time = time.perf_counter() - t0
                tp0 = time.perf_counter()
                val_pred = model.predict(val_df[predictors])
                pred_time = time.perf_counter() - tp0
                train_pred = model.predict(train_df[predictors])

                model_path = out / f"{target}_random_forest_optimized_model.joblib"
                prep_path = out / f"{target}_random_forest_optimized_preprocessor.joblib"
                joblib.dump(model, model_path, compress=3)
                joblib.dump(model.named_steps["preprocessor"], prep_path, compress=3)

                reloaded = joblib.load(model_path)
                reload_err = float(np.max(np.abs(reloaded.predict(val_df[predictors]) - val_pred)))
                transformed_cols = len(model.named_steps["preprocessor"].get_feature_names_out())
                del model, reloaded
            else:
                prep_bundle, (X_tr, X_va), feat_names, dropped = prepare_xgb_preprocessor_and_matrices(
                    predictors, train_df, [train_df, val_df]
                )
                model = build_xgb_regressor(params, n_jobs=8, seed=SEED)
                model.fit(X_tr, train_df[target])
                train_time = time.perf_counter() - t0
                tp0 = time.perf_counter()
                val_pred = model.predict(X_va)
                pred_time = time.perf_counter() - tp0
                train_pred = model.predict(X_tr)

                model_path = out / f"{target}_xgboost_optimized_model.json"
                prep_path = out / f"{target}_xgboost_optimized_preprocessor.joblib"
                model.save_model(model_path)
                joblib.dump(prep_bundle, prep_path, compress=3)

                reloaded_m = xgb.XGBRegressor()
                reloaded_m.load_model(model_path)
                reloaded_prep = joblib.load(prep_path)
                X_va_rel = transform_with_xgb_preprocessor(reloaded_prep, val_df)
                reload_err = float(np.max(np.abs(reloaded_m.predict(X_va_rel) - val_pred)))
                transformed_cols = len(feat_names)
                del model, reloaded_m, X_tr, X_va, X_va_rel

            gc.collect()
            val_true = val_df[target].to_numpy(dtype=float)
            tr_true = train_df[target].to_numpy(dtype=float)
            vmet = regression_metrics(val_true, val_pred)
            tmet = regression_metrics(tr_true, train_pred)

            vframe = pd.DataFrame({
                "sample_uid": val_df["sample_uid"].astype(str).tolist(),
                "target": target,
                "target_value": val_true,
                "predicted_value": np.asarray(val_pred, dtype=float),
                "residual_predicted_minus_true": np.asarray(val_pred, dtype=float) - val_true,
                "algorithm": f"optimized_{algo}",
                "split": "validation",
            })
            vpath = out / f"{target}_{algo}_optimized_validation_predictions.parquet"
            pq.write_table(pa.Table.from_pandas(vframe, preserve_index=False), vpath, compression="zstd")
            opt_val_preds[(target, algo)] = vframe

            trframe = pd.DataFrame({
                "sample_uid": train_df["sample_uid"].astype(str).tolist(),
                "target": target,
                "target_value": tr_true,
                "predicted_value": np.asarray(train_pred, dtype=float),
                "residual_predicted_minus_true": np.asarray(train_pred, dtype=float) - tr_true,
                "algorithm": f"optimized_{algo}",
                "split": "train_diagnostic",
            })
            pq.write_table(
                pa.Table.from_pandas(trframe, preserve_index=False),
                out / f"{target}_{algo}_optimized_train_diagnostic_predictions.parquet",
                compression="zstd",
            )

            opt_metrics_rows.append({
                "target": target,
                "unit": unit,
                "algorithm": f"optimized_{algo}",
                "split": "validation",
                "train_records": int(len(train_df)),
                "validation_records": int(len(val_df)),
                "predictor_count": len(predictors),
                "transformed_feature_count": int(transformed_cols),
                "dropped_constant_predictors": len(dropped),
                "mae": vmet["mae"],
                "rmse": vmet["rmse"],
                "r2": vmet["r2"],
                "mean_bias_pred_minus_true": vmet["mean_bias_pred_minus_true"],
                "median_absolute_error": vmet["median_absolute_error"],
                "tuning_cv_mean_mae": float(sel["best_mean_fold_mae"]),
                "tuning_cv_pooled_mae": float(sel["best_pooled_mae"]),
                "tuning_cv_mean_rmse": float(sel["best_mean_fold_rmse"]),
                "tuning_cv_mean_r2": float(sel["best_mean_fold_r2"]),
                "tuning_cv_fold_mae_std": float(sel["best_fold_mae_std"]),
                "train_mae": tmet["mae"],
                "train_rmse": tmet["rmse"],
                "train_r2": tmet["r2"],
                "training_seconds": float(train_time),
                "prediction_seconds": float(pred_time),
                "artifact_bytes": int(model_path.stat().st_size),
                "reload_max_abs_diff": float(reload_err),
                "selected_candidate_index": int(sel["best_candidate_index"]),
                "selected_same_as_untuned_ref": bool(sel["selected_same_as_untuned_ref"]),
            })

            artifact_rows.append({
                "target": target,
                "target_unit": unit,
                "algorithm": f"optimized_{algo}",
                "dataset_version": "1.0.0",
                "split_version": "1.0.0",
                "predictor_schema_version": "6.0.0",
                "search_id": "phase6_step4_spatial_cv_search_v1",
                "selection_objective": "lowest 5-fold spatial CV MAE (training partition only)",
                "selected_hyperparameters": params,
                "preprocessing_fit_scope": "7,000-row training partition only",
                "random_seed": SEED,
                "dependencies": {
                    "python": platform.python_version(),
                    "scikit_learn": sklearn.__version__,
                    "xgboost": xgb.__version__,
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "pyarrow": pa.__version__,
                    "scipy": scipy.__version__,
                    "joblib": joblib.__version__,
                },
                "training_runtime_seconds": float(train_time),
                "model_artifact_path": str(model_path.relative_to(ROOT)),
                "model_artifact_bytes": int(model_path.stat().st_size),
                "model_artifact_sha256": sha256(model_path),
                "preprocessor_artifact_path": str(prep_path.relative_to(ROOT)),
                "preprocessor_artifact_bytes": int(prep_path.stat().st_size),
                "preprocessor_artifact_sha256": sha256(prep_path),
                "reload_max_abs_diff": float(reload_err),
            })

            # Residual breakdowns (complete vs partial, OC high/low tails, Moran's I)
            vmeta = vframe.merge(val_meta, on="sample_uid", how="left", validate="one_to_one")
            comp = vmeta[vmeta["completeness_tier"] == "complete_all_5"]
            part = vmeta[vmeta["completeness_tier"] != "complete_all_5"]
            moran_i = _block_residual_moran_i(vmeta)
            r_entry: dict[str, Any] = {
                "target": target,
                "algorithm": f"optimized_{algo}",
                "val_mae": vmet["mae"],
                "complete_count": int(len(comp)),
                "complete_mae": float(mean_absolute_error(comp["target_value"], comp["predicted_value"])) if len(comp) else None,
                "partial_count": int(len(part)),
                "partial_mae": float(mean_absolute_error(part["target_value"], part["predicted_value"])) if len(part) else None,
                "moran_i_50km_blocks": moran_i,
                "state_top5_worst_mae": {
                    str(k): round(float(mean_absolute_error(g["target_value"], g["predicted_value"])), 4)
                    for k, g in sorted(
                        vmeta.groupby("state_name"),
                        key=lambda kv: mean_absolute_error(kv[1]["target_value"], kv[1]["predicted_value"]),
                        reverse=True,
                    )[:5]
                },
            }
            if target == "oc_pct_clean":
                low_oc = vmeta[vmeta["target_value"] <= 0.30]
                high_oc = vmeta[vmeta["target_value"] >= 1.00]
                r_entry["low_oc_le_0_3_count"] = int(len(low_oc))
                r_entry["low_oc_le_0_3_bias"] = float(low_oc["residual_predicted_minus_true"].mean()) if len(low_oc) else None
                r_entry["high_oc_ge_1_0_count"] = int(len(high_oc))
                r_entry["high_oc_ge_1_0_bias"] = float(high_oc["residual_predicted_minus_true"].mean()) if len(high_oc) else None
            else:
                acid = vmeta[vmeta["target_value"] < 5.5]
                alk = vmeta[vmeta["target_value"] > 8.0]
                r_entry["acidic_ph_lt_5_5_count"] = int(len(acid))
                r_entry["acidic_ph_lt_5_5_bias"] = float(acid["residual_predicted_minus_true"].mean()) if len(acid) else None
                r_entry["alkaline_ph_gt_8_0_count"] = int(len(alk))
                r_entry["alkaline_ph_gt_8_0_bias"] = float(alk["residual_predicted_minus_true"].mean()) if len(alk) else None
            residual_details.append(r_entry)

            experiment_rows.append({
                "experiment_id": f"phase6_step4_{target}_{algo}_optimized",
                "target": target,
                "algorithm": f"optimized_{algo}",
                "search_id": "phase6_step4_spatial_cv_search_v1",
                "selected_hyperparameters": params,
                "tuning_cv_mean_mae": float(sel["best_mean_fold_mae"]),
                "validation_metrics": vmet,
                "training_diagnostics": tmet,
                "training_seconds": float(train_time),
                "artifact_path": str(model_path.relative_to(ROOT)),
                "artifact_sha256": sha256(model_path),
            })

    opt_metrics_df = pd.DataFrame(opt_metrics_rows)
    opt_metrics_df.to_csv(ROOT / "AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv", index=False)
    opt_metrics_df.to_csv(out / "AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv", index=False)

    opt_cv_df = pd.concat(opt_cv_frames, ignore_index=True)
    opt_cv_df.to_csv(ROOT / "AGRIFUSION_OPTIMIZATION_CV_RESULTS.csv", index=False)
    opt_cv_df.to_csv(out / "AGRIFUSION_OPTIMIZATION_CV_RESULTS.csv", index=False)

    # 3. Eight-model aligned comparison table
    prev = _load_step1_to_3_metrics()
    label_map = [
        ("mean", "Mean Baseline"),
        ("median", "Median Baseline"),
        ("linear", "Linear Regression"),
        ("ridge", "Ridge Regression"),
        ("untuned_random_forest", "Untuned RF"),
        ("untuned_xgboost", "Untuned XGBoost"),
        ("optimized_random_forest", "Optimized RF"),
        ("optimized_xgboost", "Optimized XGBoost"),
    ]
    eight_rows = []
    for target in ("ph_clean", "oc_pct_clean"):
        opt_rf = opt_metrics_df[(opt_metrics_df["target"] == target) & (opt_metrics_df["algorithm"] == "optimized_random_forest")].iloc[0]
        opt_xg = opt_metrics_df[(opt_metrics_df["target"] == target) & (opt_metrics_df["algorithm"] == "optimized_xgboost")].iloc[0]
        m_dict = dict(prev[target])
        m_dict["optimized_random_forest"] = {
            "mae": float(opt_rf["mae"]), "rmse": float(opt_rf["rmse"]), "r2": float(opt_rf["r2"]),
            "bias": float(opt_rf["mean_bias_pred_minus_true"]), "median_ae": float(opt_rf["median_absolute_error"]),
        }
        m_dict["optimized_xgboost"] = {
            "mae": float(opt_xg["mae"]), "rmse": float(opt_xg["rmse"]), "r2": float(opt_xg["r2"]),
            "bias": float(opt_xg["mean_bias_pred_minus_true"]), "median_ae": float(opt_xg["median_absolute_error"]),
        }
        for key, lbl in label_map:
            row = {"target": target, "unit": APPROVED_TARGETS[target], "algorithm": key, "algorithm_label": lbl, **m_dict[key]}
            eight_rows.append(row)
    eight_df = pd.DataFrame(eight_rows)
    eight_df.to_csv(out / "AGRIFUSION_EIGHT_MODEL_COMPARISON.csv", index=False)

    # 4. Paired spatial block-bootstrap comparisons on identical 1,500 validation sample_uids
    paired_rows = []
    for target in ("ph_clean", "oc_pct_clean"):
        rf_un = pq.read_table(STEP2_OUT / f"{target}_random_forest_validation_predictions.parquet").to_pandas()[["sample_uid", "target_value", "residual_predicted_minus_true"]].rename(columns={"residual_predicted_minus_true": "res_rf_un"})
        xg_un = pq.read_table(STEP3_OUT / f"{target}_xgboost_validation_predictions.parquet").to_pandas()[["sample_uid", "residual_predicted_minus_true"]].rename(columns={"residual_predicted_minus_true": "res_xg_un"})
        rf_op = opt_val_preds[(target, "random_forest")][["sample_uid", "residual_predicted_minus_true"]].rename(columns={"residual_predicted_minus_true": "res_rf_op"})
        xg_op = opt_val_preds[(target, "xgboost")][["sample_uid", "residual_predicted_minus_true"]].rename(columns={"residual_predicted_minus_true": "res_xg_op"})
        simp_name = "ridge" if target == "ph_clean" else "median"
        sb_df = pq.read_table(STEP1_OUT / f"{target}_{simp_name}_validation_predictions.parquet").to_pandas()[["sample_uid", "residual_predicted_minus_true"]].rename(columns={"residual_predicted_minus_true": "res_simp"})

        m = rf_un.merge(xg_un, on="sample_uid", validate="one_to_one").merge(rf_op, on="sample_uid", validate="one_to_one").merge(xg_op, on="sample_uid", validate="one_to_one").merge(sb_df, on="sample_uid", validate="one_to_one")
        m = m.merge(val_meta[["sample_uid", "spatial_block_50km_id"]], on="sample_uid", how="left", validate="one_to_one")
        assert len(m) == 1500

        # Strongest optimized model vs simple baseline
        mae_rf_op = float(np.mean(np.abs(m["res_rf_op"])))
        mae_xg_op = float(np.mean(np.abs(m["res_xg_op"])))
        best_op_col = "res_rf_op" if mae_rf_op <= mae_xg_op else "res_xg_op"
        best_op_lbl = "Opt RF" if mae_rf_op <= mae_xg_op else "Opt XGB"

        comparisons = [
            ("Opt RF - Untuned RF", m["res_rf_op"].to_numpy(), m["res_rf_un"].to_numpy()),
            ("Opt XGB - Untuned XGB", m["res_xg_op"].to_numpy(), m["res_xg_un"].to_numpy()),
            ("Opt XGB - Opt RF", m["res_xg_op"].to_numpy(), m["res_rf_op"].to_numpy()),
            (f"{best_op_lbl} - {simp_name.title()}", m[best_op_col].to_numpy(), m["res_simp"].to_numpy()),
        ]
        for cname, ra, rb in comparisons:
            ae_a, ae_b = np.abs(ra), np.abs(rb)
            se_a, se_b = ra ** 2, rb ** 2
            boot_ae = spatial_block_bootstrap_diff(m, ae_a, ae_b, n_replicates=1000, seed=SEED)
            boot_se = spatial_block_bootstrap_diff(m, se_a, se_b, n_replicates=1000, seed=SEED)
            paired_rows.append({
                "target": target,
                "comparison_label": cname,
                "records": len(m),
                "a_lower_ae_wins": int(np.sum(ae_a < ae_b)),
                "b_lower_ae_wins": int(np.sum(ae_b < ae_a)),
                "ties": int(np.sum(ae_a == ae_b)),
                "observed_mae_diff_a_minus_b": boot_ae["observed_mean_diff"],
                "bootstrap_mae_mean": boot_ae["bootstrap_mean"],
                "bootstrap_p025": boot_ae["p025"],
                "bootstrap_p05": boot_ae["p05"],
                "bootstrap_p95": boot_ae["p95"],
                "bootstrap_p975": boot_ae["p975"],
                "mae_ci90_crosses_zero": boot_ae["crosses_zero_90"],
                "mae_ci95_crosses_zero": boot_ae["crosses_zero_95"],
                "observed_mse_diff_a_minus_b": boot_se["observed_mean_diff"],
                "mse_ci95_lo": boot_se["p025"],
                "mse_ci95_hi": boot_se["p975"],
                "mse_ci95_crosses_zero": boot_se["crosses_zero_95"],
                "n_spatial_blocks": boot_ae["n_blocks"],
                "n_bootstrap_replicates": boot_ae["n_replicates"],
                "seed": SEED,
            })

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out / "AGRIFUSION_OPTIMIZATION_PAIRED_STATISTICS.csv", index=False)

    # 5. Charts
    charts_info = generate_all_charts(
        ckpt_df=ckpt_df,
        best_json=best_json,
        eight_model_df=eight_df,
        opt_cv_df=opt_cv_df,
        opt_val_preds=opt_val_preds,
        opt_metrics_df=opt_metrics_df,
        paired_rows=paired_rows,
        chart_dir=out / "charts",
    )

    # 6. Manifests + Checksums + Reproducibility
    (ROOT / "AGRIFUSION_OPTIMIZED_MODEL_ARTIFACT_MANIFEST.json").write_text(json.dumps({
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "independent_test_locked": True,
        "test_predictions_generated": False,
        "test_metrics_generated": False,
        "artifacts": artifact_rows,
    }, indent=2), encoding="utf-8")

    (ROOT / "AGRIFUSION_OPTIMIZATION_EXPERIMENT_MANIFEST.json").write_text(json.dumps({
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "search_config_path": "AGRIFUSION_HYPERPARAMETER_SEARCH_CONFIG.json",
        "candidates_total": int(len(ckpt_df)),
        "candidates_succeeded": int((ckpt_df["status"] == "success").sum()),
        "candidates_failed": int((ckpt_df["status"] != "success").sum()),
        "experiments": experiment_rows,
        "residual_diagnostics": residual_details,
        "charts": charts_info,
        "independent_test_locked": True,
    }, indent=2), encoding="utf-8")

    # Provenance + SHA-256 Checksums covering Step 4 deliverables (excluding self-hash cycle)
    prov = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 6 Step 4",
        "source_dataset": str(FUSED_DEFAULT.relative_to(ROOT)),
        "source_dataset_sha256": sha256(FUSED_DEFAULT),
        "master_split_manifest": str(MASTER_DEFAULT.relative_to(ROOT)),
        "master_split_manifest_sha256": sha256(MASTER_DEFAULT),
        "predictor_schema_sha256": sha256(SCHEMA_DEFAULT),
        "independent_test_locked": True,
        "previous_step1_2_3_models_untouched": True,
    }
    (ROOT / "AGRIFUSION_OPTIMIZATION_PROVENANCE_MANIFEST.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    checksums: dict[str, Any] = {}
    check_paths = sorted(list(out.rglob("*")))
    for p in check_paths:
        if p.is_file() and p.name != "AGRIFUSION_OPTIMIZATION_CHECKSUMS.json":
            checksums[str(p.relative_to(ROOT)).replace("\\", "/")] = {"bytes": int(p.stat().st_size), "sha256": sha256(p)}
    for root_name in (
        "AGRIFUSION_HYPERPARAMETER_SEARCH_CONFIG.json",
        "AGRIFUSION_RANDOM_FOREST_SEARCH_RESULTS.csv",
        "AGRIFUSION_XGBOOST_SEARCH_RESULTS.csv",
        "AGRIFUSION_OPTIMIZATION_CV_RESULTS.csv",
        "AGRIFUSION_BEST_HYPERPARAMETERS.json",
        "AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv",
        "AGRIFUSION_OPTIMIZATION_EXPERIMENT_MANIFEST.json",
        "AGRIFUSION_OPTIMIZED_MODEL_ARTIFACT_MANIFEST.json",
        "AGRIFUSION_OPTIMIZATION_PROVENANCE_MANIFEST.json",
    ):
        rp = ROOT / root_name
        if rp.exists():
            checksums[root_name] = {"bytes": int(rp.stat().st_size), "sha256": sha256(rp)}
    (ROOT / "AGRIFUSION_OPTIMIZATION_CHECKSUMS.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    (out / "AGRIFUSION_OPTIMIZATION_CHECKSUMS.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")

    print("Step 4 training, paired stats, charts, and manifests complete.")


if __name__ == "__main__":
    main()
