"""Phase 6 Step 5: Generate 16 research-quality visualizations (300 DPI PNG + vector SVG).

All plots reflect verified 5-fold EPSG:7755 spatial CV (n=7,000) and external
development validation (n=1,500) only. Independent test partition remains locked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_development.hyperopt_search import ROOT

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

SHORT_NAMES: dict[str, str] = {
    "A01": "A01 S1",
    "A02": "A02 S2",
    "A03": "A03 LS",
    "A04": "A04 Wx",
    "A05": "A05 Ter",
    "A06": "A06 S2+LS",
    "A07": "A07 Sat",
    "A08": "A08 Sat+Wx",
    "A09": "A09 Sat+Ter",
    "A10": "A10 Wx+Ter",
    "A11": "A11 Full",
    "A12": "A12 -S1",
    "A13": "A13 -S2",
    "A14": "A14 -LS",
    "A15": "A15 -Wx(=A09)",
    "A16": "A16 -Ter(=A08)",
}

COLORS = {"random_forest": "#1b7837", "xgboost": "#2166ac"}


def _save_fig(fig: plt.Figure, chart_dir: Path, name: str) -> dict[str, str]:
    png = chart_dir / f"{name}.png"
    svg = chart_dir / f"{name}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return {
        "name": name,
        "png": str(png.relative_to(ROOT)).replace("\\", "/"),
        "svg": str(svg.relative_to(ROOT)).replace("\\", "/"),
    }


def _bar_all_configs(
    metrics_df: pd.DataFrame,
    baselines_df: pd.DataFrame,
    target: str,
    metric_col: str,
    ylabel: str,
    title: str,
    chart_dir: Path,
    name: str,
) -> dict[str, str]:
    sub = metrics_df[metrics_df["target"] == target].copy()
    exps = sorted(sub["experiment_id"].unique())
    x = np.arange(len(exps))
    w = 0.38
    rf_vals = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "random_forest")][metric_col].iloc[0]) for e in exps]
    xgb_vals = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "xgboost")][metric_col].iloc[0]) for e in exps]

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.bar(x - w / 2, rf_vals, w, label="Optimized RF (Frozen Hyperparams)", color=COLORS["random_forest"], alpha=0.88)
    ax.bar(x + w / 2, xgb_vals, w, label="Optimized XGBoost (Frozen Hyperparams)", color=COLORS["xgboost"], alpha=0.88)

    base_sub = baselines_df[baselines_df["target"] == target]
    col_map = {"val_mae": "mae", "val_rmse": "rmse", "val_r2": "r2"}
    bcol = col_map.get(metric_col)
    if bcol:
        med_v = float(base_sub[base_sub["algorithm"] == "median"][bcol].iloc[0])
        ridge_v = float(base_sub[base_sub["algorithm"] == "ridge"][bcol].iloc[0])
        ax.axhline(med_v, color="#636363", linestyle="--", linewidth=1.2, label=f"Step 1 Median ({med_v:.4f})")
        ax.axhline(ridge_v, color="#d95f02", linestyle="-.", linewidth=1.2, label=f"Step 1 Ridge ({ridge_v:.4f})")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[e] for e in exps], rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n(Development Validation n=1,500 across 233 EPSG:7755 50 km Blocks; Test Set Locked)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="best", ncol=2)
    return _save_fig(fig, chart_dir, name)


def generate_all_ablation_charts(
    metrics_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    baselines_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    natural_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    residual_data: dict[str, Any],
    chart_dir: Path,
) -> list[dict[str, str]]:
    """Generate and save all 16 research PNG + SVG charts from real verified data."""
    chart_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, str]] = []

    # 1 & 2: Soil pH & OC MAE across A01..A16
    saved.append(_bar_all_configs(
        metrics_df, baselines_df, "ph_clean", "val_mae",
        "Validation MAE (pH units)", "Soil pH (ph_clean): Multimodal Ablation MAE (A01–A16)",
        chart_dir, "ph_clean_ablation_mae_comparison",
    ))
    saved.append(_bar_all_configs(
        metrics_df, baselines_df, "oc_pct_clean", "val_mae",
        "Validation MAE (percentage points OC)", "Soil Organic Carbon (oc_pct_clean): Multimodal Ablation MAE (A01–A16)",
        chart_dir, "oc_pct_clean_ablation_mae_comparison",
    ))

    # 3: Dual-panel RMSE across A01..A16
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), sharex=True)
    exps = sorted(metrics_df["experiment_id"].unique())
    x = np.arange(len(exps))
    w = 0.38
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        sub = metrics_df[metrics_df["target"] == tgt]
        rf_v = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "random_forest")]["val_rmse"].iloc[0]) for e in exps]
        xgb_v = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "xgboost")]["val_rmse"].iloc[0]) for e in exps]
        ax.bar(x - w / 2, rf_v, w, label="Optimized RF", color=COLORS["random_forest"], alpha=0.88)
        ax.bar(x + w / 2, xgb_v, w, label="Optimized XGBoost", color=COLORS["xgboost"], alpha=0.88)
        ridge_v = float(baselines_df[(baselines_df["target"] == tgt) & (baselines_df["algorithm"] == "ridge")]["rmse"].iloc[0])
        ax.axhline(ridge_v, color="#d95f02", linestyle="-.", linewidth=1.2, label=f"Step 1 Ridge ({ridge_v:.4f})")
        ax.set_ylabel(f"RMSE ({unit})")
        ax.set_title(f"{ttl} Validation RMSE across A01–A16 (n=1,500)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([SHORT_NAMES[e] for e in exps], rotation=35, ha="right")
    saved.append(_save_fig(fig, chart_dir, "ablation_rmse_comparison"))

    # 4: Dual-panel R2 across A01..A16
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), sharex=True)
    for ax, (tgt, ttl) in zip(axes, [("ph_clean", "Soil pH (ph_clean)"), ("oc_pct_clean", "Organic Carbon (oc_pct_clean)")]):
        sub = metrics_df[metrics_df["target"] == tgt]
        rf_v = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "random_forest")]["val_r2"].iloc[0]) for e in exps]
        xgb_v = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "xgboost")]["val_r2"].iloc[0]) for e in exps]
        ax.bar(x - w / 2, rf_v, w, label="Optimized RF", color=COLORS["random_forest"], alpha=0.88)
        ax.bar(x + w / 2, xgb_v, w, label="Optimized XGBoost", color=COLORS["xgboost"], alpha=0.88)
        ax.axhline(0.0, color="#222222", linewidth=0.9)
        ridge_v = float(baselines_df[(baselines_df["target"] == tgt) & (baselines_df["algorithm"] == "ridge")]["r2"].iloc[0])
        ax.axhline(ridge_v, color="#d95f02", linestyle="-.", linewidth=1.2, label=f"Step 1 Ridge R² ({ridge_v:.4f})")
        ax.set_ylabel("Validation R²")
        ax.set_title(f"{ttl} Held-Out Validation R² (Secondary Metric; Same n=1,500 Split)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([SHORT_NAMES[e] for e in exps], rotation=35, ha="right")
    saved.append(_save_fig(fig, chart_dir, "ablation_r2_comparison"))

    # 5: Single-modality comparison (A01..A05 vs Median/Ridge/A11)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    s_exps = ["A01", "A02", "A03", "A04", "A05", "A11"]
    sx = np.arange(len(s_exps))
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        sub = metrics_df[metrics_df["target"] == tgt]
        rf_v = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "random_forest")]["val_mae"].iloc[0]) for e in s_exps]
        xgb_v = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "xgboost")]["val_mae"].iloc[0]) for e in s_exps]
        ax.bar(sx - w / 2, rf_v, w, label="RF", color=COLORS["random_forest"], alpha=0.88)
        ax.bar(sx + w / 2, xgb_v, w, label="XGBoost", color=COLORS["xgboost"], alpha=0.88)
        med = float(baselines_df[(baselines_df["target"] == tgt) & (baselines_df["algorithm"] == "median")]["mae"].iloc[0])
        rid = float(baselines_df[(baselines_df["target"] == tgt) & (baselines_df["algorithm"] == "ridge")]["mae"].iloc[0])
        ax.axhline(med, color="#636363", linestyle="--", label=f"Median ({med:.3f})")
        ax.axhline(rid, color="#d95f02", linestyle="-.", label=f"Ridge ({rid:.3f})")
        ax.set_xticks(sx)
        ax.set_xticklabels(["S1", "S2", "Landsat", "Weather", "Terrain", "Full A11"], rotation=20)
        ax.set_ylabel(f"Validation MAE ({unit})")
        ax.set_title(f"{ttl}: Single Modalities vs Full Fusion")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Single-Modality Predictive Performance (Development Validation n=1,500)", y=1.02)
    saved.append(_save_fig(fig, chart_dir, "single_modality_comparison"))

    # 6: Multimodal Fusion Trajectory
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    stages = ["A01", "A03", "A02", "A05", "A04", "A06", "A07", "A10", "A09", "A08", "A11"]
    st_lbls = ["S1", "LS", "S2", "Ter", "Wx", "S2+LS", "Sat", "Wx+Ter", "Sat+Ter", "Sat+Wx", "Full"]
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        sub = metrics_df[metrics_df["target"] == tgt]
        for algo, lbl in [("random_forest", "RF"), ("xgboost", "XGBoost")]:
            vals = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == algo)]["val_mae"].iloc[0]) for e in stages]
            ax.plot(np.arange(len(stages)), vals, marker="o", linewidth=2, color=COLORS[algo], label=lbl)
        ax.set_xticks(np.arange(len(stages)))
        ax.set_xticklabels(st_lbls, rotation=35, ha="right")
        ax.set_ylabel(f"Validation MAE ({unit})")
        ax.set_title(f"{ttl}: Modality Fusion Trajectory")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Multimodal Fusion Progression (Validation n=1,500; Lower MAE is Better)", y=1.02)
    saved.append(_save_fig(fig, chart_dir, "multimodal_fusion_improvement"))

    # 7: LOMO MAE Removal Effect (MAE_without - MAE_full)
    lomo_ids = ["A12", "A13", "A14", "A15", "A16"]
    lomo_lbls = ["-S1 (A12)", "-S2 (A13)", "-Landsat (A14)", "-Weather (A15)", "-Terrain (A16)"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    lx = np.arange(len(lomo_ids))
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "ΔMAE (pH units)", "Soil pH"), ("oc_pct_clean", "ΔMAE (% OC)", "Organic Carbon")]):
        sub = metrics_df[metrics_df["target"] == tgt]
        for offset, algo, lbl in [(-w / 2, "random_forest", "RF"), (w / 2, "xgboost", "XGBoost")]:
            full_mae = float(sub[(sub["experiment_id"] == "A11") & (sub["algorithm"] == algo)]["val_mae"].iloc[0])
            diffs = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == algo)]["val_mae"].iloc[0]) - full_mae for e in lomo_ids]
            ax.bar(lx + offset, diffs, w, color=COLORS[algo], alpha=0.88, label=lbl)
        ax.axhline(0.0, color="#222222", linewidth=1.0)
        ax.set_xticks(lx)
        ax.set_xticklabels(lomo_lbls, rotation=20, ha="right")
        ax.set_ylabel(f"{unit} (Without − Full)")
        ax.set_title(f"{ttl}: Conditional Modality Removal Effect")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Leave-One-Modality-Out Effect (> 0 means Modality Helped Accuracy; < 0 means Exclusion Reduced Error)", y=1.02)
    saved.append(_save_fig(fig, chart_dir, "leave_one_modality_out_effects"))

    # 8: Modality Removal Heatmap (MAE % Change)
    combos = [("ph_clean", "random_forest", "pH\nRF"), ("ph_clean", "xgboost", "pH\nXGB"),
              ("oc_pct_clean", "random_forest", "OC\nRF"), ("oc_pct_clean", "xgboost", "OC\nXGB")]
    mat = np.zeros((len(lomo_ids), len(combos)))
    for r_i, eid in enumerate(lomo_ids):
        for c_i, (tgt, algo, _) in enumerate(combos):
            sub = metrics_df[(metrics_df["target"] == tgt) & (metrics_df["algorithm"] == algo)]
            full_v = float(sub[sub["experiment_id"] == "A11"]["val_mae"].iloc[0])
            wo_v = float(sub[sub["experiment_id"] == eid]["val_mae"].iloc[0])
            mat[r_i, c_i] = ((wo_v - full_v) / full_v) * 100.0
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    vmax = max(2.0, float(np.max(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(combos)))
    ax.set_xticklabels([c[2] for c in combos])
    ax.set_yticks(np.arange(len(lomo_ids)))
    ax.set_yticklabels(["Sentinel-1 (A12)", "Sentinel-2 (A13)", "Landsat (A14)", "Weather (A15)", "Terrain (A16)"])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.2f}%", ha="center", va="center", color="black", fontsize=9.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Relative MAE Change on Removal (%)\n(+ = Error Rises Without Modality)")
    ax.set_title("Leave-One-Modality-Out Conditional Error Change Heatmap (Validation n=1,500)")
    saved.append(_save_fig(fig, chart_dir, "modality_removal_effect_heatmap"))

    # 9: RF vs XGBoost across identical subsets
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    u_exps = ["A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10", "A11", "A12", "A13", "A14"]
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        sub = metrics_df[metrics_df["target"] == tgt]
        rf_x = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "random_forest")]["val_mae"].iloc[0]) for e in u_exps]
        xgb_y = [float(sub[(sub["experiment_id"] == e) & (sub["algorithm"] == "xgboost")]["val_mae"].iloc[0]) for e in u_exps]
        lo = min(rf_x + xgb_y) * 0.97
        hi = max(rf_x + xgb_y) * 1.03
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.6, label="Parity (XGB = RF)")
        ax.scatter(rf_x, xgb_y, s=55, color="#542788", alpha=0.9)
        for e, xv, yv in zip(u_exps, rf_x, xgb_y):
            ax.annotate(e, (xv, yv), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Optimized RF Validation MAE ({unit})")
        ax.set_ylabel(f"Optimized XGBoost Validation MAE ({unit})")
        ax.set_title(f"{ttl}: XGBoost vs RF Across Feature Subsets")
        ax.grid(True, alpha=0.25)
    saved.append(_save_fig(fig, chart_dir, "rf_vs_xgboost_ablation_comparison"))

    # 10: Spatial CV Fold Variability
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fold_exps = ["A04", "A02", "A07", "A10", "A11", "A12", "A13", "A14"]
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        for offset, algo, lbl in [(-0.15, "random_forest", "RF CV Mean±SD"), (0.15, "xgboost", "XGB CV Mean±SD")]:
            sub = metrics_df[(metrics_df["target"] == tgt) & (metrics_df["algorithm"] == algo)]
            means = [float(sub[sub["experiment_id"] == e]["cv_mean_mae"].iloc[0]) for e in fold_exps]
            stds = [float(sub[sub["experiment_id"] == e]["cv_fold_mae_std"].iloc[0]) for e in fold_exps]
            ax.errorbar(np.arange(len(fold_exps)) + offset, means, yerr=stds, fmt="o", capsize=4, color=COLORS[algo], label=lbl)
        ax.set_xticks(np.arange(len(fold_exps)))
        ax.set_xticklabels([SHORT_NAMES[e] for e in fold_exps], rotation=28, ha="right")
        ax.set_ylabel(f"5-Fold Spatial CV MAE ({unit})")
        ax.set_title(f"{ttl}: 5-Fold Spatial CV Variability (7,000 Train Rows)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    saved.append(_save_fig(fig, chart_dir, "spatial_cv_fold_variability"))

    # 11: Paired Block-Bootstrap 95% CIs (for XGBoost & RF key comparisons)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        psub = paired_df[(paired_df["target"] == tgt) & (paired_df["algorithm"] == "xgboost")].copy()
        y_pos = np.arange(len(psub))
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
        ax.hlines(y_pos, psub["ae_ci95_low"], psub["ae_ci95_high"], color="#2166ac", linewidth=2.5, label="95% CI (233 blocks)")
        ax.hlines(y_pos, psub["ae_ci90_low"], psub["ae_ci90_high"], color="#053061", linewidth=4.5, alpha=0.75, label="90% CI")
        ax.plot(psub["ae_diff_a_minus_b"], y_pos, "o", color="#d73027", markersize=5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(psub["comparison_label"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(f"Mean AE Difference A − B ({unit})\n(< 0 favors Model A)")
        ax.set_title(f"{ttl} (XGBoost): Paired Spatial Block-Bootstrap CIs")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    saved.append(_save_fig(fig, chart_dir, "paired_block_bootstrap_cis"))

    # 12: Complete vs Partial + Stress-Test Masking vs Retrained
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    scens = ["mask_sentinel1", "mask_sentinel2", "mask_landsat", "mask_weather", "mask_terrain", "mask_all_satellites"]
    slbls = ["-S1\n(A12)", "-S2\n(A13)", "-LS\n(A14)", "-Wx\n(A15)", "-Ter\n(A16)", "-All Sat\n(A10)"]
    sx = np.arange(len(scens))
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        ss = stress_df[(stress_df["target"] == tgt) & (stress_df["algorithm"] == "xgboost")]
        masked_m = [float(ss[ss["scenario"] == s]["masked_full_fusion_mae"].iloc[0]) for s in scens]
        ret_m = [float(ss[ss["scenario"] == s]["retrained_complete_mae"].iloc[0]) for s in scens]
        base_m = float(ss[ss["scenario"] == "baseline_unmasked"]["masked_full_fusion_mae"].iloc[0])
        ax.bar(sx - w / 2, masked_m, w, label="Frozen A11 Evaluated With Input Masked", color="#d73027", alpha=0.82)
        ax.bar(sx + w / 2, ret_m, w, label="Model Retrained Without Modality", color="#2166ac", alpha=0.85)
        ax.axhline(base_m, color="#1b7837", linestyle="--", label=f"Unmasked A11 Complete ({base_m:.4f})")
        ax.set_xticks(sx)
        ax.set_xticklabels(slbls)
        ax.set_ylabel(f"Complete-Subset Validation MAE ({unit})")
        ax.set_title(f"{ttl} (XGBoost, n=1,446 Complete): Runtime Mask vs Native Retrain")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    saved.append(_save_fig(fig, chart_dir, "complete_vs_partial_modality_performance"))

    # 13: Regional (Agroclimatic) performance
    agro = pd.DataFrame(residual_data["agroclimatic"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    r_exps = ["A04", "A07", "A10", "A11"]
    r_cols = ["#e66101", "#5e3c99", "#b2abd2", "#1b7837"]
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        sub = agro[(agro["target"] == tgt) & (agro["algorithm"] == "xgboost")]
        regs = sorted(sub["region"].unique())
        rx = np.arange(len(regs))
        rw = 0.19
        for idx_e, (eid, col) in enumerate(zip(r_exps, r_cols)):
            vals = [float(sub[(sub["region"] == reg) & (sub["experiment_id"] == eid)]["mae"].iloc[0]) for reg in regs]
            ax.bar(rx + (idx_e - 1.5) * rw, vals, rw, label=SHORT_NAMES[eid], color=col, alpha=0.88)
        ax.set_xticks(rx)
        ax.set_xticklabels(regs, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel(f"Validation MAE ({unit})")
        ax.set_title(f"{ttl} (XGBoost): Agroclimatic Region MAE")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    saved.append(_save_fig(fig, chart_dir, "regional_ablation_performance"))

    # 14: Performance vs Predictor Count
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        sub = metrics_df[(metrics_df["target"] == tgt) & (metrics_df["experiment_id"].isin(u_exps))]
        for algo in ("random_forest", "xgboost"):
            asub = sub[sub["algorithm"] == algo]
            ax.scatter(asub["predictor_count"], asub["val_mae"], color=COLORS[algo], s=48, label=algo.upper(), alpha=0.88)
        xsub = sub[sub["algorithm"] == "xgboost"]
        for _, r in xsub.iterrows():
            ax.annotate(r["experiment_id"], (r["predictor_count"], r["val_mae"]), xytext=(4, 2), textcoords="offset points", fontsize=7.5)
        ax.set_xlabel("Raw Approved Predictor Count")
        ax.set_ylabel(f"Validation MAE ({unit})")
        ax.set_title(f"{ttl}: Validation Error vs Feature Dimensionality")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    saved.append(_save_fig(fig, chart_dir, "performance_vs_predictor_count"))

    # 15: Performance vs Compute Cost (CV + Train seconds)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, (tgt, unit, ttl) in zip(axes, [("ph_clean", "pH units", "Soil pH"), ("oc_pct_clean", "% OC", "Organic Carbon")]):
        sub = metrics_df[(metrics_df["target"] == tgt) & (metrics_df["experiment_id"].isin(u_exps))].copy()
        sub["total_sec"] = sub["cv_seconds"] + sub["train_seconds"]
        for algo in ("random_forest", "xgboost"):
            asub = sub[sub["algorithm"] == algo]
            ax.scatter(asub["total_sec"], asub["val_mae"], color=COLORS[algo], s=50, label=algo.upper(), alpha=0.88)
        for _, r in sub[sub["algorithm"] == "xgboost"].iterrows():
            ax.annotate(r["experiment_id"], (r["total_sec"], r["val_mae"]), xytext=(4, 2), textcoords="offset points", fontsize=7.5)
        ax.set_xlabel("Combined 5-Fold CV + Full Fit Time (seconds)")
        ax.set_ylabel(f"Validation MAE ({unit})")
        ax.set_title(f"{ttl}: Validation Error vs Computational Cost")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    saved.append(_save_fig(fig, chart_dir, "performance_vs_computational_cost"))

    # 16: Residual tail biases & Moran's I spatial autocorrelation
    reg_df = pd.DataFrame(residual_data["regimes"])
    mor_df = pd.DataFrame(residual_data["moran_i"])
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    key_r_exps = ["A02", "A04", "A07", "A10", "A11"]
    kx = np.arange(len(key_r_exps))
    # Panel A: pH acidic/alkaline bias
    for reg, lbl, col in [("acidic_lt_5.5", "Acidic pH < 5.5 (n=79)", "#d73027"), ("alkaline_gt_8.0", "Alkaline pH > 8.0 (n=289)", "#4575b4")]:
        bvals = [float(reg_df[(reg_df["target"] == "ph_clean") & (reg_df["algorithm"] == "xgboost") & (reg_df["regime"] == reg) & (reg_df["experiment_id"] == e)]["bias"].iloc[0]) for e in key_r_exps]
        axes[0].plot(kx, bvals, marker="o", linewidth=2, color=col, label=lbl)
    axes[0].axhline(0.0, color="k", linewidth=0.9)
    axes[0].set_xticks(kx)
    axes[0].set_xticklabels([SHORT_NAMES[e] for e in key_r_exps], rotation=25)
    axes[0].set_ylabel("Mean Bias Pred−True (pH)")
    axes[0].set_title("pH Tail Regression-to-Mean Bias (XGB)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, alpha=0.25)

    # Panel B: OC low/high bias
    for reg, lbl, col in [("low_oc_le_0.30", "Low OC <=0.30% (n=371)", "#e66101"), ("high_oc_ge_1.00", "High OC >=1.00% (n=164)", "#542788")]:
        bvals = [float(reg_df[(reg_df["target"] == "oc_pct_clean") & (reg_df["algorithm"] == "xgboost") & (reg_df["regime"] == reg) & (reg_df["experiment_id"] == e)]["bias"].iloc[0]) for e in key_r_exps]
        axes[1].plot(kx, bvals, marker="o", linewidth=2, color=col, label=lbl)
    axes[1].axhline(0.0, color="k", linewidth=0.9)
    axes[1].set_xticks(kx)
    axes[1].set_xticklabels([SHORT_NAMES[e] for e in key_r_exps], rotation=25)
    axes[1].set_ylabel("Mean Bias Pred−True (% OC)")
    axes[1].set_title("OC Tail Regression-to-Mean Bias (XGB)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(True, alpha=0.25)

    # Panel C: Moran's I across key configs
    for tgt, lbl, col in [("ph_clean", "pH Moran's I (XGB)", "#1b7837"), ("oc_pct_clean", "OC Moran's I (XGB)", "#2166ac")]:
        mvals = [float(mor_df[(mor_df["target"] == tgt) & (mor_df["algorithm"] == "xgboost") & (mor_df["experiment_id"] == e)]["moran_i_50km_k8"].iloc[0]) for e in key_r_exps]
        axes[2].plot(kx, mvals, marker="s", linewidth=2, color=col, label=lbl)
    axes[2].axhline(0.0, color="k", linewidth=0.9)
    axes[2].set_xticks(kx)
    axes[2].set_xticklabels([SHORT_NAMES[e] for e in key_r_exps], rotation=25)
    axes[2].set_ylabel("Block Residual Moran's I (k=8)")
    axes[2].set_title("Spatial Residual Clustering (50 km Blocks)")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(True, alpha=0.25)
    saved.append(_save_fig(fig, chart_dir, "key_config_residual_diagnostics"))

    return saved
