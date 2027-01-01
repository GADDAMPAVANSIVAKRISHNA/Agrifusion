"""Matplotlib chart generation for AgriFusion model evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_evaluation.config import PLOTS_DIR, RESULTS_DIR, TARGET_LABELS, TARGET_UNITS

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def _family_color(family: str) -> str:
    return {
        "baseline": "#94A3B8",
        "random_forest": "#15803D",
        "xgboost": "#0284C7",
        "pytorch_single": "#7C3AED",
        "pytorch_multitask": "#D97706",
    }.get(family, "#475569")


def generate_all_plots() -> list[str]:
    """Generate PNG evaluation charts from real held-out test results."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_json = RESULTS_DIR / "evaluation_results.json"
    preds_pq = RESULTS_DIR / "test_predictions.parquet"
    hist_json = RESULTS_DIR / "training_histories.json"
    subgroup_csv = RESULTS_DIR / "subgroup_metrics.csv"

    if not eval_json.exists() or not preds_pq.exists():
        raise FileNotFoundError("Run model_evaluation.evaluate before generating plots.")

    summary = json.loads(eval_json.read_text(encoding="utf-8"))
    reg_df = pd.DataFrame(summary["regression_records"])
    preds_df = pd.read_parquet(preds_pq)
    histories = json.loads(hist_json.read_text(encoding="utf-8")) if hist_json.exists() else {}
    sub_df = pd.read_csv(subgroup_csv) if subgroup_csv.exists() else pd.DataFrame()

    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        out = PLOTS_DIR / name
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        saved.append(str(out))

    # 1. Top-12 Model Comparison Bar Charts (MAE & R2 per target)
    for target in ("ph_clean", "oc_pct_clean"):
        sub = (
            reg_df[reg_df["target"] == target]
            .sort_values("mae", ascending=True)
            .head(12)
            .iloc[::-1]
        )
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)
        colors = [_family_color(f) for f in sub["model_family"]]
        labels = [f"{r['model_id']}" for _, r in sub.iterrows()]

        axes[0].barh(labels, sub["mae"], color=colors, edgecolor="#1E293B", linewidth=0.4)
        axes[0].set_xlabel(f"Held-Out Test MAE ({TARGET_UNITS[target]})")
        axes[0].set_title(f"{TARGET_LABELS[target]}: Top 12 Models by Test MAE")

        axes[1].barh(labels, sub["r2"], color=colors, edgecolor="#1E293B", linewidth=0.4)
        axes[1].set_xlabel("Held-Out Test R²")
        axes[1].set_title(f"{TARGET_LABELS[target]}: Held-Out Test R²")
        axes[1].set_yticklabels([])
        _save(fig, f"{target}_top12_model_comparison.png")

    # 2. Best Held-Out Model: Actual vs Predicted + Residuals (per target)
    for target in ("ph_clean", "oc_pct_clean"):
        best_row = reg_df[reg_df["target"] == target].sort_values("mae").iloc[0]
        pred_col = str(best_row["head_id"])
        if pred_col not in preds_df.columns:
            continue
        yt = preds_df[f"{target}_true"].to_numpy(dtype=float)
        yp = preds_df[pred_col].to_numpy(dtype=float)
        res = yp - yt

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
        axes[0].scatter(yt, yp, s=12, alpha=0.45, color="#16A34A", edgecolors="none")
        lo, hi = min(float(np.min(yt)), float(np.min(yp))), max(float(np.max(yt)), float(np.max(yp)))
        axes[0].plot([lo, hi], [lo, hi], "k--", lw=1.1, label="1:1 Ideal")
        axes[0].set_xlabel(f"Actual {TARGET_LABELS[target]} ({TARGET_UNITS[target]})")
        axes[0].set_ylabel(f"Predicted {TARGET_LABELS[target]}")
        axes[0].set_title(f"Actual vs Predicted ({best_row['model_id']})\nR²={best_row['r2']:.4f}, MAE={best_row['mae']:.4f}")
        axes[0].legend()

        axes[1].hist(res, bins=38, color="#0284C7", edgecolor="white", alpha=0.85)
        axes[1].axvline(0.0, color="#DC2626", ls="--", lw=1.2, label="Zero Bias")
        axes[1].axvline(float(np.mean(res)), color="#111827", ls="-", lw=1.1, label=f"Mean={np.mean(res):.4f}")
        axes[1].set_xlabel(f"Residual (Pred - Actual, {TARGET_UNITS[target]})")
        axes[1].set_ylabel("Test Samples")
        axes[1].set_title("Held-Out Residual Distribution")
        axes[1].legend(fontsize=8)

        axes[2].scatter(yp, res, s=12, alpha=0.45, color="#7C3AED", edgecolors="none")
        axes[2].axhline(0.0, color="#DC2626", ls="--", lw=1.1)
        axes[2].set_xlabel(f"Predicted {TARGET_LABELS[target]}")
        axes[2].set_ylabel("Residual (Pred - Actual)")
        axes[2].set_title("Residuals vs Predicted Values")
        _save(fig, f"{target}_best_model_diagnostics.png")

    # 3. Modality Family Generalization (CV vs Validation vs Held-Out Test) for representative models
    rep_rows = reg_df[reg_df["cv_mae"].notna() & reg_df["val_mae"].notna()].copy()
    if len(rep_rows):
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=180)
        for ax, target in zip(axes, ("ph_clean", "oc_pct_clean")):
            top_rep = rep_rows[rep_rows["target"] == target].sort_values("mae").head(8)
            x = np.arange(len(top_rep))
            w = 0.26
            ax.bar(x - w, top_rep["cv_mae"], width=w, label="5-Fold Spatial CV (Train)", color="#94A3B8")
            ax.bar(x, top_rep["val_mae"], width=w, label="Validation (n=1,500)", color="#0284C7")
            ax.bar(x + w, top_rep["mae"], width=w, label="Held-Out Test (n=1,500)", color="#16A34A")
            ax.set_xticks(x)
            ax.set_xticklabels(top_rep["model_id"].tolist(), rotation=28, ha="right", fontsize=8)
            ax.set_ylabel(f"MAE ({TARGET_UNITS[target]})")
            ax.set_title(f"{TARGET_LABELS[target]}: CV vs Validation vs Held-Out Test")
            ax.legend(fontsize=8)
        _save(fig, "generalization_cv_val_test.png")

    # 4. Regional Performance for Best Held-Out Models
    if len(sub_df):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
        for ax, target in zip(axes, ("ph_clean", "oc_pct_clean")):
            best_id = str(reg_df[reg_df["target"] == target].sort_values("mae").iloc[0]["model_id"])
            sg = sub_df[
                (sub_df["model_id"] == best_id)
                & (sub_df["target"] == target)
                & (sub_df["group_col"] == "region_group")
            ].sort_values("mae")
            if len(sg):
                ax.barh(sg["group_value"], sg["mae"], color="#15803D", alpha=0.85)
                ax.set_xlabel(f"Held-Out Test MAE ({TARGET_UNITS[target]})")
                ax.set_title(f"{TARGET_LABELS[target]} Regional MAE ({best_id})")
        _save(fig, "regional_test_performance.png")

    # 5. PyTorch Training & Inner-Stop Learning Curves (fold0 genuine histories)
    fold0_keys = [k for k in histories if k.endswith("_fold0")][:4]
    if fold0_keys:
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), dpi=180)
        for ax, key in zip(axes.flat, fold0_keys):
            hist = histories[key]
            epochs = [h.get("epoch", i + 1) for i, h in enumerate(hist)]
            loss_key = "train_huber_loss" if "train_huber_loss" in hist[0] else "train_loss"
            stop_key = "inner_stop_huber_loss" if "inner_stop_huber_loss" in hist[0] else "stop_loss"
            if loss_key in hist[0]:
                ax.plot(epochs, [h[loss_key] for h in hist], label="Train Loss", color="#0284C7", lw=1.6)
            if stop_key in hist[0]:
                ax.plot(epochs, [h[stop_key] for h in hist], label="Inner-Stop Loss", color="#D97706", lw=1.6)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Huber Loss (Normalized Target)")
            ax.set_title(key.replace("step6/", "Step 6: ").replace("step7/", "Step 7: "))
            ax.legend(fontsize=8)
        _save(fig, "pytorch_training_curves_sample.png")

    return saved
