"""Phase 7 Step 4 — Generate all 18 Publication-Quality Charts (PNG + SVG).

Reads ONLY aggregate CSVs and private Step 4 residual parquet for aggregate scatter/histogram
visualizations. Never renders GPS coordinates, sample_uids, or personally identifying fields.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"C:\OpenFarm\OpenFarm")
STEP4_DIR = ROOT / "services/api/model_development/phase7_step4_output"
CHARTS_DIR = STEP4_DIR / "charts"
METRICS_DIR = STEP4_DIR / "metrics"
PRIV_DIR = STEP4_DIR / "private"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT_LABEL = {
    "S4_opt_xgboost_ph_clean": "S4 Opt XGB",
    "S7_M05": "S7 M05 (MT+Drop)",
    "S6_D01_ph_clean": "S6 D01 MLP",
    "S6_D05_moddrop15_ph_clean": "S6 D05 Drop15",
    "S7_M03": "S7 M03 (MT CNN)",
    "S6_D01_oc_pct_clean": "S6 D01 MLP",
    "S5_A10_random_forest_oc_pct_clean": "S5 A10 RF",
    "S1_ridge_oc_pct_clean": "S1 Ridge",
}

COLORS = {
    "S4_opt_xgboost_ph_clean": "#1b4f72",
    "S7_M05": "#b03a2e",
    "S6_D01_ph_clean": "#117a65",
    "S6_D05_moddrop15_ph_clean": "#7d3c98",
    "S7_M03": "#d68910",
    "S6_D01_oc_pct_clean": "#117a65",
    "S5_A10_random_forest_oc_pct_clean": "#2874a6",
    "S1_ridge_oc_pct_clean": "#566573",
}


def _save(fig: plt.Figure, stem: str) -> list[str]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    png_p = CHARTS_DIR / f"{stem}.png"
    svg_p = CHARTS_DIR / f"{stem}.svg"
    fig.savefig(png_p, bbox_inches="tight", dpi=300)
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return [str(png_p.relative_to(ROOT)).replace("\\", "/"), str(svg_p.relative_to(ROOT)).replace("\\", "/")]


def _bar_metric(df_sub: pd.DataFrame, metric: str, title: str, ylabel: str, stem: str, sort_asc: bool = True) -> list[str]:
    d = df_sub.sort_values(metric, ascending=sort_asc).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(d))
    bars = ax.bar(x, d[metric], color=[COLORS.get(m, "#34495e") for m in d["model_id"]], width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL.get(m, m) for m in d["model_id"]], rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if metric == "r2" and float(d[metric].min()) < 0:
        ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    for b, v in zip(bars, d[metric]):
        va = "bottom" if v >= 0 else "top"
        off = 0.012 * (float(d[metric].abs().max()) or 1.0)
        y_txt = v + off if v >= 0 else v - off
        ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.4f}", ha="center", va=va, fontsize=8.5)
    y_max = float(d[metric].max())
    y_min = min(0.0, float(d[metric].min()))
    span = (y_max - y_min) or 1.0
    ax.set_ylim(y_min - (0.12 * span if y_min < 0 else 0.0), y_max + 0.16 * span)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, stem)


def generate_all_charts() -> list[str]:
    all_m = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_ALL_COHORT_METRICS.csv")
    comp_df = pd.read_csv(ROOT / "AGRIFUSION_FINAL_MODEL_COMPARISON.csv")
    resid_prim = pd.read_parquet(PRIV_DIR / "confirmatory_evaluated_residuals_primary.parquet")

    coh_a = all_m[all_m["cohort_id"] == "Cohort_A"].copy()
    ph_a = coh_a[coh_a["target_name"] == "ph_clean"]
    oc_a = coh_a[coh_a["target_name"] == "oc_pct_clean"]

    out_files: list[str] = []
    # 1-6: Primary Cohort A bar comparisons (pH & OC MAE/RMSE/R2)
    out_files += _bar_metric(ph_a, "mae", "Confirmatory Soil pH MAE Comparison (Cohort A, n=948, 59 Blocks)", "MAE (pH units)", "fig01_confirmatory_ph_mae_comparison", True)
    out_files += _bar_metric(ph_a, "rmse", "Confirmatory Soil pH RMSE Comparison (Cohort A, n=948)", "RMSE (pH units)", "fig02_confirmatory_ph_rmse_comparison", True)
    out_files += _bar_metric(ph_a, "r2", "Confirmatory Soil pH R² Comparison (Cohort A, n=948)", "R² (Coefficient of Determination)", "fig03_confirmatory_ph_r2_comparison", False)
    out_files += _bar_metric(oc_a, "mae", "Confirmatory Organic Carbon MAE Comparison (Cohort A, n=948, 59 Blocks)", "MAE (OC % points)", "fig04_confirmatory_oc_mae_comparison", True)
    out_files += _bar_metric(oc_a, "rmse", "Confirmatory Organic Carbon RMSE Comparison (Cohort A, n=948)", "RMSE (OC % points)", "fig05_confirmatory_oc_rmse_comparison", True)
    out_files += _bar_metric(oc_a, "r2", "Confirmatory Organic Carbon R² Comparison (Cohort A, n=948)", "R² (Coefficient of Determination)", "fig06_confirmatory_oc_r2_comparison", False)

    # 7. Predicted vs Observed Soil pH (all 5 models)
    ph_models = ph_a.sort_values("mae")["model_id"].tolist()
    fig, axes = plt.subplots(1, len(ph_models), figsize=(17.5, 3.6), sharex=True, sharey=True)
    for ax, mid in zip(axes, ph_models):
        d = resid_prim[(resid_prim["model_id"] == mid) & (resid_prim["target_name"] == "ph_clean") & resid_prim["cohort_A_all_eligible"]]
        ax.scatter(d["y_true"], d["y_pred"], s=8, alpha=0.35, color=COLORS.get(mid, "#1b4f72"), edgecolors="none")
        ax.plot([4.2, 9.8], [4.2, 9.8], "k--", linewidth=1.0)
        row_m = ph_a[ph_a["model_id"] == mid].iloc[0]
        ax.set_title(f"{SHORT_LABEL.get(mid, mid)}\nMAE={row_m['mae']:.3f}, R²={row_m['r2']:.3f}")
        ax.set_xlabel("Observed pH (units)")
        ax.set_xlim(4.2, 9.8)
        ax.set_ylim(4.2, 9.8)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Predicted Soil pH (units)")
    fig.suptitle("Predicted vs Observed Soil pH — Confirmatory Cohort A (n=948)", y=1.03)
    out_files += _save(fig, "fig07_predicted_vs_observed_ph")

    # 8. Predicted vs Observed OC (all 5 models)
    oc_models = oc_a.sort_values("mae")["model_id"].tolist()
    fig, axes = plt.subplots(1, len(oc_models), figsize=(17.5, 3.6), sharex=True, sharey=True)
    for ax, mid in zip(axes, oc_models):
        d = resid_prim[(resid_prim["model_id"] == mid) & (resid_prim["target_name"] == "oc_pct_clean") & resid_prim["cohort_A_all_eligible"]]
        ax.scatter(d["y_true"], d["y_pred"], s=8, alpha=0.35, color=COLORS.get(mid, "#117a65"), edgecolors="none")
        ax.plot([-0.2, 4.5], [-0.2, 4.5], "k--", linewidth=1.0)
        ax.axhline(0.0, color="#999999", linewidth=0.7, linestyle=":")
        row_m = oc_a[oc_a["model_id"] == mid].iloc[0]
        ax.set_title(f"{SHORT_LABEL.get(mid, mid)}\nMAE={row_m['mae']:.3f}, Ratio={row_m['pred_obs_std_ratio']:.2f}")
        ax.set_xlabel("Observed OC (%)")
        ax.set_xlim(-0.1, 4.5)
        ax.set_ylim(-0.35, 3.0)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Predicted OC (%)")
    fig.suptitle("Predicted vs Observed Organic Carbon — Prediction Compression & High-OC Underprediction (n=948)", y=1.03)
    out_files += _save(fig, "fig08_predicted_vs_observed_oc")

    # 9. M03 (and M05 comparison) Multitask Prediction Scatterplots
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
    pairs = [
        (axes[0, 0], "S7_M03", "ph_clean", "S7_M03 Soil pH (n=948)", [4.2, 9.8], "pH units"),
        (axes[0, 1], "S7_M03", "oc_pct_clean", "S7_M03 Organic Carbon (n=948)", [-0.2, 4.5], "OC %"),
        (axes[1, 0], "S7_M05", "ph_clean", "S7_M05 Robust Alternative: Soil pH (n=948)", [4.2, 9.8], "pH units"),
        (axes[1, 1], "S7_M05", "oc_pct_clean", "S7_M05 Robust Alternative: Organic Carbon (n=948)", [-0.2, 4.5], "OC %"),
    ]
    for ax, mid, tgt, ttl, lims, unit in pairs:
        d = resid_prim[(resid_prim["model_id"] == mid) & (resid_prim["target_name"] == tgt)]
        land = d[d["cohort_C_geovalid_land"]]
        off = d[d["is_offshore_ocean_point"]]
        ax.scatter(land["y_true"], land["y_pred"], s=11, alpha=0.4, color=COLORS[mid], label="Land (n=946)")
        if not off.empty:
            ax.scatter(off["y_true"], off["y_pred"], s=45, marker="X", color="black", label="Offshore artifact (n=2)")
        ax.plot(lims, lims, "k--", linewidth=1.0, label="1:1 line")
        rm = coh_a[(coh_a["model_id"] == mid) & (coh_a["target_name"] == tgt)].iloc[0]
        ax.set_title(f"{ttl}\nMAE={rm['mae']:.4f}, R²={rm['r2']:.4f}, Bias={rm['mean_bias_pred_minus_true']:+.4f}")
        ax.set_xlabel(f"Observed ({unit})")
        ax.set_ylabel(f"Predicted ({unit})")
        ax.set_xlim(lims)
        if tgt == "oc_pct_clean":
            ax.set_ylim(-0.2, 2.8)
        else:
            ax.set_ylim(lims)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig09_m03_multitask_scatterplots")

    # 10. Residual Distributions (histograms / KDE-free stepped histograms for pH & OC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for mid in ph_models:
        r = resid_prim[(resid_prim["model_id"] == mid) & (resid_prim["target_name"] == "ph_clean")]["residual_pred_minus_true"]
        ax1.hist(r, bins=32, density=True, histtype="step", linewidth=1.6, color=COLORS[mid], label=SHORT_LABEL[mid])
    ax1.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax1.set_title("Soil pH Residual Distributions (Pred - Obs, n=948)")
    ax1.set_xlabel("Residual (pH units)")
    ax1.set_ylabel("Density")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.2)
    for mid in oc_models:
        r = resid_prim[(resid_prim["model_id"] == mid) & (resid_prim["target_name"] == "oc_pct_clean")]["residual_pred_minus_true"]
        ax2.hist(r, bins=36, range=(-2.5, 1.5), density=True, histtype="step", linewidth=1.6, color=COLORS[mid], label=SHORT_LABEL[mid])
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax2.set_title("Organic Carbon Residual Distributions (Pred - Obs, n=948)")
    ax2.set_xlabel("Residual (OC % points)")
    ax2.set_ylabel("Density")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig10_confirmatory_residual_distributions")

    # 11. Signed Bias Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for ax, sub, ttl, unit in [(ax1, ph_a.sort_values("mean_bias_pred_minus_true"), "Soil pH Mean Signed Bias (Pred - Obs)", "Bias (pH units)"),
                                (ax2, oc_a.sort_values("mean_bias_pred_minus_true"), "Organic Carbon Mean Signed Bias (Pred - Obs)", "Bias (OC % pts)")]:
        x = np.arange(len(sub))
        bars = ax.bar(x, sub["mean_bias_pred_minus_true"], color=[COLORS[m] for m in sub["model_id"]], width=0.55)
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABEL[m] for m in sub["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(unit)
        span = float(sub["mean_bias_pred_minus_true"].abs().max()) or 0.1
        ax.set_ylim(-1.35 * span, 1.35 * span)
        for b, v in zip(bars, sub["mean_bias_pred_minus_true"]):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.05 * span if v >= 0 else -0.05 * span), f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig11_confirmatory_signed_bias_comparison")

    # 12. Absolute Error Boxplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    ph_ae = [resid_prim[(resid_prim["model_id"] == m) & (resid_prim["target_name"] == "ph_clean")]["abs_error"].to_numpy() for m in ph_models]
    oc_ae = [resid_prim[(resid_prim["model_id"] == m) & (resid_prim["target_name"] == "oc_pct_clean")]["abs_error"].to_numpy() for m in oc_models]
    bp1 = ax1.boxplot(ph_ae, tick_labels=[SHORT_LABEL[m] for m in ph_models], patch_artist=True, showfliers=False)
    for patch, m in zip(bp1["boxes"], ph_models): patch.set_facecolor(COLORS[m]); patch.set_alpha(0.65)
    ax1.set_title("Soil pH Absolute Error Distribution (IQR & 1.5x Whiskers, n=948)")
    ax1.set_ylabel("Absolute Error (pH units)")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.2)
    bp2 = ax2.boxplot(oc_ae, tick_labels=[SHORT_LABEL[m] for m in oc_models], patch_artist=True, showfliers=False)
    for patch, m in zip(bp2["boxes"], oc_models): patch.set_facecolor(COLORS[m]); patch.set_alpha(0.65)
    ax2.set_title("Organic Carbon Absolute Error Distribution (IQR & 1.5x Whiskers, n=948)")
    ax2.set_ylabel("Absolute Error (OC % points)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig12_confirmatory_absolute_error_distributions")

    # 13. Cumulative Error CDF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    y_pct = np.linspace(0, 100, 948)
    for m in ph_models:
        vals = np.sort(resid_prim[(resid_prim["model_id"] == m) & (resid_prim["target_name"] == "ph_clean")]["abs_error"].to_numpy())
        ax1.plot(vals, y_pct, linewidth=1.7, color=COLORS[m], label=SHORT_LABEL[m])
    ax1.set_title("Cumulative Soil pH Absolute Error Distribution (n=948)")
    ax1.set_xlabel("Absolute Error Threshold (pH units)")
    ax1.set_ylabel("Cumulative Samples (%)")
    ax1.set_xlim(0, 2.2)
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(alpha=0.2)
    for m in oc_models:
        vals = np.sort(resid_prim[(resid_prim["model_id"] == m) & (resid_prim["target_name"] == "oc_pct_clean")]["abs_error"].to_numpy())
        ax2.plot(vals, y_pct, linewidth=1.7, color=COLORS[m], label=SHORT_LABEL[m])
    ax2.set_title("Cumulative Organic Carbon Absolute Error Distribution (n=948)")
    ax2.set_xlabel("Absolute Error Threshold (OC % points)")
    ax2.set_ylabel("Cumulative Samples (%)")
    ax2.set_xlim(0, 1.5)
    ax2.legend(frameon=False, loc="lower right")
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig13_confirmatory_cumulative_error_cdf")

    # 14. Development (CV, Val, Retro Test) vs Confirmatory Performance
    coh_a["head_id"] = coh_a.apply(lambda r: f"{r['model_id']}__{r['target_name']}" if str(r["model_id"]).startswith("S7_") else r["model_id"], axis=1)
    m_hist = coh_a.merge(comp_df[["head_id", "dev_cv_mae", "dev_val_mae", "retrospective_test_mae"]], on="head_id", how="left")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, tgt, ttl, ylab in [
        (ax1, "ph_clean", "Soil pH MAE Across Research Evaluation Stages", "MAE (pH units)"),
        (ax2, "oc_pct_clean", "Organic Carbon MAE Across Research Evaluation Stages", "MAE (OC % points)"),
    ]:
        d = m_hist[m_hist["target_name"] == tgt].sort_values("mae")
        x = np.arange(len(d))
        w = 0.2
        ax.bar(x - 1.5 * w, d["dev_cv_mae"], width=w, label="Train Spatial CV (5-fold)", color="#95a5a6")
        ax.bar(x - 0.5 * w, d["dev_val_mae"], width=w, label="Dev Validation (n=1,500)", color="#5dade2")
        ax.bar(x + 0.5 * w, d["retrospective_test_mae"], width=w, label="Retro Held-Out (n=1,500, Exposed)", color="#f5b041")
        ax.bar(x + 1.5 * w, d["mae"], width=w, label="Confirmatory Cohort A (n=948)", color="#c0392b")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABEL[m] for m in d["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=7.5)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig14_dev_vs_retro_vs_confirmatory")

    # 15. Complete (Cohort B n=919) vs Partial Land Modality (n=27) Performance
    cb = all_m[all_m["cohort_id"] == "Cohort_B"]
    cp = all_m[all_m["cohort_id"] == "Cohort_E_incomplete_mod_land"]
    m_cp = cb.merge(cp, on=["model_id", "target_name"], suffixes=("_comp", "_part"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, tgt, ttl, ylab in [
        (ax1, "ph_clean", "Soil pH: Complete (n=919) vs Missing Sat Modality (n=27 Land)", "MAE (pH units)"),
        (ax2, "oc_pct_clean", "Organic Carbon: Complete (n=919) vs Missing Sat Modality (n=27 Land)", "MAE (OC % points)"),
    ]:
        d = m_cp[m_cp["target_name"] == tgt].sort_values("mae_part")
        x = np.arange(len(d))
        w = 0.34
        ax.bar(x - w / 2, d["mae_comp"], width=w, label="Complete 5-Mod (Cohort B, n=919)", color="#2e86c1")
        ax.bar(x + w / 2, d["mae_part"], width=w, label="Missing >=1 Sat Modality (Land n=27)", color="#e67e22")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABEL[m] for m in d["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig15_complete_vs_partial_modality")

    # 16. Cohort A (All n=948) vs Cohort C Land (n=946) vs Top-3 (n=471) vs Outside Top-3 (n=475)
    c_top = all_m[all_m["cohort_id"] == "Cohort_C_top3_blocks"]
    c_out = all_m[all_m["cohort_id"] == "Cohort_C_outside_top3_blocks"]
    c_c = all_m[all_m["cohort_id"] == "Cohort_C"]
    m_geo = coh_a.merge(c_c, on=["model_id", "target_name"], suffixes=("_A", "_C")).merge(c_top[["model_id", "target_name", "mae"]], on=["model_id", "target_name"]).rename(columns={"mae": "mae_top3"}).merge(c_out[["model_id", "target_name", "mae"]], on=["model_id", "target_name"]).rename(columns={"mae": "mae_out3"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, tgt, ttl, ylab in [
        (ax1, "ph_clean", "Soil pH: Geographic & Top-3 Block Sensitivity", "MAE (pH units)"),
        (ax2, "oc_pct_clean", "Organic Carbon: Geographic & Top-3 Block Sensitivity", "MAE (OC % points)"),
    ]:
        d = m_geo[m_geo["target_name"] == tgt].sort_values("mae_C")
        x = np.arange(len(d))
        w = 0.2
        ax.bar(x - 1.5 * w, d["mae_A"], width=w, label="Cohort A (n=948, Incl. 2 Offshore)", color="#7f8c8d")
        ax.bar(x - 0.5 * w, d["mae_C"], width=w, label="Cohort C Land (n=946, 57 Blocks)", color="#2e86c1")
        ax.bar(x + 0.5 * w, d["mae_top3"], width=w, label="Top-3 Dense Blocks (n=471, 3 Blocks)", color="#27ae60")
        ax.bar(x + 1.5 * w, d["mae_out3"], width=w, label="Remaining Blocks (n=475, 54 Blocks)", color="#c0392b")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABEL[m] for m in d["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=7.5)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig16_cohort_a_all_vs_cohort_c_land")

    # 17. Same-day temporal sensitivity (Primary vs Shifted90 vs Truncated89 vs SatOnly on Cohort C Land n=946)
    s90 = all_m[all_m["cohort_id"] == "Cohort_D_shifted90_CohortC_Land"]
    t89 = all_m[all_m["cohort_id"] == "Cohort_D_truncated89_CohortC_Land"]
    sat0 = all_m[all_m["cohort_id"] == "Cohort_D_sat_only_day0_CohortC_Land"]
    m_tmp = c_c.merge(s90[["model_id", "target_name", "mae"]], on=["model_id", "target_name"], suffixes=("", "_s90")).rename(columns={"mae_s90": "mae_s90"}).merge(t89[["model_id", "target_name", "mae"]].rename(columns={"mae": "mae_t89"}), on=["model_id", "target_name"]).merge(sat0[["model_id", "target_name", "mae"]].rename(columns={"mae": "mae_sat0"}), on=["model_id", "target_name"], how="left")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, tgt, ttl, ylab in [
        (ax1, "ph_clean", "Soil pH: Same-Day Observation Temporal Sensitivity (Land n=946)", "MAE (pH units)"),
        (ax2, "oc_pct_clean", "Organic Carbon: Same-Day Temporal Sensitivity (Land n=946)", "MAE (OC % points)"),
    ]:
        d = m_tmp[m_tmp["target_name"] == tgt].sort_values("mae")
        x = np.arange(len(d))
        w = 0.2
        ax.bar(x - 1.5 * w, d["mae"], width=w, label="Primary Inclusive ([d-89..d] Wx + Seq)", color="#34495e")
        ax.bar(x - 0.5 * w, d["mae_s90"], width=w, label="Strict Shifted [d-90..d-1] Wx + Pre-Day0 Seq*", color="#27ae60")
        ax.bar(x + 0.5 * w, d["mae_t89"], width=w, label="Shortened Fixed [d-89..d-1] Wx + Pre-Day0 Seq*", color="#f39c12")
        has_sat0 = d["mae_sat0"].notna()
        if has_sat0.any():
            ax.bar(x[has_sat0] + 1.5 * w, d.loc[has_sat0, "mae_sat0"], width=w, label="Sat-Seq Day0 Excluded Only (Inclusive Wx)", color="#8e44ad")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABEL[m] for m in d["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=7.2)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig17_same_day_temporal_sensitivity")

    # 18. Sample-Weighted vs Equal-Spatial-Block Weighted (Cohort A n=948 / 59 blocks & Cohort C n=946 / 57 blocks)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, tgt, ttl, ylab in [
        (ax1, "ph_clean", "Soil pH: Sample-Weighted vs Equal-Block-Weighted MAE (Cohort C, 57 Blocks)", "MAE (pH units)"),
        (ax2, "oc_pct_clean", "Organic Carbon: Sample-Weighted vs Equal-Block-Weighted MAE (Cohort C, 57 Blocks)", "MAE (OC % points)"),
    ]:
        d = c_c[c_c["target_name"] == tgt].sort_values("block_weighted_mae")
        x = np.arange(len(d))
        w = 0.34
        ax.bar(x - w / 2, d["mae"], width=w, label="Sample-Weighted MAE (n=946)", color="#2874a6")
        ax.bar(x + w / 2, d["block_weighted_mae"], width=w, label="Equal-Block-Weighted Mean MAE (57 Blocks)", color="#a93226")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABEL[m] for m in d["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_files += _save(fig, "fig18_sample_weighted_vs_block_weighted")

    assert len(out_files) == 36, f"Expected 36 chart files (18 PNG + 18 SVG), got {len(out_files)}"
    return out_files


if __name__ == "__main__":
    files = generate_all_charts()
    print(json.dumps({"charts_generated": len(files), "pairs": len(files) // 2}, indent=2))
