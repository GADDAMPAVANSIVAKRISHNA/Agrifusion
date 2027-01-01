"""Phase 7 Step 6 — Approved Aggregate Synthesis Charts (PNG + SVG).

Consumes ONLY `AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json` (zero private coordinates,
zero sample_uid, zero raw laboratory records, zero model inference).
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
DATA_JSON = ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json"
CHART_DIR = ROOT / "services" / "api" / "model_development" / "phase7_step6_output" / "charts"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFCFA",
})

SHORT_LABEL = {
    "S4_opt_xgboost_ph_clean": "S4 Opt XGBoost",
    "S7_M05": "S7 M05 (MT+Attn+Drop)",
    "S6_D01_ph_clean": "S6 D01 (Static MLP)",
    "S6_D05_moddrop15_ph_clean": "S6 D05 (CNN+Drop)",
    "S7_M03": "S7 M03 (Shared CNN MT)",
    "S6_D01_oc_pct_clean": "S6 D01 (Static MLP)",
    "S1_ridge_oc_pct_clean": "S1 Ridge Regression",
    "S5_A10_random_forest_oc_pct_clean": "S5 A10 Random Forest",
}


def _save(fig: plt.Figure, stem: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(CHART_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_ci_leaderboard(boot: pd.DataFrame, target: str, title: str, unit: str, stem: str, color: str) -> None:
    sub = boot[(boot["cohort_id"] == "Cohort_A") & (boot["target_name"] == target)]
    mae_df = sub[sub["metric"] == "mae"].sort_values("point_estimate", ascending=True).reset_index(drop=True)
    r2_df = sub[sub["metric"] == "r2"].set_index("model_id")
    rmse_df = sub[sub["metric"] == "rmse"].set_index("model_id")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=True)
    y = np.arange(len(mae_df))
    labels = [SHORT_LABEL.get(m, m) for m in mae_df["model_id"]]

    # MAE
    ax = axes[0]
    err_lo = mae_df["point_estimate"] - mae_df["ci_95_lower"]
    err_hi = mae_df["ci_95_upper"] - mae_df["point_estimate"]
    ax.errorbar(mae_df["point_estimate"], y, xerr=[err_lo, err_hi], fmt="o", color=color, ecolor=color, capsize=4, lw=1.8, ms=7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontweight="semibold")
    ax.invert_yaxis()
    ax.set_title(f"MAE ({unit}) [95% Block CI]")
    ax.set_xlabel("Lower is better")
    for i, r in mae_df.iterrows():
        ax.text(r["ci_95_upper"] + 0.004 * (mae_df["ci_95_upper"].max()), i, f"{r['point_estimate']:.4f}", va="center", fontsize=8)

    # RMSE
    ax = axes[1]
    rm_vals = [float(rmse_df.loc[m, "point_estimate"]) for m in mae_df["model_id"]]
    rm_lo = [v - float(rmse_df.loc[m, "ci_95_lower"]) for v, m in zip(rm_vals, mae_df["model_id"])]
    rm_hi = [float(rmse_df.loc[m, "ci_95_upper"]) - v for v, m in zip(rm_vals, mae_df["model_id"])]
    ax.errorbar(rm_vals, y, xerr=[rm_lo, rm_hi], fmt="s", color="#0F766E", ecolor="#0F766E", capsize=4, lw=1.8, ms=6.5)
    ax.set_title(f"RMSE ({unit}) [95% Block CI]")
    ax.set_xlabel("Lower is better")

    # R² (unclipped!)
    ax = axes[2]
    r2_vals = [float(r2_df.loc[m, "point_estimate"]) for m in mae_df["model_id"]]
    r2_lo = [v - float(r2_df.loc[m, "ci_95_lower"]) for v, m in zip(r2_vals, mae_df["model_id"])]
    r2_hi = [float(r2_df.loc[m, "ci_95_upper"]) - v for v, m in zip(r2_vals, mae_df["model_id"])]
    ax.axvline(0.0, color="#DC2626", ls="--", lw=1.1, label="R² = 0 baseline")
    ax.errorbar(r2_vals, y, xerr=[r2_lo, r2_hi], fmt="D", color="#1D4ED8", ecolor="#1D4ED8", capsize=4, lw=1.8, ms=6.2)
    ax.set_title("R² (Unclipped, NOT Accuracy)")
    ax.set_xlabel("Higher is better")
    ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle(f"{title} — Cohort A (n=948, 59 Disjoint 50 km Blocks, 1,000 Bootstrap Reps)", fontweight="bold", y=1.02)
    fig.text(0.5, -0.04, "Note: Error bars show 95% spatial block-bootstrap CIs on population metrics (NOT individual field prediction intervals).",
             ha="center", fontsize=8, color="#475569", style="italic")
    _save(fig, stem)


def make_paired_holm_chart(holm: pd.DataFrame) -> None:
    sub = holm[holm["cohort_id"] == "Cohort_A"].copy()
    sub = sub[sub["holm_family"].isin(["Primary_Pooled4", "Secondary_Pooled4", "Exploratory_Separate5"])].copy()
    order = {"Primary_Pooled4": 0, "Secondary_Pooled4": 1, "Exploratory_Separate5": 2}
    sub["ord"] = sub["holm_family"].map(order)
    sub = sub.sort_values(["ord", "comp_id"]).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True, gridspec_kw={"width_ratios": [1.25, 1.0]})
    y = np.arange(len(sub))
    labels = [f"[{r['comp_id']}] {r['comparison_label']}" for _, r in sub.iterrows()]
    fam_colors = {"Primary_Pooled4": "#166534", "Secondary_Pooled4": "#1D4ED8", "Exploratory_Separate5": "#D97706"}

    ax1.axvline(0.0, color="#111827", ls="--", lw=1.2)
    for i, r in sub.iterrows():
        c = fam_colors[r["holm_family"]]
        lo = r["delta_mae_a_minus_b"] - r["ci_95_lower"]
        hi = r["ci_95_upper"] - r["delta_mae_a_minus_b"]
        ax1.errorbar(r["delta_mae_a_minus_b"], i, xerr=[[lo], [hi]], fmt="o", color=c, ecolor=c, capsize=3.5, lw=1.7, ms=6.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("ΔMAE (A − B) [negative favors A]  with 95% Paired Block CI")
    ax1.set_title("Paired Effect Sizes (Cohort A, n=948)")

    # Holm p-values side by side (sample-weighted vs equal-block-weighted)
    ax2.axvline(0.05, color="#DC2626", ls="--", lw=1.2, label="α = 0.05 threshold")
    ax2.scatter(sub["holm_adjusted_p"], y - 0.14, color="#111827", s=42, marker="o", label="Sample-weighted Holm p (Sign-Flip)", zorder=4)
    ax2.scatter(sub["holm_adjusted_p_bw_perm"], y + 0.14, color="#0EA5E9", s=42, marker="^", label="Equal-block Holm p (Sign-Flip)", zorder=4)
    ax2.set_xlim(-0.03, 1.06)
    ax2.set_xlabel("Holm-Bonferroni Adjusted p-value")
    ax2.set_title("Registered vs Exploratory Significance (0/4 Pri, 0/4 Sec)")
    ax2.legend(loc="lower right", fontsize=7.6)

    for grp_end in (3.5, 7.5):
        ax1.axhline(grp_end, color="#CBD5E1", ls=":", lw=1.1)
        ax2.axhline(grp_end, color="#CBD5E1", ls=":", lw=1.1)

    fig.suptitle("Phase 7 Step 5 Formal Paired Comparisons & Holm-Bonferroni Results (Cohort A)", fontweight="bold", y=1.01)
    fig.text(0.5, -0.02, "Primary (P1–P4) and Secondary (S1–S3) families show 0 rejections (inconclusive ≠ equivalence). Only exploratory E4 rejects under sample weighting alone.",
             ha="center", fontsize=8, color="#475569", style="italic")
    _save(fig, "synth03_paired_comparisons_holm_summary")


def make_geo_concentration_chart(block_df: pd.DataFrame, state_rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Left: Sample-weighted vs Equal-block-weighted vs Excluding Top-3 (Soil pH + OC)
    sc_ids = ["Cohort_C_land", "Excl_All_Top3_Rem475"]
    ph = block_df[(block_df["target_name"] == "ph_clean") & (block_df["scenario_id"].isin(sc_ids))].copy()
    ph_all = ph[ph["scenario_id"] == "Cohort_C_land"].sort_values("mae")
    models = ph_all["model_id"].tolist()
    x = np.arange(len(models))
    w = 0.25
    sw = [float(ph[(ph["scenario_id"] == "Cohort_C_land") & (ph["model_id"] == m)]["mae"].iloc[0]) for m in models]
    bw = [float(ph[(ph["scenario_id"] == "Cohort_C_land") & (ph["model_id"] == m)]["equal_block_weighted_mae"].iloc[0]) for m in models]
    ex3 = [float(ph[(ph["scenario_id"] == "Excl_All_Top3_Rem475") & (ph["model_id"] == m)]["mae"].iloc[0]) for m in models]
    ax1.bar(x - w, sw, width=w, label="Sample-weighted (n=946)", color="#166534")
    ax1.bar(x, ex3, width=w, label="Excl. Top-3 Blocks (n=475)", color="#D97706")
    ax1.bar(x + w, bw, width=w, label="Equal-block-weighted (57 blk)", color="#1D4ED8")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABEL.get(m, m) for m in models], rotation=18, ha="right", fontsize=8)
    ax1.set_ylabel("MAE (pH units)")
    ax1.set_title("Soil pH Sensitivity to Dominant-Block Clustering")
    ax1.legend(fontsize=7.6)

    # Right: State sample counts (no GPS!) showing imbalance across 20 states/UTs
    sdf = pd.DataFrame([r for r in state_rows if r["target_name"] == "ph_clean"]).sort_values("n_valid", ascending=True)
    colors = ["#D97706" if v < 20 else "#15803D" for v in sdf["n_valid"]]
    ax2.barh(sdf["state_name"], sdf["n_valid"], color=colors)
    ax2.set_xlabel("Confirmatory Locations (n=948 across 20 States/UTs)")
    ax2.set_title("State-Level Sample Counts (Amber: n < 20 caution)")
    ax2.tick_params(axis="y", labelsize=7.5)
    for i, (_, r) in enumerate(sdf.iterrows()):
        ax2.text(r["n_valid"] + 2, i, f"{int(r['n_valid'])} ({int(r['n_blocks'])}b)", va="center", fontsize=6.6)

    fig.suptitle("Geographic Robustness: Dominant-Block Concentration (471/948 = 49.68% in 3 Blocks) & State Imbalance", fontweight="bold", y=1.02)
    _save(fig, "synth04_geographic_block_concentration_vs_mae")


def make_trajectory_chart(corr_hist: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
    stages = ["dev_cv_mae", "dev_val_mae_1500", "retro_test_mae_1500", "confirmatory_cohortA_mae_948", "confirmatory_cohortA_block_weighted_mae"]
    stage_labels = ["Dev CV\n(7,000)", "Dev Val\n(1,500)", "Retro Test*\n(1,500)", "Confirm. A\nSW (948)", "Confirm. A\nEq-Blk (59)"]
    x = np.arange(len(stages))
    for ax, tgt, title, unit in [
        (axes[0], "ph_clean", "Soil pH Across Evaluation Stages", "MAE (pH units)"),
        (axes[1], "oc_pct_clean", "Organic Carbon Across Evaluation Stages", "MAE (% OC)"),
    ]:
        sub = corr_hist[corr_hist["target_name"] == tgt]
        for _, r in sub.iterrows():
            vals = [np.nan if pd.isna(r[s]) else float(r[s]) for s in stages]
            ax.plot(x, vals, marker="o", lw=1.9, ms=5.8, label=SHORT_LABEL.get(r["model_id"], r["model_id"]))
        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels, fontsize=8.1)
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.legend(fontsize=7.6)
    fig.suptitle("Multi-Stage MAE Trajectory (Stages Strictly Separated; *Retro Test Exposed 2026-12-17)", fontweight="bold", y=1.02)
    _save(fig, "synth05_dev_vs_retro_vs_confirmatory_trajectory")


def make_high_oc_chart(soil_cat: pd.DataFrame) -> None:
    sub = soil_cat[soil_cat["target_name"] == "oc_pct_clean"].copy()
    order = ["Low (<0.40%)", "Medium (0.40-0.75%)", "High (>0.75%)", "High (>=1.00%) [Exploratory]"]
    models = sorted(sub["model_id"].unique().tolist())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))
    x = np.arange(len(order))
    w = 0.16
    palette = ["#166534", "#1D4ED8", "#0F766E", "#D97706", "#7C3AED"]
    for j, m in enumerate(models):
        biases = [float(sub[(sub["subgroup"] == g) & (sub["model_id"] == m)]["mean_bias_pred_minus_true"].iloc[0]) for g in order]
        ax1.bar(x + (j - 2) * w, biases, width=w, color=palette[j], label=SHORT_LABEL.get(m, m))
    ax1.axhline(0.0, color="#111827", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Low\n(<0.40%)\nn=223", "Medium\n(0.40–0.75%)\nn=337", "High\n(>0.75%)\nn=388", "High [Expl.]\n(>=1.00%)\nn=139"], fontsize=8.1)
    ax1.set_ylabel("Mean Bias (Pred − True, % OC)")
    ax1.set_title("Systematic OC Bias Across Soil Carbon Regimes")
    ax1.legend(fontsize=7.3)

    # Right: Cohort A overall pred_std/obs_std compression
    high = sub[sub["subgroup"] == "High (>0.75%)"].sort_values("pred_obs_std_ratio")
    ax2.barh([SHORT_LABEL.get(m, m) for m in high["model_id"]], high["pred_obs_std_ratio"], color="#B45309")
    ax2.axvline(1.0, color="#DC2626", ls="--", lw=1.2, label="Ideal dispersion = 1.0")
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("pred_std / obs_std inside High (>0.75%) OC Regime")
    ax2.set_title("Severe Variance Compression (High OC, n=388)")
    ax2.legend(fontsize=7.8)
    for i, (_, r) in enumerate(high.iterrows()):
        ax2.text(r["pred_obs_std_ratio"] + 0.02, i, f"{r['pred_obs_std_ratio']:.3f}", va="center", fontsize=8)

    fig.suptitle("Organic Carbon Limitations: Low-OC Overprediction, High-OC Underprediction & Dispersion Collapse", fontweight="bold", y=1.02)
    _save(fig, "synth06_high_oc_bias_and_dispersion_collapse")


def make_morans_chart(moran: pd.DataFrame) -> None:
    sub = moran[(moran["cohort_id"] == "Cohort_C") & (~moran["is_supplementary"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7), sharey=True)
    for ax, tgt, title in [
        (axes[0], "ph_clean", "Soil pH Residuals — Moran's I (Cohort C, n=946)"),
        (axes[1], "oc_pct_clean", "Organic Carbon Residuals — Moran's I (Cohort C, n=946)"),
    ]:
        samp = sub[(sub["target_name"] == tgt) & (sub["scale"] == "sample_level")].sort_values("moran_i", ascending=True)
        blk = sub[(sub["target_name"] == tgt) & (sub["scale"] == "block_centroid_level")].set_index("model_id")
        y = np.arange(len(samp))
        h = 0.36
        ax.barh(y - h / 2, samp["moran_i"], height=h, color="#B91C1C", label="Sample-level k=6 NN (all p=0.001)")
        ax.barh(y + h / 2, [float(blk.loc[m, "moran_i"]) for m in samp["model_id"]], height=h, color="#1D4ED8", label="Block-centroid k=6 NN (p=0.001–0.046)")
        ax.set_yticks(y)
        ax.set_yticklabels([SHORT_LABEL.get(m, m) for m in samp["model_id"]], fontsize=8.3)
        ax.set_xlabel("Moran's I (positive = spatially clustered errors)")
        ax.set_title(title)
        ax.set_xlim(0, 0.92)
        ax.legend(fontsize=7.4, loc="lower right")
    fig.suptitle("Residual Spatial Autocorrelation (EPSG:7755, k=6 NN Row-Std, 999 Permutations)", fontweight="bold", y=1.02)
    fig.text(0.5, -0.04, "Alternative supplementary block-centroid k=8 inverse-distance weights yielded non-significant p=0.092–0.401 (see Spatial Autocorrelation report).",
             ha="center", fontsize=7.9, color="#475569", style="italic")
    _save(fig, "synth07_morans_i_sample_vs_block")


def make_temporal_chart(temp_df: pd.DataFrame) -> None:
    sub = temp_df[
        (temp_df["scenario_ref"] == "primary_inclusive")
        & (temp_df["scenario_alt"] == "strict_shifted90_wx_pre_day0_sat")
        & (temp_df["subset_id"].isin(["Cohort_C_946", "NoDay0Sat_Land_634"]))
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), sharey=True)
    for ax, tgt, title, unit in [
        (axes[0], "ph_clean", "Soil pH: Shifted-90 vs Inclusive", "ΔMAE (alt − ref, pH units)"),
        (axes[1], "oc_pct_clean", "Organic Carbon: Shifted-90 vs Inclusive", "ΔMAE (alt − ref, % OC)"),
    ]:
        t = sub[sub["target_name"] == tgt]
        models = sorted(t["model_id"].unique().tolist())
        y = np.arange(len(models))
        ax.axvline(0.0, color="#111827", ls="--", lw=1.1)
        for j, (sid, col, lbl) in enumerate([("Cohort_C_946", "#166534", "Matched Land n=946"), ("NoDay0Sat_Land_634", "#D97706", "No-Day0-Sat Land n=634 (all 126 pre-Day-0)")]):
            s = t[t["subset_id"] == sid].set_index("model_id")
            for i, m in enumerate(models):
                r = s.loc[m]
                d = float(r["delta_mae_alt_minus_ref"])
                lo = d - float(r["ci95_lo"])
                hi = float(r["ci95_hi"]) - d
                ax.errorbar(d, i + (j - 0.5) * 0.22, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, capsize=3.5, lw=1.6, ms=6, label=lbl if i == 0 else None)
        ax.set_yticks(y)
        ax.set_yticklabels([SHORT_LABEL.get(m, m) for m in models], fontsize=8.3)
        ax.set_xlabel(unit)
        ax.set_title(title)
        ax.legend(fontsize=7.3, loc="lower right")
    fig.suptitle("Matched-Denominator Temporal Sensitivity (Shifted [d−90, d−1] Weather + Pre-Day-0 Satellite Seq)", fontweight="bold", y=1.02)
    fig.text(0.5, -0.04, "Note: Temporal sensitivity p-values are nominal/unadjusted exploratory (no multiple-comparison adjustment applied).",
             ha="center", fontsize=8, color="#475569", style="italic")
    _save(fig, "synth08_temporal_sensitivity_matched_denominators")


def main() -> None:
    d = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    boot = pd.DataFrame(d["bootstrap_ci_1000"])
    holm = pd.DataFrame(d["holm_adjusted_results"])
    block_df = pd.DataFrame(d["block_influence"])
    corr_hist = pd.DataFrame(d["corrected_historical_comparison_10_heads"])
    soil_cat = pd.DataFrame(d["soil_category_bootstrap_subgroups"])
    moran = pd.DataFrame(d["morans_i_results"])
    temp_df = pd.DataFrame(d["temporal_paired_sensitivity_stats"])
    state_rows = d["state_coverage_descriptive_no_gps"]

    make_ci_leaderboard(boot, "ph_clean", "Final Soil pH Confirmatory Evaluation", "pH units", "synth01_ph_confirmatory_ci_leaderboard", "#166534")
    make_ci_leaderboard(boot, "oc_pct_clean", "Final Soil Organic Carbon Confirmatory Evaluation", "% OC", "synth02_oc_confirmatory_ci_leaderboard", "#C2410C")
    make_paired_holm_chart(holm)
    make_geo_concentration_chart(block_df, state_rows)
    make_trajectory_chart(corr_hist)
    make_high_oc_chart(soil_cat)
    make_morans_chart(moran)
    make_temporal_chart(temp_df)
    print("Generated 8 synthesis charts (16 files PNG+SVG) in", CHART_DIR)


if __name__ == "__main__":
    main()
