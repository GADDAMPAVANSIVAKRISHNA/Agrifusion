"""Phase 7 Step 5 — Generate All 20 Publication-Quality Statistical Charts (PNG + SVG).

Reads ONLY aggregate Step 5 statistical tables and private bootstrap/residual arrays
strictly to render population-level histograms, forest plots, and confidence intervals.
Never renders sample_uids, GPS coordinates, or personally identifying fields.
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
STEP4_PRIV = ROOT / "services/api/model_development/phase7_step4_output/private"
STEP5_DIR = ROOT / "services/api/model_development/phase7_step5_output"
TABLES_DIR = STEP5_DIR / "tables"
PRIV_DIR = STEP5_DIR / "private"
CHARTS_DIR = STEP5_DIR / "charts"

plt.rcParams.update({
    "font.size": 9.3,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT = {
    "S4_opt_xgboost_ph_clean": "S4 Opt XGB",
    "S7_M05": "S7 M05 (MT+Drop)",
    "S6_D01_ph_clean": "S6 D01 MLP",
    "S6_D05_moddrop15_ph_clean": "S6 D05 Drop15",
    "S7_M03": "S7 M03 (MT CNN)",
    "S6_D01_oc_pct_clean": "S6 D01 MLP",
    "S5_A10_random_forest_oc_pct_clean": "S5 A10 RF",
    "S1_ridge_oc_pct_clean": "S1 Ridge",
}

COL = {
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


def _ci_bar(df_sub: pd.DataFrame, title: str, ylabel: str, stem: str, sort_asc: bool = True, allow_neg_line: bool = False) -> list[str]:
    d = df_sub.sort_values("point_estimate", ascending=sort_asc).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    x = np.arange(len(d))
    pt = d["point_estimate"].to_numpy(float)
    lo = d["ci_95_lower"].to_numpy(float)
    hi = d["ci_95_upper"].to_numpy(float)
    yerr = np.vstack([np.maximum(0.0, pt - lo), np.maximum(0.0, hi - pt)])
    bars = ax.bar(x, pt, color=[COL.get(m, "#34495e") for m in d["model_id"]], width=0.56, alpha=0.88)
    ax.errorbar(x, pt, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.4, capsize=4.5, capthick=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(m, m) for m in d["model_id"]], rotation=14, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if allow_neg_line:
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    span = float(max(np.max(np.abs(hi)), np.max(np.abs(lo)), 0.05))
    y_min = min(0.0, float(np.min(lo)) - 0.14 * span)
    y_max = max(float(np.max(hi)) + 0.18 * span, 0.1)
    ax.set_ylim(y_min, y_max)
    for xi, v, h in zip(x, pt, hi):
        ax.text(xi, h + 0.03 * span, f"{v:.4f}", ha="center", va="bottom", fontsize=7.9)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, stem)


def generate_all_step5_charts() -> list[str]:
    ci_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BOOTSTRAP_CONFIDENCE_INTERVALS.csv")
    paired_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PAIRED_COMPARISONS.csv")
    holm_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_HOLM_ADJUSTED_RESULTS.csv")
    moran_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MORANS_I_RESULTS.csv")
    blk_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BLOCK_INFLUENCE.csv")
    sub_df = pd.read_csv(TABLES_DIR / "soil_category_bootstrap_subgroups.csv")
    shift_df = pd.read_csv(TABLES_DIR / "distribution_shift_and_environment_strata.csv")
    temp_df = pd.read_csv(TABLES_DIR / "temporal_paired_sensitivity_stats.csv")
    boot_priv = pd.read_parquet(PRIV_DIR / "bootstrap_replicates_Cohort_A.parquet")
    resid_prim = pd.read_parquet(STEP4_PRIV / "confirmatory_evaluated_residuals_primary.parquet")

    ci_a = ci_df[ci_df["cohort_id"] == "Cohort_A"].copy()
    ci_c = ci_df[ci_df["cohort_id"] == "Cohort_C"].copy()
    out: list[str] = []

    # 1-4: MAE & RMSE with 95% block-bootstrap CIs (Cohort A n=948, 59 blocks, 1,000 reps)
    out += _ci_bar(ci_a[(ci_a["target_name"] == "ph_clean") & (ci_a["metric"] == "mae")], "Soil pH MAE with 95% Spatial Block-Bootstrap CI (Cohort A, n=948, 59 Blocks)", "MAE (pH units)", "fig01_ph_mae_with_ci95", True)
    out += _ci_bar(ci_a[(ci_a["target_name"] == "oc_pct_clean") & (ci_a["metric"] == "mae")], "Organic Carbon MAE with 95% Spatial Block-Bootstrap CI (Cohort A, n=948, 59 Blocks)", "MAE (OC % points)", "fig02_oc_mae_with_ci95", True)
    out += _ci_bar(ci_a[(ci_a["target_name"] == "ph_clean") & (ci_a["metric"] == "rmse")], "Soil pH RMSE with 95% Spatial Block-Bootstrap CI (Cohort A, n=948, 59 Blocks)", "RMSE (pH units)", "fig03_ph_rmse_with_ci95", True)
    out += _ci_bar(ci_a[(ci_a["target_name"] == "oc_pct_clean") & (ci_a["metric"] == "rmse")], "Organic Carbon RMSE with 95% Spatial Block-Bootstrap CI (Cohort A, n=948, 59 Blocks)", "RMSE (OC % points)", "fig04_oc_rmse_with_ci95", True)

    # 5: R2 uncertainty comparison (both targets side-by-side, negative bounds visible)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax, tgt, ttl in [(ax1, "ph_clean", "Soil pH R² with 95% Block-Bootstrap CI (n=948)"), (ax2, "oc_pct_clean", "Organic Carbon R² with 95% Block-Bootstrap CI (n=948)")]:
        d = ci_a[(ci_a["target_name"] == tgt) & (ci_a["metric"] == "r2")].sort_values("point_estimate", ascending=False).reset_index(drop=True)
        x = np.arange(len(d))
        pt, lo, hi = d["point_estimate"].to_numpy(float), d["ci_95_lower"].to_numpy(float), d["ci_95_upper"].to_numpy(float)
        ax.bar(x, pt, color=[COL[m] for m in d["model_id"]], width=0.55, alpha=0.88)
        ax.errorbar(x, pt, yerr=np.vstack([pt - lo, hi - pt]), fmt="none", ecolor="black", elinewidth=1.4, capsize=4)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in d["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel("R² (unclipped; negative allowed)")
        ax.set_ylim(min(-0.1, float(np.min(lo)) - 0.12), max(0.85, float(np.max(hi)) + 0.12))
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig05_r2_uncertainty_comparison")

    # 6: Paired Model Difference Forest Plot (Primary, Secondary, Exploratory separated)
    pa = paired_df[(paired_df["cohort_id"] == "Cohort_A")].copy()
    order_ids = ["P1", "P2", "P3", "P4", "S1", "S2a", "S2b", "S3", "E1", "E2", "E3", "E4", "E5"]
    pa["ord"] = pa["comp_id"].map({k: i for i, k in enumerate(order_ids)})
    pa = pa.sort_values("ord").reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.2))
    for ax, tgt, ttl, unit in [
        (ax1, "ph_clean", "Soil pH Paired ΔMAE (Challenger − Reference, n=948)", "ΔMAE (pH units; < 0 favors challenger)"),
        (ax2, "oc_pct_clean", "Organic Carbon Paired ΔMAE (Challenger − Reference, n=948)", "ΔMAE (OC % pts; < 0 favors challenger)"),
    ]:
        d = pa[pa["target_name"] == tgt].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        for yi, (_, r) in zip(y, d.iterrows()):
            fam = r["family_tier"]
            c = "#1b4f72" if fam == "primary_family" else ("#b9770e" if fam == "secondary_family" else "#7f8c8d")
            mk = "o" if r["holm_reject_family"] else "s"
            ax.plot([r["paired_ci_95_lower"], r["paired_ci_95_upper"]], [yi, yi], color=c, linewidth=2.2)
            ax.scatter([r["observed_delta_mae_a_minus_b"]], [yi], color=c, marker=mk, s=55, zorder=4)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([f"[{r['comp_id']}] {r['comparison_label']}" for _, r in d.iterrows()], fontsize=8.0)
        ax.set_xlabel(unit)
        ax.set_title(ttl)
        ax.grid(axis="x", alpha=0.25)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#1b4f72", lw=2.2, label="Pre-registered Primary"),
        Line2D([0], [0], color="#b9770e", lw=2.2, label="Pre-registered Secondary"),
        Line2D([0], [0], color="#7f8c8d", lw=2.2, label="Exploratory (Separate)"),
        Line2D([0], [0], marker="o", color="black", lw=0, label="Holm p < 0.05"),
        Line2D([0], [0], marker="s", color="black", lw=0, label="Inconclusive (p >= 0.05)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    out += _save(fig, "fig06_paired_model_difference_forest")

    # 7: Holm-Adjusted Significance Comparison (Raw vs Holm-adjusted p-values)
    hf_a = holm_df[(holm_df["cohort_id"] == "Cohort_A") & (holm_df["holm_family"].isin(["Primary_Pooled4", "Secondary_Pooled4", "Exploratory_Separate5"]))].copy()
    hf_a["ord"] = hf_a["comp_id"].map({k: i for i, k in enumerate(order_ids)})
    hf_a = hf_a.sort_values("ord").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    x = np.arange(len(hf_a))
    w = 0.34
    ax.bar(x - w / 2, hf_a["raw_p_signflip"], width=w, color="#5dade2", label="Raw Paired Block Sign-Flip p (10,000 perms)")
    ax.bar(x + w / 2, hf_a["holm_adjusted_p"], width=w, color="#c0392b", label="Holm-Bonferroni Adjusted p (within family)")
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1.1, label="α = 0.05 Threshold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['comp_id']}\n({r['target_name'][:2].upper()})" for _, r in hf_a.iterrows()], fontsize=8.0)
    ax.set_ylabel("Two-Sided p-value")
    ax.set_title("Paired Block Sign-Flip Permutation p-values: Raw vs Holm-Bonferroni Adjusted (Cohort A, 59 Blocks)")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig07_holm_adjusted_significance")

    # 8: Spatial Bootstrap Distributions (Cohort A 1,000 replicates)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    for mid in ["S4_opt_xgboost_ph_clean", "S7_M05", "S6_D01_ph_clean", "S6_D05_moddrop15_ph_clean", "S7_M03"]:
        vals = boot_priv[(boot_priv["model_id"] == mid) & (boot_priv["target_name"] == "ph_clean")]["mae"]
        ax1.hist(vals, bins=28, density=True, histtype="step", linewidth=1.6, color=COL[mid], label=SHORT[mid])
    ax1.set_title("Spatial Block-Bootstrap MAE Distributions — Soil pH (1,000 reps)")
    ax1.set_xlabel("Resampled MAE (pH units)")
    ax1.set_ylabel("Density")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.2)
    for mid in ["S7_M05", "S6_D01_oc_pct_clean", "S7_M03", "S1_ridge_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean"]:
        vals = boot_priv[(boot_priv["model_id"] == mid) & (boot_priv["target_name"] == "oc_pct_clean")]["mae"]
        ax2.hist(vals, bins=28, density=True, histtype="step", linewidth=1.6, color=COL[mid], label=SHORT[mid])
    ax2.set_title("Spatial Block-Bootstrap MAE Distributions — OC (1,000 reps)")
    ax2.set_xlabel("Resampled MAE (OC % points)")
    ax2.set_ylabel("Density")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    out += _save(fig, "fig08_spatial_bootstrap_distributions")

    # 9: Sample-Weighted vs Equal-Block-Weighted Performance with 95% CIs (Cohort C Land n=946, 57 blocks)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax, tgt, ttl, ylab in [(ax1, "ph_clean", "Soil pH: Sample vs Equal-Block MAE (Cohort C, 57 Blocks)", "MAE (pH units)"), (ax2, "oc_pct_clean", "OC: Sample vs Equal-Block MAE (Cohort C, 57 Blocks)", "MAE (OC % pts)")]:
        sw = ci_c[(ci_c["target_name"] == tgt) & (ci_c["metric"] == "mae")].sort_values("point_estimate").reset_index(drop=True)
        bw = ci_c[(ci_c["target_name"] == tgt) & (ci_c["metric"] == "equal_block_weighted_mae")].set_index("model_id").loc[sw["model_id"]].reset_index()
        x = np.arange(len(sw))
        w = 0.34
        ax.bar(x - w / 2, sw["point_estimate"], width=w, color="#2874a6", label="Sample-Weighted MAE (n=946)")
        ax.errorbar(x - w / 2, sw["point_estimate"], yerr=np.vstack([sw["point_estimate"] - sw["ci_95_lower"], sw["ci_95_upper"] - sw["point_estimate"]]), fmt="none", ecolor="black", capsize=3.5)
        ax.bar(x + w / 2, bw["point_estimate"], width=w, color="#a93226", label="Equal-Block-Weighted Mean MAE (57 Blocks)")
        ax.errorbar(x + w / 2, bw["point_estimate"], yerr=np.vstack([bw["point_estimate"] - bw["ci_95_lower"], bw["ci_95_upper"] - bw["point_estimate"]]), fmt="none", ecolor="black", capsize=3.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in sw["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=7.6)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig09_sample_vs_block_weighted_ci")

    # 10: Dominant-Block Influence Analysis (Aggregate Exclusions)
    agg_b = blk_df[blk_df["analysis_type"] == "aggregate_exclusion"].copy()
    sc_ord = [s for s in ["Cohort_A_all", "Cohort_C_land", "Excl_Dom1_ind7755_50km_74_80_n189", "Excl_Dom2_ind7755_50km_101_83_n168", "Excl_Dom3_ind7755_50km_97_87_n114", "Excl_All_Top3_Rem475"]]
    sc_lbls = ["Cohort A\n(n=948)", "Cohort C\n(n=946)", "Excl Dom1\n(-189)", "Excl Dom2\n(-168)", "Excl Dom3\n(-114)", "Excl Top3\n(n=475)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    for ax, tgt, ttl, ylab in [(ax1, "ph_clean", "Soil pH MAE Under Dominant-Block Exclusions", "MAE (pH units)"), (ax2, "oc_pct_clean", "OC MAE Under Dominant-Block Exclusions", "MAE (OC % pts)")]:
        sub = agg_b[agg_b["target_name"] == tgt]
        x = np.arange(len(sc_ord))
        for mid in sub["model_id"].unique():
            ys = [float(sub[(sub["scenario_id"] == sc) & (sub["model_id"] == mid)]["mae"].iloc[0]) for sc in sc_ord]
            ax.plot(x, ys, marker="o", linewidth=1.7, color=COL[mid], label=SHORT[mid])
        ax.set_xticks(x)
        ax.set_xticklabels(sc_lbls, fontsize=8.0)
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=7.6)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig10_dominant_block_influence")

    # 11: Leave-One-Block-Out (57 terrestrial blocks) Performance Stability
    lobo = blk_df[blk_df["analysis_type"] == "lobo_single_block"].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    for ax, tgt, ttl, ylab in [(ax1, "ph_clean", "Soil pH LOBO ΔMAE Across 57 Land Blocks", "ΔMAE vs Full Cohort C (pH units)"), (ax2, "oc_pct_clean", "OC LOBO ΔMAE Across 57 Land Blocks", "ΔMAE vs Full Cohort C (OC % pts)")]:
        sub = lobo[lobo["target_name"] == tgt]
        mids = sorted(sub["model_id"].unique())
        data = [sub[sub["model_id"] == m]["delta_mae_vs_cohort_c"].to_numpy() for m in mids]
        bp = ax.boxplot(data, tick_labels=[SHORT[m] for m in mids], patch_artist=True, showfliers=True)
        for p, m in zip(bp["boxes"], mids):
            p.set_facecolor(COL[m]); p.set_alpha(0.6)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig11_lobo_performance_stability")

    # 12: Residual Spatial Autocorrelation (Moran's I on Cohort C Land)
    mc = moran_df[(moran_df["cohort_id"] == "Cohort_C") & (~moran_df["is_supplementary"])].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    for ax, tgt, ttl in [(ax1, "ph_clean", "Soil pH Residual Moran's I (EPSG:7755, Cohort C Land)"), (ax2, "oc_pct_clean", "OC Residual Moran's I (EPSG:7755, Cohort C Land)")]:
        s_l = mc[(mc["target_name"] == tgt) & (mc["scale"] == "sample_level")].sort_values("moran_i", ascending=False).reset_index(drop=True)
        b_l = mc[(mc["target_name"] == tgt) & (mc["scale"] == "block_centroid_level")].set_index("model_id").loc[s_l["model_id"]].reset_index()
        x = np.arange(len(s_l))
        w = 0.34
        ax.bar(x - w / 2, s_l["moran_i"], width=w, color="#1f618d", label="Sample-level k=6 NN (n=946)")
        ax.bar(x + w / 2, b_l["moran_i"], width=w, color="#b03a2e", label="Block-centroid k=6 NN (57 blocks)")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in s_l["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel("Moran's I")
        ax.legend(frameon=False, fontsize=7.6)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig12_residual_spatial_autocorrelation_morans_i")

    # 13 & 14: Separate Soil pH & OC Residual Distributions (Cohort A)
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    for mid in ["S4_opt_xgboost_ph_clean", "S7_M05", "S6_D01_ph_clean", "S6_D05_moddrop15_ph_clean", "S7_M03"]:
        r = resid_prim[(resid_prim["model_id"] == mid) & (resid_prim["target_name"] == "ph_clean")]["residual_pred_minus_true"]
        ax.hist(r, bins=36, density=True, histtype="step", linewidth=1.7, color=COL[mid], label=f"{SHORT[mid]} (bias={r.mean():+.3f})")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Soil pH Residual Distributions (Predicted − Observed, Cohort A n=948)")
    ax.set_xlabel("Residual (pH units)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    out += _save(fig, "fig13_ph_residual_distribution")

    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    for mid in ["S7_M05", "S6_D01_oc_pct_clean", "S7_M03", "S1_ridge_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean"]:
        r = resid_prim[(resid_prim["model_id"] == mid) & (resid_prim["target_name"] == "oc_pct_clean")]["residual_pred_minus_true"]
        ax.hist(r, bins=40, range=(-3.0, 1.5), density=True, histtype="step", linewidth=1.7, color=COL[mid], label=f"{SHORT[mid]} (bias={r.mean():+.3f})")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Organic Carbon Residual Distributions (Predicted − Observed, Cohort A n=948)")
    ax.set_xlabel("Residual (OC % points)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    out += _save(fig, "fig14_oc_residual_distribution")

    # 15: Organic Carbon Variance Compression (pred_std / obs_std with 95% CIs)
    oc_rat = ci_a[(ci_a["target_name"] == "oc_pct_clean") & (ci_a["metric"] == "pred_obs_std_ratio")].sort_values("point_estimate", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = np.arange(len(oc_rat))
    pt, lo, hi = oc_rat["point_estimate"].to_numpy(float), oc_rat["ci_95_lower"].to_numpy(float), oc_rat["ci_95_upper"].to_numpy(float)
    ax.bar(x, pt, color=[COL[m] for m in oc_rat["model_id"]], width=0.55, alpha=0.88)
    ax.errorbar(x, pt, yerr=np.vstack([pt - lo, hi - pt]), fmt="none", ecolor="black", elinewidth=1.4, capsize=4.5)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Ideal Dispersion Ratio = 1.0")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in oc_rat["model_id"]], rotation=15, ha="right")
    ax.set_ylabel("Predicted Std / Observed Std")
    ax.set_title("Organic Carbon Variance Compression (95% Spatial Block-Bootstrap CI, n=948)")
    ax.set_ylim(0.0, 1.15)
    for xi, v, h in zip(x, pt, hi):
        ax.text(xi, h + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.1)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    out += _save(fig, "fig15_oc_variance_compression")

    # 16: High-Carbon Underprediction & Low-Carbon Overprediction with 95% CIs
    oc_sg = sub_df[sub_df["target_name"] == "oc_pct_clean"].copy()
    sg_ord = ["Low (<0.40%)", "Medium (0.40-0.75%)", "High (>0.75%)", "High (>=1.00%) [Exploratory]"]
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    mids_oc = ["S7_M05", "S6_D01_oc_pct_clean", "S7_M03", "S1_ridge_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean"]
    w = 0.16
    x = np.arange(len(sg_ord))
    for i, mid in enumerate(mids_oc):
        rows = [oc_sg[(oc_sg["model_id"] == mid) & (oc_sg["subgroup"] == s)].iloc[0] for s in sg_ord]
        pt = np.array([r["mean_bias_pred_minus_true"] for r in rows])
        lo = np.array([r["bias_ci95_lo"] for r in rows])
        hi = np.array([r["bias_ci95_hi"] for r in rows])
        ax.bar(x + (i - 2) * w, pt, width=w, color=COL[mid], label=SHORT[mid], alpha=0.88)
        ax.errorbar(x + (i - 2) * w, pt, yerr=np.vstack([np.maximum(0.0, pt - lo), np.maximum(0.0, hi - pt)]), fmt="none", ecolor="black", elinewidth=1.0, capsize=2.5)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["Low (<0.40%)\nn=223", "Medium (0.40-0.75%)\nn=337", "High (>0.75%)\nn=388", "High (>=1.00%)*\nn=139 [Exploratory]"])
    ax.set_ylabel("Mean Signed Bias (Pred − Obs, OC % pts)")
    ax.set_title("Organic Carbon Bias Across Pre-Registered & Exploratory Regimes (95% Block-Bootstrap CI)")
    ax.legend(frameon=False, ncol=3, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)
    out += _save(fig, "fig16_high_carbon_underprediction")

    # 17: Out-of-Distribution Performance (|z|<=5 vs |z|>5 Land, R² allowed negative!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    in_env = shift_df[shift_df["stratum"] == "OOD |z|<=5 Land (n=766)"]
    ood = shift_df[shift_df["stratum"] == "OOD Extreme |z|>5 Land (n=180)"]
    for ax, tgt, ttl in [(ax1, "ph_clean", "Soil pH R²: In-Envelope (n=766) vs |z|>5 OOD (n=180)"), (ax2, "oc_pct_clean", "OC R²: In-Envelope (n=766) vs |z|>5 OOD (n=180)")]:
        d1 = in_env[in_env["target_name"] == tgt].sort_values("r2", ascending=False).reset_index(drop=True)
        d2 = ood[ood["target_name"] == tgt].set_index("model_id").loc[d1["model_id"]].reset_index()
        x = np.arange(len(d1))
        w = 0.34
        ax.bar(x - w / 2, d1["r2"], width=w, color="#2e86c1", label="|z| <= 5 Land (n=766)")
        ax.bar(x + w / 2, d2["r2"], width=w, color="#cb4335", label="Extreme OOD |z| > 5 Land (n=180)")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in d1["model_id"]], rotation=15, ha="right")
        ax.set_ylabel("R² (unclipped; negative allowed)")
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=7.8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig17_ood_performance_comparison")

    # 18: Missing-Modality Robustness (Complete n=919 vs Incomplete Sat Land n=27)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    cb = shift_df[shift_df["stratum"] == "Complete 5-Mod (Cohort B, 919)"]
    inc = shift_df[shift_df["stratum"] == "Incomplete Sat Land (n=27)"]
    for ax, tgt, ttl, ylab in [(ax1, "ph_clean", "Soil pH: Complete (n=919) vs Incomplete Sat (n=27 Land)", "MAE (pH units)"), (ax2, "oc_pct_clean", "OC: Complete (n=919) vs Incomplete Sat (n=27 Land)", "MAE (OC % pts)")]:
        d1 = cb[cb["target_name"] == tgt].sort_values("mae").reset_index(drop=True)
        d2 = inc[inc["target_name"] == tgt].set_index("model_id").loc[d1["model_id"]].reset_index()
        x = np.arange(len(d1))
        w = 0.34
        ax.bar(x - w / 2, d1["mae"], width=w, color="#2e86c1", label="Complete 5-Modality (n=919)")
        ax.bar(x + w / 2, d2["mae"], width=w, color="#e67e22", label="Missing >=1 Sat Modality (n=27 Land)")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in d1["model_id"]], rotation=15, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=7.8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig18_missing_modality_robustness")

    # 19: Temporal Sensitivity Paired ΔMAE with 95% CIs (Cohort C n=946 & Strict 634 matched!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    t_946 = temp_df[(temp_df["subset_id"] == "Cohort_C_946") & (temp_df["scenario_ref"] == "primary_inclusive") & (temp_df["scenario_alt"] == "strict_shifted90_wx_pre_day0_sat")]
    t_634 = temp_df[(temp_df["subset_id"] == "NoDay0Sat_Land_634")]
    for ax, tgt, ttl, ylab in [(ax1, "ph_clean", "Soil pH: Matched Paired ΔMAE (Shifted 90d − Primary)", "ΔMAE (pH units)"), (ax2, "oc_pct_clean", "OC: Matched Paired ΔMAE (Shifted 90d − Primary)", "ΔMAE (OC % pts)")]:
        d1 = t_946[t_946["target_name"] == tgt].sort_values("model_id").reset_index(drop=True)
        d2 = t_634[t_634["target_name"] == tgt].set_index("model_id").loc[d1["model_id"]].reset_index()
        x = np.arange(len(d1))
        ax.errorbar(x - 0.14, d1["delta_mae_alt_minus_ref"], yerr=np.vstack([d1["delta_mae_alt_minus_ref"] - d1["ci95_lo"], d1["ci95_hi"] - d1["delta_mae_alt_minus_ref"]]), fmt="o", color="#1b4f72", capsize=4, label="Cohort C Land (n=946, matched)")
        ax.errorbar(x + 0.14, d2["delta_mae_alt_minus_ref"], yerr=np.vstack([d2["delta_mae_alt_minus_ref"] - d2["ci95_lo"], d2["ci95_hi"] - d2["delta_mae_alt_minus_ref"]]), fmt="s", color="#b03a2e", capsize=4, label="No-Day0-Sat Land (n=634, strictly all pre-Day0)")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in d1["model_id"]], rotation=15, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=7.6)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out += _save(fig, "fig19_temporal_sensitivity_paired_ci")

    # 20: Multitask Architecture Comparison (S7_M03 vs S7_M05 vs Single-Target Companions)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    mt_ph = ci_c[(ci_c["target_name"] == "ph_clean") & (ci_c["model_id"].isin(["S7_M03", "S7_M05", "S6_D05_moddrop15_ph_clean", "S6_D01_ph_clean"]))]
    mt_oc = ci_c[(ci_c["target_name"] == "oc_pct_clean") & (ci_c["model_id"].isin(["S7_M03", "S7_M05", "S6_D01_oc_pct_clean"]))]
    for ax, df_x, met, ttl, ylab in [
        (axes[0], mt_ph, "mae", "Soil pH MAE (Cohort C, 95% CI)", "MAE (pH units)"),
        (axes[1], mt_oc, "mae", "OC MAE (Cohort C, 95% CI)", "MAE (OC % pts)"),
        (axes[2], mt_oc, "equal_block_weighted_mae", "OC Equal-Block MAE (57 Blocks)", "Equal-Block MAE (OC % pts)"),
    ]:
        d = df_x[df_x["metric"] == met].sort_values("point_estimate").reset_index(drop=True)
        x = np.arange(len(d))
        pt, lo, hi = d["point_estimate"].to_numpy(float), d["ci_95_lower"].to_numpy(float), d["ci_95_upper"].to_numpy(float)
        ax.bar(x, pt, color=[COL[m] for m in d["model_id"]], width=0.52, alpha=0.88)
        ax.errorbar(x, pt, yerr=np.vstack([pt - lo, hi - pt]), fmt="none", ecolor="black", capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in d["model_id"]], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Multitask (M03 Shared vs M05 Attention+Dropout) & Single-Target DL Companions", y=1.02)
    fig.tight_layout()
    out += _save(fig, "fig20_multitask_architecture_comparison")

    assert len(out) == 40, f"Expected 40 chart files (20 PNG + 20 SVG), got {len(out)}"
    return out


if __name__ == "__main__":
    res = generate_all_step5_charts()
    print(json.dumps({"charts_generated": len(res), "pairs": len(res) // 2}, indent=2))
