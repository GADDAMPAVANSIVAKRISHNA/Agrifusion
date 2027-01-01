"""Phase 8 Step 5 — Generate publication-quality PNG & SVG diagram and reliability charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent / "phase8_step5_output"
LOGS_DIR = OUT_DIR / "logs"
CHARTS_DIR = OUT_DIR / "charts"
DIAG_DIR = OUT_DIR / "diagrams"


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _short(mid: str) -> str:
    return (
        mid.replace("S4_opt_xgboost_ph_clean", "S4 XGB pH")
        .replace("S6_D01_oc_pct_clean", "D01 OC")
        .replace("S6_D01_ph_clean", "D01 pH")
        .replace("S6_D05_moddrop15_ph_clean", "D05 md15 pH")
        .replace("S5_A10_random_forest_oc_pct_clean", "A10 RF OC")
        .replace("S1_ridge_oc_pct_clean", "S1 Ridge OC")
    )


def main() -> None:
    shift_df = pd.read_csv(OUT_DIR / "AGRIFUSION_COVARIATE_SHIFT_AUDIT.csv")
    mod_shift_df = pd.read_csv(OUT_DIR / "AGRIFUSION_MODALITY_SHIFT_SUMMARY.csv")
    ood_val_df = pd.read_csv(OUT_DIR / "AGRIFUSION_MULTIMETHOD_OOD_VALIDATION_1500.csv")
    stab_df = pd.read_csv(OUT_DIR / "AGRIFUSION_PERTURBATION_STABILITY.csv")
    drop_df = pd.read_csv(OUT_DIR / "AGRIFUSION_MODALITY_DROPOUT_SENSITIVITY.csv")
    tier_df = pd.read_csv(OUT_DIR / "AGRIFUSION_RELIABILITY_TIER_SUMMARY.csv")
    dis_obj = json.loads((OUT_DIR / "AGRIFUSION_CROSS_MODEL_DISAGREEMENT.json").read_text(encoding="utf-8"))
    gates_df = pd.read_csv(OUT_DIR / "AGRIFUSION_PHASE_8_STEP_5_UPDATED_GATES.csv")

    # Diagram 1: 7-Pillar Reliability & Uncertainty-Separation Architecture
    fig, ax = plt.subplots(figsize=(14.0, 6.2))
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 6.5); ax.axis("off")
    ax.text(7.2, 6.18, "AgriFusion Reliability, Shift, Stability & Calibration-Readiness Architecture (Phase 8 Step 5)", ha="center", va="center", fontsize=12.4, fontweight="bold", color="#102a43")
    ax.text(7.2, 5.82, "Isolated Wrapper Around Sealed agrifusion_inference_engine  |  Engineering Reliability != Calibrated Prediction Uncertainty (Gate 10 BLOCKED)", ha="center", va="center", fontsize=8.8, color="#486581")

    def box(x, y, w, h, title, body, fc, ec, ls="-"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.4, linestyle=ls))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#102a43")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.2, color="#243b53", linespacing=1.28)

    box(0.25, 3.3, 2.15, 2.0, "1. Input & Schema", "Model-scoped 44 / 126\nCompleteness & Inf Guard\nPhysical Bounds\nMissing Modalities", "#eff6ff", "#1d4ed8")
    box(2.65, 3.3, 2.15, 2.0, "2. Temporal & Spatial", "Seq Len / Age / Truncation\nLandsat LST QA Check\nUTM Clearance & TIRS Px\nZero GPS Transmitted", "#e6fffa", "#0f766e")
    box(5.05, 3.3, 2.15, 2.0, "3. Multi-Method OOD", "Univariate |z|>5 & Min/Max\nReg. Mahalanobis > p99\nSVD-PCA Recon > p99\nKS / PSI / SMD Shift", "#fef3c7", "#b45309")
    box(7.45, 3.3, 2.15, 2.0, "4. Frozen Engine", "Sealed Step 4 Wrapper\nOption B (Py3.14 / Py3.11)\n8 Bundles / 10 Heads\nSHA-256 Immutable", "#f0fdf4", "#15803d")
    box(9.85, 3.3, 2.15, 2.0, "5. Stability & Spread", "Noise Jitter 1/2/5% SD\nSensor Dropout Deltas\nActive Model Spread\n(NO Fake Ensembling!)", "#fdf4ff", "#7e22ce")
    box(12.25, 3.3, 1.9, 2.0, "6. Decision Policy", "WITHHELD_UNRELIABLE\nRESEARCH_ONLY\nEXP_LOW / CAUTION\nEXP_ELIGIBLE", "#fef2f2", "#b91c1c")

    box(0.25, 0.9, 13.9, 1.25, "7. Calibration Readiness & Strict Scientific Honesty Gate (Gate 10 & Gate 15 BLOCKED)",
        "Real Calibrated Prediction Intervals: CALIBRATION_UNAVAILABLE_BLOCKED (NULL) — 1,500 test & 948 confirmatory labels MUST NOT be repurposed.\nConformal Framework (split + block-exchangeable): Verified STRICTLY on synthetic data (SYNTHETIC_FRAMEWORK_TEST_ONLY). Zero % confidence fabricated.", "#f8fafc", "#475569", "--")
    for x1, x2 in [(2.42, 2.63), (4.82, 5.03), (7.22, 7.43), (9.62, 9.83), (12.02, 12.23)]:
        ax.annotate("", xy=(x2, 4.3), xytext=(x1, 4.3), arrowprops=dict(arrowstyle="->", lw=1.4, color="#334e68"))
    _save(fig, DIAG_DIR, "diag_01_reliability_assessment_architecture")

    # Chart 1: Covariate Shift (train n=7,000 vs val n=1,500) — Modality Summary & Top 12 Features by PSI
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    axes[0].bar(mod_shift_df["modality"], mod_shift_df["max_psi"], color="#0284c7", alpha=0.85, label="Max PSI")
    axes[0].bar(mod_shift_df["modality"], mod_shift_df["mean_psi"], color="#0f766e", alpha=0.9, label="Mean PSI")
    axes[0].axhline(0.10, color="#d97706", ls="--", lw=1.1, label="Minor shift (0.10)")
    axes[0].axhline(0.25, color="#dc2626", ls=":", lw=1.1, label="Major shift (0.25)")
    axes[0].set_ylabel("Population Stability Index (PSI)"); axes[0].set_title("Train vs Validation Shift by Modality (n=7,000 vs 1,500)", fontsize=9.8, fontweight="bold")
    axes[0].legend(fontsize=7.6); axes[0].grid(axis="y", alpha=0.25)

    top_s = shift_df.sort_values("psi", ascending=False).head(12).iloc[::-1]
    axes[1].barh(top_s["feature"], top_s["psi"], color=["#dc2626" if v >= 0.25 else ("#d97706" if v >= 0.10 else "#2563eb") for v in top_s["psi"]])
    axes[1].axvline(0.10, color="#d97706", ls="--", lw=1.0)
    axes[1].set_xlabel("PSI (Target-Free Covariate Shift)"); axes[1].set_title("Top 12 Predictors by Validation-vs-Train PSI", fontsize=9.8, fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=7.4); axes[1].grid(axis="x", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_01_covariate_shift_psi")

    # Chart 2: Multi-Method OOD Screening Comparison (44 static vs 126 full, n=1,500 validation)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    cats = ["Any Multi-Method\nOOD", "Univariate Union\n(Legacy-Compat)", "Mahalanobis\n> Train p99", "SVD-PCA Recon\n> Train p99", "Univariate\n|z| > 5"]
    v126 = ood_val_df.loc[ood_val_df["feature_scope"] == "126_full"].iloc[0]
    v44 = ood_val_df.loc[ood_val_df["feature_scope"] == "44_static"].iloc[0]
    vals_126 = [v126["any_multimethod_ood_pct"], v126["legacy_univariate_union_pct"], v126["mahalanobis_gt_p99_pct"], v126["pca_recon_gt_p99_pct"], v126["univariate_z_gt5_count"] / 15.0]
    vals_44 = [v44["any_multimethod_ood_pct"], v44["legacy_univariate_union_pct"], v44["mahalanobis_gt_p99_pct"], v44["pca_recon_gt_p99_pct"], v44["univariate_z_gt5_count"] / 15.0]
    x = np.arange(len(cats))
    b1 = ax.bar(x - 0.19, vals_126, 0.36, color="#7e22ce", label="126-feature full tabular")
    b2 = ax.bar(x + 0.19, vals_44, 0.36, color="#059669", label="44-feature static")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", fontsize=7.6)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.4); ax.set_ylabel("% of Validation Rows Flagged (n=1,500)")
    ax.set_title("Model-Scoped Multi-Method OOD Screening on Validation Set (Target-Free)", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=8.3); ax.grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_02_multimethod_ood_comparison")

    # Chart 3: Perturbation Stability (p95 |delta| at 1%, 2%, 5% train SD noise)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    for ax_i, tgt, ttl in [(axes[0], "ph_clean", "Soil pH — p95 |Δ| Under Bounded Noise"), (axes[1], "oc_pct_clean", "Organic Carbon (% OC) — p95 |Δ| Under Bounded Noise")]:
        sub = stab_df[stab_df["target"] == tgt]
        mids = sorted(sub["model_id"].unique())
        xm = np.arange(len(mids))
        for off, pnm, col, lbl in [(-0.24, "noise_1pct_std", "#0284c7", "1% SD"), (0.0, "noise_2pct_std", "#d97706", "2% SD"), (0.24, "noise_5pct_std", "#dc2626", "5% SD")]:
            ys = [float(sub[(sub["model_id"] == m) & (sub["perturbation"] == pnm)]["p95_abs_delta"].iloc[0]) for m in mids]
            ax_i.bar(xm + off, ys, 0.22, color=col, label=lbl)
        ax_i.set_xticks(xm); ax_i.set_xticklabels([_short(m) for m in mids], rotation=22, fontsize=7.8)
        ax_i.set_ylabel("p95 |Perturbed − Baseline|"); ax_i.set_title(ttl, fontsize=9.8, fontweight="bold")
        ax_i.legend(fontsize=7.6); ax_i.grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_03_perturbation_stability")

    # Chart 4: Single-Modality Dropout Sensitivity (p95 |delta| for compatible sensor-consuming heads)
    d_ok = drop_df[drop_df["n_comparable"] > 0].copy()
    d_ok["lbl"] = d_ok.apply(lambda r: f"{_short(r['model_id'])}\n({r['target'].replace('_clean','')})", axis=1)
    fig, ax = plt.subplots(figsize=(12.4, 4.7))
    heads = list(dict.fromkeys(d_ok["lbl"]))
    xh = np.arange(len(heads))
    grps = [
        ("S1", ["drop_sentinel1", "drop_s1_seq"], "#2563eb"),
        ("S2", ["drop_sentinel2", "drop_s2_seq"], "#059669"),
        ("Landsat All", ["drop_landsat", "drop_ls_seq"], "#d97706"),
        ("LS Thermal Only", ["drop_landsat_thermal", "drop_ls_thermal"], "#dc2626"),
    ]
    for gi, (g_lbl, p_opts, col) in enumerate(grps):
        vals = []
        for h_lbl in heads:
            sub = d_ok[(d_ok["lbl"] == h_lbl) & (d_ok["perturbation"].isin(p_opts))]
            vals.append(float(sub["p95_abs_delta"].iloc[0]) if len(sub) else 0.0)
        ax.bar(xh + (gi - 1.5) * 0.19, vals, 0.18, color=col, label=g_lbl)
    ax.set_xticks(xh); ax.set_xticklabels(heads, rotation=16, fontsize=8.0)
    ax.set_ylabel("p95 |Dropout − Baseline| (native target units)")
    ax.set_title("Single-Modality Dropout Sensitivity Across Satellite-Consuming Frozen Heads (n=128)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0); ax.grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_04_modality_dropout_sensitivity")

    # Chart 5: Reliability Decision Tiers (n=1,280 head decisions) & Updated 15 Gates
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.7))
    tiers = ["WITHHELD_UNRELIABLE", "RESEARCH_ONLY_SUPPRESSED", "EXPERIMENTAL_LOW_RELIABILITY", "EXPERIMENTAL_CAUTION", "EXPERIMENTAL_ELIGIBLE"]
    t_short = ["Withheld", "Research\nOnly", "Exp.\nLow Rel.", "Exp.\nCaution", "Exp.\nEligible"]
    t_cols = ["#991b1b", "#6b21a8", "#dc2626", "#d97706", "#059669"]
    t_vals = [int(tier_df[c].sum()) for c in tiers]
    bars_t = axes[0].bar(t_short, t_vals, color=t_cols, width=0.58)
    for b, v in zip(bars_t, t_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 12, str(v), ha="center", fontsize=8.6, fontweight="bold")
    axes[0].set_ylabel("Head Decisions (8 Bundles / 10 Heads × 128)"); axes[0].set_title("Reliability Decision Tiers (Zero Production Approved)", fontsize=9.8, fontweight="bold")
    axes[0].set_ylim(0, max(t_vals) * 1.18 + 20); axes[0].grid(axis="y", alpha=0.25)

    gc = gates_df["status"].value_counts().to_dict()
    g_cats = ["PASS", "PARTIAL", "BLOCKED", "NOT_TESTED"]
    g_vals = [int(gc.get(c, 0)) for c in g_cats]
    g_cols = ["#059669", "#d97706", "#dc2626", "#64748b"]
    bars_g = axes[1].bar(g_cats, g_vals, color=g_cols, width=0.55)
    for b, v in zip(bars_g, g_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.2, str(v), ha="center", fontsize=9.6, fontweight="bold")
    axes[1].set_ylim(0, 11.5); axes[1].set_ylabel("Number of Gates (of 15)")
    axes[1].set_title("Updated Gates After Phase 8 Step 5\n(Gate 10 & Gate 15 Strictly Remain BLOCKED)", fontsize=9.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_05_reliability_tiers_and_gates")

    # Chart 6: Active-Model Pairwise Max Disagreement Context (pH vs OC)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    for ax_i, key, ttl in [(axes[0], "ph_active_5", "Soil pH — Mean Pairwise |Δ| Across 5 Active Models"), (axes[1], "oc_active_3", "Organic Carbon (% OC) — Mean Pairwise |Δ| Across 3 Active Models")]:
        pairs = dis_obj[key]["all_pair_mean_abs_diff"]
        plbls = [k.replace("__vs__", "\nvs ").replace("S4_opt_xgboost_ph_clean", "S4_XGB").replace("S6_D01_ph_clean", "D01_pH").replace("S6_D01_oc_pct_clean", "D01_OC").replace("S6_D05_moddrop15_ph_clean", "D05_md15") for k in pairs.keys()]
        pvals = list(pairs.values())
        ax_i.barh(plbls, pvals, color="#0284c7" if key == "ph_active_5" else "#0f766e")
        ax_i.set_xlabel("Mean |Model A − Model B| (n=128 dev fixtures)")
        ax_i.set_title(ttl + "\n(Spread != Calibrated Interval!)", fontsize=9.2, fontweight="bold")
        ax_i.tick_params(axis="y", labelsize=7.2); ax_i.grid(axis="x", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_06_cross_model_disagreement")

    print("GENERATED 1 DIAGRAM + 6 CHARTS (PNG + SVG = 14 FILES)")


if __name__ == "__main__":
    main()
