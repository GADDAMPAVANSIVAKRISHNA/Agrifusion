"""AgriFusion – Final Research Evaluation & Confirmatory Synthesis Dashboard (v2.1 Final Quality Update).

Strictly read-only over verified aggregate Phase 6 & Phase 7 Step 1–6 artifacts.
- ZERO model training or live inference executed.
- ZERO private GPS coordinates, sample_uid values, raw laboratory records, or private row-level residuals loaded or exposed.
- Regression metrics (MAE, MSE, RMSE, R², Bias, Median AE, P90/P95, dispersion ratio, equal-block-weighted MAE)
  are NEVER labeled as classification accuracy, precision, recall, or F1.
- Original `model_evaluation/app.py` (v1) is preserved untouched for backwards compatibility.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

AGRIFUSION_WEB_URL = os.environ.get("AGRIFUSION_WEB_URL", "http://localhost:3000")
CONSOLIDATED_JSON = PROJECT_ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json"
CONSOLIDATED_CSV = PROJECT_ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv"
PROVENANCE_JSON = PROJECT_ROOT / "AGRIFUSION_DASHBOARD_DATA_PROVENANCE.json"
STEP6_OUT = PROJECT_ROOT / "services" / "api" / "model_development" / "phase7_step6_output"
STEP5_CHARTS = PROJECT_ROOT / "services" / "api" / "model_development" / "phase7_step5_output" / "charts"
STEP6_CHARTS = STEP6_OUT / "charts"
STEP6_DIAGRAMS = STEP6_OUT / "diagrams"

TARGET_LABELS = {
    "ph_clean": "Soil pH",
    "oc_pct_clean": "Soil Organic Carbon (%)",
}
TARGET_UNITS = {
    "ph_clean": "pH units",
    "oc_pct_clean": "% (percentage points)",
}

st.set_page_config(
    page_title="AgriFusion – Final Research Evaluation Dashboard (v2.1 Final)",
    page_icon=":seedling:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    .hero-banner {
        background: linear-gradient(120deg, #14532D 0%, #166534 55%, #15803D 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.15rem;
        box-shadow: 0 2px 8px rgba(20, 83, 45, 0.12);
    }
    .hero-banner h1 { color: #FFFFFF; font-size: 1.55rem; margin: 0 0 0.25rem 0; }
    .hero-banner p { color: #DCFCE7; font-size: 0.91rem; margin: 0; }
    .pill-eval {
        display: inline-block; background: #DCFCE7; color: #166534;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.78rem;
    }
    .pill-warn {
        display: inline-block; background: #FEF3C7; color: #92400E;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.78rem;
    }
    .pill-block {
        display: inline-block; background: #FEE2E2; color: #991B1B;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.78rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=600)
def load_consolidated_data() -> dict[str, Any]:
    if not CONSOLIDATED_JSON.exists() or not CONSOLIDATED_CSV.exists():
        return {}
    data = json.loads(CONSOLIDATED_JSON.read_text(encoding="utf-8"))
    cons_df = pd.read_csv(CONSOLIDATED_CSV)
    prov = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8")) if PROVENANCE_JSON.exists() else {}
    return {"data": data, "cons_df": cons_df, "provenance": prov}


def _render_overview(data: dict[str, Any]) -> None:
    inv = data["inventory"]
    prim = pd.DataFrame(data["confirmatory_primary_cohort_a"])
    ph_lead = prim[prim["target_name"] == "ph_clean"].sort_values("mae").iloc[0]
    oc_mae_lead = prim[prim["target_name"] == "oc_pct_clean"].sort_values("mae").iloc[0]
    oc_r2_lead = prim[prim["target_name"] == "oc_pct_clean"].sort_values("r2", ascending=False).iloc[0]

    st.info(
        "**Scientific Governance & Dataset Status:** The **948-site SHC–SLUSI confirmatory dataset** "
        "(59 disjoint 50 km EPSG:7755 blocks; 20 states/UTs) was **permanently evaluated** in Phase 7 Step 4 and "
        "**must never be described as an untouched future holdout**. The separate `1,500`-row retrospective test "
        "partition was exposed on `2026-12-17` prior to Step 8 selection. **Phase 8 integration status:** the isolated opt-in "
        "`ai-soil-inference` CPU worker, authenticated `/v1/ai-soil*` API, and Next.js AI Soil tab are integrated for **offline `dev_fixture` "
        "demonstration only**; **0 custom research models are production-approved for live field agronomic use** (Gate 10 & Gate 15 `BLOCKED`)."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Trained Bundles", f"{inv['total_saved_bundles']}", f"{inv['total_prediction_heads']} heads (49 pH + 49 OC)", delta_color="off")
    k2.metric("Confirmatory Bundles", f"{inv['confirmatory_selected_bundles']}", f"{inv['confirmatory_evaluated_heads']} prediction heads", delta_color="off")
    k3.metric("Confirmatory Sites", "948", "59 blocks | 20 states/UTs", delta_color="off")
    k4.metric("Best Soil pH MAE", f"{ph_lead['mae']:.4f}", f"R² {ph_lead['r2']:.4f}", delta_color="off")
    k5.metric("Best OC MAE", f"{oc_mae_lead['mae']:.4f}%", f"R² {oc_mae_lead['r2']:.4f}", delta_color="off")
    st.caption(
        f"Metric leaders (never combined from different models in one card): "
        f"**Soil pH** lowest MAE is `{ph_lead['model_id']}` (`MAE {ph_lead['mae']:.4f}`, `R² {ph_lead['r2']:.4f}`); "
        f"**Soil OC** lowest sample-weighted MAE is `{oc_mae_lead['model_id']}` (`MAE {oc_mae_lead['mae']:.4f}%`, `R² {oc_mae_lead['r2']:.4f}`); "
        f"highest OC R² is `{oc_r2_lead['model_id']}` (`R² {oc_r2_lead['r2']:.4f}`, `MAE {oc_r2_lead['mae']:.4f}%`, `RMSE {oc_r2_lead['rmse']:.4f}%`)."
    )

    with st.container(border=True):
        st.subheader("Formal Phase 6 Step 8 Selected Models (Preserved Unchanged)")
        sel_rows = []
        for _, info in data["step8_formal_selections"].items():
            sel_rows.append({
                "Role": info.get("role_label"),
                "Model ID": info.get("model_id"),
                "Target(s)": info.get("target"),
                "Dev Val MAE": info.get("dev_val_mae"),
                "Retro Test MAE*": info.get("retrospective_test_mae"),
                "Deployment": info.get("deployment_readiness"),
            })
        st.dataframe(pd.DataFrame(sel_rows), width="stretch", hide_index=True)
        st.caption(
            "*Retrospective test (n=1,500, exposed 2026-12-17). Authoritative `S1_ridge_oc_pct_clean` retrospective "
            f"test MAE verified as **`{data['governance']['authoritative_ridge_retrospective_test_mae']:.16f}`**."
        )
    with st.container(border=True):
        st.subheader("Key Scientific Takeaways & Limitations")
        st.markdown(
            """
            - **Soil pH:** `S4_opt_xgboost_ph_clean` is the numerical leader (`MAE 0.543347`, `RMSE 0.678868`, `R² 0.601907`), **not** a statistically proven universal winner (`0/4` primary Holm rejections).
            - **Soil OC:** Experimental (`all 5 OC R² 95% CIs include zero`). `S7_M05` has lowest sample-weighted MAE (`0.294027`); `S7_M03` has lowest RMSE (`0.524030`), highest R² (`0.219204`), and lowest equal-block MAE (`0.328902`); `S6_D01` remains the formally selected primary OC model.
            - **Cluster Leverage:** `471/948` (`49.68%`) sites lie in just 3 of 59 blocks.
            - **Production Status:** <span class="pill-block">0 PRODUCTION-APPROVED MODELS</span> — Option D CPU worker &amp; AI Soil UI integrated (Phase 8) for **offline `dev_fixture` demo only**; operational live-field approval remains blocked by schema parity, point-to-polygon gap, Gate 10 (calibrated intervals), and Gate 15 (blind field lab validation).
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.subheader("Evaluation Stage & Cohort Registry")
        coh_rows = [
            {"Cohort / Split": k, "Samples (n)": v.get("n_samples"), "50 km Blocks": v.get("n_blocks_50km"), "Scientific Role": v.get("role")}
            for k, v in data["cohort_definitions"].items()
        ]
        st.dataframe(pd.DataFrame(coh_rows), width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("Task Coverage & Honest Metric Status")
        status_rows = [
            {"Task": "Soil pH Prediction (ph_clean)", "Type": "Continuous Regression", "Status": "Evaluated (Confirmatory n=948)", "Metrics": "MAE, MSE, RMSE, R², Bias, Median AE, P90/P95, Dispersion"},
            {"Task": "Soil Organic Carbon (oc_pct_clean)", "Type": "Continuous Regression", "Status": "Evaluated (Experimental, Confirmatory n=948)", "Metrics": "MAE, MSE, RMSE, R², Bias, Median AE, P90/P95, Dispersion"},
        ]
        for row in data["classification_and_deferred_tasks"]:
            status_rows.append({
                "Task": row["task_name"],
                "Type": row["task_type"],
                "Status": row["status"],
                "Metrics": "Not Evaluated (no fabricated accuracy / precision / recall / F1)",
            })
        st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)


def _render_model_performance(data: dict[str, Any], cons_df: pd.DataFrame) -> None:
    st.subheader("Model Performance Explorer (Read-Only Verified Regression Metrics)")
    st.caption(
        "Soil pH and Soil Organic Carbon are **continuous regression tasks**. `R²` is the coefficient of determination "
        "(can be negative), **NOT** classification accuracy. No precision, recall, F1, or confusion matrices apply."
    )

    f1, f2, f3, f4 = st.columns(4)
    stages = sorted(cons_df["evaluation_stage"].unique().tolist())
    default_stage = "confirmatory_primary_inclusive" if "confirmatory_primary_inclusive" in stages else stages[0]
    sel_stage = f1.selectbox("Evaluation Stage / Dataset", stages, index=stages.index(default_stage))
    stage_df = cons_df[cons_df["evaluation_stage"] == sel_stage].copy()

    targets = sorted(stage_df["target_name"].unique().tolist())
    sel_target = f2.selectbox("Target", targets, format_func=lambda k: TARGET_LABELS.get(k, k))
    t_df = stage_df[stage_df["target_name"] == sel_target].copy()

    cohorts = sorted(t_df["cohort_id"].unique().tolist())
    default_coh = "Cohort_A" if "Cohort_A" in cohorts else cohorts[0]
    sel_cohort = f3.selectbox("Evaluation Cohort", cohorts, index=cohorts.index(default_coh))
    c_df = t_df[t_df["cohort_id"] == sel_cohort].copy()

    weights = sorted(c_df["weighting"].unique().tolist())
    sel_weight = f4.selectbox("Weighting", weights)
    w_df = c_df[c_df["weighting"] == sel_weight].copy()

    f5, f6, f7 = st.columns([1.1, 1.3, 1.0])
    fams = sorted(w_df["model_family"].unique().tolist())
    sel_fams = f5.multiselect("Model Family Filter", fams, default=fams)
    w_df = w_df[w_df["model_family"].isin(sel_fams)].copy()

    models = sorted(w_df["model_id"].unique().tolist())
    sel_models = f6.multiselect("Individual Model Filter", models, default=models)
    w_df = w_df[w_df["model_id"].isin(sel_models)].copy()

    sort_col = f7.selectbox("Sort By", ["mae", "rmse", "r2", "mse", "median_ae", "mean_bias_pred_minus_true"])
    asc = sort_col != "r2"
    w_df = w_df.sort_values(sort_col, ascending=asc, na_position="last").reset_index(drop=True)

    if w_df.empty:
        st.warning("No rows match the selected filters.")
        return

    # KPI bar for top sorted row
    top = w_df.iloc[0]
    c_a, c_b, c_c, c_d = st.columns(4)
    c_a.metric("Top Filtered Model", str(top["model_id"]), f"n={int(top['n_samples'])} | {sel_weight}")
    c_b.metric(f"MAE ({TARGET_UNITS[sel_target]})", f"{top['mae']:.6f}",
               f"95% CI [{top['mae_ci95_lo']:.4f}, {top['mae_ci95_hi']:.4f}]" if pd.notna(top.get("mae_ci95_lo")) else "No CI in this stage")
    c_c.metric(f"RMSE ({TARGET_UNITS[sel_target]})", f"{top['rmse']:.6f}" if pd.notna(top.get("rmse")) else "N/A",
               f"95% CI [{top['rmse_ci95_lo']:.4f}, {top['rmse_ci95_hi']:.4f}]" if pd.notna(top.get("rmse_ci95_lo")) else "")
    c_d.metric("R² (Unclipped)", f"{top['r2']:.6f}" if pd.notna(top.get("r2")) else "N/A",
               f"95% CI [{top['r2_ci95_lo']:.4f}, {top['r2_ci95_hi']:.4f}]" if pd.notna(top.get("r2_ci95_lo")) else "")

    plot_df = w_df.head(25).copy()
    has_ci = plot_df["mae_ci95_lo"].notna().any()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=plot_df["model_id"],
        y=plot_df["mae"],
        marker_color="#166534" if sel_target == "ph_clean" else "#C2410C",
        error_y=dict(
            type="data",
            symmetric=False,
            array=(plot_df["mae_ci95_hi"] - plot_df["mae"]).fillna(0).tolist(),
            arrayminus=(plot_df["mae"] - plot_df["mae_ci95_lo"]).fillna(0).tolist(),
        ) if has_ci else None,
        name="MAE",
    ))
    fig.update_layout(
        title=f"{TARGET_LABELS[sel_target]} — MAE ({sel_stage} | {sel_cohort} | {sel_weight})",
        yaxis_title=f"MAE ({TARGET_UNITS[sel_target]})",
        xaxis_tickangle=-25,
        height=410,
        margin=dict(t=45, b=80),
    )
    st.plotly_chart(fig, width="stretch")

    show_cols = [
        "model_id", "model_family", "phase_step", "n_samples", "n_blocks", "weighting",
        "mae", "mae_ci95_lo", "mae_ci95_hi",
        "mse", "rmse", "rmse_ci95_lo", "rmse_ci95_hi",
        "r2", "r2_ci95_lo", "r2_ci95_hi",
        "mean_bias_pred_minus_true", "median_ae", "p90_ae", "p95_ae", "pred_obs_std_ratio",
        "data_governance_note",
    ]
    st.dataframe(w_df[[c for c in show_cols if c in w_df.columns]], width="stretch", hide_index=True)

    st.caption(
        "Note: 95% CIs above are **population metric uncertainty intervals** from 1,000 paired 50 km block-bootstrap replicates, "
        "NOT individual farmer field prediction intervals."
    )


def _render_statistical_significance(data: dict[str, Any]) -> None:
    st.subheader("Formal Paired Comparisons & Holm-Bonferroni Significance")
    holm = pd.DataFrame(data["holm_adjusted_results"])
    paired = pd.DataFrame(data["paired_comparisons"])

    coh = st.selectbox("Select Cohort", ["Cohort_A", "Cohort_C", "Cohort_B"], index=0, key="stat_coh")
    h_sub = holm[
        (holm["cohort_id"] == coh)
        & (holm["holm_family"].isin(["Primary_Pooled4", "Secondary_Pooled4", "Exploratory_Separate5"]))
    ].copy()

    c1, c2, c3 = st.columns(3)
    p_sig = int(h_sub[h_sub["holm_family"] == "Primary_Pooled4"]["reject_null_alpha_0_05"].sum())
    s_sig = int(h_sub[h_sub["holm_family"] == "Secondary_Pooled4"]["reject_null_alpha_0_05"].sum())
    e_sig = int(h_sub[h_sub["holm_family"] == "Exploratory_Separate5"]["reject_null_alpha_0_05"].sum())
    c1.metric("Primary Family (4 tests)", f"{p_sig} / 4 rejected H₀", "α = 0.05 Holm (Sign-Flip)")
    c2.metric("Secondary Family (4 head tests)", f"{s_sig} / 4 rejected H₀", "From 3 registered bundle pairs")
    c3.metric("Exploratory Family (5 tests)", f"{e_sig} / 5 rejected H₀", "Separate from confirmatory")

    # Forest plot
    fig = go.Figure()
    colors = {"Primary_Pooled4": "#166534", "Secondary_Pooled4": "#1D4ED8", "Exploratory_Separate5": "#D97706"}
    for fam, grp in h_sub.groupby("holm_family"):
        fig.add_trace(go.Scatter(
            x=grp["delta_mae_a_minus_b"],
            y=[f"[{r['comp_id']}] {r['comparison_label']}" for _, r in grp.iterrows()],
            error_x=dict(
                type="data",
                symmetric=False,
                array=(grp["ci_95_upper"] - grp["delta_mae_a_minus_b"]).tolist(),
                arrayminus=(grp["delta_mae_a_minus_b"] - grp["ci_95_lower"]).tolist(),
            ),
            mode="markers",
            marker=dict(size=9, color=colors.get(fam, "#334155")),
            name=fam,
        ))
    fig.add_vline(x=0.0, line_dash="dash", line_color="#111827")
    fig.update_layout(
        title=f"Paired ΔMAE (Model A − Model B) with 95% Block-Bootstrap CI ({coh})",
        xaxis_title="ΔMAE (negative favors Model A)",
        height=490,
        margin=dict(t=45, b=40, l=260),
    )
    st.plotly_chart(fig, width="stretch")

    cols = [
        "holm_family", "is_pre_registered", "comp_id", "comparison_label", "target_name",
        "delta_mae_a_minus_b", "ci_95_lower", "ci_95_upper",
        "raw_p_signflip", "holm_adjusted_p", "holm_adjusted_p_bw_perm", "holm_adjusted_p_block_wilcoxon",
        "decision_label",
    ]
    st.dataframe(h_sub[[c for c in cols if c in h_sub.columns]], width="stretch", hide_index=True)

    with st.expander("Exploratory E4 Deep-Dive (`S7_M05` vs `S5_A10_random_forest_oc_pct_clean`)", expanded=True):
        st.markdown(
            """
            - **Observed ΔMAE:** `-0.036853` percentage points (favors `S7_M05` numerically).
            - **Raw sign-flip p-value:** `0.002600` (sample-weighted).
            - **Holm-adjusted sample-weighted p-value:** **`0.012999`** (significant at α=0.05 *only* inside the separate exploratory family under sample weighting).
            - **Holm-adjusted equal-block-weighted p-value:** **`0.191981`** (NOT significant when all 59 blocks have equal weight).
            - **Holm-adjusted block-Wilcoxon p-value:** **`0.154359`** (NOT significant).
            - **Interpretation:** This difference is strongly driven by dense blocks (`49.68%` of sites sit in 3 clusters) rather than uniform improvement across all 59 geographic blocks.
            """
        )

    with st.expander("Plain-English Guide for Students & Project Reviewers"):
        st.markdown(
            """
            - **Numerical improvement** means one model had a smaller average error number on this sample.
            - **Statistical significance** asks whether that difference is unlikely to happen by random cluster sampling alone (after controlling multiple comparisons with Holm-Bonferroni).
            - **Practical significance** asks whether the error reduction actually helps a farmer or agronomist make a better decision.
            - **Inconclusive ≠ Equivalence:** Failing to reject `H₀` (`p_holm >= 0.05`) means we do **not** have enough evidence across `59` clustered blocks to declare a winner — it does **NOT** prove the two models are equal.
            - **Bootstrap CI vs Permutation Test:** A 95% percentile bootstrap CI can barely exclude zero (e.g., `P1`: `[-0.1346, -0.0053]`) while the centered zero-null block sign-flip permutation test remains non-significant (`p_raw=0.0556`, `p_holm=0.2224`). The **block sign-flip procedure** assumes paired block-level error differences are exchangeable/symmetric in sign under `H₀: Δ = 0`.
            """
        )

    img = STEP6_CHARTS / "synth03_paired_comparisons_holm_summary.png"
    if img.exists():
        st.image(str(img), caption="Publication Summary: Paired ΔMAE & Holm-Bonferroni Adjusted p-values", width="stretch")


def _render_geographic_robustness(data: dict[str, Any]) -> None:
    st.subheader("Geographic Robustness & Spatial Block Concentration (Zero GPS Exposed)")
    st.warning(
        "**Severe Spatial Clustering:** Just **3 of 59** `50 km` spatial blocks hold **`471 / 948` (`49.68%`)** of all "
        "confirmatory samples (`189 + 168 + 114`). Do **NOT** claim uniform nationwide Indian agricultural accuracy."
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Cohort A (All)", "948", "59 blocks")
    k2.metric("Cohort C (Land)", "946", "57 blocks")
    k3.metric("Complete 5-Mod", "919", "56 blocks")
    k4.metric("Raw 126 Land", "873", "55 blocks")
    k5.metric("Outside Top-3", "475", "54 blocks")
    k6.metric("States / UTs", "20", "27 incomplete land")

    block_df = pd.DataFrame(data["block_influence"])
    dom_ids = [
        "Cohort_C_land",
        "Excl_Dom1_ind7755_50km_74_80_n189",
        "Excl_Dom2_ind7755_50km_101_83_n168",
        "Excl_Dom3_ind7755_50km_97_87_n114",
        "Excl_All_Top3_Rem475",
    ]
    tgt = st.selectbox("Target for Exclusion & LOBO View", ["ph_clean", "oc_pct_clean"], format_func=lambda k: TARGET_LABELS[k], key="geo_tgt")
    dom_sub = block_df[(block_df["target_name"] == tgt) & (block_df["scenario_id"].isin(dom_ids))].copy()
    st.markdown("#### Dominant-Block Exclusion Sensitivity (Sample-Weighted vs Equal-Block-Weighted)")
    st.dataframe(
        dom_sub[["scenario_id", "omitted_n", "n_samples", "n_blocks", "model_id", "mae", "equal_block_weighted_mae", "rmse", "r2", "delta_mae_vs_cohort_c", "rank_mae"]],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Notice how rankings shift under exclusions: excluding `Dom1` (n=189) or `Dom2` (n=168) flips `S7_M05` ahead of `S4_opt_xgboost` "
        "on Soil pH; excluding all Top-3 blocks leaves `475` sites and moves `S7_M03` to rank #1 on OC (`0.429854`)."
    )

    # LOBO summary
    lobo = block_df[(block_df["analysis_type"] == "leave_one_block_out") & (block_df["target_name"] == tgt)].copy()
    if not lobo.empty:
        lobo_agg = lobo.groupby("model_id", as_index=False).agg(
            lobo_mae_min=("mae", "min"),
            lobo_mae_max=("mae", "max"),
            lobo_rank_min=("rank_mae", "min"),
            lobo_rank_max=("rank_mae", "max"),
            lobo_bw_mae_min=("equal_block_weighted_mae", "min"),
            lobo_bw_mae_max=("equal_block_weighted_mae", "max"),
        )
        st.markdown("#### Leave-One-Block-Out (LOBO) Stability Across All 57 Terrestrial Blocks")
        st.dataframe(lobo_agg, width="stretch", hide_index=True)

    # State-level descriptive counts (no GPS)
    state_df = pd.DataFrame([r for r in data["state_coverage_descriptive_no_gps"] if r["target_name"] == tgt]).sort_values("n_valid", ascending=False)
    fig_st = px.bar(
        state_df,
        x="state_name",
        y="n_valid",
        color="small_state_caution",
        color_discrete_map={True: "#D97706", False: "#166534"},
        title=f"State/UT Confirmatory Sample Counts (n=948 across 20 States/UTs — Amber: n<20 or <2 blocks)",
        hover_data=["n_blocks", "mae", "rmse", "mean_bias_pred_minus_true"],
    )
    fig_st.update_layout(xaxis_tickangle=-35, height=390)
    st.plotly_chart(fig_st, width="stretch")
    st.dataframe(state_df, width="stretch", hide_index=True)

    img = STEP6_CHARTS / "synth04_geographic_block_concentration_vs_mae.png"
    if img.exists():
        st.image(str(img), caption="Sample-Weighted vs Equal-Block-Weighted vs Top-3 Excluded MAE & State Imbalance", width="stretch")


def _render_residuals_and_uncertainty(data: dict[str, Any]) -> None:
    st.subheader("Residual Diagnostics, Spatial Autocorrelation & Uncertainty Limitations")
    st.error(
        "**Metric Uncertainty ≠ Individual Field Prediction Intervals:** 95% block-bootstrap CIs quantify sampling uncertainty "
        "in **population metrics** across 59 blocks. **No frozen, development-only calibrated individual field-level prediction-interval "
        "model exists.** Confirmatory labels must not be repurposed for interval calibration."
    )

    tab_m, tab_oc, tab_ph, tab_b5k = st.tabs(["Moran's I Spatial Autocorrelation", "High-OC & Ridge Audit", "pH Tail Bias", "Bootstrap 1k vs 5k Stability"])

    with tab_m:
        moran = pd.DataFrame(data["morans_i_results"])
        coh_m = st.selectbox("Cohort", ["Cohort_C", "Cohort_A"], index=0, key="moran_coh")
        m_sub = moran[moran["cohort_id"] == coh_m].copy()
        st.dataframe(
            m_sub[["scale", "is_supplementary", "weights_spec", "target_name", "model_id", "n", "n_isolated", "moran_i", "expected_i", "z_normal_approx", "perm_p_two_sided"]],
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Primary `k=6` NN row-standardized weights show significant positive residual spatial autocorrelation across **all 10 heads** "
            "(sample-level pH `0.5625–0.6392`, OC `0.7182–0.8086`, all `p=0.001`; block-centroid `p=0.001–0.046`). "
            "By contrast, alternative supplementary block-centroid `k=8` inverse-distance weights yielded **non-significant** `p=0.092–0.401`."
        )
        img_m = STEP6_CHARTS / "synth07_morans_i_sample_vs_block.png"
        if img_m.exists():
            st.image(str(img_m), caption="Moran's I: Sample-Level vs Block-Centroid Level (Cohort C, k=6 NN)", width="stretch")

    with tab_oc:
        sc = pd.DataFrame(data["soil_category_bootstrap_subgroups"])
        oc_sc = sc[sc["target_name"] == "oc_pct_clean"].copy()
        st.dataframe(
            oc_sc[["subgroup", "category_status", "model_id", "n_samples", "n_blocks", "mean_true", "mean_pred", "mean_bias_pred_minus_true", "bias_ci95_lo", "bias_ci95_hi", "mae", "pred_obs_std_ratio"]],
            width="stretch",
            hide_index=True,
        )
        rn = data["ridge_negative_predictions_audit"]
        st.warning(
            f"**Unclipped `S1_ridge_oc_pct_clean` Negative Predictions:** `{rn['count_total']}` physically impossible `< 0%` "
            f"OC predictions (`{rn['count_land']}` terrestrial, `{rn['count_offshore']}` offshore; both `|z|>5` OOD; "
            f"range `[{rn['min_pred_oc_pct']:.6f}%, {rn['max_pred_oc_pct']:.6f}%]` vs mean observed `{rn['mean_obs_oc_pct']:.4f}%`). Preserved unclipped."
        )
        img_oc = STEP6_CHARTS / "synth06_high_oc_bias_and_dispersion_collapse.png"
        if img_oc.exists():
            st.image(str(img_oc), caption="Systematic OC Bias Across Regimes & Variance Compression", width="stretch")

    with tab_ph:
        sc = pd.DataFrame(data["soil_category_bootstrap_subgroups"])
        ph_sc = sc[sc["target_name"] == "ph_clean"].copy()
        st.dataframe(
            ph_sc[["subgroup", "category_status", "model_id", "n_samples", "n_blocks", "mean_true", "mean_pred", "mean_bias_pred_minus_true", "bias_ci95_lo", "bias_ci95_hi", "mae", "rmse"]],
            width="stretch",
            hide_index=True,
        )

    with tab_b5k:
        b1 = pd.DataFrame(data["bootstrap_ci_1000"])
        b5 = pd.DataFrame(data["bootstrap_ci_5000_sensitivity"])
        m1 = b1[(b1["cohort_id"] == "Cohort_A") & (b1["metric"] == "mae")][["target_name", "model_id", "point_estimate", "ci_95_lower", "ci_95_upper", "bootstrap_se"]]
        m5 = b5[(b5["cohort_id"] == "Cohort_A") & (b5["metric"] == "mae")][["target_name", "model_id", "ci_95_lower", "ci_95_upper", "bootstrap_se"]]
        merged = m1.merge(m5, on=["target_name", "model_id"], suffixes=("_1k", "_5k"))
        st.dataframe(merged, width="stretch", hide_index=True)

    # Link to approved Step 5 residual plots
    with st.expander("Approved Phase 7 Step 5 Residual Distribution Charts", expanded=False):
        for fn in ("fig13_ph_residual_distribution.png", "fig14_oc_residual_distribution.png", "fig15_oc_variance_compression.png", "fig16_high_carbon_underprediction.png"):
            p = STEP5_CHARTS / fn
            if p.exists():
                st.image(str(p), caption=fn, width="stretch")


def _render_multitask_architecture(data: dict[str, Any]) -> None:
    st.subheader("Multitask Architecture Comparison: M03 vs M05 (Strictly 1D Temporal CNN Sequences)")
    st.info(
        "**Attribution Caution:** `S7_M05` bundles **(1) bidirectional cross-task attention + (2) modality dropout `p=0.15` + "
        "(3) `+34,304` extra parameters (`+63.05%`)**. Performance differences vs `S7_M03` CANNOT be attributed solely to cross-task attention. "
        "Recorded CPU batch timings are single-run measurements over `n=948` and do NOT establish universal inference speed superiority. "
        "Neither model is a 2D satellite image CNN."
    )

    arch = data["multitask_architecture_metadata"]
    rows = []
    for k in ("M03", "M05"):
        a = arch[k]
        rows.append({
            "Model": k,
            "Model ID": a["model_id"],
            "Trainable Params": f"{a['trainable_parameters']:,}",
            "Bundle Size (KB)": a["artifact_kb"],
            "Recorded CPU Batch ms (n=948)": a["recorded_confirmatory_batch_ms_n948"],
            "Cross-Task Attention": "Yes (K=4, d=32, 4h)" if a["cross_task_attention"] else "No",
            "Modality Dropout": a["modality_dropout_p"],
            "2D Image CNN?": "No (1D Temporal Seq)",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Separate physical heads (no combined score!)
    prim = pd.DataFrame(data["confirmatory_primary_cohort_a"])
    mt_prim = prim[prim["model_id"].isin(["S7_M03", "S7_M05"])].copy()
    st.markdown("#### Separate Physical Head Results — Cohort A (`n=948`, No Combined Unitless Score)")
    st.dataframe(
        mt_prim[["model_id", "target_name", "mae", "rmse", "r2", "mean_bias_pred_minus_true", "block_weighted_mae", "pred_obs_std_ratio"]],
        width="stretch",
        hide_index=True,
    )

    # Missing-modality robustness on real n=27 land sites
    sh = pd.DataFrame(data["distribution_shift_and_environment_strata"])
    inc = sh[sh["stratum"].str.contains("Incomplete Sat Land", na=False)].copy()
    if not inc.empty:
        st.markdown("#### Genuine Missing-Satellite Land Sites (`n=27`, `5` Blocks — Exploratory)")
        st.dataframe(inc[["target_name", "model_id", "n_samples", "n_blocks", "mae", "rmse", "r2", "mean_bias_pred_minus_true"]], width="stretch", hide_index=True)

    for diag_name, cap in [
        ("arch01_multitask_m03_temporal_cnn.png", "M03 — Shared 1D Temporal CNN Multitask Architecture (54,405 params)"),
        ("arch02_multitask_m05_cross_attn_moddrop.png", "M05 — 1D Temporal CNN + Bidirectional Cross-Task Attention + Modality Dropout p=0.15 (88,709 params)"),
        ("arch03_agrifusion_system_pipeline.png", "AgriFusion End-to-End Research vs Live OpenFarm Separation Architecture"),
    ]:
        p = STEP6_DIAGRAMS / diag_name
        if p.exists():
            st.image(str(p), caption=cap, width="stretch")


def _render_temporal_sensitivity(data: dict[str, Any]) -> None:
    st.subheader("Matched-Denominator Temporal Sensitivity Analysis")
    st.warning(
        "**Nominal / Unadjusted Exploratory p-values:** Step 5 temporal sensitivity permutation p-values were **not** adjusted "
        "for multiple comparisons and are labeled strictly as nominal/exploratory. Across 126-predictor models, **`634`** terrestrial sites "
        "are strictly pre-Day-0 across ALL predictors, while **`312`** retain Day-0 single-scene spectral summaries."
    )
    tdf = pd.DataFrame(data["temporal_paired_sensitivity_stats"])
    sub_opt = sorted(tdf["subset_id"].unique().tolist())
    sel_sub = st.selectbox("Matched Subset", sub_opt, index=0, key="temp_sub")
    show = tdf[tdf["subset_id"] == sel_sub].copy()
    st.dataframe(
        show[["subset_id", "target_name", "model_id", "scenario_ref", "scenario_alt", "all_predictors_strictly_pre_day0", "n_samples", "n_blocks", "mae_ref", "mae_alt", "delta_mae_alt_minus_ref", "ci95_lo", "ci95_hi", "signflip_p_5000", "p_value_status"]],
        width="stretch",
        hide_index=True,
    )
    img = STEP6_CHARTS / "synth08_temporal_sensitivity_matched_denominators.png"
    if img.exists():
        st.image(str(img), caption="Matched-Denominator Shifted-90 vs Inclusive Weather Sensitivity", width="stretch")


def _render_classification_audit(data: dict[str, Any]) -> None:
    st.subheader("Classification & Deferred Tasks (Honest Audit — Separate From Regression)")
    st.markdown('<span class="pill-warn">STATUS: NOT EVALUATED — ZERO FABRICATED SCORES</span>', unsafe_allow_html=True)
    st.markdown(
        "No crop disease classification model or N/P/K/EC regression model was trained in Phase 6–7. "
        "Therefore, **zero** accuracy, precision, recall, F1-score, or confusion-matrix values exist for those tasks. "
        "OpenFarm's upstream pretrained FTW field-boundary segmentation runs inference-only without India labeled IoU ground truth."
    )
    cls_df = pd.DataFrame(data["classification_and_deferred_tasks"]).rename(columns={
        "task_name": "Task",
        "task_type": "Type",
        "status": "Status",
        "trained_models": "Trained Models",
        "test_samples_available": "Test Samples",
        "accuracy": "Accuracy",
        "precision_macro": "Precision (Macro)",
        "recall_macro": "Recall (Macro)",
        "f1_macro": "F1 (Macro)",
        "roc_auc": "ROC-AUC",
        "reason": "Reason",
        "recommended_next_step": "Recommended Next Step",
    })
    st.dataframe(cls_df, width="stretch", hide_index=True)


def _render_docs_and_downloads(data: dict[str, Any]) -> None:
    st.subheader("Approved Aggregate Research Documentation & Downloads")
    st.caption("Private raw predictions, GPS coordinates, `sample_uid`s, and raw laboratory files are **NOT** exposed for download.")

    dl_specs = [
        ("Download Final Scientific PDF Report", "AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf", "application/pdf"),
        ("Download Final Scientific MD Report", "AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.md", "text/markdown"),
        ("Download Consolidated Metrics CSV", "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv", "text/csv"),
        ("Download Consolidated Results JSON", "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json", "application/json"),
        ("Download Data Provenance JSON", "AGRIFUSION_DASHBOARD_DATA_PROVENANCE.json", "application/json"),
        ("Download Guide Demo Script (MD)", "AGRIFUSION_GUIDE_DEMONSTRATION_SCRIPT.md", "text/markdown"),
        ("Download Viva Q&A (MD)", "AGRIFUSION_FINAL_VIVA_QUESTIONS_AND_ANSWERS.md", "text/markdown"),
        ("Download Phase 8 Handover (MD)", "AGRIFUSION_PHASE_8_DEPLOYMENT_READINESS_HANDOVER.md", "text/markdown"),
    ]
    cols = st.columns(4)
    for idx, (label, rel, mime) in enumerate(dl_specs):
        p = PROJECT_ROOT / rel
        if p.exists():
            cols[idx % 4].download_button(
                label,
                data=p.read_bytes(),
                file_name=p.name,
                mime=mime,
                width="stretch",
                key=f"dl_{idx}",
            )

    st.divider()
    concl = PROJECT_ROOT / "AGRIFUSION_FINAL_RESEARCH_CONCLUSIONS.md"
    if concl.exists():
        st.markdown(concl.read_text(encoding="utf-8"))

    with st.expander("Preview Full Approved Aggregate Synthesis Charts (Phase 7 Step 6)", expanded=False):
        for pf in sorted(STEP6_CHARTS.glob("*.png")):
            st.image(str(pf), caption=pf.name, width="stretch")


def main() -> None:
    bundle = load_consolidated_data()
    with st.sidebar:
        st.markdown("### AgriFusion Research v2.1")
        st.caption("Phase 7 Step 6 Metrics + Phase 8 Status")
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Model Performance",
                "Statistical Significance",
                "Geographic Robustness",
                "Residual & Uncertainty Analysis",
                "Multitask Architecture",
                "Temporal Sensitivity",
                "Classification & Deferred Tasks",
                "Research Documentation",
            ],
            index=0,
        )
        st.divider()
        st.link_button("Back to AgriFusion App", AGRIFUSION_WEB_URL, icon=":material/arrow_back:", width="stretch")
        st.caption(f"Web UI: `{AGRIFUSION_WEB_URL}`")
        st.caption("Legacy v1 (`app.py`) & sealed v2 (`app_v2.py`) preserved intact.")

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AgriFusion – Final Research Evaluation &amp; Confirmatory Synthesis Dashboard (v2.1 Final)</h1>
            <p>Phase 6–7 Read-Only Aggregate Metrics (948 Evaluated SHC–SLUSI Sites) | Phase 8 Offline Demo Worker Integrated | 0 Production-Approved Models (Gates 10 &amp; 15 BLOCKED)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not bundle:
        st.error("Consolidated Step 6 data package not found. Run `phase7_step6_data_builder.py` first.")
        return

    data = bundle["data"]
    cons_df = bundle["cons_df"]

    if page == "Overview":
        _render_overview(data)
    elif page == "Model Performance":
        _render_model_performance(data, cons_df)
    elif page == "Statistical Significance":
        _render_statistical_significance(data)
    elif page == "Geographic Robustness":
        _render_geographic_robustness(data)
    elif page == "Residual & Uncertainty Analysis":
        _render_residuals_and_uncertainty(data)
    elif page == "Multitask Architecture":
        _render_multitask_architecture(data)
    elif page == "Temporal Sensitivity":
        _render_temporal_sensitivity(data)
    elif page == "Classification & Deferred Tasks":
        _render_classification_audit(data)
    elif page == "Research Documentation":
        _render_docs_and_downloads(data)


if __name__ == "__main__":
    main()
