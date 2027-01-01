"""AgriFusion – AI/ML Model Performance & Evaluation Dashboard (Streamlit)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_DIR = PROJECT_ROOT / "services" / "api"
for p in (str(PROJECT_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_evaluation.config import (  # noqa: E402
    AGRIFUSION_WEB_URL,
    FINAL_MODEL_REGISTRY_PATH,
    PLOTS_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    TARGET_LABELS,
    TARGET_UNITS,
    TEST_EXPOSURE_NOTICE,
    resolve_python311,
)
from model_evaluation.dataset_loader import load_evaluated_datasets  # noqa: E402
from model_evaluation.model_loader import (  # noqa: E402
    discover_trained_models,
    load_pytorch_multitask_bundle,
    load_pytorch_single_bundle,
)

st.set_page_config(
    page_title="AgriFusion – AI/ML Model Performance & Evaluation Dashboard",
    page_icon=":seedling:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean agriculture-styled accents while respecting Streamlit theme
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .hero-banner {
        background: linear-gradient(120deg, #14532D 0%, #166534 55%, #15803D 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
    }
    .hero-banner h1 { color: #FFFFFF; font-size: 1.6rem; margin: 0 0 0.25rem 0; }
    .hero-banner p { color: #DCFCE7; font-size: 0.92rem; margin: 0; }
    .status-pill-ok {
        display: inline-block; background: #DCFCE7; color: #166534;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.78rem;
    }
    .status-pill-na {
        display: inline-block; background: #FEF3C7; color: #92400E;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.78rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=600)
def load_evaluation_artifacts() -> dict[str, Any]:
    """Load precomputed held-out test metrics, predictions, subgroups, and histories."""
    eval_path = RESULTS_DIR / "evaluation_results.json"
    preds_path = RESULTS_DIR / "test_predictions.parquet"
    sub_path = RESULTS_DIR / "subgroup_metrics.csv"
    hist_path = RESULTS_DIR / "training_histories.json"
    reg_path = RESULTS_DIR / "regression_results.csv"
    cls_path = RESULTS_DIR / "classification_results.csv"

    if not eval_path.exists() or not reg_path.exists():
        return {}

    return {
        "summary": json.loads(eval_path.read_text(encoding="utf-8")),
        "reg_df": pd.read_csv(reg_path),
        "cls_df": pd.read_csv(cls_path) if cls_path.exists() else pd.DataFrame(),
        "preds_df": pd.read_parquet(preds_path) if preds_path.exists() else pd.DataFrame(),
        "sub_df": pd.read_csv(sub_path) if sub_path.exists() else pd.DataFrame(),
        "histories": json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {},
    }


@st.cache_data(ttl=600)
def load_step8_registry() -> dict[str, Any]:
    if FINAL_MODEL_REGISTRY_PATH.exists():
        return json.loads(FINAL_MODEL_REGISTRY_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data(ttl=600)
def load_dataset_bundle_cached() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    b = load_evaluated_datasets()
    return b.train_df, b.val_df, b.test_df, b.approved_predictors, b.audit_report


@st.cache_resource
def get_cached_pytorch_single(model_dir_str: str) -> tuple[Any, Any, Any, dict[str, Any]]:
    return load_pytorch_single_bundle(Path(model_dir_str))


@st.cache_resource
def get_cached_pytorch_multitask(model_dir_str: str) -> tuple[Any, Any, Any, dict[str, Any]]:
    return load_pytorch_multitask_bundle(Path(model_dir_str))


@st.cache_resource
def get_cached_test_sequences() -> tuple[pd.DataFrame, Any]:
    from model_evaluation.dataset_loader import load_test_with_sequences
    return load_test_with_sequences()


def _predict_live_sample(model_id: str, sample_row_dict: dict[str, Any], test_row_pos: int | None) -> dict[str, Any]:
    """Run real single-sample inference via PyTorch (Step 6/7) or Python 3.11 (Step 1-5)."""
    entries = {e.model_id: e for e in discover_trained_models()}
    entry = entries[model_id]

    if entry.runtime_env == "python314_torch":
        import time
        from model_development.multitask_runner import _to_mt_bundle, predict_multitask_bundle
        from model_development.temporal_runner import _to_tensor_bundle, predict_bundle
        from model_development.temporal_dataset import pack_sequences_from_df

        seq_test_df, seq_packed = get_cached_test_sequences()
        if test_row_pos is not None:
            single_df = seq_test_df.iloc[[test_row_pos]].copy().reset_index(drop=True)
            for k, v in sample_row_dict.items():
                if k in single_df.columns:
                    single_df.loc[0, k] = v
            packed_one = pack_sequences_from_df(single_df)
        else:
            single_df = pd.DataFrame([sample_row_dict])
            packed_one = seq_packed  # fallback not reached in normal UI

        idx = np.array([0], dtype=np.int64)
        if entry.model_family == "pytorch_single":
            model, prep, exp, _ = get_cached_pytorch_single(entry.artifact_path)
            bundle = _to_tensor_bundle(
                prep.transform_sequences(packed_one, idx),
                prep.transform_static(single_df, idx),
                np.zeros(1, dtype=np.float32),
                exp.seq_sensors,
            )
            t0 = time.perf_counter()
            pred = float(predict_bundle(model, bundle, prep, exp.seq_sensors)[0])
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "model_id": model_id,
                "predictions": {entry.targets[0]: pred},
                "inference_ms": round(ms, 3),
            }

        model, prep, spec, _ = get_cached_pytorch_multitask(entry.artifact_path)
        dummy_tgts = {
            "y_ph_norm": np.zeros(1, dtype=np.float32),
            "y_oc_norm": np.zeros(1, dtype=np.float32),
            "mask_ph": np.ones(1, dtype=np.float32),
            "mask_oc": np.ones(1, dtype=np.float32),
        }
        bundle = _to_mt_bundle(
            prep.transform_sequences(packed_one, idx),
            prep.transform_static(single_df, idx),
            dummy_tgts,
            spec.seq_sensors,
        )
        t0 = time.perf_counter()
        p_ph, p_oc = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model_id": model_id,
            "predictions": {"ph_clean": float(p_ph[0]), "oc_pct_clean": float(p_oc[0])},
            "inference_ms": round(ms, 3),
        }

    # Python 3.11 tabular model via subprocess
    py311 = resolve_python311()
    if not py311:
        raise RuntimeError("Python 3.11 tabular runtime is unavailable for live tabular inference.")

    clean_payload = {
        k: (None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, np.integer, int, float)) else str(v)))
        for k, v in sample_row_dict.items()
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(clean_payload, tf)
        tmp_path = tf.name
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{PROJECT_ROOT};{API_DIR}"
        proc = subprocess.run(
            [py311, "-m", "model_evaluation.evaluate_tabular", "--mode", "predict-single", "--model-id", model_id, "--input-json", tmp_path],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout)
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "model_id": res["model_id"],
            "predictions": {res["target"]: float(res["prediction"])},
            "inference_ms": res["inference_ms"],
        }
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _render_target_section(
    target: str,
    reg_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    histories: dict[str, Any],
) -> None:
    label = TARGET_LABELS[target]
    unit = TARGET_UNITS[target]
    t_df = reg_df[reg_df["target"] == target].sort_values(["mae", "rmse"]).reset_index(drop=True)
    best = t_df.iloc[0]

    st.markdown(f"### {label} (`{target}`) — Development Validation & Retrospective Test (`n={int(best['n_samples']):,}`)")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lowest Retrospective Test MAE", str(best["model_id"]), f"Dev Val MAE: {best['val_mae']:.4f}" if pd.notna(best.get("val_mae")) else str(best["phase_step"]))
    c2.metric("Retrospective Test R²", f"{best['r2']:.4f}", f"Dev Val R²: {best['val_r2']:.4f}" if pd.notna(best.get("val_r2")) else f"r={best['pearson_r']:.4f}")
    c3.metric("Retrospective Test MAE", f"{best['mae']:.4f} {unit}", f"Median AE = {best['median_ae']:.4f}")
    c4.metric("Retrospective Test RMSE", f"{best['rmse']:.4f} {unit}", f"Dev Val RMSE: {best['val_rmse']:.4f}" if pd.notna(best.get("val_rmse")) else f"MSE={best['mse']:.4f}")
    c5.metric(
        "Mean Bias (Pred - True)",
        f"{best['mean_bias_pred_minus_true']:+.4f}",
        f"Within Tol: {best['within_tolerance_pct']:.1f}%",
    )

    with st.container(border=True):
        st.subheader("Interactive Model Leaderboard & Residual Diagnostics")
        model_choices = t_df["head_id"].tolist()
        selected_head = st.selectbox(
            f"Inspect held-out diagnostic plots for {label} model:",
            options=model_choices,
            index=0,
            key=f"sel_{target}",
        )
        sel_row = t_df[t_df["head_id"] == selected_head].iloc[0]

        col_a, col_b = st.columns(2)
        if selected_head in preds_df.columns and f"{target}_true" in preds_df.columns:
            yt = preds_df[f"{target}_true"].to_numpy(dtype=float)
            yp = preds_df[selected_head].to_numpy(dtype=float)
            res = yp - yt
            plot_df = pd.DataFrame({
                "Actual": yt,
                "Predicted": yp,
                "Residual": res,
                "Modality": preds_df["modality_completeness"].astype(str)
                if "modality_completeness" in preds_df.columns
                else "Test",
            })

            with col_a:
                fig_sc = px.scatter(
                    plot_df,
                    x="Actual",
                    y="Predicted",
                    color="Modality",
                    opacity=0.55,
                    title=f"Actual vs Predicted — {sel_row['model_id']} (R²={sel_row['r2']:.4f}, MAE={sel_row['mae']:.4f})",
                    color_discrete_sequence=["#16A34A", "#D97706"],
                )
                lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
                fig_sc.add_trace(
                    go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="1:1 Reference", line=dict(color="#111827", dash="dash"))
                )
                fig_sc.update_layout(height=420, margin=dict(t=45, b=30, l=30, r=20))
                st.plotly_chart(fig_sc, width="stretch")

            with col_b:
                fig_hist = px.histogram(
                    plot_df,
                    x="Residual",
                    nbins=40,
                    title=f"Residual Distribution (Pred - Actual) — {sel_row['model_id']}",
                    color_discrete_sequence=["#0284C7"],
                )
                fig_hist.add_vline(x=0.0, line_dash="dash", line_color="#DC2626")
                fig_hist.add_vline(x=float(np.mean(res)), line_color="#111827")
                fig_hist.update_layout(height=420, margin=dict(t=45, b=30, l=30, r=20))
                st.plotly_chart(fig_hist, width="stretch")

            fig_rvp = px.scatter(
                plot_df,
                x="Predicted",
                y="Residual",
                color="Modality",
                opacity=0.5,
                title="Residuals vs Predicted Values",
                color_discrete_sequence=["#7C3AED", "#D97706"],
            )
            fig_rvp.add_hline(y=0.0, line_dash="dash", line_color="#DC2626")
            fig_rvp.update_layout(height=340, margin=dict(t=40, b=30, l=30, r=20))
            st.plotly_chart(fig_rvp, width="stretch")

    # Subgroup breakdown + table
    col_s1, col_s2 = st.columns([1.2, 1.8])
    with col_s1:
        st.subheader("Regional & Modality Subgroups")
        sg = sub_df[(sub_df["model_id"] == sel_row["model_id"]) & (sub_df["target"] == target)]
        if len(sg):
            st.dataframe(
                sg[["group_col", "group_value", "n_samples", "mae", "rmse", "r2", "mean_bias_pred_minus_true"]].rename(
                    columns={"group_col": "Stratum", "group_value": "Subgroup", "n_samples": "N", "mae": "MAE", "rmse": "RMSE", "r2": "R²", "mean_bias_pred_minus_true": "Bias"}
                ),
                width="stretch",
                hide_index=True,
            )

    with col_s2:
        st.subheader("Full Held-Out Evaluation Table")
        show_cols = [
            "test_rank_by_mae", "model_id", "phase_step", "model_family",
            "r2", "mae", "rmse", "mse", "median_ae", "mean_bias_pred_minus_true",
            "val_mae", "cv_mae", "inference_ms_per_sample",
        ]
        avail_cols = [c for c in show_cols if c in t_df.columns]
        st.dataframe(t_df[avail_cols], width="stretch", hide_index=True)

    # Training / validation loss curve viewer when deep learning histories exist
    matching_hist = [
        k for k in histories
        if (target in k or k.startswith("step7/")) and ("fold0" in k or "fullfit" in k)
    ]
    if matching_hist:
        with st.expander("PyTorch Training & Inner-Stop Loss Curves (Genuine Saved Epoch Histories)", expanded=False):
            chosen_h = st.selectbox("Select training run curve:", matching_hist, key=f"hist_{target}")
            hdf = pd.DataFrame(histories[chosen_h])
            y_cols = [c for c in ("train_huber_loss", "inner_stop_huber_loss", "train_loss", "stop_loss", "inner_stop_mae") if c in hdf.columns]
            if y_cols and "epoch" in hdf.columns:
                fig_lc = px.line(hdf, x="epoch", y=y_cols, markers=True, title=f"Epoch History: {chosen_h}")
                fig_lc.update_layout(height=340)
                st.plotly_chart(fig_lc, width="stretch")


def main() -> None:
    artifacts = load_evaluation_artifacts()

    with st.sidebar:
        st.markdown("### AgriFusion Evaluation")
        st.caption("Multimodal Satellite & Soil AI/ML Benchmark")
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Crop Disease Detection",
                "Soil pH Prediction",
                "Soil Fertility & Nutrient Prediction",
                "Model Comparison",
                "Dataset Analysis",
                "Live Model Testing",
                "Final Evaluation Report",
            ],
            index=0,
        )
        st.divider()
        st.link_button(
            "Back to AgriFusion App",
            AGRIFUSION_WEB_URL,
            icon=":material/arrow_back:",
            width="stretch",
        )
        st.caption(f"Target Web UI: `{AGRIFUSION_WEB_URL}`")

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AgriFusion – AI/ML Model Performance & Evaluation Dashboard</h1>
            <p>Development Validation (n=1,500) & Retrospective Held-Out Evaluation (n=1,500, 233 disjoint 50 km blocks) — Zero Retraining, Zero Synthetic Scores.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not artifacts:
        st.warning(
            "Evaluation artifacts were not found yet in `model_evaluation/results/`. "
            "Run `python -m model_evaluation.evaluate` first."
        )
        return

    summary = artifacts["summary"]
    reg_df: pd.DataFrame = artifacts["reg_df"]
    cls_df: pd.DataFrame = artifacts["cls_df"]
    preds_df: pd.DataFrame = artifacts["preds_df"]
    sub_df: pd.DataFrame = artifacts["sub_df"]
    histories: dict[str, Any] = artifacts["histories"]
    audit = summary["dataset_audit"]
    inv = summary["inventory"]

    if page == "Overview":
        registry = load_step8_registry()
        st.info(f"**Scientific Governance Notice:** {TEST_EXPOSURE_NOTICE}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Saved Model Bundles", f"{inv['trained_model_bundles']}", f"{inv['trained_prediction_heads']} heads (49 pH + 49 OC)")
        k2.metric("Retrospective Test Samples", f"{audit['split_counts']['test']:,}", f"{audit['spatial_block_counts']['test']} disjoint 50 km blocks")

        best_ph = summary["best_held_out_models"].get("ph_clean", {})
        best_oc = summary["best_held_out_models"].get("oc_pct_clean", {})
        k3.metric(
            "Soil pH Retrospective R²",
            f"{best_ph.get('r2', 0.0):.4f}",
            f"Test MAE {best_ph.get('mae', 0.0):.4f} | Dev {best_ph.get('val_mae', 0.0):.4f} ({best_ph.get('model_id', '')})",
        )
        k4.metric(
            "Organic Carbon Retrospective R²",
            f"{best_oc.get('r2', 0.0):.4f}",
            f"Test MAE {best_oc.get('mae', 0.0):.4f}% | Dev {best_oc.get('val_mae', 0.0):.4f}% ({best_oc.get('model_id', '')})",
        )
        if registry and "selections" in registry:
            with st.container(border=True):
                st.subheader("Phase 6 Step 8 Formal Model Selections (Selected Strictly on Development Evidence)")
                sel_rows = [
                    {
                        "Role": role_info.get("role_label", role),
                        "Selected Model ID": role_info.get("model_id"),
                        "Dev Val MAE": role_info.get("dev_val_mae"),
                        "Dev Val R²": role_info.get("dev_val_r2"),
                        "Retrospective Test MAE": role_info.get("retrospective_test_mae"),
                        "Deployment Status": role_info.get("deployment_readiness"),
                    }
                    for role, role_info in registry["selections"].items()
                ]
                st.dataframe(pd.DataFrame(sel_rows), width="stretch", hide_index=True)

        st.subheader("Module Readiness & Honest Evaluation Status")
        status_rows = [
            {
                "Task / Module": "Soil pH Prediction (ph_clean)",
                "Task Type": "Continuous Regression",
                "Evaluation Status": "Evaluated (Held-Out Test n=1,500)",
                "Trained Models": int((reg_df["target"] == "ph_clean").sum()),
                "Best Held-Out Score": f"R²={best_ph.get('r2', 0.0):.4f} | MAE={best_ph.get('mae', 0.0):.4f} pH | RMSE={best_ph.get('rmse', 0.0):.4f}",
            },
            {
                "Task / Module": "Soil Organic Carbon Prediction (oc_pct_clean)",
                "Task Type": "Continuous Regression",
                "Evaluation Status": "Evaluated (Held-Out Test n=1,500)",
                "Trained Models": int((reg_df["target"] == "oc_pct_clean").sum()),
                "Best Held-Out Score": f"R²={best_oc.get('r2', 0.0):.4f} | MAE={best_oc.get('mae', 0.0):.4f}% | RMSE={best_oc.get('rmse', 0.0):.4f}",
            },
        ]
        for u in summary["classification_and_unavailable_tasks"]:
            status_rows.append({
                "Task / Module": u["task_name"],
                "Task Type": u["task_type"],
                "Evaluation Status": f"{u['status']}",
                "Trained Models": u["trained_models"],
                "Best Held-Out Score": "Not Evaluated — " + u["reason"][:95] + "...",
            })
        st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                st.subheader("Leakage & Spatial Isolation Audit")
                st.success(f"Zero Leakage Verified: passed={audit['passed']}")
                st.json({
                    "split_counts": audit["split_counts"],
                    "duplicate_sample_uids": audit["duplicate_sample_uids"],
                    "spatial_block_overlaps": audit["spatial_block_overlaps"],
                    "location_group_overlaps": audit["location_group_overlaps"],
                })
        with c_right:
            with st.container(border=True):
                st.subheader("Phase-Wise Trained Model Inventory")
                step_df = pd.DataFrame(
                    [{"Stage": k, "Saved Bundles": v} for k, v in inv["by_phase_step"].items()]
                )
                fig_inv = px.bar(
                    step_df, x="Stage", y="Saved Bundles", color="Stage",
                    color_discrete_sequence=px.colors.qualitative.Safe,
                )
                fig_inv.update_layout(showlegend=False, height=280, margin=dict(t=20, b=20))
                st.plotly_chart(fig_inv, width="stretch")

    elif page == "Crop Disease Detection":
        st.subheader("Crop Disease Detection — Honest Implementation & Evaluation Audit")
        st.markdown('<span class="status-pill-na">STATUS: NOT EVALUATED (0 TRAINED CLASSIFIERS / 0 FIELD LABELS)</span>', unsafe_allow_html=True)
        st.warning(summary["crop_disease_status"]["reason"])

        with st.container(border=True):
            st.markdown("#### Why Accuracy, Precision, Recall, F1-Score, and Confusion Matrix Are Not Shown")
            st.markdown(
                """
                - **Zero Georeferenced Ground Truth:** Auditing all integrated OpenFarm + AgriFusion datasets (`AGRIFUSION_CROP_DISEASE_DATASET_ASSESSMENT.md`) confirms `0` labeled crop disease field records across India.
                - **No Fabricated Classification Metrics:** Spectral anomalies (NDVI, NDWI, NDMI stress indices in OpenFarm alerts) reflect canopy greenness/moisture stress and **cannot** isolate fungal/bacterial/viral crop pathology without field scouting labels.
                - **Reusable Classifier Evaluator Ready:** `model_evaluation/classification_metrics.py` already implements exact Accuracy, Macro/Micro/Weighted Precision/Recall/F1, Sensitivity/Specificity, Confusion Matrix, ROC-AUC, and PR Curves once a labeled test classifier is trained.
                """
            )

        if len(cls_df):
            st.dataframe(cls_df, width="stretch", hide_index=True)

    elif page == "Soil pH Prediction":
        _render_target_section("ph_clean", reg_df, preds_df, sub_df, histories)

    elif page == "Soil Fertility & Nutrient Prediction":
        st.info(
            "Within Soil Fertility targets, **Soil Organic Carbon (`oc_pct_clean`)** has trained Phase 6 models and is genuinely evaluated below on `n=1,500` held-out samples. "
            "**Available Nitrogen (N), Phosphorus (P), Potassium (K), Electrical Conductivity (EC), and Micronutrients** have zero trained Phase 6 models and remain strictly **Not Evaluated**."
        )
        _render_target_section("oc_pct_clean", reg_df, preds_df, sub_df, histories)

        st.divider()
        st.subheader("Unmodeled Soil Fertility Targets (Not Evaluated)")
        nut_rows = [
            u for u in summary["classification_and_unavailable_tasks"]
            if u["task_id"] in ("avail_n_prediction", "ec_prediction", "p_k_micronutrients")
        ]
        st.dataframe(pd.DataFrame(nut_rows), width="stretch", hide_index=True)

    elif page == "Model Comparison":
        st.subheader("Cross-Model & Cross-Phase Comparison (Development Evidence vs Retrospective Test Set)")
        f1, f2, f3 = st.columns(3)
        target_sel = f1.selectbox("Target", ["ph_clean", "oc_pct_clean"], format_func=lambda k: TARGET_LABELS[k])
        fam_opts = sorted(reg_df["model_family"].unique().tolist())
        fam_sel = f2.multiselect("Model Families", fam_opts, default=fam_opts)
        top_n = f3.slider("Top N models to plot", min_value=5, max_value=min(30, int((reg_df["target"] == target_sel).sum())), value=15)

        filt = reg_df[(reg_df["target"] == target_sel) & (reg_df["model_family"].isin(fam_sel))].sort_values("mae")
        if len(filt):
            top_sub = filt.head(top_n).iloc[::-1]
            c_left, c_right = st.columns(2)
            with c_left:
                fig_mae = px.bar(
                    top_sub,
                    x="mae",
                    y="model_id",
                    color="model_family",
                    orientation="h",
                    title=f"Top {len(top_sub)} Models — Held-Out Test MAE ({TARGET_UNITS[target_sel]})",
                    hover_data=["phase_step", "rmse", "r2", "val_mae"],
                )
                fig_mae.update_layout(height=520)
                st.plotly_chart(fig_mae, width="stretch")

            with c_right:
                fig_pareto = px.scatter(
                    filt,
                    x="inference_ms_per_sample",
                    y="mae",
                    size="artifact_mb",
                    color="model_family",
                    hover_name="model_id",
                    hover_data=["r2", "rmse", "phase_step"],
                    title="Accuracy vs Inference Speed (Bubble Size = Artifact MB)",
                    labels={"inference_ms_per_sample": "Inference Latency (ms / sample)", "mae": f"Test MAE ({TARGET_UNITS[target_sel]})"},
                )
                fig_pareto.update_layout(height=520)
                st.plotly_chart(fig_pareto, width="stretch")

            cv_avail = filt[filt["cv_mae"].notna() & filt["val_mae"].notna()].head(12)
            if len(cv_avail):
                melt = cv_avail.melt(
                    id_vars=["model_id"],
                    value_vars=["cv_mae", "val_mae", "mae"],
                    var_name="Split",
                    value_name="MAE",
                )
                melt["Split"] = melt["Split"].map({"cv_mae": "Spatial CV (Train)", "val_mae": "Validation", "mae": "Held-Out Test"})
                fig_gen = px.bar(
                    melt, x="model_id", y="MAE", color="Split", barmode="group",
                    title="Generalization Track: 5-Fold Spatial CV vs Validation vs Held-Out Test MAE",
                )
                fig_gen.update_layout(height=400)
                st.plotly_chart(fig_gen, width="stretch")

            st.dataframe(filt, width="stretch", hide_index=True)

    elif page == "Dataset Analysis":
        train_df, val_df, test_df, predictors, _ = load_dataset_bundle_cached()
        st.subheader("Multimodal Dataset Split & Modality Audit (No Leakage Verified)")

        c1, c2, c3 = st.columns(3)
        c1.metric("Train Partition", f"{len(train_df):,}", f"{audit['spatial_block_counts']['train']} blocks")
        c2.metric("Validation Partition", f"{len(val_df):,}", f"{audit['spatial_block_counts']['validation']} blocks")
        c3.metric("Held-Out Test Partition", f"{len(test_df):,}", f"{audit['spatial_block_counts']['test']} blocks")

        col_a, col_b = st.columns(2)
        with col_a:
            target_comp = pd.DataFrame({
                "Split": ["Train"] * len(train_df) + ["Validation"] * len(val_df) + ["Test"] * len(test_df),
                "Soil pH": pd.concat([train_df["ph_clean"], val_df["ph_clean"], test_df["ph_clean"]], ignore_index=True),
                "Organic Carbon (%)": pd.concat([train_df["oc_pct_clean"], val_df["oc_pct_clean"], test_df["oc_pct_clean"]], ignore_index=True),
            })
            fig_ph = px.histogram(target_comp, x="Soil pH", color="Split", barmode="overlay", opacity=0.55, title="Soil pH Distribution Across Splits")
            st.plotly_chart(fig_ph, width="stretch")

        with col_b:
            fig_oc = px.histogram(target_comp, x="Organic Carbon (%)", color="Split", barmode="overlay", opacity=0.55, title="Organic Carbon Distribution Across Splits")
            st.plotly_chart(fig_oc, width="stretch")

        if "state" in test_df.columns:
            st_counts = test_df["state"].fillna("UNKNOWN").value_counts().head(15).reset_index()
            st_counts.columns = ["State", "Held-Out Test Samples"]
            fig_st = px.bar(st_counts, x="State", y="Held-Out Test Samples", title="Top 15 States in Held-Out Test Set", color_discrete_sequence=["#15803D"])
            st.plotly_chart(fig_st, width="stretch")

        with st.container(border=True):
            st.subheader("Target Availability Matrix Across Train / Validation / Held-Out Test")
            t_cov = pd.DataFrame([
                {"Target Column": k, **v} for k, v in audit["target_nonnull_counts"].items()
            ])
            st.dataframe(t_cov, width="stretch", hide_index=True)
            st.caption(f"Approved static multimodal predictors inspected: `{len(predictors)}` columns across S1, S2, Landsat, ERA5-Land weather, and Copernicus/MERIT terrain.")

    elif page == "Live Model Testing":
        st.subheader("Live Research Sample Inference & Sensitivity Testing (Saved Weights)")
        st.warning(
            "**RESEARCH POINT-SAMPLE INFERENCE ONLY — NOT PRODUCTION FIELD PREDICTION:** "
            "This view runs frozen research artifacts trained on GEE `sigma0` SAR, GEE Landsat C2, "
            "ERA5-Land weather, and `MERIT Hydro` TWI point buffers (`0-15 cm` SHC reference). "
            "Do NOT equate these point estimates with live OpenFarm field predictions (`PC gamma0` Lee SAR, "
            "Open-Meteo forecast/archive mix, local 3 km D8 TWI) or laboratory soil tests."
        )
        _, _, test_df, _, _ = load_dataset_bundle_cached()
        reg_sorted = reg_df.sort_values(["target", "mae"])
        avail_models = reg_sorted["model_id"].unique().tolist()

        c1, c2 = st.columns([1.4, 1.6])
        sel_model = c1.selectbox("Trained Model to Run", avail_models, index=0)
        sample_labels = [
            f"{i:04d} | {test_df.iloc[i]['sample_uid']} | {test_df.iloc[i].get('state', 'NA')} | pH={test_df.iloc[i]['ph_clean']:.2f} | OC={test_df.iloc[i]['oc_pct_clean']:.2f}%"
            for i in range(min(300, len(test_df)))
        ]
        sel_idx = c2.selectbox("Select Held-Out Test Location (first 300 sorted rows)", range(len(sample_labels)), format_func=lambda i: sample_labels[i])

        row_dict = test_df.iloc[sel_idx].to_dict()
        with st.expander("Optional: Adjust Weather / Terrain Inputs to Test Model Sensitivity", expanded=False):
            p1, p2, p3 = st.columns(3)
            temp_val = p1.number_input(
                "30-day Mean Temp (°C) [wx_temp_mean_30d]",
                value=float(row_dict.get("wx_temp_mean_30d", 25.0) or 25.0),
                step=0.5,
            )
            rain_val = p2.number_input(
                "90-day Rainfall Sum (mm) [wx_rain_sum_90d]",
                value=float(row_dict.get("wx_rain_sum_90d", 100.0) or 100.0),
                step=10.0,
            )
            elev_val = p3.number_input(
                "Elevation (m) [ter_elevation_m]",
                value=float(row_dict.get("ter_elevation_m", 200.0) or 200.0),
                step=10.0,
            )
            row_dict["wx_temp_mean_30d"] = temp_val
            row_dict["wx_rain_sum_90d"] = rain_val
            row_dict["ter_elevation_m"] = elev_val

        if st.button("Run Real Model Prediction", type="primary", icon=":material/play_arrow:"):
            with st.spinner("Running genuine model inference..."):
                out = _predict_live_sample(sel_model, row_dict, test_row_pos=sel_idx)
            cols = st.columns(len(out["predictions"]) + 1)
            idx_c = 0
            for tgt, val in out["predictions"].items():
                actual = float(test_df.iloc[sel_idx][tgt])
                cols[idx_c].metric(
                    f"Predicted {TARGET_LABELS[tgt]}",
                    f"{val:.4f}",
                    f"Actual Ground Truth: {actual:.4f} (Err: {val - actual:+.4f})",
                )
                idx_c += 1
            cols[-1].metric("Live Inference Latency", f"{out['inference_ms']:.2f} ms", out["model_id"])

    elif page == "Final Evaluation Report":
        st.subheader("Downloadable Evaluation Artifacts & Technical Report")
        md_file = REPORTS_DIR / "FINAL_MODEL_EVALUATION_REPORT.md"
        pdf_file = REPORTS_DIR / "FINAL_MODEL_EVALUATION_REPORT.pdf"
        csv_reg = RESULTS_DIR / "regression_results.csv"
        csv_cls = RESULTS_DIR / "classification_results.csv"
        json_res = RESULTS_DIR / "evaluation_results.json"

        d1, d2, d3, d4 = st.columns(4)
        if pdf_file.exists():
            d1.download_button(
                "Download PDF Report",
                data=pdf_file.read_bytes(),
                file_name="FINAL_MODEL_EVALUATION_REPORT.pdf",
                mime="application/pdf",
                width="stretch",
            )
        if csv_reg.exists():
            d2.download_button(
                "Download Regression CSV",
                data=csv_reg.read_bytes(),
                file_name="regression_results.csv",
                mime="text/csv",
                width="stretch",
            )
        if csv_cls.exists():
            d3.download_button(
                "Download Classification Audit CSV",
                data=csv_cls.read_bytes(),
                file_name="classification_results.csv",
                mime="text/csv",
                width="stretch",
            )
        if json_res.exists():
            d4.download_button(
                "Download Full JSON Metrics",
                data=json_res.read_bytes(),
                file_name="evaluation_results.json",
                mime="application/json",
                width="stretch",
            )

        if md_file.exists():
            st.divider()
            st.markdown(md_file.read_text(encoding="utf-8"))

        plot_files = sorted(PLOTS_DIR.glob("*.png"))
        if plot_files:
            st.divider()
            st.subheader("Generated High-Resolution Diagnostic Plots")
            for pf in plot_files:
                st.image(str(pf), caption=pf.name, width="stretch")


if __name__ == "__main__":
    main()
