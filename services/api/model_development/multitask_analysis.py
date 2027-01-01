"""Phase 6 Step 7: Multitask & Cross-Task Attention evaluation, statistical testing, charts & reports.

Evaluates (`ph_clean`, `oc_pct_clean`) strictly on `train` (OOF, n=7,000) and `validation` (n=1,500)
against Step 6 (`D01`, `D05`, `D06`, `D05_moddrop15`) and Step 4/5 tree (`XGB A11`, `RF A10`) references.
Never touches the locked independent `test` split (`n=1,500`).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from model_development.metrics import regression_metrics
from model_development.multitask_dataset import (
    MULTITASK_BY_ID,
    MULTITASK_SPECS,
    MULTITASK_TARGETS,
    load_dev_multitask_dataframe,
)
from model_development.multitask_models import DEFAULT_MULTITASK_MODEL_CONFIG, DEFAULT_MULTITASK_TRAINING_CONFIG
from model_development.temporal_analysis import (
    STEP4_COMP_CSV,
    STEP5_METRICS_CSV,
    STEP5_PREDS_DIR,
    STEP6_DIR,
    _load_step5_val_pred,
    _load_step6_val_pred,
    _save_fig,
    compute_block_moran_i,
    holm_bonferroni_adjust,
    spatial_block_bootstrap_diff,
)
from model_development.temporal_audit import ROOT
from model_development.temporal_dataset import APPROVED_TARGETS

STEP7_DIR = ROOT / "services/api/model_development/phase6_step7_output"
STEP6_METRICS_CSV = ROOT / "AGRIFUSION_ADVANCED_MODEL_METRICS.csv"
HANDOVER_PATH = ROOT / "PHASE_6_STEP_7_PROGRESS_HANDOVER.md"


def _load_step7_val_pred(exp_id: str, target: str, seed: int = 42) -> pd.DataFrame:
    p = STEP7_DIR / "val_predictions" / f"{exp_id}_{target}_s{seed}_val.parquet"
    return pq.read_table(p).to_pandas()[["sample_uid", "y_true", "y_pred"]]


def _df_to_md(df: pd.DataFrame, float_fmt: str = ".5f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join([":---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                vals.append("nan" if np.isnan(v) else f"{float(v):{float_fmt}}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run_all_step7_analyses(output_dir: Path = STEP7_DIR) -> dict[str, Any]:
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    ckpt_df = pd.read_csv(output_dir / "step7_checkpoint.csv")
    ckpt_df = ckpt_df[ckpt_df["status"] == "completed"].copy().reset_index(drop=True)
    step4_df = pd.read_csv(STEP4_COMP_CSV)
    step5_df = pd.read_csv(STEP5_METRICS_CSV)
    step6_df = pd.read_csv(STEP6_METRICS_CSV)

    dev_df = load_dev_multitask_dataframe()
    train_df = dev_df.loc[dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df.loc[dev_df["primary_split"] == "validation"].copy().reset_index(drop=True)

    # Assemble CV table
    cv_frames = [pd.read_csv(p) for p in sorted((output_dir / "cv_results").glob("*_s42_cv.csv"))]
    all_cv_df = pd.concat(cv_frames, ignore_index=True)
    all_cv_df.to_csv(ROOT / "AGRIFUSION_MULTITASK_CV_RESULTS.csv", index=False)
    ckpt_sorted = ckpt_df.sort_values(["target", "experiment_id"]).reset_index(drop=True)
    ckpt_sorted.to_csv(ROOT / "AGRIFUSION_MULTITASK_METRICS.csv", index=False)

    # Identify strongest multitask config overall and temporal by balanced training-SD-normalized Val MAE
    ph_sd = float(train_df["ph_clean"].std())
    oc_sd = float(train_df["oc_pct_clean"].std())
    best_joint_eid = "M03"
    best_joint_score = float("inf")
    best_mt_by_tgt: dict[str, str] = {}
    for tgt in MULTITASK_TARGETS:
        best_mt_by_tgt[tgt] = str(ckpt_sorted[ckpt_sorted["target"] == tgt].sort_values("val_mae").iloc[0]["experiment_id"])
    for spec in MULTITASK_SPECS:
        sub = ckpt_sorted[ckpt_sorted["experiment_id"] == spec.experiment_id]
        p_m = float(sub[sub["target"] == "ph_clean"].iloc[0]["val_mae"])
        o_m = float(sub[sub["target"] == "oc_pct_clean"].iloc[0]["val_mae"])
        sc = 0.5 * (p_m / ph_sd + o_m / oc_sd)
        if sc < best_joint_score:
            best_joint_score = sc
            best_joint_eid = spec.experiment_id

    tree_refs = {
        ("ph_clean", "XGB_A11"): _load_step5_val_pred("A11", "ph_clean", "xgboost"),
        ("ph_clean", "RF_A10"): _load_step5_val_pred("A10", "ph_clean", "random_forest"),
        ("oc_pct_clean", "RF_A10"): _load_step5_val_pred("A10", "oc_pct_clean", "random_forest"),
        ("oc_pct_clean", "XGB_A11"): _load_step5_val_pred("A11", "oc_pct_clean", "xgboost"),
    }

    # 1. Paired Spatial Block-Bootstrap Statistical Comparisons (233 blocks, 1,000 reps, Holm-Bonferroni per target)
    stat_rows: list[dict[str, Any]] = []
    for tgt in MULTITASK_TARGETS:
        y_val = val_df[tgt].to_numpy(dtype=float)
        blocks = val_df["spatial_block_50km_id"].to_numpy()
        best_mt = best_mt_by_tgt[tgt]
        best_tree = "XGB_A11" if tgt == "ph_clean" else "RF_A10"

        pair_specs = [
            ("M01_vs_D01", "M01 (Static MT) - D01 (Static ST)", ("step7", "M01"), ("step6", "D01")),
            ("M02_vs_M01", "M02 (Static CrossAttn) - M01 (Static MT)", ("step7", "M02"), ("step7", "M01")),
            ("M02_vs_D01", "M02 (Static CrossAttn) - D01 (Static ST)", ("step7", "M02"), ("step6", "D01")),
            ("M03_vs_D05", "M03 (D05 MT) - D05 (D05 ST)", ("step7", "M03"), ("step6", "D05")),
            ("M03_cap_vs_M03", "M03_cap (Param Ctrl) - M03 (D05 MT)", ("step7", "M03_cap"), ("step7", "M03")),
            ("M04_vs_M03", "M04 (D05 CrossAttn) - M03 (D05 MT)", ("step7", "M04"), ("step7", "M03")),
            ("M04_vs_M03_cap", "M04 (D05 CrossAttn) - M03_cap (Param Ctrl)", ("step7", "M04"), ("step7", "M03_cap")),
            ("M04_vs_D05", "M04 (D05 CrossAttn) - D05 (D05 ST)", ("step7", "M04"), ("step6", "D05")),
            ("M05_vs_M04", "M05 (CrossAttn+ModDrop) - M04 (CrossAttn)", ("step7", "M05"), ("step7", "M04")),
            ("M05_vs_D05", "M05 (CrossAttn+ModDrop) - D05 (D05 ST)", ("step7", "M05"), ("step6", "D05")),
            ("BestMT_vs_D01", f"Best MT ({best_mt}) - D01", ("step7", best_mt), ("step6", "D01")),
            ("BestMT_vs_D05", f"Best MT ({best_mt}) - D05", ("step7", best_mt), ("step6", "D05")),
            ("BestMT_vs_BestTree", f"Best MT ({best_mt}) - Best Tree ({best_tree})", ("step7", best_mt), ("tree", best_tree)),
            ("JointBest_vs_XGB_A11", f"Best Joint ({best_joint_eid}) - XGB A11", ("step7", best_joint_eid), ("tree", "XGB_A11")),
            ("JointBest_vs_RF_A10", f"Best Joint ({best_joint_eid}) - RF A10", ("step7", best_joint_eid), ("tree", "RF_A10")),
        ]
        fam_start = len(stat_rows)
        seen = set()
        for pid, desc, (sa, ka), (sb, kb) in pair_specs:
            if (sa, ka) == (sb, kb) or pid in seen:
                continue
            seen.add(pid)
            fa = _load_step7_val_pred(ka, tgt) if sa == "step7" else (_load_step6_val_pred(ka, tgt) if sa == "step6" else tree_refs[(tgt, ka)])
            fb = _load_step7_val_pred(kb, tgt) if sb == "step7" else (_load_step6_val_pred(kb, tgt) if sb == "step6" else tree_refs[(tgt, kb)])
            assert list(fa["sample_uid"]) == list(val_df["sample_uid"]), f"UID mismatch on {pid}"
            assert list(fb["sample_uid"]) == list(val_df["sample_uid"]), f"UID mismatch on {pid}"
            ae_a = np.abs(fa["y_pred"].to_numpy(dtype=float) - y_val)
            ae_b = np.abs(fb["y_pred"].to_numpy(dtype=float) - y_val)
            se_a = (fa["y_pred"].to_numpy(dtype=float) - y_val) ** 2
            se_b = (fb["y_pred"].to_numpy(dtype=float) - y_val) ** 2
            ba = spatial_block_bootstrap_diff(blocks, ae_a, ae_b, n_replicates=1000, seed=42)
            bs = spatial_block_bootstrap_diff(blocks, se_a, se_b, n_replicates=1000, seed=42)
            stat_rows.append({
                "target": tgt,
                "pair_id": pid,
                "comparison_label": desc,
                "n_samples": ba["n_samples"],
                "n_spatial_blocks": ba["n_spatial_blocks"],
                "mae_a": float(np.mean(ae_a)),
                "mae_b": float(np.mean(ae_b)),
                "delta_mae_a_minus_b": ba["mean_diff_a_minus_b"],
                "ae_ci_95_low": ba["ci_95_low"],
                "ae_ci_95_high": ba["ci_95_high"],
                "ae_crosses_zero": ba["crosses_zero"],
                "ae_empirical_p": ba["empirical_two_sided_p"],
                "rmse_a": float(np.sqrt(np.mean(se_a))),
                "rmse_b": float(np.sqrt(np.mean(se_b))),
                "se_ci_95_low": bs["ci_95_low"],
                "se_ci_95_high": bs["ci_95_high"],
                "se_empirical_p": bs["empirical_two_sided_p"],
            })
        adj_ae = holm_bonferroni_adjust([r["ae_empirical_p"] for r in stat_rows[fam_start:]])
        adj_se = holm_bonferroni_adjust([r["se_empirical_p"] for r in stat_rows[fam_start:]])
        for off, r in enumerate(stat_rows[fam_start:]):
            r["ae_holm_p"] = adj_ae[off]
            r["se_holm_p"] = adj_se[off]

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(output_dir / "multitask_paired_statistics.csv", index=False)

    # 2. Transfer summary table (M01..M05 vs D01 / D05)
    xfer_rows = []
    for spec in MULTITASK_SPECS:
        eid = spec.experiment_id
        r_ph = ckpt_sorted[(ckpt_sorted["experiment_id"] == eid) & (ckpt_sorted["target"] == "ph_clean")].iloc[0]
        r_oc = ckpt_sorted[(ckpt_sorted["experiment_id"] == eid) & (ckpt_sorted["target"] == "oc_pct_clean")].iloc[0]
        ph_t = float(r_ph["transfer_pct_vs_single"])
        oc_t = float(r_oc["transfer_pct_vs_single"])
        if ph_t > 0 and oc_t > 0:
            outcome = "Positive transfer on BOTH tasks"
        elif ph_t > 0 and oc_t <= 0:
            outcome = "Mixed: pH improves, OC deteriorates"
        elif ph_t <= 0 and oc_t > 0:
            outcome = "Mixed: OC improves, pH deteriorates"
        else:
            outcome = "Negative transfer on BOTH tasks"
        xfer_rows.append({
            "experiment_id": eid,
            "matched_single_target": str(r_ph["matched_single_ref"]),
            "ph_single_mae": float(step6_df[(step6_df["experiment_id"] == ("D01" if spec.backbone == "static_wx_ter" else "D05")) & (step6_df["target"] == "ph_clean")].iloc[0]["val_mae"]),
            "ph_mt_mae": float(r_ph["val_mae"]),
            "ph_transfer_pct": ph_t,
            "oc_single_mae": float(step6_df[(step6_df["experiment_id"] == ("D01" if spec.backbone == "static_wx_ter" else "D05")) & (step6_df["target"] == "oc_pct_clean")].iloc[0]["val_mae"]),
            "oc_mt_mae": float(r_oc["val_mae"]),
            "oc_transfer_pct": oc_t,
            "transfer_classification": outcome,
        })
    xfer_df = pd.DataFrame(xfer_rows)
    xfer_df.to_csv(output_dir / "transfer_summary.csv", index=False)

    # 3. Residual, Range, Sequence-Length, Complete-vs-Partial, Regional & Moran's I analysis
    regime_rows, seqlen_rows, moran_rows, region_rows = [], [], [], []
    s2_lens = val_df["s2_observation_count"].to_numpy(dtype=int)
    s2_bins = [
        ("S2 Missing (0)", s2_lens == 0),
        ("S2 Short (1-5)", (s2_lens >= 1) & (s2_lens <= 5)),
        ("S2 Medium (6-10)", (s2_lens >= 6) & (s2_lens <= 10)),
        ("S2 Dense (11+)", s2_lens >= 11),
    ]
    comp_mask = ((val_df["s1_availability_mask"] == 1) & (val_df["s2_availability_mask"] == 1) & (val_df["ls_availability_mask"] == 1)).to_numpy()
    for tgt in MULTITASK_TARGETS:
        y_true = val_df[tgt].to_numpy(dtype=float)
        bins = (
            [("Acidic (<6.0)", y_true < 6.0), ("Mild Acidic (6.0-6.5)", (y_true >= 6.0) & (y_true < 6.5)), ("Neutral (6.5-7.5)", (y_true >= 6.5) & (y_true <= 7.5)), ("Alkaline (>7.5)", y_true > 7.5)]
            if tgt == "ph_clean"
            else [("Low (<0.40%)", y_true < 0.40), ("Medium (0.40-0.75%)", (y_true >= 0.40) & (y_true <= 0.75)), ("High (>0.75%)", y_true > 0.75)]
        )
        mids = [(s.experiment_id, _load_step7_val_pred(s.experiment_id, tgt)) for s in MULTITASK_SPECS] + [
            ("D01", _load_step6_val_pred("D01", tgt)),
            ("D05", _load_step6_val_pred("D05", tgt)),
            ("XGB_A11", tree_refs[(tgt, "XGB_A11")]),
            ("RF_A10", tree_refs[(tgt, "RF_A10")]),
        ]
        for mid, df_p in mids:
            y_p = df_p["y_pred"].to_numpy(dtype=float)
            res = y_p - y_true
            mor = compute_block_moran_i(val_df, res, k_neighbors=6)
            moran_rows.append({"target": tgt, "model_id": mid, "n_blocks": int(mor["n_blocks"]), "moran_i": mor["moran_i"], "z_score": mor["z_score"]})
            for lbl, msk in bins + [("Complete (All 3 Sat)", comp_mask), ("Partial (Missing >=1 Sat)", ~comp_mask)]:
                met = regression_metrics(y_true[msk], y_p[msk])
                regime_rows.append({"target": tgt, "model_id": mid, "subgroup": lbl, "n_samples": int(msk.sum()), "mae": met["mae"], "rmse": met["rmse"], "mean_bias": met["mean_bias_pred_minus_true"]})
            for lbl, msk in s2_bins:
                met = regression_metrics(y_true[msk], y_p[msk])
                seqlen_rows.append({"target": tgt, "model_id": mid, "s2_length_bin": lbl, "n_samples": int(msk.sum()), "mae": met["mae"], "rmse": met["rmse"], "mean_bias": met["mean_bias_pred_minus_true"]})
            if mid in {best_joint_eid, "M03", "M04", "M05", "D05"}:
                for reg, grp in val_df.groupby("agroclimatic_region"):
                    idx = grp.index.to_numpy()
                    met = regression_metrics(y_true[idx], y_p[idx])
                    region_rows.append({"target": tgt, "model_id": mid, "agroclimatic_region": str(reg), "n_samples": int(len(idx)), "mae": met["mae"], "rmse": met["rmse"], "mean_bias": met["mean_bias_pred_minus_true"]})

    regime_df = pd.DataFrame(regime_rows)
    seqlen_df = pd.DataFrame(seqlen_rows)
    moran_df = pd.DataFrame(moran_rows)
    region_df = pd.DataFrame(region_rows)
    regime_df.to_csv(output_dir / "residual_target_regimes.csv", index=False)
    seqlen_df.to_csv(output_dir / "residual_by_s2_length.csv", index=False)
    moran_df.to_csv(output_dir / "spatial_moran_i.csv", index=False)
    region_df.to_csv(output_dir / "residual_by_region.csv", index=False)

    # 4. Generate 13 Research Charts (PNG + SVG)
    _generate_step7_charts(ckpt_sorted, all_cv_df, step4_df, step5_df, step6_df, stat_df, xfer_df, regime_df, output_dir, charts_dir, best_joint_eid)

    # 5. Write Markdown & JSON Deliverables
    _write_step7_reports(ckpt_sorted, all_cv_df, step4_df, step5_df, step6_df, stat_df, xfer_df, regime_df, seqlen_df, moran_df, region_df, output_dir, best_joint_eid, best_mt_by_tgt)

    # 6. Write Manifests & SHA-256 Checksums
    _write_step7_manifests_and_checksums(ckpt_sorted, output_dir, charts_dir, best_joint_eid, best_mt_by_tgt)

    return {
        "completed_models": int(len(MULTITASK_SPECS)),
        "best_joint_eid": best_joint_eid,
        "best_mt_by_tgt": best_mt_by_tgt,
        "charts_png": len(list(charts_dir.glob("*.png"))),
        "charts_svg": len(list(charts_dir.glob("*.svg"))),
    }


def _generate_step7_charts(
    ckpt_df: pd.DataFrame,
    all_cv_df: pd.DataFrame,
    step4_df: pd.DataFrame,
    step5_df: pd.DataFrame,
    step6_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    xfer_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    output_dir: Path,
    charts_dir: Path,
    best_joint_eid: str,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})
    sub_lbl = "AgriFusion Phase 6 Step 7 | External Validation (n=1,500) | Test Set Locked (0 Test Predictions)"

    # Fig 1: Multitask & Cross-Task Attention Architecture
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    boxes = [
        (0.3, 4.3, 2.3, 1.3, "#DCEEFF", "Sentinel-1 / S2 / LS\n1D Temporal CNN Encoders\n(D05 Backbone + Masks)"),
        (0.3, 0.7, 2.3, 1.3, "#E8F5E9", "Static Wx (34) + Ter (10)\nStandardized + OHE -> 48\nMLP (64 -> 32)"),
        (3.2, 2.2, 2.0, 2.0, "#FFF4DB", "Shared Fusion\nz_shared (64)\nLayerNorm + GELU"),
        (5.8, 3.5, 2.5, 1.8, "#FCE4EC", "K=4 Latent pH Tokens\nCross-Attn (Q=pH, KV=OC)\nnhead=4, d=32 + FFN"),
        (5.8, 0.9, 2.5, 1.8, "#EDE7F6", "K=4 Latent OC Tokens\nCross-Attn (Q=OC, KV=pH)\nnhead=4, d=32 + FFN"),
        (9.0, 3.7, 2.4, 1.4, "#E3F2FD", "pH Tower -> Head\nScalar y_hat_pH (pH)\n0.5 * Masked Huber Loss"),
        (9.0, 1.1, 2.4, 1.4, "#E8F5E9", "OC Tower -> Head\nScalar y_hat_OC (%)\n0.5 * Masked Huber Loss"),
    ]
    for x, y, w, h, col, txt in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=col, ec="#222", lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(3.15, 3.4), xytext=(2.65, 4.9), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(3.15, 2.9), xytext=(2.65, 1.35), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(5.75, 4.4), xytext=(5.25, 3.4), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(5.75, 1.8), xytext=(5.25, 2.9), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(7.05, 3.45), xytext=(7.05, 2.75), arrowprops=dict(arrowstyle="<->", lw=1.5, color="#C62828"))
    ax.annotate("", xy=(8.95, 4.4), xytext=(8.35, 4.4), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(8.95, 1.8), xytext=(8.35, 1.8), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.set_title("AgriFusion Step 7 — D05 Temporal CNN Multitask + Bidirectional Cross-Task Attention (No Label Leakage)", fontweight="bold")
    _save_fig(fig, "fig01_multitask_cross_task_architecture", charts_dir)

    # Fig 2: Individual & Combined Loss Curves (Fold 0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for eid, col in [("M01", "#607D8B"), ("M03", "#1E88E5"), ("M04", "#8E24AA"), ("M05", "#43A047")]:
        hp = output_dir / "fold_histories" / f"{eid}_s42_fold0.json"
        if not hp.exists():
            continue
        hdf = pd.DataFrame(json.loads(hp.read_text(encoding="utf-8")))
        axes[0].plot(hdf["epoch"], hdf["train_loss_total"], label=eid, color=col, lw=1.8)
        axes[1].plot(hdf["epoch"], hdf["train_loss_ph"], label=eid, color=col, lw=1.8)
        axes[2].plot(hdf["epoch"], hdf["train_loss_oc"], label=eid, color=col, lw=1.8)
    for ax, ttl in zip(axes, ["Combined Loss (0.5*pH + 0.5*OC)", "pH Task Loss (z-Huber)", "OC Task Loss (z-Huber)"]):
        ax.set_title(ttl)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
    fig.suptitle(f"Multitask Fold-0 Training Loss Trajectories | {sub_lbl}", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig02_multitask_training_loss_curves", charts_dir)

    # Figs 3, 4, 5: MAE, RMSE, R2 comparison vs ST baselines & Trees
    def _comp_table(tgt: str) -> pd.DataFrame:
        rows = []
        xgb_r = step4_df[(step4_df["target"] == tgt) & (step4_df["algorithm"] == "optimized_xgboost")].iloc[0]
        rows.append({"label": "XGB A11 (Tree)", "mae": xgb_r["mae"], "rmse": xgb_r["rmse"], "r2": xgb_r["r2"], "grp": "Tree"})
        rf10_r = step5_df[(step5_df["target"] == tgt) & (step5_df["experiment_id"] == "A10") & (step5_df["algorithm"] == "random_forest")].iloc[0]
        rows.append({"label": "RF A10 (Tree)", "mae": rf10_r["val_mae"], "rmse": rf10_r["val_rmse"], "r2": rf10_r["val_r2"], "grp": "Tree"})
        for s6id in ("D01", "D05", "D06"):
            r6 = step6_df[(step6_df["experiment_id"] == s6id) & (step6_df["target"] == tgt)].iloc[0]
            rows.append({"label": f"{s6id} (Single DL)", "mae": r6["val_mae"], "rmse": r6["val_rmse"], "r2": r6["val_r2"], "grp": "Single"})
        for _, r7 in ckpt_df[ckpt_df["target"] == tgt].sort_values("experiment_id").iterrows():
            rows.append({"label": f"{r7['experiment_id']} (MT)", "mae": r7["val_mae"], "rmse": r7["val_rmse"], "r2": r7["val_r2"], "grp": "MT"})
        return pd.DataFrame(rows)

    for met, fn, ttl in [
        ("mae", "fig03_single_vs_multitask_mae", "Validation MAE: Single-Task, Multitask & Tree Benchmarks"),
        ("rmse", "fig04_single_vs_multitask_rmse", "Validation RMSE: Single-Task, Multitask & Tree Benchmarks"),
        ("r2", "fig05_single_vs_multitask_r2", "Validation R²: Single-Task, Multitask & Tree Benchmarks"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for i, tgt in enumerate(MULTITASK_TARGETS):
            cdf = _comp_table(tgt)
            cols = ["#455A64" if g == "Tree" else ("#FB8C00" if g == "Single" else "#1E88E5") for g in cdf["grp"]]
            yp = np.arange(len(cdf))
            axes[i].barh(yp, cdf[met], color=cols, edgecolor="#222")
            axes[i].set_yticks(yp)
            axes[i].set_yticklabels(cdf["label"], fontsize=9)
            axes[i].invert_yaxis()
            axes[i].set_title(f"{tgt} ({APPROVED_TARGETS[tgt]})")
            axes[i].set_xlabel(met.upper())
            for y_i, v in zip(yp, cdf[met]):
                axes[i].text(v, y_i, f" {v:.4f}", va="center", fontsize=8)
        fig.suptitle(f"{ttl} | {sub_lbl}", fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, fn, charts_dir)

    # Fig 6: Positive vs Negative Transfer (%)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(xfer_df))
    w = 0.36
    ax.bar(x - w / 2, xfer_df["ph_transfer_pct"], width=w, label="Soil pH Transfer (%)", color="#1976D2", edgecolor="#222")
    ax.bar(x + w / 2, xfer_df["oc_transfer_pct"], width=w, label="Organic Carbon Transfer (%)", color="#43A047", edgecolor="#222")
    ax.axhline(0.0, color="red", linestyle="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(xfer_df["experiment_id"])
    ax.set_ylabel("Transfer Improvement vs Single-Target (%) [+ = Better]")
    ax.set_title(f"Positive vs Negative Task Transfer | {sub_lbl}", fontweight="bold")
    ax.legend()
    for xi, vp, vo in zip(x, xfer_df["ph_transfer_pct"], xfer_df["oc_transfer_pct"]):
        ax.text(xi - w / 2, vp, f"{vp:+.2f}%", ha="center", va="bottom" if vp >= 0 else "top", fontsize=8)
        ax.text(xi + w / 2, vo, f"{vo:+.2f}%", ha="center", va="bottom" if vo >= 0 else "top", fontsize=8)
    _save_fig(fig, "fig06_positive_negative_transfer", charts_dir)

    # Fig 7: Cross-Task Attention Ablation (M01->M02, M03->M03_cap->M04->M05)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    e_ord = ["M01", "M02", "M03", "M03_cap", "M04", "M05"]
    for i, tgt in enumerate(MULTITASK_TARGETS):
        sub = ckpt_df[ckpt_df["target"] == tgt].set_index("experiment_id").loc[e_ord]
        cols = ["#90A4AE", "#FFB74D", "#64B5F6", "#9575CD", "#1E88E5", "#26A69A"]
        axes[i].bar(e_ord, sub["val_mae"], color=cols, edgecolor="#222")
        for xi, v in enumerate(sub["val_mae"]):
            axes[i].text(xi, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
        axes[i].set_title(f"{tgt} — Cross-Task Attn & Capacity Control")
        axes[i].set_ylabel(f"Validation MAE ({APPROVED_TARGETS[tgt]})")
        axes[i].set_ylim(bottom=sub["val_mae"].min() * 0.94, top=sub["val_mae"].max() * 1.03)
    fig.suptitle(f"Cross-Task Attention Ablation (Static, Temporal, Param-Matched Control, ModDrop) | {sub_lbl}", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig07_cross_task_attention_ablation", charts_dir)

    # Fig 8: Modality-Dropout Robustness Stress Test
    st_p = output_dir / "missing_modality_stress_results.csv"
    if st_p.exists():
        st_df = pd.read_csv(st_p)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        for i, tgt in enumerate(MULTITASK_TARGETS):
            sub = st_df[st_df["target"] == tgt]
            for eid, grp in sub.groupby("experiment_id"):
                axes[i].plot(grp["scenario"], grp["pct_degradation"], marker="o", lw=1.8, label=eid)
            axes[i].set_title(f"{tgt} — MAE Degradation Under Missing Inputs (n=1,446)")
            axes[i].set_ylabel("MAE Degradation (%)")
            axes[i].tick_params(axis="x", rotation=28)
            axes[i].legend()
        fig.suptitle(f"Multitask Modality-Dropout Robustness Stress Test | {sub_lbl}", fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, "fig08_modality_dropout_robustness", charts_dir)

    # Fig 9: Paired Spatial Confidence Intervals
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for i, tgt in enumerate(MULTITASK_TARGETS):
        sub = stat_df[stat_df["target"] == tgt]
        yp = np.arange(len(sub))
        x = sub["delta_mae_a_minus_b"].to_numpy()
        xerr = np.vstack([x - sub["ae_ci_95_low"].to_numpy(), sub["ae_ci_95_high"].to_numpy() - x])
        axes[i].errorbar(x, yp, xerr=xerr, fmt="o", color="#1565C0", ecolor="#546E7A", capsize=3)
        axes[i].axvline(0.0, color="red", linestyle="--", lw=1.2)
        axes[i].set_yticks(yp)
        axes[i].set_yticklabels(sub["pair_id"], fontsize=8.5)
        axes[i].invert_yaxis()
        axes[i].set_title(f"{tgt} — Delta MAE (A - B; Negative Favor A)")
        axes[i].set_xlabel(f"Delta MAE ({APPROVED_TARGETS[tgt]}) [95% Spatial Bootstrap CI]")
    fig.suptitle(f"Paired 50 km Spatial Block-Bootstrap Confidence Intervals | {sub_lbl}", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig09_paired_spatial_bootstrap_ci", charts_dir)

    # Fig 10: Residual Tail Bias Diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for i, tgt in enumerate(MULTITASK_TARGETS):
        sub = regime_df[(regime_df["target"] == tgt) & (regime_df["model_id"].isin([best_joint_eid, "M04", "D05", "XGB_A11" if tgt == "ph_clean" else "RF_A10"])) & (~regime_df["subgroup"].str.contains("Complete|Partial"))]
        piv = sub.pivot(index="subgroup", columns="model_id", values="mean_bias")
        piv.plot(kind="bar", ax=axes[i], edgecolor="#222")
        axes[i].axhline(0.0, color="black", lw=1)
        axes[i].set_title(f"{tgt} Mean Prediction Bias by Range")
        axes[i].set_ylabel(f"Mean Bias Pred-True ({APPROVED_TARGETS[tgt]})")
        axes[i].tick_params(axis="x", rotation=20)
    fig.suptitle(f"Tail Over/Underprediction & Negative OC Bias Diagnostics | {sub_lbl}", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig10_residual_tail_bias", charts_dir)

    # Fig 11: Actual vs Predicted Values (Best Joint vs Single D05)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    for r_i, tgt in enumerate(MULTITASK_TARGETS):
        for c_i, (lbl, pdf) in enumerate([(f"Best Joint ({best_joint_eid})", _load_step7_val_pred(best_joint_eid, tgt)), ("Single-Target D05", _load_step6_val_pred("D05", tgt))]):
            ax = axes[r_i, c_i]
            yt = pdf["y_true"].to_numpy()
            yp = pdf["y_pred"].to_numpy()
            ax.scatter(yt, yp, s=10, alpha=0.35, color="#1976D2" if c_i == 0 else "#FB8C00")
            lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
            ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
            ax.set_title(f"{tgt} — {lbl}")
            ax.set_xlabel("Actual Measured")
            ax.set_ylabel("Predicted")
    fig.suptitle(f"Actual vs Predicted Values | {sub_lbl}", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig11_actual_vs_predicted_scatter", charts_dir)

    # Fig 12: Parameter Count vs MAE & Runtime Cost
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, tgt in enumerate(MULTITASK_TARGETS):
        sub = ckpt_df[ckpt_df["target"] == tgt]
        axes[i].scatter(sub["param_count"], sub["val_mae"], s=80, color="#7B1FA2")
        for _, r in sub.iterrows():
            axes[i].annotate(f"{r['experiment_id']} ({r['cv_seconds']:.0f}s)", (r["param_count"], r["val_mae"]), xytext=(4, 4), textcoords="offset points", fontsize=8.5)
        axes[i].set_title(f"{tgt} Val MAE vs Params & CV Runtime")
        axes[i].set_xlabel("Trainable Parameters")
        axes[i].set_ylabel(f"Validation MAE ({APPROVED_TARGETS[tgt]})")
    fig.suptitle(f"Parameter Capacity & Compute Cost vs Accuracy | {sub_lbl}", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig12_params_and_runtime_vs_mae", charts_dir)

    # Fig 13: Spatial CV Fold Stability Boxplot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, tgt in enumerate(MULTITASK_TARGETS):
        sub = all_cv_df[all_cv_df["target"] == tgt]
        data_f = [sub[sub["experiment_id"] == eid]["fold_mae"].to_numpy() for eid in e_ord]
        axes[i].boxplot(data_f, tick_labels=e_ord, patch_artist=True)
        axes[i].set_title(f"{tgt} — 5-Fold Spatial CV MAE")
        axes[i].set_ylabel(f"Fold MAE ({APPROVED_TARGETS[tgt]})")
    fig.suptitle(f"50 km Spatial Cross-Validation Fold Variability | {sub_lbl}", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig13_spatial_cv_fold_stability", charts_dir)


def _write_step7_reports(
    ckpt_df: pd.DataFrame,
    all_cv_df: pd.DataFrame,
    step4_df: pd.DataFrame,
    step5_df: pd.DataFrame,
    step6_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    xfer_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    seqlen_df: pd.DataFrame,
    moran_df: pd.DataFrame,
    region_df: pd.DataFrame,
    output_dir: Path,
    best_joint_eid: str,
    best_mt_by_tgt: dict[str, str],
) -> None:
    seed_df = pd.read_csv(output_dir / "seed_stability_results.csv") if (output_dir / "seed_stability_results.csv").exists() else pd.DataFrame()
    stress_df = pd.read_csv(output_dir / "missing_modality_stress_results.csv") if (output_dir / "missing_modality_stress_results.csv").exists() else pd.DataFrame()
    attn_df = pd.read_csv(output_dir / "cross_task_attention_audit.csv") if (output_dir / "cross_task_attention_audit.csv").exists() else pd.DataFrame()
    loss_diag_df = pd.read_csv(output_dir / "loss_type_cv_diagnostic.csv") if (output_dir / "loss_type_cv_diagnostic.csv").exists() else pd.DataFrame()

    # 9. AGRIFUSION_MULTITASK_MODEL_COMPARISON.md
    comp_lines = [
        "# AgriFusion Phase 6 Step 7 — Multitask vs Single-Task & Tree Benchmark Comparison",
        "",
        "All validation metrics evaluated on identical `1,500`-row external validation partition (`1,446` complete + `54` partial). Independent `1,500`-row test set strictly locked.",
        "",
    ]
    for tgt in MULTITASK_TARGETS:
        comp_lines.append(f"## `{tgt}` ({APPROVED_TARGETS[tgt]})")
        comp_lines.append("")
        comp_lines.append("| Model / Experiment | Type | Params | Val MAE | Val RMSE | Val R² | Val Bias | CV Mean MAE | Complete MAE | Partial MAE |")
        comp_lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        xgb_r = step4_df[(step4_df["target"] == tgt) & (step4_df["algorithm"] == "optimized_xgboost")].iloc[0]
        rf_r = step5_df[(step5_df["target"] == tgt) & (step5_df["experiment_id"] == "A10") & (step5_df["algorithm"] == "random_forest")].iloc[0]
        comp_lines.append(f"| **XGBoost A11** (Full 126) | Step 4/5 Tree | - | {xgb_r['mae']:.5f} | {xgb_r['rmse']:.5f} | {xgb_r['r2']:.4f} | {xgb_r['bias']:.4f} | - | - | - |")
        comp_lines.append(f"| **RF A10** (Wx+Ter) | Step 5 Tree | - | {rf_r['val_mae']:.5f} | {rf_r['val_rmse']:.5f} | {rf_r['val_r2']:.4f} | {rf_r['val_mean_bias']:.4f} | {rf_r['cv_mean_mae']:.5f} | {rf_r['val_complete_mae']:.5f} | {rf_r['val_partial_mae']:.5f} |")
        for s6id in ("D01", "D05", "D06"):
            r6 = step6_df[(step6_df["experiment_id"] == s6id) & (step6_df["target"] == tgt)].iloc[0]
            comp_lines.append(f"| **{s6id}** (Single-Target DL) | Step 6 ST | {int(r6['param_count']):,} | {r6['val_mae']:.5f} | {r6['val_rmse']:.5f} | {r6['val_r2']:.4f} | {r6['val_mean_bias']:.4f} | {r6['cv_mean_mae']:.5f} | {r6['val_complete_mae']:.5f} | {r6['val_partial_mae']:.5f} |")
        for _, r7 in ckpt_df[ckpt_df["target"] == tgt].sort_values("val_mae").iterrows():
            comp_lines.append(f"| **{r7['experiment_id']}** ({r7['experiment_name']}) | Step 7 MT | {int(r7['param_count']):,} | {r7['val_mae']:.5f} | {r7['val_rmse']:.5f} | {r7['val_r2']:.4f} | {r7['val_mean_bias']:.4f} | {r7['cv_mean_mae']:.5f} | {r7['val_complete_mae']:.5f} | {r7['val_partial_mae']:.5f} |")
        comp_lines.append("")
    (ROOT / "AGRIFUSION_MULTITASK_MODEL_COMPARISON.md").write_text("\n".join(comp_lines), encoding="utf-8")

    # 10. AGRIFUSION_POSITIVE_NEGATIVE_TRANSFER_REPORT.md
    (ROOT / "AGRIFUSION_POSITIVE_NEGATIVE_TRANSFER_REPORT.md").write_text(
        "# AgriFusion Phase 6 Step 7 — Positive vs Negative Task Transfer Report\n\n"
        "Formula: `Transfer (%) = ((single_task_MAE - multitask_MAE) / single_task_MAE) * 100` (positive = multitask improved; negative = multitask deteriorated).\n\n"
        + _df_to_md(xfer_df)
        + "\n\nEach task is reported independently; averaged scores are never used to obscure negative transfer on either pH or organic carbon.\n",
        encoding="utf-8",
    )

    # 11. AGRIFUSION_CROSS_TASK_ATTENTION_ABLATION_REPORT.md
    attn_pairs = stat_df[stat_df["pair_id"].isin(["M02_vs_M01", "M03_cap_vs_M03", "M04_vs_M03", "M04_vs_M03_cap", "M05_vs_M04"])]
    (ROOT / "AGRIFUSION_CROSS_TASK_ATTENTION_ABLATION_REPORT.md").write_text(
        "# AgriFusion Phase 6 Step 7 — Cross-Task Attention & Parameter-Matched Capacity Ablation Report\n\n"
        "## 1. Controlled Ablation & Capacity-Control Comparisons\n"
        + _df_to_md(attn_pairs[["target", "pair_id", "comparison_label", "mae_a", "mae_b", "delta_mae_a_minus_b", "ae_ci_95_low", "ae_ci_95_high", "ae_crosses_zero", "ae_holm_p"]])
        + "\n\n## 2. Non-Trivial Multi-Token Attention Weight Diagnostics (`K=4`, `n=1,446` Complete Validation Rows)\n"
        + (_df_to_md(attn_df) if len(attn_df) else "*No attention audit file.*")
        + "\n",
        encoding="utf-8",
    )

    # 12. AGRIFUSION_MULTITASK_STATISTICAL_COMPARISON.md
    (ROOT / "AGRIFUSION_MULTITASK_STATISTICAL_COMPARISON.md").write_text(
        "# AgriFusion Phase 6 Step 7 — Paired 50 km Spatial Block-Bootstrap Statistical Comparison\n\n"
        "- **Setup:** `1,000` cluster-bootstrap replicates across `233` disjoint 50 km validation blocks (`seed=42`), Holm-Bonferroni corrected per target.\n\n"
        + _df_to_md(stat_df)
        + "\n",
        encoding="utf-8",
    )

    # 13. AGRIFUSION_MULTITASK_ROBUSTNESS_REPORT.md
    bias_notes = ""
    if len(loss_diag_df):
        oc_hub = loss_diag_df[(loss_diag_df["target"] == "oc_pct_clean") & (loss_diag_df["loss_type"] == "huber")]
        oc_mse = loss_diag_df[(loss_diag_df["target"] == "oc_pct_clean") & (loss_diag_df["loss_type"] == "mse")]
        ph_hub = loss_diag_df[(loss_diag_df["target"] == "ph_clean") & (loss_diag_df["loss_type"] == "huber")]
        ph_mse = loss_diag_df[(loss_diag_df["target"] == "ph_clean") & (loss_diag_df["loss_type"] == "mse")]
        if len(oc_hub) and len(oc_mse):
            bias_notes += (
                f"- **Negative OC Bias Diagnostic (`M04`, Train 5-Fold Spatial CV Only):** Switching `M04` training loss from "
                f"`Huber` (`cv_bias={float(oc_hub.iloc[0]['cv_mean_bias']):+.5f}`, `cv_mae={float(oc_hub.iloc[0]['cv_mean_mae']):.5f}`, `cv_r2={float(oc_hub.iloc[0]['cv_mean_r2']):.4f}`) "
                f"to `MSE (L2)` (`cv_bias={float(oc_mse.iloc[0]['cv_mean_bias']):+.5f}`, `cv_mae={float(oc_mse.iloc[0]['cv_mean_mae']):.5f}`, `cv_r2={float(oc_mse.iloc[0]['cv_mean_r2']):.4f}`) "
                f"directly shifts mean signed prediction bias, testing whether Huber's median-seeking L1 tail compresses right-skewed OC predictions below the conditional mean. "
            )
        if len(ph_hub) and len(ph_mse):
            bias_notes += (
                f"On pH (`ph_clean`), `Huber` vs `MSE` yields `cv_mae={float(ph_hub.iloc[0]['cv_mean_mae']):.5f}` (`bias={float(ph_hub.iloc[0]['cv_mean_bias']):+.5f}`) vs `cv_mae={float(ph_mse.iloc[0]['cv_mean_mae']):.5f}` (`bias={float(ph_mse.iloc[0]['cv_mean_bias']):+.5f}`).\n"
            )
    stress_notes = ""
    if len(stress_df):
        for tgt in MULTITASK_TARGETS:
            s_m4 = stress_df[(stress_df["target"] == tgt) & (stress_df["experiment_id"] == "M04") & (stress_df["scenario"] == "mask_all_satellites")]
            s_m5 = stress_df[(stress_df["target"] == tgt) & (stress_df["experiment_id"] == "M05") & (stress_df["scenario"] == "mask_all_satellites")]
            if len(s_m4) and len(s_m5):
                stress_notes += (
                    f"- **`M05` vs `M04` All-Satellite Outage (`{tgt}`):** `M04` degrades `{float(s_m4.iloc[0]['pct_degradation']):+.2f}%` (`MAE={float(s_m4.iloc[0]['mae']):.5f}`) vs `M05` (`p=0.15` dropout) `{float(s_m5.iloc[0]['pct_degradation']):+.2f}%` (`MAE={float(s_m5.iloc[0]['mae']):.5f}`).\n"
                )
    (ROOT / "AGRIFUSION_MULTITASK_ROBUSTNESS_REPORT.md").write_text(
        "# AgriFusion Phase 6 Step 7 — Missing-Modality Robustness, Seed Stability & Loss Diagnostics\n\n"
        "## 1. Controlled Missing-Modality Stress Test (`n=1,446` Complete Validation Rows)\n"
        + (stress_notes + "\n" if stress_notes else "")
        + (_df_to_md(stress_df) if len(stress_df) else "*None*")
        + "\n\n## 2. Multi-Seed Stability (`seeds = 42, 101, 202`)\n"
        + (_df_to_md(seed_df) if len(seed_df) else "*None*")
        + "\n\n## 3. Secondary CV-Only Diagnostic: Huber vs MSE (L2) Impact on Right-Skewed OC Mean Bias\n"
        + (bias_notes + "\n" if bias_notes else "")
        + (_df_to_md(loss_diag_df) if len(loss_diag_df) else "*None*")
        + "\n",
        encoding="utf-8",
    )

    # 14. AGRIFUSION_MULTITASK_RESIDUAL_ANALYSIS.md
    (ROOT / "AGRIFUSION_MULTITASK_RESIDUAL_ANALYSIS.md").write_text(
        "# AgriFusion Phase 6 Step 7 — Residual, Tail Bias, Sequence-Length & Moran's I Analysis\n\n"
        "## 1. Target Tail Regimes & Complete vs Partial Subgroups\n" + _df_to_md(regime_df)
        + "\n\n## 2. Error Stratification by Sentinel-2 Sequence Length\n" + _df_to_md(seqlen_df)
        + "\n\n## 3. Block-Level Spatial Autocorrelation (Moran's I, k=6)\n" + _df_to_md(moran_df, ".4f")
        + "\n\n## 4. Agroclimatic Regional Residuals\n" + _df_to_md(region_df, ".4f") + "\n",
        encoding="utf-8",
    )

    # 15. AGRIFUSION_MULTITASK_RESOURCE_REPORT.md
    unique_runs = ckpt_df.drop_duplicates("experiment_id")
    tot_cv_s = float(unique_runs["cv_seconds"].sum())
    tot_tr_s = float(unique_runs["train_seconds"].sum())
    res_cols = ["experiment_id", "param_count", "cv_median_best_epoch", "cv_seconds", "train_seconds", "predict_seconds", "artifact_bytes", "peak_rss_bytes"]
    (ROOT / "AGRIFUSION_MULTITASK_RESOURCE_REPORT.md").write_text(
        "# AgriFusion Phase 6 Step 7 — Compute, Runtime, Memory & Reload Resource Report\n\n"
        f"- **Device:** CPU-only (`PyTorch 2.15.0+cpu`, `torch_num_threads=4`, `0` GPU/CUDA)\n"
        f"- **Main Matrix Compute Runtime (`6` joint configs = `30` CV + `6` dev fits):** `{tot_cv_s + tot_tr_s:.2f}s` (`{(tot_cv_s + tot_tr_s)/60.0:.2f} min`)\n"
        f"- **Peak RSS Memory:** `{int(unique_runs['peak_rss_bytes'].max())/1e6:.2f} MB`\n"
        f"- **Max Model Reload Numerical Difference:** `{float(ckpt_df['reload_max_abs_diff'].max()):.2e}`\n\n"
        + _df_to_md(unique_runs[res_cols], ".4f") + "\n",
        encoding="utf-8",
    )

    # 18. AGRIFUSION_MULTITASK_REPRODUCIBILITY_GUIDE.md
    (ROOT / "AGRIFUSION_MULTITASK_REPRODUCIBILITY_GUIDE.md").write_text(
        "# AgriFusion Phase 6 Step 7 — Reproducibility Guide\n\n"
        "1. Python ML environment: `C:\\Users\\Pavan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe` (`torch 2.15.0+cpu`, `threads=4`).\n"
        "2. Joint M01-M05 (+M03_cap) Training: `python -m model_development.multitask_runner --mode run-all --threads 4 --max-epochs 60 --patience 10 --seed 42`\n"
        "3. Seeds, Stress Tests, Attention Audit & Loss Diagnostic: `python -m model_development.multitask_runner --mode run-extras --threads 4`\n"
        "4. Statistical Analysis, Charts & Reports: `python -m model_development.multitask_analysis`\n"
        "5. Automated Tests: `python -m unittest services/api/tests/test_phase6_step7_multitask.py -v`\n",
        encoding="utf-8",
    )

    # 16. AGRIFUSION_MULTITASK_EXPERIMENT_MANIFEST.json
    n_seed_fits = int(len(seed_df[seed_df["seed"] != 42]["seed"].unique()) * len(seed_df[seed_df["seed"] != 42]["experiment_id"].unique()) * 6) if len(seed_df) else 0
    n_loss_fits = 10 if len(loss_diag_df) else 0  # 2 loss types * 5 CV folds
    exp_manifest = {
        "schema_version": "6.7.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_multitask_configs": [s.experiment_id for s in MULTITASK_SPECS],
        "total_joint_models": int(len(unique_runs)),
        "total_cv_fits": int(len(all_cv_df) // 2),
        "total_dev_fits": int(len(unique_runs)),
        "extra_seed_fits": n_seed_fits,
        "loss_diagnostic_cv_fits": n_loss_fits,
        "strongest_joint_model": best_joint_eid,
        "strongest_mt_by_target": best_mt_by_tgt,
        "locked_test_set_untouched": True,
        "deployed_to_live_app": False,
    }
    (ROOT / "AGRIFUSION_MULTITASK_EXPERIMENT_MANIFEST.json").write_text(json.dumps(exp_manifest, indent=2), encoding="utf-8")

    # 1. PHASE_6_STEP_7_MULTITASK_LEARNING_REPORT.md
    ph_xgb = step4_df[(step4_df["target"] == "ph_clean") & (step4_df["algorithm"] == "optimized_xgboost")].iloc[0]
    oc_rf10 = step5_df[(step5_df["target"] == "oc_pct_clean") & (step5_df["experiment_id"] == "A10") & (step5_df["algorithm"] == "random_forest")].iloc[0]
    d05_ph = step6_df[(step6_df["experiment_id"] == "D05") & (step6_df["target"] == "ph_clean")].iloc[0]
    d01_oc = step6_df[(step6_df["experiment_id"] == "D01") & (step6_df["target"] == "oc_pct_clean")].iloc[0]
    d05_oc = step6_df[(step6_df["experiment_id"] == "D05") & (step6_df["target"] == "oc_pct_clean")].iloc[0]
    best_ph_r = ckpt_df[(ckpt_df["experiment_id"] == best_mt_by_tgt["ph_clean"]) & (ckpt_df["target"] == "ph_clean")].iloc[0]
    best_oc_r = ckpt_df[(ckpt_df["experiment_id"] == best_mt_by_tgt["oc_pct_clean"]) & (ckpt_df["target"] == "oc_pct_clean")].iloc[0]

    m04_vs_m03_ph = stat_df[(stat_df["target"] == "ph_clean") & (stat_df["pair_id"] == "M04_vs_M03")].iloc[0]
    m04_vs_m03_oc = stat_df[(stat_df["target"] == "oc_pct_clean") & (stat_df["pair_id"] == "M04_vs_M03")].iloc[0]
    m04_vs_cap_ph = stat_df[(stat_df["target"] == "ph_clean") & (stat_df["pair_id"] == "M04_vs_M03_cap")].iloc[0]
    m04_vs_cap_oc = stat_df[(stat_df["target"] == "oc_pct_clean") & (stat_df["pair_id"] == "M04_vs_M03_cap")].iloc[0]
    m05_vs_m04_ph = stat_df[(stat_df["target"] == "ph_clean") & (stat_df["pair_id"] == "M05_vs_M04")].iloc[0]
    m05_vs_m04_oc = stat_df[(stat_df["target"] == "oc_pct_clean") & (stat_df["pair_id"] == "M05_vs_M04")].iloc[0]

    m01_oc = ckpt_df[(ckpt_df["experiment_id"] == "M01") & (ckpt_df["target"] == "oc_pct_clean")].iloc[0]
    m02_oc = ckpt_df[(ckpt_df["experiment_id"] == "M02") & (ckpt_df["target"] == "oc_pct_clean")].iloc[0]
    m02_ph = ckpt_df[(ckpt_df["experiment_id"] == "M02") & (ckpt_df["target"] == "ph_clean")].iloc[0]
    m01_ph = ckpt_df[(ckpt_df["experiment_id"] == "M01") & (ckpt_df["target"] == "ph_clean")].iloc[0]
    m03_ph = ckpt_df[(ckpt_df["experiment_id"] == "M03") & (ckpt_df["target"] == "ph_clean")].iloc[0]
    m03c_ph = ckpt_df[(ckpt_df["experiment_id"] == "M03_cap") & (ckpt_df["target"] == "ph_clean")].iloc[0]
    m04_ph = ckpt_df[(ckpt_df["experiment_id"] == "M04") & (ckpt_df["target"] == "ph_clean")].iloc[0]
    m05_ph = ckpt_df[(ckpt_df["experiment_id"] == "M05") & (ckpt_df["target"] == "ph_clean")].iloc[0]
    m03_oc = ckpt_df[(ckpt_df["experiment_id"] == "M03") & (ckpt_df["target"] == "oc_pct_clean")].iloc[0]
    m04_oc = ckpt_df[(ckpt_df["experiment_id"] == "M04") & (ckpt_df["target"] == "oc_pct_clean")].iloc[0]
    m05_oc = ckpt_df[(ckpt_df["experiment_id"] == "M05") & (ckpt_df["target"] == "oc_pct_clean")].iloc[0]

    oc_loss_line = ""
    if len(loss_diag_df):
        oc_hub = loss_diag_df[(loss_diag_df["target"] == "oc_pct_clean") & (loss_diag_df["loss_type"] == "huber")]
        oc_mse = loss_diag_df[(loss_diag_df["target"] == "oc_pct_clean") & (loss_diag_df["loss_type"] == "mse")]
        if len(oc_hub) and len(oc_mse):
            oc_loss_line = (
                f"- **Negative OC Bias & Loss Diagnostic:** Huber-trained models show negative signed OC validation bias "
                f"(`M02={float(m02_oc['val_mean_bias']):+.5f}`, `M03={float(m03_oc['val_mean_bias']):+.5f}`, `M04={float(m04_oc['val_mean_bias']):+.5f}`) "
                f"on right-skewed OC; in `M04` 5-fold CV-only diagnostic, `Huber` (`cv_bias={float(oc_hub.iloc[0]['cv_mean_bias']):+.5f}`, `cv_mae={float(oc_hub.iloc[0]['cv_mean_mae']):.5f}`) "
                f"vs `MSE` (`cv_bias={float(oc_mse.iloc[0]['cv_mean_bias']):+.5f}`, `cv_mae={float(oc_mse.iloc[0]['cv_mean_mae']):.5f}`) quantifies median-seeking bias vs variance-minimizing loss."
            )

    total_fits = (len(all_cv_df) // 2) + len(unique_runs) + n_seed_fits + n_loss_fits
    rep_lines = [
        "# AgriFusion Phase 6 Step 7 — Multitask Learning & Cross-Task Attention Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        "- **Scope:** Joint prediction of soil pH (`ph_clean`, pH units) and organic carbon (`oc_pct_clean`, percentage points) across `6` controlled configurations (`M01`–`M05` + parameter-matched non-attention control `M03_cap`), trained on `train=7,000` (5 spatial 50 km CV folds with disjoint inner stopping) and evaluated on `validation=1,500`. `test=1,500` remains strictly locked inside Phase 6 Step 7 (`0` test predictions in `phase6_step7_output/`).",
        "- **Joint Population:** `7,000 / 7,000` train and `1,500 / 1,500` validation carry both non-null `ph_clean` and `oc_pct_clean` (`corr(ph, oc) = -0.26275` on train); explicit availability masks retained.",
        "",
        "## 1. Execution Inventory & Compute Summary",
        f"- **Completed Joint Models:** `{len(unique_runs)}/6` configurations (`30` primary spatial CV fits + `6` full dev fits + `{n_seed_fits}` extra-seed fits + `{n_loss_fits}` CV Huber/MSE bias-diagnostic fits = **`{total_fits}` total joint PyTorch fits**).",
        f"- **Main Matrix Compute Runtime:** `{tot_cv_s + tot_tr_s:.2f}s` (`{(tot_cv_s + tot_tr_s)/60.0:.2f} min`, CPU `PyTorch 2.15.0+cpu`, `threads=4`). Peak RSS: `{int(unique_runs['peak_rss_bytes'].max())/1e6:.2f} MB`. Reload max diff: `{float(ckpt_df['reload_max_abs_diff'].max()):.2e}`.",
        "",
        "## 2. Joint Multitask Results (`M01`–`M05` + `M03_cap`) & Best Multitask Model",
        f"- **Best Balanced Joint Multitask Model:** **`{best_joint_eid}`**",
        f"- **Best Multitask on Soil pH (`ph_clean`):** **`{best_mt_by_tgt['ph_clean']}`** (`Val MAE = {best_ph_r['val_mae']:.5f}`, `RMSE = {best_ph_r['val_rmse']:.5f}`, `R² = {best_ph_r['val_r2']:.4f}`; vs Step 6 `D05` `{d05_ph['val_mae']:.5f}`, Step 4 `XGB A11` `{ph_xgb['mae']:.5f}`).",
        f"- **Best Multitask on Organic Carbon (`oc_pct_clean`):** **`{best_mt_by_tgt['oc_pct_clean']}`** (`Val MAE = {best_oc_r['val_mae']:.5f}`, `RMSE = {best_oc_r['val_rmse']:.5f}`, `R² = {best_oc_r['val_r2']:.4f}`, `Bias = {best_oc_r['val_mean_bias']:+.5f}`; vs Step 6 `D01` `{d01_oc['val_mae']:.5f}` / `D05` `{d05_oc['val_mae']:.5f}`, Step 5 `RF A10` `{oc_rf10['val_mae']:.5f}`).",
        "",
        _df_to_md(ckpt_df[["experiment_id", "target", "param_count", "val_mae", "val_rmse", "val_r2", "val_mean_bias", "cv_mean_mae", "cv_fold_mae_std", "transfer_pct_vs_single", "cv_median_best_epoch", "cv_seconds", "train_seconds"]]),
        "",
        "## 3. Positive / Negative Transfer, Attention Ablation & Bias Investigation",
        _df_to_md(xfer_df),
        "",
        f"- **Cross-Task Attention (`M04` vs `M03` & Capacity-Control `M03_cap`):** pH `M04 ({m04_ph['val_mae']:.5f}) - M03 ({m03_ph['val_mae']:.5f}) = {m04_vs_m03_ph['delta_mae_a_minus_b']:+.5f}` (`95% CI [{m04_vs_m03_ph['ae_ci_95_low']:+.5f}, {m04_vs_m03_ph['ae_ci_95_high']:+.5f}]`, Holm `p = {m04_vs_m03_ph['ae_holm_p']:.4f}`); vs capacity control `M03_cap ({m03c_ph['val_mae']:.5f}) = {m04_vs_cap_ph['delta_mae_a_minus_b']:+.5f}` (`p = {m04_vs_cap_ph['ae_holm_p']:.4f}`). OC `M04 ({m04_oc['val_mae']:.5f}) - M03 ({m03_oc['val_mae']:.5f}) = {m04_vs_m03_oc['delta_mae_a_minus_b']:+.5f}` (`95% CI [{m04_vs_m03_oc['ae_ci_95_low']:+.5f}, {m04_vs_m03_oc['ae_ci_95_high']:+.5f}]`, Holm `p = {m04_vs_m03_oc['ae_holm_p']:.4f}`); vs `M03_cap = {m04_vs_cap_oc['delta_mae_a_minus_b']:+.5f}` (`p = {m04_vs_cap_oc['ae_holm_p']:.4f}`).",
        f"- **Modality Dropout (`M05` vs `M04`):** `M05` (`p=0.15`) vs `M04` pH `delta_MAE = {m05_vs_m04_ph['delta_mae_a_minus_b']:+.5f}` (`M05={m05_ph['val_mae']:.5f}` vs `M04={m04_ph['val_mae']:.5f}`, Holm `p = {m05_vs_m04_ph['ae_holm_p']:.4f}`), OC `delta_MAE = {m05_vs_m04_oc['delta_mae_a_minus_b']:+.5f}` (`M05={m05_oc['val_mae']:.5f}` vs `M04={m04_oc['val_mae']:.5f}`, Holm `p = {m05_vs_m04_oc['ae_holm_p']:.4f}`).",
        f"- **M02 Lower Organic Carbon MAE vs Bias & Generalization (`M02` vs `M01` & `D01`):** `M02` achieves lower OC Val MAE (`{m02_oc['val_mae']:.5f}`) than `M01` (`{m01_oc['val_mae']:.5f}`) and `D01` (`{d01_oc['val_mae']:.5f}`), **at the cost of substantially stronger negative bias (`M02 bias={m02_oc['val_mean_bias']:+.5f}` vs `M01={m01_oc['val_mean_bias']:+.5f}` vs `D01={d01_oc['val_mean_bias']:+.5f}`), worse OC RMSE (`M02={m02_oc['val_rmse']:.5f}` vs `M01={m01_oc['val_rmse']:.5f}` vs `D01={d01_oc['val_rmse']:.5f}`), lower OC R² (`M02={m02_oc['val_r2']:.4f}` vs `M01={m01_oc['val_r2']:.4f}` vs `D01={d01_oc['val_r2']:.4f}`), and pH deterioration (`M02 pH Val MAE={m02_ph['val_mae']:.5f}` vs `M01={m01_ph['val_mae']:.5f}`)** — confirming MAE compression via downward Huber shift rather than uniform generalization gain.",
        oc_loss_line,
        "- All detailed statistical CIs, missing-modality stress tables, Huber-vs-MSE negative OC bias diagnostics, attention weight entropy checks, and residual breakdowns are in the companion Step 7 reports below.",
        "",
        "## 4. Supporting Step 7 Deliverables",
        "- [AGRIFUSION_MULTITASK_ARCHITECTURE.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_ARCHITECTURE.md)",
        "- [AGRIFUSION_CROSS_TASK_ATTENTION_ARCHITECTURE.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_CROSS_TASK_ATTENTION_ARCHITECTURE.md)",
        "- [AGRIFUSION_MULTITASK_MODEL_COMPARISON.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_MODEL_COMPARISON.md)",
        "- [AGRIFUSION_POSITIVE_NEGATIVE_TRANSFER_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_POSITIVE_NEGATIVE_TRANSFER_REPORT.md)",
        "- [AGRIFUSION_CROSS_TASK_ATTENTION_ABLATION_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_CROSS_TASK_ATTENTION_ABLATION_REPORT.md)",
        "- [AGRIFUSION_MULTITASK_STATISTICAL_COMPARISON.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_STATISTICAL_COMPARISON.md)",
        "- [AGRIFUSION_MULTITASK_ROBUSTNESS_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_ROBUSTNESS_REPORT.md)",
        "- [AGRIFUSION_MULTITASK_RESIDUAL_ANALYSIS.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_RESIDUAL_ANALYSIS.md)",
        "- [AGRIFUSION_MULTITASK_RESOURCE_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_RESOURCE_REPORT.md)",
    ]
    (ROOT / "PHASE_6_STEP_7_MULTITASK_LEARNING_REPORT.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    # Update final handover log
    (ROOT / "PHASE_6_STEP_7_PROGRESS_HANDOVER.md").write_text(
        f"""# AgriFusion Phase 6 — Step 7: Progress & Agent Handover Log

**Last Updated (UTC):** {datetime.now(timezone.utc).isoformat()}  
**Current Execution Stage:** Stage 5 Complete — All Multitask Experiments, Diagnostics, Charts, Reports & Checksums Finalized  
**Completed Multitask Experiments (6/6):** M01, M02, M03, M03_cap, M04, M05  
**Pending Multitask Experiments (0/6):** None  
**Completed Joint Model Fits ({total_fits} Total):** 30 primary 5-fold spatial CV fits + 6 primary dev fits + {n_seed_fits} extra-seed fits (`101, 202`) + {n_loss_fits} Huber-vs-MSE CV diagnostic fits  
**Saved Artifact Paths:** `services/api/model_development/phase6_step7_output/`  
**Checkpoint Path:** `services/api/model_development/phase6_step7_output/step7_checkpoint.csv`  
**Main Matrix Compute Runtime:** `{tot_cv_s + tot_tr_s:.2f}s` (`{(tot_cv_s + tot_tr_s)/60.0:.2f} min`)  
**Strongest Step 7 Joint Benchmark:** **`{best_joint_eid}`** (Best pH: **`{best_mt_by_tgt['ph_clean']}`** Val MAE=`{best_ph_r['val_mae']:.5f}`; Best OC: **`{best_mt_by_tgt['oc_pct_clean']}`** Val MAE=`{best_oc_r['val_mae']:.5f}`)  
**Status:** Phase 6 Step 7 complete; Step 7 artifacts sealed under `AGRIFUSION_MULTITASK_CHECKSUMS.json`; experimental models NOT deployed to live app.
""",
        encoding="utf-8",
    )


def _write_step7_manifests_and_checksums(
    ckpt_df: pd.DataFrame,
    output_dir: Path,
    charts_dir: Path,
    best_joint_eid: str,
    best_mt_by_tgt: dict[str, str],
) -> None:
    artifacts = []
    checksums: dict[str, dict[str, Any]] = {}

    def _rec(p: Path, cat: str) -> None:
        if p.exists() and p.is_file():
            rel = p.relative_to(ROOT).as_posix()
            checksums[rel] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size, "category": cat}

    for spec in MULTITASK_SPECS:
        eid = spec.experiment_id
        m_dir = output_dir / "models" / f"{eid}_s42"
        for f in m_dir.glob("*"):
            _rec(f, "model_bundle")
        sub = ckpt_df[ckpt_df["experiment_id"] == eid]
        reloads = {}
        for tgt in MULTITASK_TARGETS:
            oof_p = output_dir / "oof_predictions" / f"{eid}_{tgt}_s42_oof.parquet"
            val_p = output_dir / "val_predictions" / f"{eid}_{tgt}_s42_val.parquet"
            _rec(oof_p, "oof_predictions")
            _rec(val_p, "val_predictions")
            reloads[tgt] = float(sub[sub["target"] == tgt].iloc[0]["reload_max_abs_diff"])
        artifacts.append({
            "experiment_id": eid,
            "seed": 42,
            "param_count": int(sub.iloc[0]["param_count"]),
            "model_dir": m_dir.relative_to(ROOT).as_posix(),
            "reload_max_abs_diff": reloads,
        })

    for cf in sorted(charts_dir.glob("*")):
        _rec(cf, "chart")
    for fn in [
        "AGRIFUSION_MULTITASK_METRICS.csv",
        "AGRIFUSION_MULTITASK_CV_RESULTS.csv",
        "AGRIFUSION_MULTITASK_MODEL_CONFIG.json",
        "AGRIFUSION_MULTITASK_TRAINING_CONFIG.json",
        "AGRIFUSION_MULTITASK_LOSS_CONFIG.json",
        "AGRIFUSION_MULTITASK_EXPERIMENT_MANIFEST.json",
    ]:
        _rec(ROOT / fn, "deliverable")

    (ROOT / "AGRIFUSION_MULTITASK_ARTIFACT_MANIFEST.json").write_text(
        json.dumps({"schema_version": "6.7.0", "best_joint_model": best_joint_eid, "best_mt_by_target": best_mt_by_tgt, "artifacts": artifacts}, indent=2),
        encoding="utf-8",
    )
    (ROOT / "AGRIFUSION_MULTITASK_CHECKSUMS.json").write_text(
        json.dumps({"schema_version": "6.7.0", "file_count": len(checksums), "files": checksums}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    summary = run_all_step7_analyses()
    print(json.dumps(summary, indent=2))
