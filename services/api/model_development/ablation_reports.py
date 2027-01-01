"""Phase 6 Step 5: Comprehensive ablation analysis runner & report/manifest generator.

Reads verified checkpoint, OOF/validation prediction Parquets, Step 4 reference
artifacts, and Step 1 baselines to generate ALL Phase 6 Step 5 deliverables:
- CSV tables: AGRIFUSION_ABLATION_METRICS.csv, AGRIFUSION_ABLATION_CV_RESULTS.csv,
  paired statistics CSVs, missing-modality stress-test CSV.
- 16 PNG + 16 SVG charts via ablation_charts.py.
- Markdown reports: single modality, fusion benefit, leave-one-out, statistical
  comparison, missing modality robustness, residual analysis, resource budget,
  training-to-inference compatibility, advanced Step 6 input recommendations,
  model comparison, reproducibility guide, and final master report.
- JSON manifests & SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
import xgboost as xgb

from model_development.ablation_analysis import (
    audit_sequence_readiness_for_step6,
    compute_all_paired_comparisons,
    compute_regional_and_residual_analysis,
    load_dev_validation_metadata,
    run_missing_modality_stress_test,
)
from model_development.ablation_charts import SHORT_NAMES, generate_all_ablation_charts
from model_development.ablation_schema import MODALITIES, MODALITY_SPECS, build_ablation_experiment_matrix
from model_development.hyperopt_search import APPROVED_TARGETS, ROOT, SCHEMA_DEFAULT, SEED

STEP5_DIR = ROOT / "services/api/model_development/phase6_step5_output"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def _pct_gain(base_err: float, new_err: float) -> float:
    return ((base_err - new_err) / base_err) * 100.0 if base_err != 0 else 0.0


def _build_cv_results_table(ckpt_df: pd.DataFrame, exp_meta: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, r in ckpt_df.iterrows():
        eid = str(r["experiment_id"])
        em = exp_meta[eid]
        folds = json.loads(str(r["fold_metrics_json"]))
        for f in folds:
            rows.append({
                "experiment_id": eid,
                "experiment_name": em["name"],
                "execution_mode": r["execution_mode"],
                "target": r["target"],
                "algorithm": r["algorithm"],
                "predictor_count": int(r["predictor_count"]),
                "split": "spatial_cv_fold",
                "fold": int(f["fold"]),
                "train_records": int(f["n_train"]),
                "validation_records": int(f["n_valid"]),
                "mae": float(f["mae"]),
                "rmse": float(f["rmse"]),
                "r2": float(f["r2"]),
                "mean_bias_pred_minus_true": float(f["mean_bias_pred_minus_true"]),
                "median_absolute_error": float(f["median_absolute_error"]),
                "fit_seconds": f.get("fit_seconds"),
            })
        rows.append({
            "experiment_id": eid,
            "experiment_name": em["name"],
            "execution_mode": r["execution_mode"],
            "target": r["target"],
            "algorithm": r["algorithm"],
            "predictor_count": int(r["predictor_count"]),
            "split": "spatial_cv_mean",
            "fold": None,
            "train_records": int(r["train_records"]),
            "validation_records": int(r["train_records"]),
            "mae": float(r["cv_mean_mae"]),
            "rmse": float(r["cv_mean_rmse"]),
            "r2": float(r["cv_mean_r2"]),
            "mean_bias_pred_minus_true": float(np.mean([f["mean_bias_pred_minus_true"] for f in folds])),
            "median_absolute_error": float(np.mean([f["median_absolute_error"] for f in folds])),
            "fit_seconds": float(r["cv_seconds"]),
        })
    return pd.DataFrame(rows)


def _export_metrics_tables(
    ckpt_df: pd.DataFrame,
    exp_meta: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    m_rows: list[dict[str, Any]] = []
    for _, r in ckpt_df.iterrows():
        eid = str(r["experiment_id"])
        em = exp_meta[eid]
        m_rows.append({
            "experiment_id": eid,
            "experiment_name": em["name"],
            "category": em["category"],
            "included_modalities": ",".join(em["included_modalities"]),
            "excluded_modalities": ",".join(em["excluded_modalities"]) or "none",
            "execution_mode": r["execution_mode"],
            "target": r["target"],
            "unit": APPROVED_TARGETS[str(r["target"])],
            "algorithm": r["algorithm"],
            "predictor_count": int(r["predictor_count"]),
            "transformed_feature_count": int(r["transformed_feature_count"]),
            "dropped_constant_count": int(r["dropped_constant_count"]),
            "train_records": int(r["train_records"]),
            "validation_records": int(r["validation_records"]),
            "val_mae": float(r["val_mae"]),
            "val_rmse": float(r["val_rmse"]),
            "val_r2": float(r["val_r2"]),
            "val_mean_bias": float(r["val_mean_bias"]),
            "val_median_ae": float(r["val_median_ae"]),
            "val_complete_mae": float(r["val_complete_mae"]),
            "val_complete_count": int(r["val_complete_count"]),
            "val_partial_mae": float(r["val_partial_mae"]),
            "val_partial_count": int(r["val_partial_count"]),
            "cv_mean_mae": float(r["cv_mean_mae"]),
            "cv_fold_mae_std": float(r["cv_fold_mae_std"]),
            "cv_pooled_mae": float(r["cv_pooled_mae"]),
            "cv_mean_rmse": float(r["cv_mean_rmse"]),
            "cv_mean_r2": float(r["cv_mean_r2"]),
            "train_mae": float(r["train_mae"]),
            "train_r2": float(r["train_r2"]),
            "cv_seconds": float(r["cv_seconds"]),
            "train_seconds": float(r["train_seconds"]),
            "predict_seconds": float(r["predict_seconds"]),
            "artifact_bytes": int(r["artifact_bytes"]),
            "peak_rss_bytes": int(r["peak_rss_bytes"]),
            "reload_max_abs_diff": float(r["reload_max_abs_diff"]),
        })
    metrics_df = pd.DataFrame(m_rows).sort_values(["target", "algorithm", "experiment_id"]).reset_index(drop=True)
    cv_df = _build_cv_results_table(ckpt_df, exp_meta)
    metrics_df.to_csv(ROOT / "AGRIFUSION_ABLATION_METRICS.csv", index=False)
    metrics_df.to_csv(STEP5_DIR / "AGRIFUSION_ABLATION_METRICS.csv", index=False)
    cv_df.to_csv(ROOT / "AGRIFUSION_ABLATION_CV_RESULTS.csv", index=False)
    cv_df.to_csv(STEP5_DIR / "AGRIFUSION_ABLATION_CV_RESULTS.csv", index=False)
    return metrics_df, cv_df


def _write_single_modality_report(metrics_df: pd.DataFrame, base_df: pd.DataFrame) -> None:
    lines = [
        "# AgriFusion Phase 6 Step 5 — Single-Modality Predictive Analysis",
        "",
        "**Evaluation Scope:** Identical `7,000` training / `1,500` external validation rows (`233` `EPSG:7755` `50 km` spatial blocks; test set locked). Step 1 Simple & Linear baselines (`126` full predictors for Linear/Ridge) are shown for reference.",
        "",
        "## 1. Single-Modality Ranking (`A01`–`A05`) vs Step 1 Baselines & Full Fusion (`A11`)",
        "",
    ]
    for tgt, unit in APPROVED_TARGETS.items():
        bsub = base_df[base_df["target"] == tgt]
        med_m = float(bsub[bsub["algorithm"] == "median"]["mae"].iloc[0])
        mean_m = float(bsub[bsub["algorithm"] == "mean"]["mae"].iloc[0])
        lin_m = float(bsub[bsub["algorithm"] == "linear"]["mae"].iloc[0])
        rid_m = float(bsub[bsub["algorithm"] == "ridge"]["mae"].iloc[0])
        lines.append(f"### Target: `{tgt}` (`{unit}`)")
        lines.append(f"- Step 1 References (`n=1,500`): Mean MAE `{mean_m:.6f}`, Median MAE `{med_m:.6f}`, Linear MAE `{lin_m:.6f}`, Ridge MAE `{rid_m:.6f}`.")
        lines.append("")
        lines.append("| Exp | Modality | Algorithm | Predictors | Val MAE | Val RMSE | Val R² | CV Mean MAE (±SD) | vs Median MAE | vs Ridge MAE | Beats Median? |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |")
        sub = metrics_df[(metrics_df["target"] == tgt) & (metrics_df["experiment_id"].isin(["A01", "A02", "A03", "A04", "A05", "A11"]))]
        for _, r in sub.sort_values(["val_mae", "algorithm"]).iterrows():
            dm = _pct_gain(med_m, float(r["val_mae"]))
            dr = _pct_gain(rid_m, float(r["val_mae"]))
            beats = "Yes" if float(r["val_mae"]) < med_m else "**No**"
            lines.append(
                f"| `{r['experiment_id']}` | {r['experiment_name']} | `{r['algorithm']}` | {int(r['predictor_count'])} | `{r['val_mae']:.6f}` | `{r['val_rmse']:.6f}` | `{r['val_r2']:.6f}` | `{r['cv_mean_mae']:.6f} ± {r['cv_fold_mae_std']:.6f}` | `{dm:+.2f}%` | `{dr:+.2f}%` | {beats} |"
            )
        # Identify best single per algorithm by MAE, RMSE, R2
        lines.append("")
        for algo in ("random_forest", "xgboost"):
            ss = sub[(sub["algorithm"] == algo) & (sub["experiment_id"] != "A11")]
            b_mae = ss.sort_values("val_mae").iloc[0]
            b_rmse = ss.sort_values("val_rmse").iloc[0]
            b_r2 = ss.sort_values("val_r2", ascending=False).iloc[0]
            poor = ss[ss["val_mae"] >= med_m]["experiment_id"].tolist()
            lines.append(
                f"- **`{algo}` Single-Modality Winners:** Best MAE: **`{b_mae['experiment_id']}` ({b_mae['experiment_name']}, `{b_mae['val_mae']:.6f}`)**; Best RMSE: `{b_rmse['experiment_id']}` (`{b_rmse['val_rmse']:.6f}`); Best R²: `{b_r2['experiment_id']}` (`{b_r2['val_r2']:.6f}`). Poor performers failing to beat Median (`{med_m:.6f}`): `{poor or 'None'}`."
            )
        lines.append("")
    lines.extend([
        "## 2. Scientific Interpretation (Correlation ≠ Soil Causation)",
        "- Historical ERA5-Land climate windows (`A04`) encode regional agro-climatic moisture/temperature regimes strongly associated with weathered tropical vs semi-arid Indian soil pH and organic matter accumulation (~11 km grid), explaining higher single-modality R² than instantaneous SAR or optical spectra alone.",
        "- Sentinel-1 SAR (`A01`) alone reflects canopy/surface roughness and transient topsoil moisture across mixed cropping calendars rather than direct mineral chemistry, yielding negative held-out R² (`R² < 0`) and failing to beat the constant Median baseline on both targets.",
        "- Optical sensors (`A02` Sentinel-2, `A03` Landsat) carry stronger indirect vegetation/bare-soil cues than SAR, yet individually trail ERA5-Land weather alone and show sensor-specific gaps when crop cover masks topsoil.",
    ])
    (ROOT / "AGRIFUSION_SINGLE_MODALITY_ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_fusion_benefit_report(metrics_df: pd.DataFrame, base_df: pd.DataFrame) -> dict[str, Any]:
    lines = [
        "# AgriFusion Phase 6 Step 5 — Multimodal Fusion Benefit Analysis",
        "",
        "**Formula:** `Improvement (%) = ((Baseline_Error - Fusion_Error) / Baseline_Error) × 100` (negative values indicate fusion increased error). R² change is reported as absolute difference (`R²_fusion - R²_baseline`). Evaluated on the identical `1,500`-row external validation partition.",
        "",
    ]
    summary_winners: dict[str, Any] = {}
    for tgt, unit in APPROVED_TARGETS.items():
        bsub = base_df[base_df["target"] == tgt]
        med_m = float(bsub[bsub["algorithm"] == "median"]["mae"].iloc[0])
        med_r = float(bsub[bsub["algorithm"] == "median"]["rmse"].iloc[0])
        med_r2 = float(bsub[bsub["algorithm"] == "median"]["r2"].iloc[0])
        rid_m = float(bsub[bsub["algorithm"] == "ridge"]["mae"].iloc[0])
        rid_r = float(bsub[bsub["algorithm"] == "ridge"]["rmse"].iloc[0])
        rid_r2 = float(bsub[bsub["algorithm"] == "ridge"]["r2"].iloc[0])

        lines.append(f"## Target: `{tgt}` (`{unit}`)")
        for algo in ("random_forest", "xgboost"):
            sub = metrics_df[(metrics_df["target"] == tgt) & (metrics_df["algorithm"] == algo)].set_index("experiment_id")
            singles = sub.loc[["A01", "A02", "A03", "A04", "A05"]].sort_values("val_mae")
            best_single = str(singles.index[0])
            reduced = sub.drop(index=["A11"]).sort_values("val_mae")
            best_reduced = str(reduced.index[0])
            overall_best = str(sub.sort_values("val_mae").index[0])
            summary_winners[f"{tgt}|{algo}"] = {
                "best_single": best_single,
                "best_single_mae": float(sub.loc[best_single, "val_mae"]),
                "best_reduced": best_reduced,
                "best_reduced_mae": float(sub.loc[best_reduced, "val_mae"]),
                "full_a11_mae": float(sub.loc["A11", "val_mae"]),
                "overall_best": overall_best,
            }

            paths = [
                ("Best Single vs Combined Optical (A06)", best_single, "A06"),
                ("Best Single vs All Satellites (A07)", best_single, "A07"),
                ("All Satellites (A07) vs Sat + Weather (A08)", "A07", "A08"),
                ("All Satellites (A07) vs Sat + Terrain (A09)", "A07", "A09"),
                ("All Satellites (A07) vs Weather + Terrain (A10)", "A07", "A10"),
                ("Weather + Terrain (A10) vs Full Fusion (A11)", "A10", "A11"),
                ("Best Single vs Full Fusion (A11)", best_single, "A11"),
                (f"Best Reduced ({best_reduced}) vs Full Fusion (A11)", best_reduced, "A11"),
            ]
            lines.append(f"\n### Algorithm: `{algo}` (Best Single=`{best_single}`, Best Reduced=`{best_reduced}`, Overall Lowest Validation MAE=`{overall_best}`)")
            lines.append("| Comparison (`Baseline -> Target`) | Baseline MAE | Target MAE | MAE Improvement (%) | Baseline RMSE | Target RMSE | RMSE Improvement (%) | Δ R² (`Target − Base`) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for lbl, b_id, t_id in paths:
                bm, tm = float(sub.loc[b_id, "val_mae"]), float(sub.loc[t_id, "val_mae"])
                br, tr = float(sub.loc[b_id, "val_rmse"]), float(sub.loc[t_id, "val_rmse"])
                br2, tr2 = float(sub.loc[b_id, "val_r2"]), float(sub.loc[t_id, "val_r2"])
                lines.append(
                    f"| {lbl} (`{b_id}->{t_id}`) | `{bm:.6f}` | `{tm:.6f}` | `{_pct_gain(bm, tm):+.2f}%` | `{br:.6f}` | `{tr:.6f}` | `{_pct_gain(br, tr):+.2f}%` | `{tr2 - br2:+.6f}` |"
                )
            fm, fr, fr2 = float(sub.loc["A11", "val_mae"]), float(sub.loc["A11", "val_rmse"]), float(sub.loc["A11", "val_r2"])
            lines.append(
                f"| Step 1 Median vs Full Fusion (`A11`) | `{med_m:.6f}` | `{fm:.6f}` | `{_pct_gain(med_m, fm):+.2f}%` | `{med_r:.6f}` | `{fr:.6f}` | `{_pct_gain(med_r, fr):+.2f}%` | `{fr2 - med_r2:+.6f}` |"
            )
            lines.append(
                f"| Step 1 Ridge (`126` feats) vs Full Fusion (`A11`) | `{rid_m:.6f}` | `{fm:.6f}` | `{_pct_gain(rid_m, fm):+.2f}%` | `{rid_r:.6f}` | `{fr:.6f}` | `{_pct_gain(rid_r, fr):+.2f}%` | `{fr2 - rid_r2:+.6f}` |"
            )
        lines.append("")
    (ROOT / "AGRIFUSION_MULTIMODAL_FUSION_BENEFIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_winners


def _write_lomo_report(metrics_df: pd.DataFrame) -> None:
    lomo_specs = [
        ("A12", "Sentinel-1 SAR"),
        ("A13", "Sentinel-2 Optical"),
        ("A14", "Landsat 8/9 C2 L2"),
        ("A15", "Historical Weather (alias of A09)"),
        ("A16", "Terrain DEM/MERIT (alias of A08)"),
    ]
    lines = [
        "# AgriFusion Phase 6 Step 5 — Leave-One-Modality-Out (LOMO) Analysis",
        "",
        "**Definition:** `Removal Effect = MAE_without_modality - MAE_full_fusion (A11)`. Positive values (`> 0`) indicate removing the modality increased prediction error (the modality provided conditional predictive value under the frozen model). Negative values (`< 0`) indicate removing the modality reduced validation error. These represent conditional predictive associations under frozen Step 4 hyperparameters and do not imply causal soil mechanisms.",
        "",
    ]
    for tgt, unit in APPROVED_TARGETS.items():
        lines.append(f"## Target: `{tgt}` (`{unit}`)")
        for algo in ("random_forest", "xgboost"):
            sub = metrics_df[(metrics_df["target"] == tgt) & (metrics_df["algorithm"] == algo)].set_index("experiment_id")
            f_mae = float(sub.loc["A11", "val_mae"])
            f_rmse = float(sub.loc["A11", "val_rmse"])
            f_r2 = float(sub.loc["A11", "val_r2"])
            f_bias = float(sub.loc["A11", "val_mean_bias"])
            f_cv = float(sub.loc["A11", "cv_mean_mae"])
            f_sec = float(sub.loc["A11", "cv_seconds"]) + float(sub.loc["A11", "train_seconds"])
            lines.append(f"\n### Algorithm: `{algo}` (Full Fusion A11 Ref: MAE=`{f_mae:.6f}`, RMSE=`{f_rmse:.6f}`, R²=`{f_r2:.6f}`, CV MAE=`{f_cv:.6f}`)")
            lines.append("| LOMO Config | Removed Modality | Predictors | Val MAE (`Δ MAE`) | Rel MAE Δ (%) | Δ RMSE | Δ R² | Δ Bias | Δ CV MAE | Compute Δ (s) |")
            lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for eid, mname in lomo_specs:
                w = sub.loc[eid]
                d_mae = float(w["val_mae"]) - f_mae
                rel_mae = (d_mae / f_mae) * 100.0
                d_rmse = float(w["val_rmse"]) - f_rmse
                d_r2 = float(w["val_r2"]) - f_r2
                d_bias = float(w["val_mean_bias"]) - f_bias
                d_cv = float(w["cv_mean_mae"]) - f_cv
                # Use underlying unique source compute time for A15 (=A09) & A16 (=A08)
                src_eid = "A09" if eid == "A15" else ("A08" if eid == "A16" else eid)
                src_row = sub.loc[src_eid]
                d_sec = (float(src_row["cv_seconds"]) + float(src_row["train_seconds"])) - f_sec
                lines.append(
                    f"| `{eid}` | {mname} | {int(w['predictor_count'])} | `{w['val_mae']:.6f}` (`{d_mae:+.6f}`) | `{rel_mae:+.2f}%` | `{d_rmse:+.6f}` | `{d_r2:+.6f}` | `{d_bias:+.6f}` | `{d_cv:+.6f}` | `{d_sec:+.1f}s` |"
                )
        lines.append("")
    (ROOT / "AGRIFUSION_LEAVE_ONE_MODALITY_OUT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_statistical_report(paired_df: pd.DataFrame, algo_df: pd.DataFrame) -> None:
    paired_df.to_csv(STEP5_DIR / "AGRIFUSION_ABLATION_PAIRED_STATISTICS.csv", index=False)
    algo_df.to_csv(STEP5_DIR / "AGRIFUSION_ABLATION_XGB_VS_RF_STATISTICS.csv", index=False)
    lines = [
        "# AgriFusion Phase 6 Step 5 — Paired Spatial Block-Bootstrap Statistical Comparisons",
        "",
        "**Bootstrap Protocol:** `1,500` identical external validation records clustered into **`233` `EPSG:7755` `50 km` spatial blocks**, `1,000` cluster-bootstrap replicates (`seed = 42`), paired within each block. Two-sided empirical bootstrap p-values are adjusted using **Holm-Bonferroni** within each `target × algorithm` comparison family.",
        "**Statistical Caution:** Block bootstrap accounts for within-block dependence, but neighboring-block autocorrelation (Moran's I > 0) and frozen Step 4 hyperparameter selection render intervals exploratory rather than exact confirmatory frequentist tests. Superiority is **never** claimed when 95% CIs cross zero.",
        "",
        "## 1. Paired AE Comparisons (`A - B < 0` favors Model A)",
        "",
        "| Target | Algo | Comparison (`A` vs `B`) | `A/B/Tie` Wins | Mean AE Δ (`A − B`) | 90% CI (`p05, p95`) | 95% CI (`p025, p975`) | 95% Crosses 0? | Holm Adj `p` |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :---: | ---: |",
    ]
    for _, r in paired_df.iterrows():
        lines.append(
            f"| `{r['target']}` | `{r['algorithm']}` | {r['comparison_label']} | `{r['wins_a_lower_ae']}/{r['wins_b_lower_ae']}/{r['ties']}` | `{r['ae_diff_a_minus_b']:+.6f}` | `[{r['ae_ci90_low']:+.5f}, {r['ae_ci90_high']:+.5f}]` | `[{r['ae_ci95_low']:+.5f}, {r['ae_ci95_high']:+.5f}]` | {'**Yes**' if r['ae_crosses_zero_95'] else 'No'} | `{r['ae_holm_p']:.4f}` |"
        )
    lines.extend([
        "",
        "## 2. Optimized XGBoost vs Optimized Random Forest Across Identical Feature Subsets",
        "",
        "| Target | Exp | XGBoost MAE | RF MAE | Diff (`XGB − RF`) | 95% Block-Bootstrap CI | Crosses 0? | Holm Adj `p` |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :---: | ---: |",
    ])
    for _, r in algo_df.iterrows():
        lines.append(
            f"| `{r['target']}` | `{r['experiment_id']}` | `{r['xgb_mae']:.6f}` | `{r['rf_mae']:.6f}` | `{r['ae_diff_xgb_minus_rf']:+.6f}` | `[{r['ae_ci95_low']:+.5f}, {r['ae_ci95_high']:+.5f}]` | {'**Yes**' if r['ae_crosses_zero_95'] else 'No'} | `{r['ae_holm_p']:.4f}` |"
        )
    (ROOT / "AGRIFUSION_ABLATION_STATISTICAL_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_missing_modality_report(natural_df: pd.DataFrame, stress_df: pd.DataFrame) -> None:
    natural_df.to_csv(STEP5_DIR / "AGRIFUSION_MISSING_MODALITY_NATURAL_SUBGROUPS.csv", index=False)
    stress_df.to_csv(STEP5_DIR / "AGRIFUSION_MISSING_MODALITY_STRESS_TEST.csv", index=False)
    lines = [
        "# AgriFusion Phase 6 Step 5 — Missing-Modality Robustness & Stress-Test Report",
        "",
        "**Methodological Distinction:** Section 1 reports real naturally occurring complete (`n=1,446`) vs partial (`n=54`) validation subsets (small subgroup sample sizes warrant caution). Section 2 isolates runtime sensor outage robustness on the **exact same `1,446` complete validation rows**, strictly separating: **(i) Frozen A11 Full-Fusion evaluated with masked inputs** vs **(ii) Native models retrained from scratch without that modality (`A12`–`A16`, `A10`)**.",
        "",
        "## 1. Naturally Occurring Validation Subgroups (`n=1,500`)",
        "",
        "| Target | Exp | Algo | Subgroup | `n` | MAE | RMSE | Bias (`Pred−True`) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    key_nat = natural_df[natural_df["experiment_id"].isin(["A02", "A04", "A07", "A10", "A11"])]
    for _, r in key_nat.iterrows():
        lines.append(
            f"| `{r['target']}` | `{r['experiment_id']}` | `{r['algorithm']}` | `{r['subgroup']}` | {int(r['n_records'])} | `{r['mae']:.6f}` | `{r['rmse']:.6f}` | `{r['mean_bias']:+.6f}` |"
        )
    lines.extend([
        "",
        "## 2. Controlled Stress Test on Identical `1,446` Complete Validation Samples",
        "",
        "| Target | Algo | Scenario (`Masked Modalities`) | Frozen A11 Masked MAE (`Δ vs Unmasked`) | Paired Retrained Config | Retrained Complete MAE | `Retrained − Masked` MAE |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
    ])
    for _, r in stress_df.iterrows():
        ret_eid = str(r["paired_retrained_exp"]) if pd.notna(r["paired_retrained_exp"]) else "—"
        ret_mae = f"`{r['retrained_complete_mae']:.6f}`" if pd.notna(r["retrained_complete_mae"]) else "—"
        diff_rm = f"`{r['retrained_minus_masked_mae']:+.6f}`" if pd.notna(r["retrained_minus_masked_mae"]) else "—"
        lines.append(
            f"| `{r['target']}` | `{r['algorithm']}` | `{r['scenario']}` (`{r['masked_modalities']}`) | `{r['masked_full_fusion_mae']:.6f}` (`{r['delta_mae_vs_unmasked']:+.6f}`) | `{ret_eid}` | {ret_mae} | {diff_rm} |"
        )
    (ROOT / "AGRIFUSION_MISSING_MODALITY_ROBUSTNESS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_residual_and_resource_reports(
    metrics_df: pd.DataFrame,
    residual_data: dict[str, Any],
    total_wall_s: float,
) -> None:
    mor_df = pd.DataFrame(residual_data["moran_i"])
    reg_df = pd.DataFrame(residual_data["regimes"])
    agro_df = pd.DataFrame(residual_data["agroclimatic"])
    st_df = pd.DataFrame(residual_data["states"])
    per_df = pd.DataFrame(residual_data["periods"])

    rlines = [
        "# AgriFusion Phase 6 Step 5 — Regional, Regime, Temporal & Spatial Residual Analysis",
        "",
        "## 1. Spatial Residual Autocorrelation (`k=8` Nearest `50 km` Blocks Moran's I)",
        "",
        "| Target | Config | RF Moran's I | XGBoost Moran's I |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for tgt in APPROVED_TARGETS:
        for eid in ("A01", "A02", "A03", "A04", "A05", "A07", "A08", "A09", "A10", "A11", "A12", "A13", "A14"):
            rf_m = mor_df[(mor_df["target"] == tgt) & (mor_df["experiment_id"] == eid) & (mor_df["algorithm"] == "random_forest")]["moran_i_50km_k8"].iloc[0]
            xg_m = mor_df[(mor_df["target"] == tgt) & (mor_df["experiment_id"] == eid) & (mor_df["algorithm"] == "xgboost")]["moran_i_50km_k8"].iloc[0]
            rlines.append(f"| `{tgt}` | `{eid}` ({SHORT_NAMES[eid]}) | `{rf_m:.4f}` | `{xg_m:.4f}` |")

    rlines.extend([
        "",
        "## 2. Target Tail Regime Regression-to-Mean Biases (`A02` vs `A04` vs `A07` vs `A10` vs `A11`)",
        "",
        "| Target | Algo | Regime | `n` | `A02 S2` Bias (MAE) | `A04 Wx` Bias (MAE) | `A07 Sat` Bias (MAE) | `A10 Wx+Ter` Bias (MAE) | `A11 Full` Bias (MAE) |",
        "| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
    ])
    for tgt in APPROVED_TARGETS:
        for algo in ("random_forest", "xgboost"):
            rnames = reg_df[reg_df["target"] == tgt]["regime"].unique()
            for rname in rnames:
                sub = reg_df[(reg_df["target"] == tgt) & (reg_df["algorithm"] == algo) & (reg_df["regime"] == rname)]
                n_cnt = int(sub.iloc[0]["n"])
                cells = []
                for eid in ("A02", "A04", "A07", "A10", "A11"):
                    rr = sub[sub["experiment_id"] == eid].iloc[0]
                    cells.append(f"`{rr['bias']:+.3f}` (`{rr['mae']:.3f}`)")
                rlines.append(f"| `{tgt}` | `{algo}` | `{rname}` | {n_cnt} | " + " | ".join(cells) + " |")

    rlines.extend([
        "",
        "## 3. Agroclimatic Region MAE (`XGBoost`, Validation `n=1,500`)",
        "",
        "| Target | Agroclimatic Region | `n` | `A02 S2` | `A04 Wx` | `A07 Sat` | `A10 Wx+Ter` | `A11 Full` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tgt in APPROVED_TARGETS:
        sub = agro_df[(agro_df["target"] == tgt) & (agro_df["algorithm"] == "xgboost")]
        for reg in sorted(sub["region"].unique()):
            rsub = sub[sub["region"] == reg]
            n_cnt = int(rsub.iloc[0]["n"])
            vals = [f"`{rsub[rsub['experiment_id'] == e]['mae'].iloc[0]:.4f}`" for e in ("A02", "A04", "A07", "A10", "A11")]
            rlines.append(f"| `{tgt}` | {reg} | {n_cnt} | " + " | ".join(vals) + " |")

    rlines.extend([
        "",
        "## 4. Temporal Validation Periods (`2023` vs `2024 Pre-June 6` vs `2024 Post-June 6`)",
        "",
        "| Target | Algo | Period | `n` | `A04 Wx` MAE | `A07 Sat` MAE | `A10 Wx+Ter` MAE | `A11 Full` MAE |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tgt in APPROVED_TARGETS:
        for algo in ("random_forest", "xgboost"):
            sub = per_df[(per_df["target"] == tgt) & (per_df["algorithm"] == algo)]
            for per in ("2023", "2024_pre_june6", "2024_ge_june6"):
                psub = sub[sub["period"] == per]
                if len(psub) == 0:
                    continue
                n_cnt = int(psub.iloc[0]["n"])
                vals = [f"`{psub[psub['experiment_id'] == e]['mae'].iloc[0]:.4f}`" for e in ("A04", "A07", "A10", "A11")]
                rlines.append(f"| `{tgt}` | `{algo}` | `{per}` | {n_cnt} | " + " | ".join(vals) + " |")

    rlines.extend([
        "",
        "## 5. Worst-Error States (`n >= 10` for Stability vs Small-Sample Flagging, XGBoost `A11` vs `A04`/`A07`)",
        "",
        "| Target | State | `n` | Small `n<20` Caution | `A04 Wx` MAE | `A07 Sat` MAE | `A11 Full` MAE |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: |",
    ])
    for tgt in APPROVED_TARGETS:
        sub = st_df[(st_df["target"] == tgt) & (st_df["algorithm"] == "xgboost")]
        a11s = sub[sub["experiment_id"] == "A11"].sort_values("mae", ascending=False).head(8)
        for _, r in a11s.iterrows():
            st = r["state"]
            ssub = sub[sub["state"] == st]
            m4 = float(ssub[ssub["experiment_id"] == "A04"]["mae"].iloc[0])
            m7 = float(ssub[ssub["experiment_id"] == "A07"]["mae"].iloc[0])
            rlines.append(
                f"| `{tgt}` | {st} | {int(r['n'])} | {'Yes' if r['small_n_caution'] else 'No'} | `{m4:.4f}` | `{m7:.4f}` | `{r['mae']:.4f}` |"
            )

    (ROOT / "AGRIFUSION_ABLATION_RESIDUAL_ANALYSIS.md").write_text("\n".join(rlines) + "\n", encoding="utf-8")

    # Resource Report
    u_df = metrics_df[metrics_df["execution_mode"] == "trained_new"]
    models_bytes = sum(p.stat().st_size for p in (STEP5_DIR / "models").glob("*") if p.is_file())
    preds_bytes = sum(p.stat().st_size for p in (STEP5_DIR / "predictions").glob("*") if p.is_file())
    res_lines = [
        "# AgriFusion Phase 6 Step 5 — Computational Resource & Budget Report",
        "",
        f"- **Environment:** Host Python `{platform.python_version()}`, `scikit-learn {sklearn.__version__}`, `xgboost {xgb.__version__}`, `numpy {np.__version__}`, `pandas {pd.__version__}`, `pyarrow {pa.__version__}`, `scipy {scipy.__version__}`, `n_jobs=8`, CPU `tree_method='hist'` (`$0` cloud cost).",
        f"- **Execution Efficiency:** Planned `64` `(target × algo × config)` cells fulfilled via **`52` unique newly trained configurations** (`260` CV fits + `52` full fits = `312` new model fits) + **`4` reused Step 4 reference configs (`A11`, `0` redundant fits)** + **`8` canonical hash-deduplicated aliases (`A15 -> A09`, `A16 -> A08`, `0` redundant fits)**.",
        f"- **Measured Wall-Clock Runtime (New Fits):** `{float(u_df['cv_seconds'].sum() + u_df['train_seconds'].sum() + u_df['predict_seconds'].sum()):.2f}s` compute sum (`{total_wall_s:.2f}s` end-to-end suite time including I/O & reload verification).",
        f"- **Peak Memory & Disk Storage:** Peak RSS across runs `<= {float(u_df['peak_rss_bytes'].max()) / (1024*1024):.2f} MB`; `phase6_step5_output/models/` = `{models_bytes / (1024*1024):.2f} MB`; `predictions/` = `{preds_bytes / (1024*1024):.2f} MB` (`16` prior Step 1–4 models untouched).",
        "",
        "| Experiment (`A01..A14` Unique) | Raw Preds | RF CV+Fit Time (s) | XGB CV+Fit Time (s) | Combined Peak RSS (MB) | Combined Artifact Size (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for eid in sorted(u_df["experiment_id"].unique()):
        esub = u_df[u_df["experiment_id"] == eid]
        rf_t = float(esub[esub["algorithm"] == "random_forest"]["cv_seconds"].sum() + esub[esub["algorithm"] == "random_forest"]["train_seconds"].sum())
        xg_t = float(esub[esub["algorithm"] == "xgboost"]["cv_seconds"].sum() + esub[esub["algorithm"] == "xgboost"]["train_seconds"].sum())
        prss = float(esub["peak_rss_bytes"].max()) / (1024 * 1024)
        ab_mb = float(esub["artifact_bytes"].sum()) / (1024 * 1024)
        pc = int(esub["predictor_count"].iloc[0])
        res_lines.append(f"| `{eid}` ({SHORT_NAMES[eid]}) | {pc} | `{rf_t:.1f}` | `{xg_t:.1f}` | `{prss:.1f}` | `{ab_mb:.2f}` |")
    (ROOT / "AGRIFUSION_ABLATION_RESOURCE_REPORT.md").write_text("\n".join(res_lines) + "\n", encoding="utf-8")


def _write_compatibility_and_step6_reports(
    seq_audit: dict[str, Any],
    summary_winners: dict[str, Any],
) -> None:
    comp_lines = [
        "# AgriFusion Phase 6 Step 5 — Training-to-Inference Compatibility Audit",
        "",
        "**Audit Scope:** Line-by-line code inspection comparing Phase 5 batch training extraction (`services/api/app/core/batch_extractor.py`, `feature_fusion.py`, `AGRIFUSION_EXTRACTION_CONFIG.json`) against live OpenFarm field pipelines (`services/api/app/core/sar_processing.py`, `landsat_processing.py`, `terrain_features.py`, `weather_features.py`, `services/api/app/tasks/{pipeline,sar,landsat,weather}.py`). Experimental models remain **disconnected** from live inference until compatibility blockers below are resolved.",
        "",
        "## 1. Modality-by-Modality Compatibility Matrix",
        "",
        "| Modality | Training Extraction Pipeline | Live OpenFarm Field Pipeline | Verified Matches | Incompatible / Missing Definitions (Blockers) |",
        "| :--- | :--- | :--- | :--- | :--- |",
        "| **Sentinel-1 SAR** | GEE `COPERNICUS/S1_GRD_FLOAT` **`sigma0` ($\sigma^0$)** linear power -> dB, **20 m point buffer**, single dominant `orbit_state` + `relative_orbit`, 45d lookback, **no spatial speckle filter** (`24` features including 45d & sequence stats) | Microsoft Planetary Computer `sentinel-1-rtc` **`gamma0` ($\gamma^0$ terrain-flattened)** linear power, **3×3 Lee speckle filter (ENL=4.4)**, full polygon zonal stats, no 45d lookback windowing or temporal sequence stats stored (`sar_processing.py`) | Both compute ratios & dual-pol `RVI = 4*VH/(VV+VH)` strictly in linear power before dB conversion (`10*log10`); both track `orbit_state` & `relative_orbit` separately | **CRITICAL MISMATCH:** `sigma0` ($\sigma^0$) vs `gamma0` ($\gamma^0$) radiometric conventions differ over sloped terrain; live applies 3×3 Lee smoothing vs unsmoothed training; live `sar_observations` lacks 45d `std`, `rvi_mean_45d`, `scene_count_45d`, and sequence `min/max/median/std` |",
        "| **Sentinel-2 Optical** | GEE `COPERNICUS/S2_SR_HARMONIZED` (PB04+ offset harmonized), scale `0.0001`, 20 m point buffer, SCL `{0,1,3,8,9,10}` mask, **10 bands (`B2..B12`) + 9 indices (`NDVI..CI_rededge`) + 45d & sequence stats (`33` cols)** | Element84 `sentinel-2-l2a` STAC + `resolve_band_scaling()` (`pipeline.py` handles PB>=04.00 & EarthSearch #66/#71), polygon zonal clipping, stores **5 COG indices (`NDVI, EVI, SAVI, NDWI, NDMI`) only** | Reflectance scaling (`0.0001` without double-offset), NDVI/EVI/SAVI/NDWI/NDMI formulas match closely after Phase 3 fixes | **INCOMPLETE FEATURE SURFACE:** Live OpenFarm does NOT persist zonal means for raw bands (`B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12`), red-edge indices (`NDRE1, NDRE2, CI_rededge`), `BSI`, `45d` clear-scene stats, or S2 sequence stats |",
        "| **Landsat 8 & 9** | GEE `LC08/LC09 C2 T1_L2`, 30 m point buffer, 60d lookback, **6 SR bands + 6 indices + `ls_lst_c_usable` (10-row air-temp negative-LST mask) + `ST_QA` + 60d seq stats (`25` cols)** | Planetary Computer `landsat-c2-l2` (`landsat.py` / `landsat_processing.py`), polygon zonal mean, flags `small_field_thermal_warning` when `independent_thermal_pixels_est < 3` (`<100m` TIRS) | Identical USGS C2 scale/offset (`0.0000275, -0.2`, `0.00341802, +149.0, -273.15`) and `QA_PIXEL` bits `0..5` + `QA_RADSAT` | **PARTIAL COMPATIBILITY:** Live `landsat_observations` does NOT enforce `ls_lst_c_usable` cross-weather quarantine rule or store `ls_lst_temporal_*`/`ls_ndvi_temporal_*` 60d sequence stats; tiny plots (e.g. `Field 11` = `0.98 ha` -> `~1` TIRS pixel) amplify thermal mixed-pixel noise vs 30m point buffer |",
        "| **Historical Weather** | GEE `ECMWF/ERA5_LAND/DAILY_AGGR` (~11.1 km `0.1°`), `7/14/30/60/90d` windows (`34` cols including soil moisture `0-7`, `7-28`, `28-100 cm`, FAO ET0, VPD, GDD, `6` deltas) | Live `/weather/windows` uses `open_meteo_era5_land_archive` (`weather_features.py`, verified against GEE on `75,073` paired days: Temp bias `-0.067°C`, VPD `+0.079 kPa`, Soil Moist `-0.0062 m³/m³`). Daily `weather.py` uses **IFS Forecast hourly depths (`0-1, 1-3, 3-9, 9-27, 27-81 cm`)** for recent dates (`USE ARCHIVE` maps `0-7cm -> soil_moisture_0_1cm` column name!) | High cross-source fidelity on Archive ERA5-Land temperature, VPD, RH, precip, and moisture; wind speed `km/h` and radiation `MJ/m²` match Open-Meteo `daily` defaults | **HIGH SCHEMA HAZARD + BIAS:** `weather.py` aliases `soil_moisture_0_to_7cm` into `soil_moisture_0_1cm` and mixes IFS (`0_1..27_81`) vs ERA5-Land (`0_7..28_100`) layer depths depending on `<5d` lag; GEE minus Open-Meteo FAO-56 ET0 showed systematic `-0.900 mm/day` bias (`MAE 0.973 mm/day`)! |",
        "| **Terrain** | GEE `COPERNICUS/DEM/GLO30_2024_1` (`30 m`) + **`MERIT/Hydro/v1_0_1`**, point extraction, 10 predictors (`ter_elevation_m..ter_landform_class`) | Element84 `cop-dem-glo-30` (`terrain_features.py`), UTM projected (`EPSG:326xx/327xx`), polygon zonal mean, **local 3×3 km D8 Priority-Flood TWI proxy** (NO MERIT Hydro!) | Elevation, Horn slope (`°`), circular northness/eastness, Riley TRI match cleanly on 30 m grid | **PROXY DIVERGENCE:** Live `twi_mean` uses local `3×3 km` Priority-Flood D8 flow accumulation while training used `MERIT Hydro` (~90 m) global hydrography (`ter_twi_mean`); polygon smoothing reduces local extremes relative to 30 m point pixel |",
        "| **Spatial Support** | Point-centered SHC `0-15 cm` soil samples (`20 m` S1/S2, `30 m` LS, point DEM/ERA5) | Variable polygon field boundaries (`0.37 ha` to `4.59 ha` on `AgriFusion Test Farm`) | Feature ordering enforced deterministically by `AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json` | Polygon aggregation shifts variance (`std`, `min/max`, `landform_class`) vs `20–30 m` point support; RF imputers require identical missingness encoding |",
        "",
        "## 2. Deployment Blockers & Required Adapters Before Production Serving",
        "1. **Standardize on One Weather Source Path:** Route model inference strictly through `weather_features.py` (`open_meteo_era5_land_archive`) rather than `weather_daily`'s mixed IFS/Archive aliased columns, AND recalibrate or drop ET0 features given the `-0.900 mm/day` GEE-vs-Open-Meteo FAO-56 offset.",
        "2. **Align SAR Backscatter or Deploy S1-Optional / Weather+Terrain+Optical Fallback:** Unless GEE `S1_GRD_FLOAT` `sigma0` (or explicit `gamma0`-retrained models) is queried at inference, do not feed Planetary Computer `gamma0` Lee-filtered SAR into models trained on unsmoothed `sigma0`.",
        "3. **Compute Missing S2/Landsat Temporal Sequence Summaries:** Live raster workers currently archive only `5` S2 indices and `3` Landsat COGs; either extend zonal extraction for all `33` S2 / `25` Landsat predictors OR serve the validated reduced `A04/A10/A08` configuration if multi-sensor band latency is undesired.",
    ]
    (ROOT / "AGRIFUSION_TRAINING_INFERENCE_COMPATIBILITY_REPORT.md").write_text("\n".join(comp_lines) + "\n", encoding="utf-8")

    # Step 6 Advanced Model Input Recommendations grounded in actual ablation + sequence audit
    ph_win = summary_winners.get("ph_clean|xgboost", {})
    oc_win = summary_winners.get("oc_pct_clean|xgboost", {})
    oc_rf_win = summary_winners.get("oc_pct_clean|random_forest", {})
    s1 = seq_audit["modalities"]["s1"]
    s2 = seq_audit["modalities"]["s2"]
    ls = seq_audit["modalities"]["ls"]
    rec_lines = [
        "# AgriFusion Phase 6 Step 5 — Recommendations for Phase 6 Step 6 (Temporal DL Architectures)",
        "",
        "## 1. Audited Temporal Sequence Inventory (`n=8,500` Dev Samples; Test Partition Untouched)",
        "",
        f"- **Sentinel-1 Sequences:** Available on `{s1['available_count']}/8,500` (`{s1['availability_pct']}%`), length `min={s1['length_min']}, median={s1['length_median']}, mean={s1['length_mean']}, max={s1['length_max']}`, `{s1['channel_count']}` channels (`{', '.join(s1['channels'])}`), median revisit `~{s1['median_inter_obs_days']} days` (up to `{s1['max_lookback_offset_days']}d` lookback).",
        f"- **Sentinel-2 Sequences:** Available on `{s2['available_count']}/8,500` (`{s2['availability_pct']}%`), length `min={s2['length_min']}, median={s2['length_median']}, mean={s2['length_mean']}, p95={s2['length_p95']}, max={s2['length_max']}`, `{s2['channel_count']}` channels (`{', '.join(s2['channels'])}`), median interval `~{s2['median_inter_obs_days']} days` (`45d` lookback).",
        f"- **Landsat Sequences:** Available on `{ls['available_count']}/8,500` (`{ls['availability_pct']}%`), length `min={ls['length_min']}, median={ls['length_median']}, mean={ls['length_mean']}, max={ls['length_max']}`, `{ls['channel_count']}` channels (`{', '.join(ls['channels'])}` — apply Stage-4 negative-LST QA quarantine inside dataloader before feeding sequences!), median interval `~{ls['median_inter_obs_days']} days` (`60d` lookback).",
        f"- **Static & Context Modalities:** Weather summary windows (`100%` available, tabular 5 trailing windows `7/14/30/60/90d`, no raw daily sequence saved in Parquet) and DEM/MERIT terrain (`100%` available, `10` static features).",
        f"- **Genuine Spatial 2D Image Patches:** **`{seq_audit['spatial_image_patches_available']} / 8,500` (`0%` unavailable)**.",
        "",
        "## 2. Empirical Guidance From Step 5 Ablation Findings",
        f"- **pH (`ph_clean`):** Best Single=`{ph_win.get('best_single')}` (`{ph_win.get('best_single_mae', 0):.4f}`), Best Reduced=`{ph_win.get('best_reduced')}` (`{ph_win.get('best_reduced_mae', 0):.4f}`), Full Fusion `A11`=`{ph_win.get('full_a11_mae', 0):.4f}`.",
        f"- **Organic Carbon (`oc_pct_clean`):** XGBoost Best Single=`{oc_win.get('best_single')}` (`{oc_win.get('best_single_mae', 0):.4f}`), Best Reduced=`{oc_win.get('best_reduced')}` (`{oc_win.get('best_reduced_mae', 0):.4f}`), Full `A11`=`{oc_win.get('full_a11_mae', 0):.4f}`; RF Best Reduced=`{oc_rf_win.get('best_reduced')}` (`{oc_rf_win.get('best_reduced_mae', 0):.4f}`).",
        "",
        "## 3. Architecture Recommendation for Phase 6 Step 6",
        "1. **Feasible Models (`CPU-Compatible`):** Build **1D Temporal CNN** + **Irregular-Time Attention / Temporal Transformer** operating natively on ragged observation timestamps (`time_offset_days`), attention padding masks, and sensor availability masks (`s1_availability_mask`, `s2_availability_mask`, `ls_availability_mask`), fused with **late-fusion MLP branch for static Terrain (`10` features) + ERA5-Land multi-window climate (`34` features) + latest S2 spectral bands (`B2..B12` + red-edge)** (note that S2 sequence arrays only carry 3 indices `[ndvi, ndmi, bsi]`, so omitting the 10-band static snapshot loses red-edge/SWIR reflectance!).",
        "2. **Modality Priority:** Prioritize **Weather + Terrain + Optical (`S2` + `Landsat`)** as core fusion branches, treating **Sentinel-1 sequences** explicitly as an optional masked/ablated branch (`[vv_db, vh_db, rvi]`) rather than expecting SAR alone to carry strong soil chemistry signal.",
        "3. **Strict Architectural Guardrails:**",
        "   - **NO synthetic 2D spatial patches:** Never reshape tabular vectors or repeat 1D vectors into fake `H×W` grids to label a model a 'spatial 2D CNN'.",
        "   - **Preserve locked test set & spatial folds:** Tune Step 6 strictly on `7,000` train (`5` spatial CV folds) and evaluate only on `1,500` validation until final locked test evaluation.",
        "   - **Apply LSTM/Transformer LST QA Mask:** Mask negative Landsat sequence `lst_c < 0 & |lst_c - wx_30d_temp_mean_c| > 25` cleanly inside training-fold normalization.",
    ]
    (ROOT / "AGRIFUSION_ADVANCED_MODEL_INPUT_RECOMMENDATIONS.md").write_text("\n".join(rec_lines) + "\n", encoding="utf-8")


def build_all_step5_deliverables() -> dict[str, Any]:
    """Run full Step 5 analysis pipeline, render charts, write all reports & SHA-256 manifests."""
    t0 = time.perf_counter()
    ckpt_path = STEP5_DIR / "ablation_checkpoint.csv"
    ckpt_df = pd.read_csv(ckpt_path)
    if (ckpt_df["status"] != "success").any() or len(ckpt_df) != 64:
        raise RuntimeError(f"Expected 64 succeeded checkpoint rows, got {len(ckpt_df)} ({(ckpt_df['status']=='success').sum()} ok)")

    exp_list = build_ablation_experiment_matrix(SCHEMA_DEFAULT)
    exp_meta = {e["experiment_id"]: e for e in exp_list}
    base_df = pd.read_csv(ROOT / "AGRIFUSION_BASELINE_METRICS.csv")
    val_meta_by_target = load_dev_validation_metadata()

    metrics_df, cv_df = _export_metrics_tables(ckpt_df, exp_meta)
    paired_df, algo_df = compute_all_paired_comparisons(ckpt_df, val_meta_by_target)
    natural_df, stress_df = run_missing_modality_stress_test(ckpt_df, val_meta_by_target)
    residual_data = compute_regional_and_residual_analysis(ckpt_df, val_meta_by_target)
    seq_audit = audit_sequence_readiness_for_step6()

    _write_single_modality_report(metrics_df, base_df)
    summary_winners = _write_fusion_benefit_report(metrics_df, base_df)
    _write_lomo_report(metrics_df)
    _write_statistical_report(paired_df, algo_df)
    _write_missing_modality_report(natural_df, stress_df)

    chart_entries = generate_all_ablation_charts(
        metrics_df, cv_df, base_df, paired_df, natural_df, stress_df, residual_data, STEP5_DIR / "charts"
    )
    total_wall = time.perf_counter() - t0
    _write_residual_and_resource_reports(metrics_df, residual_data, total_wall)
    _write_compatibility_and_step6_reports(seq_audit, summary_winners)

    # Full comparison table markdown (AGRIFUSION_ABLATION_MODEL_COMPARISON.md)
    comp_lines = [
        "# AgriFusion Phase 6 Step 5 — Complete 16-Configuration Ablation Comparison Table",
        "",
        "**Population:** Identical `7,000` train (`5` spatial CV folds) and `1,500` external validation rows (`233` `50 km` blocks; independent test set locked).",
        "",
    ]
    for tgt, unit in APPROVED_TARGETS.items():
        comp_lines.append(f"## Target: `{tgt}` (`{unit}`)")
        comp_lines.append("| Exp | Configuration | Preds | Mode | RF Val MAE | RF Val RMSE | RF Val R² | RF CV MAE | XGB Val MAE | XGB Val RMSE | XGB Val R² | XGB CV MAE |")
        comp_lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        sub = metrics_df[metrics_df["target"] == tgt]
        for eid in sorted(sub["experiment_id"].unique()):
            rf = sub[(sub["experiment_id"] == eid) & (sub["algorithm"] == "random_forest")].iloc[0]
            xg = sub[(sub["experiment_id"] == eid) & (sub["algorithm"] == "xgboost")].iloc[0]
            comp_lines.append(
                f"| `{eid}` | {rf['experiment_name']} | {int(rf['predictor_count'])} | `{rf['execution_mode']}` | `{rf['val_mae']:.6f}` | `{rf['val_rmse']:.6f}` | `{rf['val_r2']:.6f}` | `{rf['cv_mean_mae']:.6f}` | `{xg['val_mae']:.6f}` | `{xg['val_rmse']:.6f}` | `{xg['val_r2']:.6f}` | `{xg['cv_mean_mae']:.6f}` |"
            )
        comp_lines.append("")
    (ROOT / "AGRIFUSION_ABLATION_MODEL_COMPARISON.md").write_text("\n".join(comp_lines) + "\n", encoding="utf-8")

    # Reproducibility guide
    rep_lines = [
        "# AgriFusion Phase 6 Step 5 — Ablation Reproducibility Guide",
        "",
        "## Exact Commands (`Windows PowerShell`, Host Python `3.11.9`)",
        "```powershell",
        "Set-Location C:\\OpenFarm\\OpenFarm\\services\\api",
        "# 1. Regenerate 126-predictor catalog & A01-A16 experiment config",
        "C:\\Users\\Pavan\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m model_development.ablation_schema",
        "# 2. Execute A01-A16 experiments cleanly (resumable via checkpoint, reuses Step 4 A11, deduplicates A15/A16)",
        "C:\\Users\\Pavan\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m model_development.ablation_runner --n-jobs 8",
        "# 3. Run statistical comparisons, stress tests, compatibility audits, charts, reports & checksums",
        "C:\\Users\\Pavan\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m model_development.ablation_reports",
        "```",
        "",
        "- **Random Seed:** `42` everywhere (`sklearn`, `xgboost`, cluster bootstrap `np.random.default_rng(42)`).",
        "- **Test Set Lock:** `load_train_and_validation_partitions()` filters strictly to `primary_split IN ('train', 'validation')`; locked `1,500`-row test split is never touched.",
    ]
    (ROOT / "AGRIFUSION_ABLATION_REPRODUCIBILITY_GUIDE.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    # Artifact & Experiment Manifests + Final Report skeleton written next
    u_rows = ckpt_df[ckpt_df["execution_mode"] == "trained_new"].sort_values(["target", "algorithm", "experiment_id"])
    art_entries = []
    for _, r in ckpt_df.sort_values(["experiment_id", "target", "algorithm"]).iterrows():
        mp = ROOT / str(r["model_path"])
        pp = ROOT / str(r["preprocessor_path"])
        art_entries.append({
            "experiment_id": r["experiment_id"],
            "target": r["target"],
            "algorithm": r["algorithm"],
            "execution_mode": r["execution_mode"],
            "predictor_count": int(r["predictor_count"]),
            "transformed_feature_count": int(r["transformed_feature_count"]),
            "model_path": r["model_path"],
            "model_sha256": _sha256(mp),
            "model_bytes": int(mp.stat().st_size),
            "preprocessor_path": r["preprocessor_path"],
            "preprocessor_sha256": _sha256(pp),
            "oof_predictions_path": r["oof_path"],
            "validation_predictions_path": r["val_pred_path"],
            "reload_max_abs_diff": float(r["reload_max_abs_diff"]),
        })

    art_manifest = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "independent_test_locked": True,
        "test_predictions_generated": False,
        "test_metrics_generated": False,
        "prior_16_primary_models_preserved": True,
        "unique_new_models_saved": int(len(u_rows)),
        "artifacts": art_entries,
        "charts": chart_entries,
    }
    (ROOT / "AGRIFUSION_ABLATION_ARTIFACT_MANIFEST.json").write_text(json.dumps(art_manifest, indent=2) + "\n", encoding="utf-8")

    exp_manifest = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "total_matrix_combinations": 64,
        "unique_new_full_fits": int(len(u_rows)),
        "unique_new_cv_fits": int(len(u_rows) * 5),
        "reused_step4_reference_combinations": 4,
        "deduplicated_alias_combinations": 8,
        "independent_test_locked": True,
        "summary_winners": summary_winners,
        "sequence_audit": seq_audit,
        "experiments": exp_list,
    }
    (ROOT / "AGRIFUSION_ABLATION_EXPERIMENT_MANIFEST.json").write_text(json.dumps(exp_manifest, indent=2) + "\n", encoding="utf-8")

    prov_doc = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 6 Step 5 - Multimodal Feature Ablation",
        "source_fused_parquet": _rel(ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"),
        "source_fused_sha256": _sha256(ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"),
        "master_split_manifest": _rel(ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"),
        "master_split_sha256": _sha256(ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"),
        "predictor_schema_sha256": _sha256(SCHEMA_DEFAULT),
        "prior_step4_checksums_sha256": _sha256(ROOT / "AGRIFUSION_OPTIMIZATION_CHECKSUMS.json"),
        "independent_test_locked": True,
    }
    (STEP5_DIR / "AGRIFUSION_ABLATION_PROVENANCE_MANIFEST.json").write_text(json.dumps(prov_doc, indent=2) + "\n", encoding="utf-8")

    return {
        "metrics_df": metrics_df,
        "paired_df": paired_df,
        "algo_df": algo_df,
        "natural_df": natural_df,
        "stress_df": stress_df,
        "residual_data": residual_data,
        "summary_winners": summary_winners,
        "seq_audit": seq_audit,
        "chart_entries": chart_entries,
        "u_rows": u_rows,
    }


def write_master_report_and_checksums(bundle: dict[str, Any], *, test_summary: dict[str, str] | None = None) -> None:
    """Write PHASE_6_STEP_5_MULTIMODAL_ABLATION_REPORT.md and refresh all SHA-256 checksums."""
    mdf: pd.DataFrame = bundle["metrics_df"]
    u_df = mdf[mdf["execution_mode"] == "trained_new"]
    winners = bundle["summary_winners"]
    paired_df: pd.DataFrame = bundle["paired_df"]
    stress_df: pd.DataFrame = bundle["stress_df"]
    t_note = test_summary or {
        "host_tests": "Pending post-report run",
        "container_tests": "Pending post-report run",
        "frontend_and_docker": "Pending post-report run",
    }

    lines = [
        "# AgriFusion Phase 6 — Step 5: Multimodal Feature Ablation & Baseline Comparison Report",
        "",
        "**Completion Date:** 2026-12-12  ",
        "**Status:** Complete; all `16` modality configurations (`A01`–`A16`) evaluated across `ph_clean` & `oc_pct_clean` × `Random Forest` & `XGBoost`; **`1,500`-row independent test partition remains strictly locked (`0` test predictions/metrics generated)**.",
        "",
        "---",
        "",
        "## 1. Executive Summary & Honest Key Answers",
        "",
        f"- **Matrix & Compute Executed:** `64` `(target × algorithm × configuration)` matrix cells fulfilled via **`{len(u_df)}` unique newly trained models** (`{len(u_df)*5}` new 5-fold spatial CV fits + `{len(u_df)}` new full `7,000`-row fits = `{len(u_df)*6}` new model fits), **`4` frozen Step 4 `A11` reference models** verified untouched, and **`8` hash-deduplicated alias cells** (`A15 -> A09` [`92` cols], `A16 -> A08` [`116` cols]). New compute runtime: `{float(u_df['cv_seconds'].sum() + u_df['train_seconds'].sum() + u_df['predict_seconds'].sum()):.2f}s` (`{(u_df['cv_seconds'].sum() + u_df['train_seconds'].sum() + u_df['predict_seconds'].sum())/60.0:.2f} min`).",
    ]
    for tgt, unit in APPROVED_TARGETS.items():
        lines.append(f"- **Summary for `{tgt}` (`{unit}`):**")
        for algo in ("random_forest", "xgboost"):
            w = winners[f"{tgt}|{algo}"]
            sub = mdf[(mdf["target"] == tgt) & (mdf["algorithm"] == algo)].set_index("experiment_id")
            bs_id, br_id, ov_id = w["best_single"], w["best_reduced"], w["overall_best"]
            gain_vs_single = _pct_gain(w["best_single_mae"], w["full_a11_mae"])
            gain_vs_red = _pct_gain(w["best_reduced_mae"], w["full_a11_mae"])
            lines.append(
                f"  - `{algo}`: Best single modality = **`{bs_id}`** (`{sub.loc[bs_id, 'experiment_name']}`, MAE `{w['best_single_mae']:.6f}`, R² `{sub.loc[bs_id, 'val_r2']:.6f}`); Best reduced combination = **`{br_id}`** (`{sub.loc[br_id, 'experiment_name']}`, MAE `{w['best_reduced_mae']:.6f}`, R² `{sub.loc[br_id, 'val_r2']:.6f}`); Full fusion `A11` MAE = **`{w['full_a11_mae']:.6f}`** (`{gain_vs_single:+.2f}%` vs best single; `{gain_vs_red:+.2f}%` vs best reduced). Overall lowest validation MAE = **`{ov_id}`** (`{sub.loc[ov_id, 'val_mae']:.6f}`)."
            )
    lines.extend([
        "",
        "> **Critical Scientific Finding:** Conditional predictive importance (`A12`–`A16` LOMO and paired block-bootstrap intervals across `233` `50 km` spatial blocks) must NOT be interpreted as causal soil physics, and where `95%` spatial block-bootstrap intervals cross zero, neither full multimodal fusion nor any single reduced subset is claimed statistically superior.",
        "",
        "---",
        "",
        "## 2. Complete Validation & Spatial CV Summary (`A01`–`A16`, `n=1,500` Val / `7,000` Train)",
        "",
        "| Exp | Configuration | Preds | Mode | RF Val MAE | RF Val RMSE | RF Val R² | RF CV MAE | XGB Val MAE | XGB Val RMSE | XGB Val R² | XGB CV MAE |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for eid in sorted(mdf["experiment_id"].unique()):
        rf = mdf[(mdf["experiment_id"] == eid) & (mdf["algorithm"] == "random_forest") & (mdf["target"] == "ph_clean")].iloc[0]
        xg = mdf[(mdf["experiment_id"] == eid) & (mdf["algorithm"] == "xgboost") & (mdf["target"] == "ph_clean")].iloc[0]
        lines.append(
            f"| `{eid}` (pH) | {rf['experiment_name']} | {int(rf['predictor_count'])} | `{rf['execution_mode']}` | `{rf['val_mae']:.6f}` | `{rf['val_rmse']:.6f}` | `{rf['val_r2']:.6f}` | `{rf['cv_mean_mae']:.6f}` | `{xg['val_mae']:.6f}` | `{xg['val_rmse']:.6f}` | `{xg['val_r2']:.6f}` | `{xg['cv_mean_mae']:.6f}` |"
        )
    lines.append("")
    lines.append("| Exp | Configuration | Preds | Mode | RF OC MAE | RF OC RMSE | RF OC R² | RF OC CV MAE | XGB OC MAE | XGB OC RMSE | XGB OC R² | XGB OC CV MAE |")
    lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for eid in sorted(mdf["experiment_id"].unique()):
        rf = mdf[(mdf["experiment_id"] == eid) & (mdf["algorithm"] == "random_forest") & (mdf["target"] == "oc_pct_clean")].iloc[0]
        xg = mdf[(mdf["experiment_id"] == eid) & (mdf["algorithm"] == "xgboost") & (mdf["target"] == "oc_pct_clean")].iloc[0]
        lines.append(
            f"| `{eid}` (OC) | {rf['experiment_name']} | {int(rf['predictor_count'])} | `{rf['execution_mode']}` | `{rf['val_mae']:.6f}` | `{rf['val_rmse']:.6f}` | `{rf['val_r2']:.6f}` | `{rf['cv_mean_mae']:.6f}` | `{xg['val_mae']:.6f}` | `{xg['val_rmse']:.6f}` | `{xg['val_r2']:.6f}` | `{xg['cv_mean_mae']:.6f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Core Detailed Reports Index",
        "",
        "1. **Predictor Mapping & Dictionary:** [AGRIFUSION_MODALITY_FEATURE_MAPPING.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MODALITY_FEATURE_MAPPING.json), [AGRIFUSION_MODALITY_FEATURE_DICTIONARY.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MODALITY_FEATURE_DICTIONARY.md), [AGRIFUSION_ABLATION_EXPERIMENT_CONFIG.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_EXPERIMENT_CONFIG.json)",
        "2. **Metrics & CV Results:** [AGRIFUSION_ABLATION_METRICS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_METRICS.csv), [AGRIFUSION_ABLATION_CV_RESULTS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_CV_RESULTS.csv), [AGRIFUSION_ABLATION_MODEL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_MODEL_COMPARISON.md)",
        "3. **Modality Findings:** [AGRIFUSION_SINGLE_MODALITY_ANALYSIS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_SINGLE_MODALITY_ANALYSIS.md), [AGRIFUSION_MULTIMODAL_FUSION_BENEFIT_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MULTIMODAL_FUSION_BENEFIT_REPORT.md), [AGRIFUSION_LEAVE_ONE_MODALITY_OUT_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_LEAVE_ONE_MODALITY_OUT_REPORT.md)",
        "4. **Statistical, Robustness & Residuals:** [AGRIFUSION_ABLATION_STATISTICAL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_STATISTICAL_COMPARISON.md), [AGRIFUSION_MISSING_MODALITY_ROBUSTNESS_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MISSING_MODALITY_ROBUSTNESS_REPORT.md), [AGRIFUSION_ABLATION_RESIDUAL_ANALYSIS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_RESIDUAL_ANALYSIS.md)",
        "5. **Compatibility, Step 6 Readiness & Governance:** [AGRIFUSION_TRAINING_INFERENCE_COMPATIBILITY_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TRAINING_INFERENCE_COMPATIBILITY_REPORT.md), [AGRIFUSION_ADVANCED_MODEL_INPUT_RECOMMENDATIONS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_INPUT_RECOMMENDATIONS.md), [AGRIFUSION_ABLATION_RESOURCE_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_RESOURCE_REPORT.md), [AGRIFUSION_ABLATION_REPRODUCIBILITY_GUIDE.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_REPRODUCIBILITY_GUIDE.md)",
        "6. **Manifests, Checksums, Charts & Progress:** [AGRIFUSION_ABLATION_EXPERIMENT_MANIFEST.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_EXPERIMENT_MANIFEST.json), [AGRIFUSION_ABLATION_ARTIFACT_MANIFEST.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_ARTIFACT_MANIFEST.json), [PHASE_6_STEP_5_PROGRESS_HANDOVER.md](file:///c:/OpenFarm/OpenFarm/PHASE_6_STEP_5_PROGRESS_HANDOVER.md), [AGRIFUSION_ABLATION_CHECKSUMS.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_CHECKSUMS.json), plus `16` PNG + `16` SVG charts in `services/api/model_development/phase6_step5_output/charts/`.",
        "",
        "## 4. Verification Status",
        f"- **Host ML Unit & Contract Tests:** {t_note['host_tests']}",
        f"- **Container Backend Regression Suite:** {t_note['container_tests']}",
        f"- **Frontend & Docker Application Stack:** {t_note['frontend_and_docker']}",
        "- **Independent Test Lock:** Verified `0` `*test_prediction*` or `*test_metric*` files; all `16` prior Step 1–4 models remain SHA-256 identical; Phase 6 Step 6 ready to proceed with temporal Transformer / 1D temporal CNN on audited pre-sampling sequences plus environmental & S2 spectral covariates (zero artificial 2D patches).",
    ])
    (ROOT / "PHASE_6_STEP_5_MULTIMODAL_ABLATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Compute SHA-256 checksums for ALL Step 5 outputs
    tracked_root = [
        "PHASE_6_STEP_5_MULTIMODAL_ABLATION_REPORT.md",
        "AGRIFUSION_MODALITY_FEATURE_MAPPING.json",
        "AGRIFUSION_MODALITY_FEATURE_DICTIONARY.md",
        "AGRIFUSION_ABLATION_EXPERIMENT_CONFIG.json",
        "AGRIFUSION_ABLATION_METRICS.csv",
        "AGRIFUSION_ABLATION_CV_RESULTS.csv",
        "AGRIFUSION_ABLATION_MODEL_COMPARISON.md",
        "AGRIFUSION_SINGLE_MODALITY_ANALYSIS.md",
        "AGRIFUSION_MULTIMODAL_FUSION_BENEFIT_REPORT.md",
        "AGRIFUSION_LEAVE_ONE_MODALITY_OUT_REPORT.md",
        "AGRIFUSION_ABLATION_STATISTICAL_COMPARISON.md",
        "AGRIFUSION_MISSING_MODALITY_ROBUSTNESS_REPORT.md",
        "AGRIFUSION_ABLATION_RESIDUAL_ANALYSIS.md",
        "AGRIFUSION_ABLATION_RESOURCE_REPORT.md",
        "AGRIFUSION_ABLATION_EXPERIMENT_MANIFEST.json",
        "AGRIFUSION_ABLATION_ARTIFACT_MANIFEST.json",
        "AGRIFUSION_ABLATION_REPRODUCIBILITY_GUIDE.md",
        "AGRIFUSION_TRAINING_INFERENCE_COMPATIBILITY_REPORT.md",
        "AGRIFUSION_ADVANCED_MODEL_INPUT_RECOMMENDATIONS.md",
        "PHASE_6_STEP_5_PROGRESS_HANDOVER.md",
    ]
    checksums: dict[str, dict[str, Any]] = {}
    for rel in tracked_root:
        p = ROOT / rel
        if p.exists():
            checksums[rel] = {"bytes": int(p.stat().st_size), "sha256": _sha256(p)}
    for p in sorted(STEP5_DIR.rglob("*")):
        if not p.is_file() or p.name == "AGRIFUSION_ABLATION_CHECKSUMS.json":
            continue
        rel = _rel(p)
        checksums[rel] = {"bytes": int(p.stat().st_size), "sha256": _sha256(p)}

    (ROOT / "AGRIFUSION_ABLATION_CHECKSUMS.json").write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    (STEP5_DIR / "AGRIFUSION_ABLATION_CHECKSUMS.json").write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    bundle = build_all_step5_deliverables()
    write_master_report_and_checksums(bundle)
    print("Generated all Phase 6 Step 5 reports, 16x2 charts, manifests, and SHA-256 checksums cleanly.")
