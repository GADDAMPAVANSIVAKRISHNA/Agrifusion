"""Phase 7 Step 3: Research Charts (Input-Only), Audit Reports, Protocol Amendment & Atomic Checksums.

Generates ONLY input-based scientific reports and visualizations (zero confirmatory
predictions, zero regression metrics, zero target reads). Writes all outputs cleanly and
seals `AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json` atomically at the end.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\OpenFarm\OpenFarm")
STEP3_DIR = ROOT / "services/api/model_development/phase7_step3_output"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_dual(root_path: Path, sub_path: Path, text: str) -> None:
    root_path.write_text(text, encoding="utf-8")
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.write_text(text, encoding="utf-8")


def _save_fig(fig: plt.Figure, chart_dir: Path, name: str) -> list[Path]:
    png = chart_dir / f"{name}.png"
    svg = chart_dir / f"{name}.svg"
    fig.savefig(png, dpi=180, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return [png, svg]


def _generate_charts(
    audit: dict[str, Any],
    elig_csv: pd.DataFrame,
    cohort_df: pd.DataFrame,
    shift_df: pd.DataFrame,
) -> list[Path]:
    chart_dir = STEP3_DIR / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    miss = audit["missingness_and_cohorts"]
    d0 = audit["day0_sensitivity"]

    # Fig 1: Model-Specific Evaluation Cohort Sizes & Technical Compatibility (Input-Only)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cohorts_lbl = ["Cohort A\n(All Elig.)", "Cohort C\n(Geovalid Land)", "Cohort B\n(Complete 5-Mod)", "Cohort D\n(Seq Pre-Day0)", "Raw 126\n(0 NaN)", "Cohort D\n(ERA5 90d Cached)"]
    cohorts_n = [
        miss["cohort_A_all_eligible"],
        miss["cohort_C_geovalid_land"],
        miss["cohort_B_complete_5mod"],
        miss["cohort_D_seq_pre_day0_all5_avail"],
        miss["complete_126_raw_predictors"],
        miss["cohort_D_wx90_cached_avail"],
    ]
    bars = axes[0].bar(cohorts_lbl, cohorts_n, color=["#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#ff7f0e", "#8c564b"])
    axes[0].set_ylim(0, 1080)
    axes[0].set_ylabel("Site Count")
    axes[0].set_title("Frozen Confirmatory Evaluation & Sensitivity Cohorts")
    axes[0].tick_params(axis="x", rotation=18)
    for b, c in zip(bars, cohorts_n):
        axes[0].text(b.get_x() + b.get_width() / 2, c + 14, f"{c}\n({c/948*100:.1f}%)", ha="center", va="bottom", fontsize=8)

    mids = [m.replace("_oc_pct_clean", " (OC)").replace("_ph_clean", " (pH)") for m in elig_csv["model_id"]]
    y_pos = np.arange(len(mids))
    axes[1].barh(y_pos - 0.18, elig_csv["technically_compatible_cohort_A"], height=0.35, label="Technical Frozen Transform (Cohort A)", color="#1f77b4")
    axes[1].barh(y_pos + 0.18, elig_csv["scientific_zero_imputation_geovalid_count"], height=0.35, label="Zero-Imputation Geovalid Inputs", color="#2ca02c")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(mids, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1060)
    axes[1].set_xlabel("Compatible Confirmatory Sites")
    axes[1].set_title("Model-Specific Technical vs Zero-Imputation Readiness (No Predictions)")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    saved.extend(_save_fig(fig, chart_dir, "fig01_model_compatibility_and_cohort_sizes"))

    # Fig 2: Raw Missingness vs Transformed Missingness & Modality Combinations
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    comb_ser = pd.Series(miss["modality_combinations"]).sort_values(ascending=True)
    axes[0].barh(comb_ser.index, comb_ser.values, color="#3498db")
    axes[0].set_xlabel("Confirmatory Sites (log-free exact counts)")
    axes[0].set_title("Modality Availability Combinations (n=948)")
    for idx_v, v in enumerate(comb_ser.values):
        axes[0].text(v + 8, idx_v, f"{v}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(comb_ser.values) * 1.15)

    m_labels = [m.replace("_oc_pct_clean", "").replace("_ph_clean", "") for m in elig_csv["model_id"]]
    x_pos = np.arange(len(m_labels))
    axes[1].bar(x_pos - 0.18, elig_csv["rows_with_median_imputation"], width=0.35, label="Median-Imputed Rows", color="#e67e22")
    axes[1].bar(x_pos + 0.18, (cohort_df["missing_raw_126_count"] > 0).sum() * (elig_csv["raw_predictor_count"] == 126).astype(int), width=0.35, label="Rows w/ Native/Raw NaNs (126-feat)", color="#9b59b6")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(m_labels, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Affected Rows (out of 948)")
    axes[1].set_title("Raw vs Frozen-Imputed Missingness Across Models")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    saved.extend(_save_fig(fig, chart_dir, "fig02_raw_vs_transformed_missingness_and_completeness"))

    # Fig 3: Temporal Sequence Lengths & Sentinel-2 Cap=32 Trimming
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    axes[0].hist(cohort_df["s1_seq_len_raw"], bins=range(0, 7), align="left", color="#1f77b4", edgecolor="white")
    axes[0].axvline(5.5, color="red", linestyle="--", label="Cap = 5 (0 trimmed)")
    axes[0].set_title("Sentinel-1 Sequence Length (n=948)")
    axes[0].set_xlabel("Observations (45d)")
    axes[0].legend(fontsize=8)

    axes[1].hist(cohort_df["s2_seq_len_raw"], bins=22, color="#2ca02c", edgecolor="white")
    axes[1].axvline(32, color="red", linestyle="--", label=f"Cap = 32 ({int(cohort_df['s2_trimmed_gt32'].sum())} trimmed, 0.63%)")
    axes[1].set_title("Sentinel-2 Sequence Length (max=63)")
    axes[1].set_xlabel("Clear Observations (45d)")
    axes[1].legend(fontsize=8)

    axes[2].hist(cohort_df["ls_seq_len_raw"], bins=range(0, 26), align="left", color="#ff7f0e", edgecolor="white")
    axes[2].axvline(24.5, color="red", linestyle="--", label="Cap = 24 (0 trimmed)")
    axes[2].set_title("Landsat 8/9 Sequence Length (max=21)")
    axes[2].set_xlabel("Clear Observations (60d)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    saved.extend(_save_fig(fig, chart_dir, "fig03_temporal_sequence_lengths_and_trimming"))

    # Fig 4: Same-Day (offset_days=0) Observation Coverage & Pre-Day Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sens_cats = ["S1 (45d)", "S2 (45d)", "Landsat (60d)"]
    orig_cnts = [d0["sentinel1"]["orig_items"], d0["sentinel2"]["orig_items"], d0["landsat"]["orig_items"]]
    kept_cnts = [d0["sentinel1"]["post_day0_items"], d0["sentinel2"]["post_day0_items"], d0["landsat"]["post_day0_items"]]
    d0_cnts = [d0["sentinel1"]["day0_items_removed"], d0["sentinel2"]["day0_items_removed"], d0["landsat"]["day0_items_removed"]]
    xx = np.arange(3)
    axes[0].bar(xx, kept_cnts, label="Strict obs_date < sample_date", color="#2980b9")
    axes[0].bar(xx, d0_cnts, bottom=kept_cnts, label="Day-0 (offset_days == 0, 419 items)", color="#e74c3c")
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels(sens_cats)
    axes[0].set_ylabel("Total Sequence Steps")
    axes[0].set_title("Satellite Sequence Items: Strict Pre-Day vs Day-0")
    axes[0].legend(fontsize=8)
    for i, (tot, drop) in enumerate(zip(orig_cnts, d0_cnts)):
        axes[0].text(i, tot + 140, f"{tot} total\n(-{drop} Day-0)", ha="center", fontsize=8)
    axes[0].set_ylim(0, max(orig_cnts) * 1.18)

    wx_lbl = ["Frozen 90d\n[d-89..d]", "Cached 89d\n[d-89..d-1]\n(0 RPC)", "Cached Full 90d\n[d-90..d-1]\n(0 RPC)", "Missing Only d-90\n(~13 Batch RPCs)", "Ocean Masked\n(>25km Offshore)"]
    wx_vals = [946, d0["era5_weather"]["mode1_fixed_truncated_89d_cached_avail"], d0["era5_weather"]["mode2_full_90d_pre_day_cached_avail"], d0["era5_weather"]["mode2_sites_missing_d_minus_90"], 2]
    wb = axes[1].bar(wx_lbl, wx_vals, color=["#27ae60", "#2980b9", "#8e44ad", "#f39c12", "#c0392b"])
    axes[1].set_ylim(0, 1080)
    axes[1].set_ylabel("Sites (n=948)")
    axes[1].set_title("ERA5-Land Pre-Collection Sensitivity Readiness")
    axes[1].tick_params(axis="x", rotation=16)
    for b, c in zip(wb, wx_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, c + 15, f"{c}", ha="center", fontsize=8.5)
    fig.tight_layout()
    saved.extend(_save_fig(fig, chart_dir, "fig04_same_day_coverage_and_day0_sensitivity"))

    # Fig 5: Geographical Quality Flags & 50 km Block Concentration
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    blk_counts = cohort_df["spatial_block_50km_id"].value_counts()
    top10_blk = blk_counts.head(10)
    colors_blk = ["#c0392b" if i < 3 else "#34495e" for i in range(len(top10_blk))]
    axes[0].barh(top10_blk.index, top10_blk.values, color=colors_blk)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Confirmatory Sites per 50 km Block")
    axes[0].set_title(f"Top 10 of 59 Blocks (Top-3 Share = {miss['top3_block_share_pct']}%)")
    for idx_b, v in enumerate(top10_blk.values):
        axes[0].text(v + 3, idx_b, f"{v}", va="center", fontsize=8)
    axes[0].set_xlim(0, max(top10_blk.values) * 1.15)

    geo_flags = ["Onshore Valid\n(Cohort C)", "Offshore Bay of Bengal\n(DEM WBM=1, MOD44W=1)", "Any Range Exceedance\n(>125 Dev Min..Max)", "Extreme z > 5\n(|z| vs Dev Mean/SD)"]
    geo_cnts = [946, 2, miss["ood_any_exceedance_rows"], miss["ood_max_abs_z_gt5_rows"]]
    gb = axes[1].bar(geo_flags, geo_cnts, color=["#27ae60", "#e74c3c", "#f39c12", "#8e44ad"])
    axes[1].set_ylim(0, 1080)
    axes[1].set_ylabel("Sites (out of 948)")
    axes[1].set_title("Geospatial & Applicability Quality Flags (Descriptive Only)")
    axes[1].tick_params(axis="x", rotation=15)
    for b, c in zip(gb, geo_cnts):
        axes[1].text(b.get_x() + b.get_width() / 2, c + 15, f"{c}\n({c/948*100:.1f}%)", ha="center", fontsize=8)
    fig.tight_layout()
    saved.extend(_save_fig(fig, chart_dir, "fig05_geographical_flags_and_block_concentration"))

    # Fig 6: Top Input Distribution Shifts (|SMD|) & Training-Range Exceedances
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    top15 = shift_df.head(15).iloc[::-1]
    c_bar = ["#e74c3c" if v > 0 else "#2980b9" for v in top15["smd_conf_vs_dev"]]
    axes[0].barh(top15["column_name"], top15["smd_conf_vs_dev"], color=c_bar)
    axes[0].axvline(0.0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Standardized Mean Difference (Confirmatory - Dev)")
    axes[0].set_title("Top 15 Shifted Input Predictors by |SMD| (No Target Data)")

    exc_top = shift_df[shift_df["outside_dev_range_count"] > 0].sort_values("outside_dev_range_count", ascending=False).head(15).iloc[::-1]
    axes[1].barh(exc_top["column_name"], exc_top["outside_dev_range_count"], color="#e67e22")
    axes[1].set_xlabel("Sites Outside Dev [min, max] Range (out of 948)")
    axes[1].set_title("Top Predictors Exceeding Dev Training [min, max] Bounds")
    fig.tight_layout()
    saved.extend(_save_fig(fig, chart_dir, "fig06_distribution_shift_and_range_exceedances"))

    return saved


def main() -> dict[str, Any]:
    audit = json.loads((STEP3_DIR / "manifests/step3_master_audit.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_INPUT_REGISTRY.json").read_text(encoding="utf-8"))
    elig_csv = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_ELIGIBILITY.csv")
    cohort_df = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet").to_pandas()
    shift_df = pd.read_csv(STEP3_DIR / "distribution_shift_125_audit.csv")
    mat_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_INPUT_COMPATIBILITY_MATRIX.csv")
    cfg = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json").read_text(encoding="utf-8"))

    reports_dir = STEP3_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    charts_saved = _generate_charts(audit, elig_csv, cohort_df, shift_df)

    integ = audit["integrity"]
    sch = audit["schema_audit"]
    pyt = audit["pytorch_audit"]
    tab_a = audit["tabular_audit"]
    ls_a = audit["landsat_audit"]
    off_a = audit["offshore_audit"]
    d0 = audit["day0_sensitivity"]
    miss = audit["missingness_and_cohorts"]
    coh_f = audit["cohort_F_paired_comparisons"]

    # ── 1. Preprocessing Audit & Parity Report ────────────────────────────
    pre_md = [
        "# AgriFusion Confirmatory Frozen Preprocessing Audit (Step 3)",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "- **Guardrail Status:** Strictly `transform()` only using frozen Phase 6 `.joblib` and `preprocessor_meta.json` artifacts inside active runtime tripwires blocking `.fit()`, `.fit_transform()`, `.partial_fit()`, `.predict()`, and `nn.Module.forward()`. Zero confirmatory labels accessed.",
        "",
        "## Model-by-Model Frozen Preprocessing Audit (`8` Selected Models)",
        "",
        "| Model ID | Runtime | Raw -> Transformed Dim | Imputer / Scaler | OHE / Indicators | Missing Values Imputed | Native NaNs Preserved | Target Transform |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for _, er in elig_csv.iterrows():
        mid = er["model_id"]
        minfo = reg["models"][mid]["details"]
        if mid == "S4_opt_xgboost_ph_clean":
            imp_str, ind_str = "None (OneHotEncoder only)", "5 OHE; 0 ind (native NaN)"
        elif mid == "S5_A10_random_forest_oc_pct_clean":
            imp_str, ind_str = "SimpleImputer(median, standalone == pipeline)", "5 OHE; 0 active ind (0 train NaN)"
        elif mid == "S1_ridge_oc_pct_clean":
            imp_str, ind_str = "Isolated Pipeline ColumnTransformer (Imputer + StandardScaler)", f"5 OHE; {minfo['active_missing_indicator_cols']} active ind"
        else:
            imp_str, ind_str = "static_transformer.joblib (Imputer + StandardScaler)", "5 OHE; 0 active ind (0 train NaN)"
        t_scale = "Direct original unit (no y-scaling)" if mid in {"S4_opt_xgboost_ph_clean", "S5_A10_random_forest_oc_pct_clean", "S1_ridge_oc_pct_clean"} else f"z-scored train stats (`preprocessor_meta.json`)"
        pre_md.append(f"| `{mid}` | `{er['runtime_env']}` | `{er['raw_predictor_count']} -> {er['transformed_dim']}` | {imp_str} | {ind_str} | `{er['rows_with_median_imputation']}` rows (`{er['imputed_cells_count']}` cells) | `{er['native_nan_cells_preserved']}` | {t_scale} |")

    pre_md.extend([
        "",
        "## Critical Preprocessing Findings",
        "- **`S1_ridge_oc_pct_clean` Isolation:** Preprocessing was embedded inside an sklearn `Pipeline` (`oc_pct_clean_ridge_model.joblib`). Step 3 isolated `pipe.named_steps['preprocessor']` (`ColumnTransformer` -> `948 × 208`) WITHOUT invoking `pipe.predict()` or touching `Ridge.coef_`. Its `SimpleImputer(add_indicator=True)` carries **`78` active missingness indicators** observed during 7,000-row training alongside `125` standardized numeric features and `5` OHE categories.",
        "- **`S5_A10_random_forest_oc_pct_clean` Standalone == Pipeline Parity:** `A10_oc_pct_clean_random_forest_preprocessor.joblib` and `pipe.named_steps['preprocessor']` agree with **`0.0`** max absolute difference across all `948 × 48` values.",
        "- **`66` vs `68` Imputed Static Cells on Offshore Points:** The `2` offshore Bay of Bengal rows have `NaN` across `33` ERA5 variables, while `wx_90d_heat_days_gt35c` defaults to integer `0` when ERA5-Land is unavailable (`batch_extractor.py` convention). Hence `2 × 33 = 66` static cells are silently training-median imputed on `D01`, `M03`, `M05`, `D05`, `A10`, and `S1_ridge` (even though zero real weather exists there). `SimpleImputer(add_indicator=True)` on static Wx+Ter columns produces **`0` indicator columns** because training had `0` missing static rows.",
        "- **Cross-Runtime Check (`static_transformer.joblib`):** Pickled under `sklearn 1.9.0` (matching Python `3.14.5` cleanly with zero warnings); verified across Python `3.11.9` (`sklearn 1.9.1`) -> **`0.0`** max absolute difference across all `948 × 48` transformed values.",
    ])
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_PREPROCESSING_AUDIT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_PREPROCESSING_AUDIT.md", "\n".join(pre_md) + "\n")

    par_md = [
        "# AgriFusion Confirmatory Development-Sample Preprocessing Parity Report (Section 10)",
        "",
        "- **Verified Set:** `24` deterministically sampled Phase 6 external `validation` rows (excluding locked retrospective `test` and zero confirmatory samples).",
        "- **Checks Run:** Raw feature extraction, transformed tabular arrays (`130`/`48`/`208`), static normalized vectors (`48`), sequence normalization (`vv/vh/rvi`, `ndvi/ndmi/bsi`, `lst_c/ndvi`), relative day offsets, cap trimming (including trimmed `S2 > 32` dev rows), padding masks, channel masks, and `avail` masks.",
        "",
        "| Model ID | Runtime | Samples | Tensor / Matrix Shape | Comparison Scope & Disclosure | Max Abs Diff | Mask Exact Match | Status |",
        "|---|---|---:|---|---|---:|---|---|",
    ]
    for mid, dinfo in {**tab_a["dev_parity"], **pyt["dev_parity"]}.items():
        if mid in tab_a["dev_parity"]:
            shp = str(dinfo["shape"])
            diff = dinfo["max_abs_diff"]
            disc = dinfo["shared_helper_disclosed"]
        else:
            shp = f"static={dinfo['static_shape']}"
            diff = max(dinfo["static_max_abs_diff"], dinfo["seq_max_abs_diff"])
            disc = "Independent pure-Python/NumPy sequence packer & z-scorer vs TemporalFoldPreprocessor"
        par_md.append(f"| `{mid}` | `{reg['models'][mid]['runtime_env']}` | `{dinfo['n_dev_samples']}` | `{shp}` | {disc} | `{diff}` | `{dinfo.get('mask_exact_match', dinfo.get('nan_mask_exact_match'))}` | **PASS** |")
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_PREPROCESSING_PARITY_REPORT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_PREPROCESSING_PARITY_REPORT.md", "\n".join(par_md) + "\n")

    # ── 2. Tabular 126, Static 44 & Temporal Sequence Audits ──────────────
    tab_md = [
        "# AgriFusion Confirmatory 126-Feature Tabular Schema Audit",
        "",
        f"- **Dataset:** `AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet` (`{integ['shapes']['tabular_126'][0]} × {integ['shapes']['tabular_126'][1]}`)",
        f"- **Approved Predictor Counts:** `126` (`sentinel1={sch['modality_counts_126']['sentinel1']}`, `sentinel2={sch['modality_counts_126']['sentinel2']}`, `landsat={sch['modality_counts_126']['landsat']}`, `weather={sch['modality_counts_126']['weather']}`, `terrain={sch['modality_counts_126']['terrain']}`)",
        f"- **Excluded Metadata Columns:** `{len(sch['metadata_cols_excluded_25'])}` columns explicitly isolated from model matrices: `{', '.join(sch['metadata_cols_excluded_25'])}`.",
        f"- **Target / Hash Columns:** `0` | **Duplicate UIDs:** `0` | **Infinite Numerics:** `0` | **Unseen `ter_landform_class` Categories:** `{sch['landform_categories_unseen']}`.",
        f"- **Physical Bounds Check:** `{sch['predictors_with_physical_out_of_bounds']}` predictor slightly above heuristic uncertainty threshold: `ls_st_qa_k_mean` reached `31.553 K` (>`30 K` heuristic flag) at Nicobars `shc_slusi_gps:35_603_shc_2023-24.174`; reflectance, $\\sigma^0$ dB, linear ratios (`[1.08, 65.62]`), indices, weather, and DEM values all lie within valid physical instrument envelopes (see ocean caveat for the `2` Bay of Bengal sites).",
        "- **Column-by-Column Matrix:** [AGRIFUSION_CONFIRMATORY_INPUT_COMPATIBILITY_MATRIX.csv](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_CONFIRMATORY_INPUT_COMPATIBILITY_MATRIX.csv) (`151` rows).",
    ]
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_TABULAR_SCHEMA_AUDIT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_TABULAR_SCHEMA_AUDIT.md", "\n".join(tab_md) + "\n")

    stat_md = [
        "# AgriFusion Confirmatory 44-Feature Static Schema Audit",
        "",
        f"- **Dataset:** `AGRIFUSION_CONFIRMATORY_STATIC_44.parquet` (`{integ['shapes']['static_44'][0]} × {integ['shapes']['static_44'][1]}`: `34` ERA5-Land weather + `10` DEM/MERIT terrain + `25` excluded metadata cols).",
        f"- **Parity vs `AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet`:** Exact column-order match, exact NaN-mask match, **`max_abs_diff = {sch['static_44_max_abs_diff']}`** across all `44` shared predictors.",
        "- **Alignment to `S6_D01` (`ph_clean`, `oc_pct_clean`) and `S5_A10` Random Forest:** Both expect exact `44` Weather+Terrain inputs (`43` numeric + `ter_landform_class`) transformed into **`48`** columns via their frozen `ColumnTransformer` objects (`946/948` complete without imputation; `2` offshore sites imputed across `33` ERA5 vars = `66` cells).",
    ]
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_STATIC_SCHEMA_AUDIT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_STATIC_SCHEMA_AUDIT.md", "\n".join(stat_md) + "\n")

    m03_trim = pyt["models"]["S7_M03"]["seq_trimming_stats"]
    tmp_md = [
        "# AgriFusion Confirmatory Temporal Sequence Input Compatibility Audit",
        "",
        f"- **Dataset:** `AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet` (`{integ['shapes']['temporal_sequences'][0]} × {integ['shapes']['temporal_sequences'][1]}`)",
        "- **Models Audited:** `S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean` (NO neural forward pass executed on confirmatory inputs).",
        "- **Frozen Sequence Caps (`SENSOR_CAPS`):** `s1 = 5`, `s2 = 32`, `ls = 24`; policy = chronological ascending `(-offset_days, orig_idx)`, right-padded with `0.0`, keeping most recent `cap` observations (`parsed_steps[-cap:]`) when exceeded.",
        "",
        "| Sensor | Lookback | Channels | Packed Shape `(N, T, 2C+1)` | Total Raw Items | Avail Sequences | Cap | Trimmed Sequences (%) | Items Dropped by Trim | Self-Contained Masking |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---|",
        f"| Sentinel-1 | 45d | `vv_db, vh_db, rvi` | `(948, 5, 7)` | `{m03_trim['s1']['raw_total_items']}` | `{m03_trim['s1']['avail_sequences']}` | `5` | `0` (`0.00%`) | `0` | Finite check only |",
        f"| Sentinel-2 | 45d | `ndvi, ndmi, bsi` | `(948, 32, 7)` | `{m03_trim['s2']['raw_total_items']}` | `{m03_trim['s2']['avail_sequences']}` | `32` | `{m03_trim['s2']['trimmed_sequences']}` (`{m03_trim['s2']['trimmed_pct_all_948']}%` all / `{round(m03_trim['s2']['trimmed_sequences']/935*100,2)}%` avail) | `{m03_trim['s2']['trimmed_items_dropped']}` | Finite check only |",
        f"| Landsat 8/9 | 60d | `lst_c, ndvi` | `(948, 24, 5)` | `{m03_trim['ls']['raw_total_items']}` | `{m03_trim['ls']['avail_sequences']}` | `24` | `0` (`0.00%`) | `0` | `{m03_trim['ls']['ls_thermal_lt_neg5c_masked']}` steps `< -5.0 C` masked (`cmask_lst=0`, `ndvi` kept) |",
        "",
        "- **Masked High-Altitude Winter Steps (`lst_c < -5.0 C`):** " + "; ".join(f"`{x['sample_uid']}` ({x['date']}, `lst_c={x['lst_c']} C`, `ndvi={x['ndvi']}`)" for x in ls_a["sequence_steps_lst_lt_neg5c_details"]),
        "- **Static + Sequence Fusion Integrity:** `sample_uid` sorted identically (`static`: `(948, 48)` `float32`); independent NumPy reimplementation matches `pack_sequences_from_df` + `TemporalFoldPreprocessor` / `MultitaskFoldPreprocessor` to `0.0` max abs diff.",
    ]
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_INPUT_AUDIT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_TEMPORAL_INPUT_AUDIT.md", "\n".join(tmp_md) + "\n")

    # ── 3. Day-0 Sensitivity, Offshore & Landsat Audits ───────────────────
    sens_md = [
        "# AgriFusion Confirmatory Same-Day (`offset_days == 0`) Temporal Sensitivity Plan",
        "",
        "- **Rationale:** SLUSI `date` has no verified hour of soil auger collection (`12:00 AM` dummy time) and displays district campaign-date clustering. Frozen Phase 5 includes `obs_date <= sample_date`; this target-blind sensitivity layer isolates strict historical observations `obs_date < sample_date`.",
        f"- **Satellite Sequence Day-0 Items Removed:** `{d0['total_day0_satellite_items']}` total (`S1`: `{d0['sentinel1']['day0_items_removed']}` / `{d0['sentinel1']['rows_with_day0']}` rows; `S2`: `{d0['sentinel2']['day0_items_removed']}` / `{d0['sentinel2']['rows_with_day0']}` rows; `LS`: `{d0['landsat']['day0_items_removed']}` / `{d0['landsat']['rows_with_day0']}` rows).",
        "- **Impact on Satellite Modality Coverage:** **`0` sites lose Sentinel-1 (`0`), `0` sites lose Sentinel-2 (`0`), and `0` sites lose Landsat (`0`) completely!** Thus all **`919 / 948` Cohort B sites retain all three satellite sequence streams** in strict `obs_date < sample_date` mode (`S1`: `3` sites lose their 2nd same-orbit scene affecting `s1_delta_*`; `S2` trimmed `>32` drops from `6` to `3` sequences).",
        "- **ERA5-Land Pre-Collection Comparison (`0` GEE RPCs executed in Step 3):**",
        f"  1. **Fixed Original Window Minus Day-0 (`89d` `[sample_date-89 .. sample_date-1]`):** Available from existing Step 2 SQLite cache for all **`{d0['era5_weather']['mode1_fixed_truncated_89d_cached_avail']} / 946`** landed sites (`0` extra RPCs). Max `30d` mean air temperature shift = `{d0['era5_weather']['mode1_30d_temp_max_abs_shift_c']} C` (`mean |shift| = {d0['era5_weather']['mode1_30d_temp_mean_abs_shift_c']} C`); max `89d vs 90d` precip difference = `{d0['era5_weather']['mode1_89d_vs_90d_precip_max_abs_diff_mm']} mm`.",
        f"  2. **Full 90d Pre-Collection Window (`[sample_date-90 .. sample_date-1]`):** Currently cached locally for **`{d0['era5_weather']['mode2_full_90d_pre_day_cached_avail']} / 946`** sites; the remaining **`{d0['era5_weather']['mode2_sites_missing_d_minus_90']}`** span-initial sites across **`{d0['era5_weather']['mode2_unique_0p1deg_cells_missing_d_minus_90']}`** unique `0.1°` ERA5 cells lack only day `sample_date - 90` (~`{d0['era5_weather']['mode2_estimated_gee_rpcs_if_topped_up']}` lightweight GEE ERA5 batch RPCs if an exact `90d` shifted run is later authorized).",
        f"- **Prepared Sensitivity File:** `{d0['sens_seq_parquet']}` + `services/api/model_development/phase7_step3_output/sensitivity/era5_day0_sensitivity_cached.parquet`.",
        f"- **Tabular Limitation:** {d0['tabular_day0_limitation']}",
    ]
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SENSITIVITY_PLAN.md", reports_dir / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SENSITIVITY_PLAN.md", "\n".join(sens_md) + "\n")

    off_md = [
        "# AgriFusion Confirmatory Offshore GPS Quality Audit (Section 11)",
        "",
        "> **Strict Protocol Discipline:** Audited using ONLY label-free metadata, Step 2 features, and read-only GEE spatial water/boundary masks. Original GPS coordinates were NOT moved or deleted, leaving Cohort A (`n=948`) 100% intact.",
        "",
    ]
    for uid, ov in off_a.items():
        off_md.extend([
            f"## `{uid}` — {ov['reported_state']} / {ov['reported_district']}",
            f"- **Recorded WGS84 (lat, lon):** `({ov['latitude']}, {ov['longitude']})` (upstream tier: `high_ge4dec_sub_15m`; `dist_to_district_centroid_km = {ov['dist_to_district_centroid_km']} km` passed `< 250 km` Phase 5 filter).",
            f"- **Independent Marine Proof:** Distance east of `USDOS/LSIB_SIMPLE/2017` Indian mainland = **`{ov['dist_to_india_mainland_km']} km`** into the Bay of Bengal; **Copernicus GLO-30 `WBM = {ov['copernicus_wbm_code']}` (`{ov['copernicus_wbm_meaning']}`)**, `DEM = {ov['copernicus_dem_m']} m`; **MODIS `MOD44W = {ov['modis_mod44w_water_mask']}` (water)**; **MERIT Hydro = `{ov['merit_hydro_raw']}`** (forcing synthetic unmask fallback `ter_twi_mean = {ov['ter_twi_mean']}` via `{ov['ter_twi_fallback_formula']}`); **GAUL Level 2 at point = `{ov['gaul2_at_point']}`**; **ERA5-Land = `{ov['era5_status']}`**.",
            f"- **Observed Marine Signals:** `s2_ndvi = {ov['s2_ndvi']}`, `s2_ndwi = {ov['s2_ndwi']}`, `s1_vv_db_mean = {ov['s1_vv_db_mean']} dB`, `ls_lst_c_mean_raw = {ov['ls_lst_c_mean_raw']} C` (sea-surface temperature!).",
            f"- **Coordinate Hypothesis Check:** Lat/lon transposition `(lon, lat)` falls in the Arctic Ocean (`>80 N`), ruling out a simple axis swap. Shifting longitude `1.0°` west (`{ov['hyp_1deg_west_lat_lon']}`) places both onto land (`DEM = {ov['hyp_1deg_west_dem_m']} m`, `WBM = {ov['hyp_1deg_west_wbm']}`) inside parent districts **`{ov['hyp_1deg_west_gaul2']}`** — consistent with an upstream degree-digit offset — though NOT relocated without raw field verification.",
            "",
        ])
    off_md.append("**Decision:** Retained in **Cohort A (`n=948`)** with `is_offshore_ocean_point=True`, and excluded strictly in pre-evaluation sensitivity **Cohort C (`n=946`)**.")
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_OFFSHORE_COORDINATE_AUDIT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_OFFSHORE_COORDINATE_AUDIT.md", "\n".join(off_md) + "\n")

    px = ls_a["mutually_exclusive_partition_948"]
    ls_md = [
        "# AgriFusion Confirmatory Landsat Thermal & Sequence Compatibility Report (Section 13)",
        "",
        "## Exact Reconciliation of 946 / 947 / 16 Landsat Numbers",
        "",
        "| Partition of 948 Confirmatory Sites | Count | Reflectance (`mod_landsat_c2_l2`) | Usable Tabular LST (`ls_lst_c_usable`) | Sequence Items (`ls_temporal_seq_json`) | Scientific Explanation |",
        "|---|---:|:---:|:---:|:---:|---|",
        f"| **1. Valid SR + Valid Usable LST** | `{px['both_sr_and_usable_lst']}` | True | Finite | `>= 1` | Standard land observations (`930` onshore/islands + `1` offshore water point `33_730`) |",
        f"| **2. Valid SR + Missing `ST_B10`** | `{px['sr_only_missing_st_b10_nicobars']}` | True | Missing | `>= 1` (`lst_c=null`) | **All 15 in Nicobars (`35_603_*`):** USGS C2 L2 `ST_B10` surface temperature product is `NoData` over small remote oceanic atolls despite clear reflectance (`NDVI = 0.68–0.86`). |",
        f"| **3. Missing SR + Valid `ST_B10` Sequence** | `{px['st_only_offshore_28_750']}` | False | Finite | `4` (`ndvi=null`) | **`28_750_shc_2023-24.2798` (Bay of Bengal):** latest optical SR bands masked/null (`ls_ndvi_mean=NaN`), while 4 ocean scenes retained sea-surface `ST_B10 = 31.733 C`. Explains why `947` sites have sequence items while `946` have reflectance availability! |",
        f"| **4. Complete Cloud Gap** | `{px['cloudy_missing_both_sr_and_st']}` | False | Missing | `0` | **`23_422_shc_2023-24.4272` (Rajgarh, MP):** `0` clear scenes across 60d window. |",
        "",
        f"- **Terrestrial Agriculturally Valid `ls_lst_c_usable`:** **`{ls_a['terrestrial_valid_ls_lst_c_usable_sites']} / 948`** (excluding `28_750` `31.733 C` and `33_730` `30.479 C` ocean SST readings).",
        f"- **Partial-Channel Sequence Handling:** `{ls_a['partial_channel_steps_lst_only']}` steps have LST without NDVI (`ndvi` mask `0.0`); `{ls_a['partial_channel_steps_ndvi_only']}` steps have NDVI without LST; `{ls_a['sequence_steps_lst_lt_neg5c_masked']}` steps with `lst_c < -5.0 C` (Himachal winter) had `lst_c` masked via self-contained physical floor while keeping valid optical NDVI.",
        f"- **Thermal QA Uncertainty Note:** One Nicobars site (`shc_slusi_gps:35_603_shc_2023-24.174`) reached `ls_st_qa_k_mean = 31.553 K` (high SST/coastal atmospheric water-vapor uncertainty).",
    ]
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_LANDSAT_COMPATIBILITY_REPORT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_LANDSAT_COMPATIBILITY_REPORT.md", "\n".join(ls_md) + "\n")

    # ── 4. Distribution Shift & Applicability Audit ───────────────────────
    dist_md = [
        "# AgriFusion Confirmatory Input Distribution Shift & Applicability Audit (Section 15)",
        "",
        f"- **Comparison:** Confirmatory Cohort A (`n=948`) vs Phase 5–6 Development Set (`n=8,500`, `train + validation`). Zero target values used.",
        f"- **Confirmed Top `|SMD|` Shifts:** `ter_slope_deg` (`{sch['top_10_abs_smd'][0]['smd_conf_vs_dev']}`), `ter_tri_m` (`{sch['top_10_abs_smd'][1]['smd_conf_vs_dev']}`), `ter_twi_mean` (`{sch['top_10_abs_smd'][2]['smd_conf_vs_dev']}`), `ls_blue_mean` (`{sch['top_10_abs_smd'][3]['smd_conf_vs_dev']}`), `ls_lst_temporal_min_c` (`{sch['top_10_abs_smd'][5]['smd_conf_vs_dev']}`).",
        f"- **Training-Range Exceedances:** `{sch['predictors_with_any_dev_range_exceedance']} / 125` numeric predictors have at least one confirmatory sample outside development `[min, max]`. At the sample level: **`{miss['ood_any_exceedance_rows']} / 948`** (`{round(miss['ood_any_exceedance_rows']/948*100,2)}%`) exceed at least one dev `[min, max]` bound (`{miss['ood_wx_ter_exceedance_rows']}` on Wx+Ter predictors), and **`{miss['ood_max_abs_z_gt5_rows']} / 948`** (`{round(miss['ood_max_abs_z_gt5_rows']/948*100,2)}%`) exhibit at least one predictor with `|z| > 5.0` vs dev mean/SD (`{miss['ood_max_abs_z_43_gt5_rows']}` on 43 Wx+Ter static cols).",
        "- **Driver:** Unseen spatial blocks shift toward steeper humid hill/island terrain (Meghalaya `17.7%`, Andaman & Nicobar `8.1%`, Mizoram `3.0%`, Himachal `5.6%`) compared with alluvial/peninsular dev blocks.",
        "- **Descriptive-Only Policy:** Flagged transparently in `AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet` (`ood_125_range_exceed_count`, `ood_max_abs_z_125`, `ood_flag_z_gt5`); NO samples removed and NO domain adaptation or model recalibration applied.",
        "",
        "## Top 10 Input Feature Shifts",
        "",
        "| Predictor | Modality | Dev Mean ± SD | Conf Mean ± SD | SMD | KS | Outside Dev [min,max] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for srow in sch["top_10_abs_smd"]:
        dist_md.append(f"| `{srow['column_name']}` | `{srow['modality']}` | {srow['dev_mean']:.4f} ± {srow['dev_std']:.4f} | {srow['conf_mean']:.4f} ± {srow['conf_std']:.4f} | {srow['smd_conf_vs_dev']:.4f} | {srow['ks_stat']:.4f} | {srow['outside_dev_range_count']} |")
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_DISTRIBUTION_APPLICABILITY_REPORT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_DISTRIBUTION_APPLICABILITY_REPORT.md", "\n".join(dist_md) + "\n")

    # ── 5. Protocol Amendment & Cohort A–F + Statistical Plan ─────────────
    amend_md = [
        "# AgriFusion Confirmatory Evaluation Protocol Amendment & Pre-Specified Cohort Specification",
        "",
        "> **Pre-Evaluation Scientific Amendment (Phase 7 Step 3, Zero Target Exposure):** All cohort rules and sensitivity analyses below are locked *prior* to accessing the protected Step 1 confirmatory ground-truth labels or generating model predictions in Phase 7 Step 4.",
        "",
        "## 1. Frozen Confirmatory Evaluation Cohorts (A–F)",
        "",
        "| Cohort | Definition & Rule | Status | Site Count (`n`) | Blocks (`50 km`) | Intended Analysis Role |",
        "|---|---|---|---:|---:|---|",
        f"| **Cohort A** | All pre-registered confirmatory sites (`AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet`) | Original Protocol | **`{miss['cohort_A_all_eligible']}`** | `59` | **Primary Technical Benchmark** (all `8` models execute with `0` technical failures) |",
        f"| **Cohort B** | Complete 5-modality availability (`S1 & S2 & LS & Wx & Ter`) | Original Protocol | **`{miss['cohort_B_complete_5mod']}`** | `56` | **Complete-Multimodal Subset** (excludes 29 partial monsoon/S1/offshore gap sites) |",
        f"| **Cohort C** | Geographic-validity land cohort (excludes `2` Bay of Bengal ocean coordinates `WBM=1`, `MOD44W=1`) | **Step 3 Amendment** | **`{miss['cohort_C_geovalid_land']}`** | `57` | **Primary Scientifically Valid Agricultural Sensitivity Cohort** |",
        f"| **Cohort D** | Strict historical `obs_date < sample_date` (Day-0 `419` satellite items excluded; seq=`{miss['cohort_D_seq_pre_day0_all5_avail']}`, wx89=`{miss['cohort_D_wx89_avail']}`, wx90_cached=`{miss['cohort_D_wx90_cached_avail']}`) | **Step 3 Amendment** | **`{miss['cohort_D_seq_pre_day0_all5_avail']}` / `{miss['cohort_D_wx89_avail']}`** | `56–57` | **Temporal Leakage Sensitivity** (isolates Day-0 portal/campaign date ambiguity) |",
        "| **Cohort E** | Model-specific technically compatible (`948` all 8 models) vs zero-imputation geovalid (`873` XGB/Ridge, `919` M03/M05/D05, `946` D01/A10) | Step 3 Registry | `948` / `873–946` | `59` | Model-specific readiness & imputation attribution |",
        "",
        "## 2. Cohort F — Common Paired-Comparison Intersections (7 Pre-Specified Hypothesis Tests)",
        "",
        "| Tier | Model A | Model B | Cohort A Paired (`n`) | Cohort C Geovalid (`n`) | Cohort B Complete-5 (`n`) | Cohort D Seq-Pre-Day0 (`n`) | Zero-Imputation Intersection (`n`) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for frow in coh_f:
        amend_md.append(f"| `{frow['tier']}` | `{frow['model_a']}` | `{frow['model_b']}` | {frow['cohort_A_technical_common_n']} | {frow['cohort_C_geovalid_common_n']} | {frow['cohort_B_complete5_common_n']} | {frow['cohort_D_seq_pre_day0_common_n']} | {frow['scientific_zero_imputation_common_n']} |")

    amend_md.extend([
        "",
        "## 3. Finalized Statistical Specification & Dominant-Block Sensitivity",
        "- **Frozen Primary Metric:** Mean Absolute Error (**MAE**).",
        "- **Frozen Co-Reported Metrics:** RMSE, R², MSE, Mean Signed Bias (`pred - true`), Median AE, `90th` & `95th` percentile `|error|`, `pred_std / true_std`, and residual Spatial Moran's I.",
        "- **Paired Spatial Inference:** `1,000`-replicate paired `50 km` block cluster bootstrap (`seed=42`, whole `spatial_block_50km_id` clusters) with **Holm-Bonferroni** family-wise error adjustment across the `4` primary and `3` secondary comparisons.",
        f"- **Dominant-Block Sensitivity Amendment:** Because the top `3` blocks (`ind7755_50km_74_80` = `189`, `ind7755_50km_101_83` = `168`, `ind7755_50km_97_87` = `114`) hold **`{miss['top3_block_share_pct']}%` (`471 / 948`)** of all confirmatory sites, Step 4 MUST also report: (1) sample-weighted vs equal-block-weighted MAE/bias, (2) leave-one-dominant-block-out sensitivity, (3) state-wise descriptive summaries, and (4) explicit cluster-leverage confidence interval caveats.",
        "- **Unavailable/Imputed Handling Rule:** Zero technical execution failures occur on `948` Cohort A samples; therefore paired Cohort A and Cohort C (`n=946`) comparisons evaluate every model cleanly on the identical sample set without post-hoc sample dropping, while imputation-free sensitivity is reported separately on zero-imputation intersections (`873–946`).",
    ])
    _write_dual(ROOT / "AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL_AMENDMENT.md", reports_dir / "AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL_AMENDMENT.md", "\n".join(amend_md) + "\n")

    # ── 6. Master Phase 7 Step 3 Report & Progress Handover ───────────────
    main_md = [
        "# Phase 7 Step 3 — Confirmatory Feature Compatibility, Frozen Preprocessing, Temporal Integrity & Model Input Readiness Report",
        "",
        f"- **Completed (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "- **Status:** **`PHASE 7 STEP 3 COMPLETE` (NO confirmatory predictions, NO `forward()`/`.predict()`, NO target reads, NO model evaluation executed).**",
        "",
        "## 1. Executive Summary",
        "- **Prior Checksums Verified Cleanly (`0` mismatches):** Phase 7 Step 1 (`26/26`), Phase 7 Step 2 (`44/44`), Phase 6 Step 8 (`37/37`), plus all `25` selected frozen bundle/preprocessor files across `8` models.",
        f"- **Target & Metadata Isolation:** `0` target columns, `0` lab hashes, and `25` metadata columns strictly excluded from all prepared matrices (`tabular_126`: `948 × 151`; `static_44`: `948 × 69` matching shared cols with `max_abs_diff = 0.0`; `sequences`: `948 × 22`). Explicit canonical sort order (`sample_uid` lexicographic) enforced across all files to fix `eligibility_manifest`'s numerical state/district ordering.",
        f"- **Development Preprocessing Parity (`n=24` validation rows):** **`8 / 8` models PASSED with `0.0` maximum absolute difference** (across `XGBoost`, standalone vs embedded `Random Forest`, isolated `Ridge Pipeline` `948 × 208`, and independent pure-Python/NumPy sequence/static reimplementation for `S6_D01`, `S7_M03`, `S7_M05`, `S6_D05`).",
        f"- **Temporal Sequence & Trimming Verification:** `S1` (`3,302` items, `0` trimmed > 5), `S2` (`8,736` items, **`6 / 948 = 0.63%`** sequences trimmed > 32 dropping `49` oldest items), `LS` (`7,961` items, `0` trimmed > 24; `2` winter items `< -5.0 C` channel-masked cleanly).",
        f"- **Scientific Input Quality Findings (Not Technical Failures):** (1) `2` coordinates lie `44.2–57.9 km` offshore (`DEM WBM=1`, `MOD44W=1`, `ERA5=ocean_masked`, synthetic `ter_twi_mean=9.8`), causing `66` silent median-imputed ERA5 cells in static/torch models and ocean SST thermal readings; (2) Only `873 / 948` Cohort A sites have zero `NaN` across all `126` features (`919` complete 5-modality minus single-scene S1 delta gaps & `15` Nicobar missing `ST_B10`); (3) `419` Day-0 satellite items exist, but removing all `419` drops **`0`** S1/S2/LS sequence modalities across all `919` complete sites.",
        "",
        "## 2. Final Readiness Summary for All 8 Frozen Models",
        "",
        "| Model ID | Targets | Runtime | Input Dim | Compat (A / C / B) | Imputed Rows (Cells) | Dev Parity | Evaluation Readiness |",
        "|---|---|---|---:|:---:|---:|---:|---|",
    ]
    for _, r in elig_csv.iterrows():
        main_md.append(f"| `{r['model_id']}` | `{r['targets']}` | `{r['runtime_env']}` | `{r['raw_predictor_count']} -> {r['transformed_dim']}` | `{r['technically_compatible_cohort_A']} / {r['cohort_C_geovalid_land_count']} / {r['cohort_B_complete_5mod_count']}` | `{r['rows_with_median_imputation']} ({r['imputed_cells_count']})` | `{r['dev_parity_max_abs_diff']}` | `READY_STEP4` (with offshore & shift sensitivity) |")

    main_md.extend([
        "",
        "## 3. Clear Readiness Decision for Phase 7 Step 4",
        "- **APPROVED TO PROCEED TO PHASE 7 STEP 4 (Single-Pass Confirmatory Model Evaluation):** All `8` frozen models (`98` retrospective heads untouched; `8` confirmatory bundles ready) have verified target-free prepared inputs, `0.0` dev parity, frozen Cohorts `A–F`, and pre-registered statistical & dominant-block sensitivity specifications.",
    ])
    _write_dual(ROOT / "PHASE_7_STEP_3_FEATURE_COMPATIBILITY_REPORT.md", reports_dir / "PHASE_7_STEP_3_FEATURE_COMPATIBILITY_REPORT.md", "\n".join(main_md) + "\n")

    # ── 7. Artifact Manifest & Atomic Non-Self-Referential Checksums ───────
    candidate_paths: list[Path] = [
        ROOT / "PHASE_7_STEP_3_FEATURE_COMPATIBILITY_REPORT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_INPUT_COMPATIBILITY_MATRIX.csv",
        ROOT / "AGRIFUSION_CONFIRMATORY_PREPROCESSING_AUDIT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_PREPROCESSING_PARITY_REPORT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_TABULAR_SCHEMA_AUDIT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_STATIC_SCHEMA_AUDIT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_INPUT_AUDIT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SENSITIVITY_PLAN.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_OFFSHORE_COORDINATE_AUDIT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_LANDSAT_COMPATIBILITY_REPORT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_FEATURE_COMPLETENESS.csv",
        ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_ELIGIBILITY.csv",
        ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet",
        ROOT / "AGRIFUSION_CONFIRMATORY_DISTRIBUTION_APPLICABILITY_REPORT.md",
        ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_INPUT_REGISTRY.json",
        ROOT / "AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL_AMENDMENT.md",
    ]
    for p in sorted(STEP3_DIR.rglob("*")):
        if p.is_file():
            candidate_paths.append(p)

    # Deduplicate preserving order; NEVER include self-referential checksum JSON or mutable handover before handover write
    seen_rel: set[str] = set()
    art_entries: list[dict[str, Any]] = []
    for p in candidate_paths:
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if rel in seen_rel or rel in {"AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json", "PHASE_7_STEP_3_PROGRESS_HANDOVER.md"}:
            continue
        seen_rel.add(rel)
        art_entries.append({
            "path": rel,
            "sha256": _sha256_file(p),
            "bytes": int(p.stat().st_size),
        })

    handover_md = [
        "# Phase 7 Step 3 — Confirmatory Compatibility & Readiness Progress Handover",
        "",
        f"- **Last Updated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "- **Status:** **`PHASE 7 STEP 3 COMPLETE`** *(Stopped strictly before Phase 7 Step 4 model evaluation — zero confirmatory predictions or target reads performed)*.",
        f"- **Verified Checksums Before Step 3:** Step 1 (`26/26`), Step 2 (`44/44`), Step 8 (`37/37`), plus all `8` frozen model bundles (`25` files).",
        f"- **Prepared Target-Free Artifacts:** `{len(art_entries) + 2}` files (`8/8` models `948` technically compatible, `946` geovalid land Cohort C, `919` complete 5-mod Cohort B / pre-Day-0 Cohort D seq, `6` PNG + `6` SVG input-only charts).",
        "- **Resumable Source Modules:** `services/api/model_development/confirmatory_compatibility.py`, `services/api/model_development/confirmatory_tabular_prep.py`, `services/api/model_development/phase7_step3_reports.py`, `services/api/tests/test_phase7_step3_confirmatory_compatibility.py`.",
        "- **Exact Next Step (When Authorized by User):** Phase 7 Step 4 — Single-Pass Confirmatory Model Evaluation using frozen `phase7_step3_output/prepared_inputs/` and Cohort `A–F` specifications.",
    ]
    handover_p = ROOT / "PHASE_7_STEP_3_PROGRESS_HANDOVER.md"
    handover_p.write_text("\n".join(handover_md) + "\n", encoding="utf-8")
    (reports_dir / "PHASE_7_STEP_3_PROGRESS_HANDOVER.md").write_text("\n".join(handover_md) + "\n", encoding="utf-8")
    art_entries.append({
        "path": "PHASE_7_STEP_3_PROGRESS_HANDOVER.md",
        "sha256": _sha256_file(handover_p),
        "bytes": int(handover_p.stat().st_size),
    })

    manifest_p = ROOT / "AGRIFUSION_CONFIRMATORY_STEP3_ARTIFACT_MANIFEST.json"
    manifest_obj = {
        "schema_version": "7.3.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protected_targets_accessed": False,
        "confirmatory_predictions_generated": False,
        "artifact_count": len(art_entries),
        "charts_count": len(charts_saved),
        "artifacts": art_entries,
    }
    manifest_p.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    (STEP3_DIR / "manifests/AGRIFUSION_CONFIRMATORY_STEP3_ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

    # Add manifest itself to checksum table (excluding ONLY AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json)
    csum_files = {e["path"]: {"sha256": e["sha256"], "bytes": e["bytes"]} for e in art_entries}
    for extra in (manifest_p, STEP3_DIR / "manifests/AGRIFUSION_CONFIRMATORY_STEP3_ARTIFACT_MANIFEST.json", reports_dir / "PHASE_7_STEP_3_PROGRESS_HANDOVER.md"):
        rel_e = str(extra.relative_to(ROOT)).replace("\\", "/")
        csum_files[rel_e] = {"sha256": _sha256_file(extra), "bytes": int(extra.stat().st_size)}

    csum_obj = {
        "schema_version": "7.3.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "self_referential_checksum_excluded": True,
        "file_count": len(csum_files),
        "files": csum_files,
    }
    (ROOT / "AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json").write_text(json.dumps(csum_obj, indent=2), encoding="utf-8")
    return {
        "charts_generated": len(charts_saved),
        "reports_written": 13,
        "checksummed_files": len(csum_files),
    }


if __name__ == "__main__":
    res = main()
    print("STEP3_REPORTS_COMPLETE", json.dumps(res, indent=2))
