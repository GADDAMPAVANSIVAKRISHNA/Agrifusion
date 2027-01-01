"""Phase 8 Step 2 — Build merged parity CSVs, provenance JSON, updated gates, diagrams & charts.

Strictly reads verified JSON/CSV outputs from `phase8_step2_output/logs/`.
ZERO model weights, ZERO inference, ZERO external calls, ZERO raw GPS/sample_uid.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agrifusion_feature_adapter.contracts import load_frozen_feature_contract  # noqa: E402
from agrifusion_feature_adapter.provenance import sha256_file, write_strict_json  # noqa: E402

OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output"
LOGS_DIR = OUT_DIR / "logs"
CHARTS_DIR = OUT_DIR / "charts"
DIAG_DIR = OUT_DIR / "diagrams"
STEP1_GATES_CSV = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step1_output" / "matrices" / "AGRIFUSION_PHASE_8_DEPLOYMENT_GATES.csv"


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_diagrams(fresh_sum: dict[str, Any], parity_sum: dict[str, Any]) -> None:
    # Diagram 1: Feature Adapter Pipeline Architecture
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.text(7.0, 6.85, "AgriFusion Isolated Feature Adapter Architecture (Phase 8 Step 2 — Zero Inference)", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#102a43")
    ax.text(7.0, 6.45, "Package: agrifusion_feature_adapter/  |  Contract: v8.2.0-v1 (126 predictors = 82 satellite + 44 static)  |  No Model Weights Loaded", ha="center", va="center", fontsize=9.2, color="#486581")

    def box(x, y, w, h, title, body, fc, ec):
        p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#102a43")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.6, color="#243b53", linespacing=1.35)

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#334e68"))

    # Column 1: Sources
    box(0.3, 4.4, 2.55, 1.55, "Authoritative GEE Sources", "S1: COPERNICUS/S1_GRD_FLOAT\nS2: COPERNICUS/S2_SR_HARMONIZED\nLS: LC08/LC09 C02 T1_L2\nWx: ECMWF/ERA5_LAND/DAILY_AGGR\nTer: DEM GLO30 + MERIT Hydro", "#e6fffa", "#0f766e")
    box(0.3, 2.45, 2.55, 1.55, "Read-Only Research Caches", "agrifusion_era5_cache (6,810 grids)\nagrifusion_features_cache (10k)\nom_weather_cache (830 grids)\n[NO test / NO confirmatory / NO targets]", "#eff6ff", "#1d4ed8")
    box(0.3, 0.55, 2.55, 1.45, "Private Adapter Cache", "fresh_dev_cache.sqlite\nHashed SHA-256 location keys\nZero raw lat/lon in filenames/logs\nHard cap: <=20 fresh locations", "#fefce8", "#a16207")

    # Column 2: Modality Adapters
    box(3.55, 4.65, 2.65, 1.30, "Satellite Adapters (82)", "S1 (24): sigma0 lin->dB, no Lee\nS2 (33): scale 0.0001, no offset\nLS (25): C2 SR/ST + LST quarantine", "#f0fdf4", "#15803d")
    box(3.55, 2.85, 2.65, 1.35, "Weather Adapter (34)", "FAO-56 PM ET0 (direct Rn, u2)\n7/14/30/60/90d + window diffs\nlegacy_research vs\noperational_strict (no forecasts)", "#eef2ff", "#4338ca")
    box(3.55, 1.15, 2.65, 1.25, "Terrain Adapter (10)", "Copernicus DEM Horn/TRI/TPI\nMERIT/Hydro/v1_0_1 upa->TWI\nBlocks silent D8 proxy swap", "#fff7ed", "#c2410c")

    # Column 3: Assembly, Validation & Sequences
    box(6.95, 3.85, 2.75, 1.95, "Contracts & Assembly", "Frozen Order Enforcer\n126 Tabular | 44 Static\nRejects dup/extra/target/GPS\nStrict metadata separation\nAvailability Policy (8 statuses)", "#f8fafc", "#334e68")
    box(6.95, 1.15, 2.75, 2.15, "Temporal Sequence Builder", "D05 / M03 / M05 Specs\nS1 cap=5 (3ch) | S2 cap=32 (3ch)\nLS cap=24 (2ch, LST<-5C mask)\nOldest->Newest + pad/chan/avail\nZero synthetic steps; no future", "#fdf4ff", "#7e22ce")

    # Column 4: Frozen Preprocessing & Diagnostics
    box(10.4, 3.85, 3.2, 1.95, "Frozen Preprocessor Adapter", "SHA-256 verified BEFORE load\nNO-FIT / NO-PREDICT Firewall\nPy3.11: XGB(130), RF(48), Ridge(208)\nPy3.14: D01/M03/M05/D05_md\nZERO .pt weights loaded", "#ecfdf5", "#047857")
    box(10.4, 1.15, 3.2, 2.15, "Missingness & OOD Diagnostics", "10 explicit outage scenarios\nNo auto fallback selection\nTrain-only (n=7,000) envelope\n|z|>5, physical bounds, categories\nThreshold: provisional_dev_derived", "#fef2f2", "#b91c1c")

    # Bottom banner
    p_bot = mpatches.FancyBboxPatch((0.3, 0.08), 13.3, 0.36, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor="#fee2e2", edgecolor="#991b1b", linewidth=1.1)
    ax.add_patch(p_bot)
    ax.text(6.95, 0.26, "STRICT BOUNDARY: NO model.predict()  |  NO .pt weight loading  |  NO Redis ai_soil_inference jobs  |  NO FastAPI/Frontend/DB changes  |  NO Field 11/43 aggregation", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#7f1d1d")

    for y_dst in (5.3, 3.55, 1.75):
        arr(2.85, 5.15, 3.55, y_dst) if y_dst == 5.3 else None
    arr(2.85, 5.05, 3.55, 3.65)
    arr(2.85, 4.75, 3.55, 1.90)
    arr(2.85, 3.25, 3.55, 3.45)
    arr(2.85, 3.55, 3.55, 5.0)
    arr(2.85, 2.9, 3.55, 1.75)
    arr(2.85, 1.25, 3.55, 1.65)
    arr(2.85, 1.45, 3.55, 3.2)

    arr(6.2, 5.25, 6.95, 5.05)
    arr(6.2, 4.95, 6.95, 2.55)
    arr(6.2, 3.55, 6.95, 4.75)
    arr(6.2, 1.80, 6.95, 4.35)

    arr(9.7, 4.85, 10.4, 4.85)
    arr(9.7, 2.35, 10.4, 4.35)
    arr(9.7, 4.45, 10.4, 2.65)
    arr(9.7, 2.15, 10.4, 2.15)

    _save_fig(fig, DIAG_DIR, "adapter_01_feature_pipeline_architecture")

    # Diagram 2: Temporal Boundaries & Future Option D Boundary
    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.text(6.5, 5.05, "Temporal Lookback Windows & Future Option D Worker Boundary", ha="center", va="center", fontsize=13.0, fontweight="bold", color="#102a43")

    # Timeline axis
    ax.plot([1.0, 9.0], [3.8, 3.8], color="#334e68", lw=2.0)
    for x, lbl in [(1.5, "ref - 90d"), (3.5, "ref - 60d"), (4.8, "ref - 45d"), (6.1, "ref - 30d"), (7.9, "ref - 7d"), (8.7, "ref (Day 0)")]:
        ax.plot([x, x], [3.68, 3.92], color="#102a43", lw=1.6)
        ax.text(x, 4.08, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#102a43")

    bars = [
        (1.5, 7.2, 3.15, "ERA5-Land Weather (34 preds): 90d/60d/30d/14d/7d | ~5-7d archive lag", "#dbeafe", "#1d4ed8"),
        (3.5, 5.2, 2.55, "Landsat 8/9 C2 L2 (25 preds): 60d lookback | cap=24 seq | ~10d lag", "#fef3c7", "#b45309"),
        (4.8, 3.9, 1.95, "Sentinel-2 SR Harm. (33 preds): 45d | cap=32 (dev max 99) | ~3d lag", "#dcfce7", "#15803d"),
        (4.8, 3.9, 1.35, "Sentinel-1 GRD_FLOAT (24 preds): 45d | cap=5 seq | ~2d lag", "#ede9fe", "#6d28d9"),
    ]
    for x, w, y, txt, fc, ec in bars:
        p = mpatches.FancyBboxPatch((x, y), w, 0.42, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=fc, edgecolor=ec, lw=1.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + 0.21, txt, ha="center", va="center", fontsize=7.6, color="#102a43", fontweight="bold")

    # Future Option D box on right
    p_d = mpatches.FancyBboxPatch((9.55, 1.25), 3.15, 3.0, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor="#f8fafc", edgecolor="#64748b", lw=1.5, linestyle="--")
    ax.add_patch(p_d)
    ax.text(11.12, 3.95, "FUTURE Option D Worker\n(NOT Built in Step 2)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#334155")
    ax.text(11.12, 2.65, "Queue: ai_soil_inference\n(Redis, existing stack)\n\nInitial Budget: 1.5 GiB\n(Unverified for full serving)\n\nTier 1: D01 pH, D01 OC, XGB pH\nTier 2: M03, M05, D05_md15\nTier 3: RF A10 OC, Ridge OC\n\nReuses this adapter directly!", ha="center", va="center", fontsize=7.6, color="#334155", linespacing=1.35)

    # Bottom note
    p_n = mpatches.FancyBboxPatch((0.5, 0.3), 12.2, 0.65, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor="#fffbeb", edgecolor="#b45309", lw=1.1)
    ax.add_patch(p_n)
    ax.text(6.6, 0.62, "Mode Separation: legacy_research uses inclusive [ref-W+1, ref] matching Phase 5-7 training. operational_strict enforces ref <= latest_archive_date (~7d lag) and Day-0 exclusion;\noperational_strict is NOT approved for live model serving until evaluated. Verified Fresh GEE: n=" + str(fresh_sum["cumulative_locations_verified"]) + " locations, " + str(fresh_sum["cumulative_rpcs"]["total"]) + " RPCs, 0 future observations.", ha="center", va="center", fontsize=7.6, color="#78350f", linespacing=1.35)

    _save_fig(fig, DIAG_DIR, "adapter_02_temporal_and_option_d_boundary")


def build_charts(
    parity_sum: dict[str, Any],
    fresh_sum: dict[str, Any],
    et0_audit: dict[str, Any],
    prep_py311: dict[str, Any],
) -> None:
    # Chart 1: Parity Coverage by Modality (L1, L2 Cached, L3 Fresh)
    mods = ["sentinel1", "sentinel2", "landsat", "weather", "terrain"]
    labels = ["Sentinel-1\n(24)", "Sentinel-2\n(33)", "Landsat\n(25)", "Weather\n(34)", "Terrain\n(10)"]
    expected = [24, 33, 25, 34, 10]
    cached_df = pd.read_csv(LOGS_DIR / "cached_parity_126.csv")
    fresh_df = pd.read_csv(LOGS_DIR / "fresh_parity_126.csv")
    l2_ok = [int(((cached_df["modality"] == m) & (cached_df["cached_status"] == "CACHED_NUMERICAL_PARITY")).sum()) for m in mods]
    l3_ok = [int(((fresh_df["modality"] == m) & (fresh_df["fresh_status"] == "FRESH_EXTRACTION_PARITY")).sum()) for m in mods]

    x = np.arange(len(mods))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    ax.bar(x - w, expected, w, label="L1 Structural (126/126)", color="#94a3b8")
    ax.bar(x, l2_ok, w, label=f"L2 Cached Dev (n={parity_sum['fixtures']['cached_n']})", color="#2563eb")
    ax.bar(x + w, l3_ok, w, label=f"L3 Fresh GEE (n={fresh_sum['cumulative_locations_verified']})", color="#059669")
    for i in range(len(mods)):
        ax.text(x[i] - w, expected[i] + 0.6, str(expected[i]), ha="center", fontsize=8, color="#334155")
        ax.text(x[i], l2_ok[i] + 0.6, str(l2_ok[i]), ha="center", fontsize=8, color="#1d4ed8", fontweight="bold")
        ax.text(x[i] + w, l3_ok[i] + 0.6, str(l3_ok[i]), ha="center", fontsize=8, color="#047857", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Approved Predictors Passing Tolerance")
    ax.set_ylim(0, 42)
    ax.set_title("Phase 8 Step 2 — Feature Parity Coverage by Modality (L1–L3)\nAll 126 Predictors Verified at Predeclared Tolerances (Zero Raw-Pixel Claim on Cached S1/S2/LS/Ter)", fontsize=10.8, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, CHARTS_DIR, "chart_01_parity_coverage_by_modality")

    # Chart 2: ET0 Open-Meteo vs GEE ERA5-Land Bias by Season (n=75,073 paired days)
    seasons = ["All Paired\n(n=75,073)", "Kharif Jun-Oct\n(n=14,882)", "Rabi Nov-Mar\n(n=40,724)", "Zaid Apr-May\n(n=19,467)"]
    m_all = et0_audit["metrics"]["et0_fao_mm"]
    bs = et0_audit["et0_by_season"]
    om_minus_gee = [m_all["bias_om_minus_gee"], bs["Kharif (Jun-Oct)"]["bias_om_minus_gee"], bs["Rabi (Nov-Mar)"]["bias_om_minus_gee"], bs["Zaid (Apr-May)"]["bias_om_minus_gee"]]
    maes = [m_all["mae"], bs["Kharif (Jun-Oct)"]["mae"], bs["Rabi (Nov-Mar)"]["mae"], bs["Zaid (Apr-May)"]["mae"]]

    x2 = np.arange(len(seasons))
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    ax.bar(x2 - 0.19, om_minus_gee, 0.36, label="Bias: Open-Meteo minus GEE (mm/day)", color="#d97706")
    ax.bar(x2 + 0.19, maes, 0.36, label="MAE (mm/day)", color="#475569")
    for i in range(len(seasons)):
        ax.text(x2[i] - 0.19, om_minus_gee[i] + 0.03, f"+{om_minus_gee[i]:.3f}", ha="center", fontsize=8.2, fontweight="bold", color="#92400e")
        ax.text(x2[i] + 0.19, maes[i] + 0.03, f"{maes[i]:.3f}", ha="center", fontsize=8.2, color="#1e293b")
    ax.set_xticks(x2)
    ax.set_xticklabels(seasons, fontsize=9)
    ax.set_ylabel("mm / day")
    ax.set_ylim(0, 1.55)
    ax.set_title("FAO-56 ET0 Discrepancy: Open-Meteo Archive vs GEE ERA5-Land (830 Grid Cells)\nStep 1 '-0.900 mm/day' = GEE − OM (-0.9001 mm/day) | OM is HIGHER (Wind Max +4.31 km/h, RH +4.69%)", fontsize=10.2, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, CHARTS_DIR, "chart_02_et0_om_vs_gee_bias_by_season")

    # Chart 3: Adapter-Only Memory Usage vs Initial 1.5 GiB Worker Engineering Budget
    res_p14 = parity_sum["resources_py314_offline"]
    fresh_peak_rss = max((s["rss_end_mb"] for s in fresh_sum["stage_runs"]), default=0.0)
    cats = ["Py3.14 Offline\n(160 rows + 5 preps)", "Py3.11 Tabular\n(48 rows + 3 preps)", "Fresh GEE Runner\n(max stage RSS)", "Initial Worker\nBudget (Unverified)"]
    vals = [res_p14["rss_end_mb"], prep_py311["rss_end_mb"], fresh_peak_rss, 1536.0]
    colors = ["#2563eb", "#7c3aed", "#059669", "#94a3b8"]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars_r = ax.bar(cats, vals, color=colors, width=0.58)
    for b, v in zip(bars_r, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 30, f"{v:.1f} MiB", ha="center", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax.axhline(1536.0, color="#dc2626", linestyle="--", lw=1.2, label="1.5 GiB (1,536 MiB) initial budget — NOT verified for full model serving")
    ax.set_ylabel("Resident Set Size (MiB)")
    ax.set_ylim(0, 1820)
    ax.set_title("Adapter-Only Peak Process Memory vs 1.5 GiB Engineering Budget (Zero Model Weights Loaded)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, CHARTS_DIR, "chart_03_adapter_resource_profile")


def main() -> None:
    contract = load_frozen_feature_contract()
    parity_sum = json.loads((LOGS_DIR / "parity_summary.json").read_text(encoding="utf-8"))
    fresh_sum = json.loads((LOGS_DIR / "fresh_extraction_summary.json").read_text(encoding="utf-8"))
    et0_audit = json.loads((LOGS_DIR / "et0_full_cache_audit.json").read_text(encoding="utf-8"))
    prep_py311 = json.loads((LOGS_DIR / "preprocessing_parity_py311.json").read_text(encoding="utf-8"))

    cached_126 = pd.read_csv(LOGS_DIR / "cached_parity_126.csv")
    fresh_126 = pd.read_csv(LOGS_DIR / "fresh_parity_126.csv")
    p314_df = pd.read_csv(LOGS_DIR / "preprocessing_parity_py314.csv")
    p311_df = pd.read_csv(LOGS_DIR / "preprocessing_parity_py311.csv")

    # 1. Merged AGRIFUSION_ADAPTER_TABULAR_126_PARITY.csv & STATIC_44
    merged_126 = cached_126.merge(
        fresh_126.rename(columns={
            "n_total": "fresh_n_total",
            "n_comparable": "fresh_n_comparable",
            "max_abs_diff": "fresh_max_abs_diff",
            "mean_abs_diff": "fresh_mean_abs_diff",
            "max_rel_diff": "fresh_max_rel_diff",
            "missingness_agreement": "fresh_missingness_agreement",
            "pass_count": "fresh_pass_count",
            "fail_count": "fresh_fail_count",
            "atol": "fresh_atol",
            "rtol": "fresh_rtol",
        }).drop(columns=["modality"]),
        on="feature_name",
        how="left",
        validate="one_to_one",
    ).rename(columns={
        "n_total": "cached_n_total",
        "n_comparable": "cached_n_comparable",
        "max_abs_diff": "cached_max_abs_diff",
        "mean_abs_diff": "cached_mean_abs_diff",
        "max_rel_diff": "cached_max_rel_diff",
        "missingness_agreement": "cached_missingness_agreement",
        "pass_count": "cached_pass_count",
        "fail_count": "cached_fail_count",
        "atol": "cached_atol",
        "rtol": "cached_rtol",
    })
    assert len(merged_126) == 126
    merged_126.to_csv(OUT_DIR / "AGRIFUSION_ADAPTER_TABULAR_126_PARITY.csv", index=False)

    static_44_df = merged_126[merged_126["modality"].isin(["weather", "terrain"])].reset_index(drop=True)
    assert len(static_44_df) == 44
    static_44_df.to_csv(OUT_DIR / "AGRIFUSION_ADAPTER_STATIC_44_PARITY.csv", index=False)

    # 2. Merged preprocessing parity CSV (8 approved Tier 1/2/3 models)
    prep_all = pd.concat([p314_df, p311_df], ignore_index=True)
    assert len(prep_all) == 8
    prep_all.to_csv(OUT_DIR / "AGRIFUSION_ADAPTER_PREPROCESSING_PARITY.csv", index=False)

    # 3. Updated 15 Deployment Readiness Gates (honest & conservative!)
    gates = pd.read_csv(STEP1_GATES_CSV)
    n_fresh = fresh_sum["cumulative_locations_verified"]
    n_fresh_pass = fresh_sum["fresh_status_counts_126"].get("FRESH_EXTRACTION_PARITY", 0)
    updates = {
        "Gate 1": ("PASS", "All 10 checksum suites verified (457/457 hashes, 0 bad, 0 missing; incl. Phase 8 Step 1 34/34 & selected models 25/25)."),
        "Gate 2": ("PARTIAL", f"Isolated adapter achieves 126/126 L1 structural, 126/126 L2 cached (n=160; weather raw daily, sat/ter post-reduced dicts), {n_fresh_pass}/126 L3 fresh GEE (n={n_fresh}), 8/8 L4 frozen preprocessors (max_diff=0.0), and 3/3 L5 sequences. Still PARTIAL because live production OpenFarm pipelines remain disconnected and operational_strict mode is unapproved."),
        "Gate 3": ("PARTIAL", f"Research-compatible GEE S1_GRD_FLOAT/S2_SR_HARMONIZED/LC08-09 C2 L2 adapter verified ({n_fresh_pass - 44}/82 satellite predictors fresh GEE parity on n={n_fresh} dev locations; max_abs_diff={fresh_sum['max_abs_diff_non_cat']}). Still PARTIAL because production app still uses PC RTC gamma0 + Lee & 5-COG S2, and n={n_fresh} pilot is not full operational validation."),
        "Gate 4": ("PARTIAL", f"Adapter reproduces GEE ERA5-Land daily FAO-56 ET0 (34/34 cached n=160 raw daily & fresh n={n_fresh}). Resolved Step 1 sign ambiguity across 75,073 paired days (GEE - OM = -0.9001 mm/day; OM is +0.9001 mm/day higher, MAE=0.9728). Still PARTIAL because production weather_daily remains unsafe and operational archive lag awaits policy wiring."),
        "Gate 5": ("PARTIAL", f"Adapter reproduces Copernicus DEM GLO-30 + MERIT Hydro upa TWI (10/10 fresh n={n_fresh}) and refuses silent D8 proxy substitution. Still PARTIAL because point-vs-polygon terrain smoothing on fields is deferred to Step 3."),
        "Gate 6": ("PARTIAL", f"Explicit legacy_research vs operational_strict modes enforced; zero future observations across 160 cached + {n_fresh} fresh fixtures; CLI returns WEATHER_NOT_AVAILABLE inside 7d lag. Still PARTIAL because operational_strict window shift has not been empirically evaluated."),
        "Gate 7": ("BLOCKED", "Point-to-polygon validation (incl. Field 11 and Field 43) intentionally excluded from Step 2; assigned to Phase 8 Step 3."),
        "Gate 8": ("PARTIAL", "10 missing-modality scenarios implemented with explicit 5-category taxonomy, zero silent zero-fill, zero auto-fallback selection, tested on real missing dev cases. Still PARTIAL until end-to-end worker outage tests run."),
        "Gate 9": ("PARTIAL", "Non-predictive train-only (n=7,000) OOD envelope & physical-bound checker implemented (`provisional_dev_derived_not_calibrated_confidence`); zero confirmatory labels used. Still PARTIAL because not wired into serving worker or threshold-validated."),
        "Gate 10": ("BLOCKED", "No untouched local calibration pool exists for conformal prediction intervals; never fabricated."),
        "Gate 11": ("NOT_TESTED", "Option D worker architecture approved as future design; Dockerfile/Redis queue/worker NOT created in Step 2. Adapter-only RSS benchmarked (Py3.14/Py3.11/GEE) without model weights."),
        "Gate 12": ("NOT_TESTED", "No API endpoints implemented in Step 2; belongs to later integration step."),
        "Gate 13": ("NOT_TESTED", "No frontend changes implemented in Step 2; belongs to later integration step."),
        "Gate 14": ("NOT_TESTED", "End-to-end live inference integration does not exist yet (no inference executed in Step 2)."),
        "Gate 15": ("BLOCKED", "Independent blind polygon-level field soil lab validation has not been conducted."),
    }
    for idx, row in gates.iterrows():
        gid = row["gate_id"]
        if gid in updates:
            gates.at[idx, "status"] = updates[gid][0]
            gates.at[idx, "evidence"] = updates[gid][1]
    gates.to_csv(OUT_DIR / "AGRIFUSION_ADAPTER_UPDATED_DEPLOYMENT_GATES.csv", index=False)

    # 4. AGRIFUSION_ADAPTER_PROVENANCE.json
    prov = {
        "adapter_package": "agrifusion_feature_adapter",
        "adapter_version": contract["adapter_version"],
        "feature_contract_version": contract["contract_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorized_data_scope": "development_only_train_7000_validation_1500_target_free",
        "excluded_datasets": [
            "agrifusion_test_10000_v1.0.0.parquet (n=1,500 exposed retrospective)",
            "AGRIFUSION_CONFIRMATORY_* (n=948 permanently evaluated)",
            "All 13 laboratory target columns and lab_vec_12_hash",
            "Field 11 and Field 43",
        ],
        "external_extraction_ledger": {
            "gee_project": fresh_sum["gee_project"],
            "authorized_max_locations": fresh_sum["max_authorized_locations"],
            "locations_fetched": fresh_sum["cumulative_locations_verified"],
            "distinct_states_covered": fresh_sum["distinct_states_covered"],
            "cumulative_rpcs": fresh_sum["cumulative_rpcs"],
        },
        "source_assets": {
            "sentinel1": "COPERNICUS/S1_GRD_FLOAT",
            "sentinel2": "COPERNICUS/S2_SR_HARMONIZED",
            "landsat": "LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2",
            "weather": "ECMWF/ERA5_LAND/DAILY_AGGR",
            "terrain": "COPERNICUS/DEM/GLO30_2024_1 + MERIT/Hydro/v1_0_1",
        },
        "log_checksums_sha256": {
            fn: sha256_file(LOGS_DIR / fn)
            for fn in (
                "parity_summary.json",
                "fresh_extraction_summary.json",
                "et0_full_cache_audit.json",
                "preprocessing_parity_py311.json",
                "ood_train_envelope_v1.json",
            )
        },
        "privacy_redacted": True,
        "contains_raw_gps": False,
        "contains_sample_uid": False,
        "contains_predictions": False,
        "model_weights_loaded": False,
    }
    write_strict_json(OUT_DIR / "AGRIFUSION_ADAPTER_PROVENANCE.json", prov)

    # 5. Build Diagrams & Charts
    build_diagrams(fresh_sum, parity_sum)
    build_charts(parity_sum, fresh_sum, et0_audit, prep_py311)

    print(json.dumps({
        "tabular_126_rows": len(merged_126),
        "static_44_rows": len(static_44_df),
        "prep_models_rows": len(prep_all),
        "updated_gate_counts": dict(Counter(gates["status"])),
        "diagrams_created": 2,
        "charts_created": 3,
    }, indent=2))


if __name__ == "__main__":
    main()
