"""Phase 8 Step 4 — Generate research-quality PNG & SVG diagrams and benchmark charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent / "phase8_step4_output"
LOGS_DIR = OUT_DIR / "logs"
CHARTS_DIR = OUT_DIR / "charts"
DIAG_DIR = OUT_DIR / "diagrams"


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    s4 = json.loads((LOGS_DIR / "phase8_step4_summary.json").read_text(encoding="utf-8"))
    par_df = pd.read_csv(OUT_DIR / "AGRIFUSION_INFERENCE_NUMERICAL_PARITY.csv")
    load_df = pd.read_csv(OUT_DIR / "AGRIFUSION_MODEL_LOADING_BENCHMARK.csv")
    lat_df = pd.read_csv(OUT_DIR / "AGRIFUSION_INFERENCE_LATENCY_BENCHMARK.csv")
    mem_df = pd.read_csv(OUT_DIR / "AGRIFUSION_INFERENCE_MEMORY_BENCHMARK.csv")
    gates_df = pd.read_csv(OUT_DIR / "AGRIFUSION_PHASE_8_STEP_4_UPDATED_GATES.csv")

    short = lambda s: s.replace("S4_opt_xgboost_ph_clean", "S4 XGB pH").replace("S6_D01_oc_pct_clean", "D01 OC").replace("S6_D01_ph_clean", "D01 pH").replace("S6_D05_moddrop15_ph_clean", "D05 md15 pH").replace("S5_A10_random_forest_oc_pct_clean", "A10 RF OC").replace("S1_ridge_oc_pct_clean", "S1 Ridge OC").replace("COLOAD_D01_pH_plus_D01_OC", "D01 pH+OC")

    # Diagram 1: Unified Dual-Runtime Inference & Option D Worker Architecture
    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.5); ax.axis("off")
    ax.text(7.0, 6.18, "AgriFusion Unified Multimodal Inference Engine & Option D Prototype (Phase 8 Step 4)", ha="center", va="center", fontsize=12.8, fontweight="bold", color="#102a43")
    ax.text(7.0, 5.82, "Option B Dual Runtime (Py3.14 PyTorch + Py3.11 Tabular Subprocess)  |  8 Frozen Bundles / 10 Heads  |  Offline Experimental Only", ha="center", va="center", fontsize=8.9, color="#486581")

    def box(x, y, w, h, title, body, fc, ec, ls="-"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.4, linestyle=ls))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", fontsize=8.7, fontweight="bold", color="#102a43")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.3, color="#243b53", linespacing=1.3)

    box(0.3, 3.3, 2.35, 2.0, "1. Local Test Queue", "mock:ai_soil_inference\nStrict Job Contract\nIdempotency + Timeout\nRedis Stub: DISABLED", "#eff6ff", "#1d4ed8", "--")
    box(3.1, 3.3, 2.5, 2.0, "2. Feature Adapter (Step 2)", "126 Tabular | 44 Static\nS1(5x7) S2(32x7) LS(24x5)\nNo Inf / Exact Order\nReal Location BBox Check", "#e6fffa", "#0f766e")
    box(6.05, 3.3, 2.45, 2.0, "3. Secure Model Loader", "Registry Lookup Only\nCanonical Path + No Symlink\nSHA-256 Pre-Load Check\nLRU Cache (max_cached=1)", "#fef3c7", "#b45309")
    box(8.95, 4.15, 2.35, 1.35, "4a. Py3.14 PyTorch (5 / 7)", "weights_only=True + strict\neval() + inference_mode()\nD01, M03, M05, D05_md15", "#f0fdf4", "#15803d")
    box(8.95, 2.45, 2.35, 1.35, "4b. Py3.11 Subproc (3 / 3)", "XGB JSON + RF/Ridge\nNo-Fit Guard + NPZ/JSON\nIsolated OS Memory", "#fdf4ff", "#7e22ce")
    box(11.7, 3.3, 2.0, 2.0, "5. Safety Policy", "RFC-8259 Strict JSON\nNegative OC Suppressed\nOOD Flags (NO % conf!)\nPROD_SERVING_BLOCKED", "#fef2f2", "#b91c1c")

    box(0.3, 0.95, 13.4, 1.15, "Strict Phase 8 Step 4 Verification Boundary", "NO retraining / NO backward() / NO production Redis / NO FastAPI endpoints / NO live DB writes / NO Field 11-43 predictions / NO external GEE RPCs.\nAll 8 model bundles SHA-256 identical BEFORE and AFTER inference. Actual Docker build: PENDING_BASE_IMAGE_DOWNLOAD.", "#f8fafc", "#475569")

    for x1, y1, x2, y2 in [(2.7, 4.3, 3.05, 4.3), (5.65, 4.3, 6.0, 4.3), (8.55, 4.65, 8.9, 4.75), (8.55, 3.85, 8.9, 3.25), (11.35, 4.75, 11.65, 4.45), (11.35, 3.25, 11.65, 4.1)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#334e68"))
    _save(fig, DIAG_DIR, "diag_01_unified_inference_architecture")

    # Chart 1: Numerical Parity Max Abs Diff Across All 10 Prediction Heads
    labels_h = [f"{short(r['model_id'])}\n({r['target'].replace('_clean','')})" for _, r in par_df.iterrows()]
    diffs_h = [max(float(r["max_abs_diff"]), 1e-10) for _, r in par_df.iterrows()]
    fig, ax = plt.subplots(figsize=(12.0, 4.6))
    ax.bar(np.arange(len(labels_h)), diffs_h, color=["#7e22ce" if r["runtime_id"] == "python311_tabular" else "#059669" for _, r in par_df.iterrows()])
    ax.axhline(1e-5, color="#dc2626", ls="--", lw=1.2, label="PyTorch tolerance (1e-5)")
    ax.axhline(1e-6, color="#d97706", ls=":", lw=1.2, label="Tabular tolerance (1e-6)")
    ax.set_yscale("log"); ax.set_ylim(5e-11, 1e-3)
    ax.set_xticks(np.arange(len(labels_h))); ax.set_xticklabels(labels_h, rotation=22, fontsize=7.8)
    ax.set_ylabel("Max |Engine − Reference| (log scale; 0 plotted at 1e-10)")
    ax.set_title("Numerical Parity Verification — All 8 Model Bundles / 10 Prediction Heads (n=128 Dev Fixtures)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2); ax.grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_01_numerical_parity_10_heads")

    # Chart 2: Model Load Latency & Warm Single-Row Latency
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x_m = np.arange(len(load_df))
    lbls_m = [short(m) for m in load_df["model_id"]]
    axes[0].bar(x_m, load_df["load_ms"], color=["#7e22ce" if r == "python311_tabular" else "#2563eb" for r in load_df["runtime_id"]])
    axes[0].set_xticks(x_m); axes[0].set_xticklabels(lbls_m, rotation=25, fontsize=8.0)
    axes[0].set_ylabel("Load Time (ms)"); axes[0].set_title("Frozen Model Load Latency (ms)", fontsize=10.0, fontweight="bold"); axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x_m - 0.19, lat_df["warm_single_median_ms"], 0.36, color="#059669", label="Warm single median (ms)")
    axes[1].bar(x_m + 0.19, lat_df["warm_single_p95_ms"], 0.36, color="#d97706", label="Warm single p95 (ms)")
    axes[1].set_xticks(x_m); axes[1].set_xticklabels(lbls_m, rotation=25, fontsize=8.0)
    axes[1].set_ylabel("Latency (ms)"); axes[1].set_title("Warm Single-Row Inference Latency (25 Repeats)", fontsize=10.0, fontweight="bold")
    axes[1].legend(fontsize=8.0); axes[1].grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_02_loading_and_warm_latency")

    # Chart 3: Batch Throughput (bs=64, rows/s) & Peak RSS vs 1.0/1.5/2.0/3.0 GiB Budgets
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    axes[0].bar(x_m, lat_df["throughput_bs64_rows_per_s"], color="#0284c7")
    axes[0].set_yscale("log"); axes[0].set_xticks(x_m); axes[0].set_xticklabels(lbls_m, rotation=25, fontsize=8.0)
    axes[0].set_ylabel("Rows / second (log scale)"); axes[0].set_title("Batch Inference Throughput (batch_size=64)", fontsize=10.0, fontweight="bold"); axes[0].grid(axis="y", alpha=0.25)

    xm2 = np.arange(len(mem_df))
    lbls_mem = [short(m) for m in mem_df["model_id"]]
    axes[1].bar(xm2, mem_df["peak_rss_mb"], color=["#7e22ce" if r == "python311_tabular" else "#059669" for r in mem_df["runtime_id"]])
    for cap_mb, col, lbl in [(1024, "#dc2626", "1.0 GiB"), (1536, "#d97706", "1.5 GiB (initial)"), (2048, "#2563eb", "2.0 GiB")]:
        axes[1].axhline(cap_mb, color=col, ls="--", lw=1.1, label=lbl)
    axes[1].set_xticks(xm2); axes[1].set_xticklabels(lbls_mem, rotation=28, fontsize=7.6)
    axes[1].set_ylabel("OS Peak Working Set RSS (MiB)"); axes[1].set_ylim(0, 2250)
    axes[1].set_title("Real Measured Peak RSS vs Worker Memory Budgets", fontsize=10.0, fontweight="bold")
    axes[1].legend(fontsize=7.6, loc="upper left"); axes[1].grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_03_throughput_and_peak_memory")

    # Chart 4: Updated 15 Deployment Readiness Gates
    gc = gates_df["status"].value_counts().to_dict()
    cats = ["PASS", "PARTIAL", "BLOCKED", "NOT_TESTED"]
    vals = [int(gc.get(c, 0)) for c in cats]
    cols = ["#059669", "#d97706", "#dc2626", "#64748b"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bars = ax.bar(cats, vals, color=cols, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, str(v), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 11.5); ax.set_ylabel("Number of Gates (of 15)")
    ax.set_title("Updated Deployment Readiness Gates After Phase 8 Step 4\nGate 11 Progressed NOT_TESTED -> PARTIAL (Mock Worker Only; Prod Serving Still Blocked)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_04_updated_deployment_gates")

    print("GENERATED 1 DIAGRAM + 4 CHARTS (PNG + SVG = 10 FILES)")


if __name__ == "__main__":
    main()
