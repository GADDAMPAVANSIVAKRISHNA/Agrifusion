"""Phase 8 Step 6 — Generate crisp PNG & SVG architecture diagram, API async workflow diagram & container benchmark chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent / "phase8_step6_output"
CHARTS_DIR = OUT_DIR / "charts"
DIAG_DIR = OUT_DIR / "diagrams"


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    bench_df = pd.read_csv(OUT_DIR / "AGRIFUSION_AI_WORKER_RESOURCE_BENCHMARK.csv")

    # Diagram 1: Option D Isolated Worker + Backend API + Separate Storage Architecture
    fig, ax = plt.subplots(figsize=(14.0, 6.4))
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 6.8); ax.axis("off")
    ax.text(7.2, 6.45, "AgriFusion Option D Isolated AI Soil Inference Architecture (Phase 8 Step 6)", ha="center", va="center", fontsize=12.6, fontweight="bold", color="#102a43")
    ax.text(7.2, 6.08, "Profile-Disabled-By-Default Compose Override  |  Non-Root 10001:10001  |  Read-Only Model Mounts  |  2 GiB / 1 CPU Cap", ha="center", va="center", fontsize=8.8, color="#486581")

    def box(x, y, w, h, title, body, fc, ec, ls="-"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.4, linestyle=ls))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#102a43")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.2, color="#243b53", linespacing=1.28)

    box(0.3, 3.6, 2.3, 1.9, "Authenticated Client", "Bearer HS256 JWT\n+ X-Org-Id Header\nRBAC: owner/admin/member\nViewer: read-only", "#eff6ff", "#1d4ed8")
    box(3.05, 3.6, 2.7, 1.9, "FastAPI (/v1/ai-soil*)", "Strict Pydantic extra=forbid\nAllowlisted 8 Models\nIdempotency + Rate Limit\nLive GEE Blocked (403)", "#e6fffa", "#0f766e")
    box(6.2, 3.6, 2.2, 1.9, "Redis Queue", "Dedicated List:\nai_soil_inference\nHeartbeat TTL 30s\nCancel & Idem Keys", "#fef3c7", "#b45309")
    box(8.85, 3.5, 2.85, 2.1, "ai-soil-inference Worker", "python:3.11-slim CPU-only\nZero Ports | cap_drop ALL\nread_only FS | mem 2g\nSHA-256 Pre-Load + LRU(1)\nStep 5 7-Pillar Policy", "#f0fdf4", "#15803d", "--")
    box(12.1, 3.6, 2.0, 1.9, "Models (:ro)", "Phase 6 Bundles (8/10)\nStep 2/3/4/5 Packages\nNO .env / NO test\nNO confirmatory", "#fdf4ff", "#7e22ce")

    box(3.05, 1.0, 5.35, 1.75, "PostgreSQL + PostGIS (Alembic 0020 — Non-Destructive)",
        "NEW Isolated Tables: ai_soil_prediction_jobs & ai_soil_predictions\nCheckConstraints: experimental_only=true, prod_auth=false, conf=NULL, PI=NULL\nSTRICTLY SEPARATED from SoilGrids, WoSIS (9,456), SHC (5,181,660), & fields (24).", "#f8fafc", "#334e68")
    box(8.85, 1.0, 5.25, 1.75, "Scientific Safety & Gate Boundaries",
        "Gate 10 (Conformal Intervals): BLOCKED (NULL)\nGate 15 (Independent Lab Validation): BLOCKED\nRidge & RF OC: RESEARCH_ONLY_SUPPRESSED (NULL public value)\nZero PRODUCTION_APPROVED | Zero External GEE RPCs", "#fef2f2", "#b91c1c")

    for x1, y1, x2, y2 in [(2.62, 4.55, 3.03, 4.55), (5.77, 4.55, 6.18, 4.55), (8.42, 4.55, 8.83, 4.55), (12.08, 4.55, 11.72, 4.55), (4.4, 3.58, 4.4, 2.77), (10.2, 3.48, 7.6, 2.77)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#334e68"))
    _save(fig, DIAG_DIR, "diag_01_ai_worker_architecture")

    # Diagram 2: Asynchronous API Job Lifecycle Sequence
    fig, ax = plt.subplots(figsize=(13.0, 5.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.4); ax.axis("off")
    ax.text(6.5, 5.05, "Asynchronous AI Soil Prediction Job Workflow & Safety Gates", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#102a43")
    lanes = [("Client", 1.2), ("FastAPI /v1", 3.9), ("PostgreSQL", 6.5), ("Redis", 9.0), ("AI Worker", 11.6)]
    for lbl, lx in lanes:
        ax.add_patch(mpatches.FancyBboxPatch((lx - 0.8, 4.25), 1.6, 0.45, boxstyle="round,pad=0.04", facecolor="#e2e8f0", edgecolor="#334e68", lw=1.2))
        ax.text(lx, 4.47, lbl, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#102a43")
        ax.plot([lx, lx], [0.55, 4.25], color="#94a3b8", ls=":", lw=1.0)
    steps = [
        (3.9, 1.2, 3.9, "POST /fields/{id}/ai-soil-predictions (JWT + X-Org-Id)", True),
        (3.9, 6.5, 3.4, "Validate org/field ownership & idempotency_key (pending)", False),
        (3.9, 9.0, 2.9, "RPUSH ai_soil_inference (allowlist JSON, no GPS/secrets)", False),
        (1.2, 3.9, 2.4, "202 Accepted (job_id, status=pending, worker_online)", True),
        (9.0, 11.6, 1.9, "BLPOP + idem NX lock + cancel check", True),
        (11.6, 6.5, 1.4, "In-mem UTM geom check -> SHA-256 load -> predict -> policy", True),
        (6.5, 11.6, 0.9, "INSERT ai_soil_predictions (conf=NULL, PI=NULL) + status", True),
    ]
    for x1, x2, y, txt, rev in steps:
        sx, ex = (x2, x1) if rev else (x1, x2)
        ax.annotate("", xy=(ex, y), xytext=(sx, y), arrowprops=dict(arrowstyle="->", lw=1.3, color="#0f766e"))
        ax.text((x1 + x2) / 2, y + 0.14, txt, ha="center", va="center", fontsize=7.5, color="#1e293b", bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"))
    _save(fig, DIAG_DIR, "diag_02_api_async_workflow")

    # Chart 1: Real Container Benchmark (Warm 128-row Throughput & RSS vs 2 GiB Budget)
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.7))
    short = lambda s: s.replace("S4_opt_xgboost_ph_clean", "S4 XGB pH").replace("S6_D01_oc_pct_clean", "D01 OC").replace("S6_D01_ph_clean", "D01 pH").replace("S6_D05_moddrop15_ph_clean", "D05 md15").replace("S5_A10_random_forest_oc_pct_clean", "A10 RF OC").replace("S1_ridge_oc_pct_clean", "S1 Ridge OC")
    lbls = [f"{short(r['model_id'])}\n({r['target'].replace('_clean','')})" for _, r in bench_df.iterrows()]
    x = np.arange(len(lbls))

    axes[0].bar(x, bench_df["throughput_rows_per_s"], color="#0284c7")
    axes[0].set_yscale("log"); axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, rotation=24, fontsize=7.4)
    axes[0].set_ylabel("Rows / second (log scale)"); axes[0].set_title("Linux Container CPU Throughput (bs=64, 1 CPU)", fontsize=9.8, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, bench_df["rss_mb"], color="#059669")
    axes[1].axhline(2048, color="#dc2626", ls="--", lw=1.2, label="Container mem_limit (2,048 MiB)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(lbls, rotation=24, fontsize=7.4)
    axes[1].set_ylim(0, 2300); axes[1].set_ylabel("Measured Container RSS (MiB)")
    axes[1].set_title("Real Container RSS vs 2 GiB Limit (python:3.11-slim)", fontsize=9.8, fontweight="bold")
    axes[1].legend(fontsize=8.0); axes[1].grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "chart_01_container_benchmarks")

    print("GENERATED 2 DIAGRAMS + 1 CHART (PNG + SVG = 6 FILES)")


if __name__ == "__main__":
    main()
