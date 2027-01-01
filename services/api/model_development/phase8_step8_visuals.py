"""Phase 8 Step 8 — Generate final complete architecture diagram & verified 10-head model comparison chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent / "phase8_step8_output"
DIAG_DIR = OUT_DIR / "diagrams"
CHARTS_DIR = OUT_DIR / "charts"


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    # Diagram 1: Final Complete AgriFusion System Architecture
    fig, ax = plt.subplots(figsize=(14.4, 7.0))
    ax.set_xlim(0, 14.8); ax.set_ylim(0, 7.2); ax.axis("off")
    ax.text(7.4, 6.86, "AgriFusion: Complete System Architecture & Data Flow (Phase 8 Step 8 Final)", ha="center", va="center", fontsize=13.0, fontweight="bold", color="#102a43")
    ax.text(7.4, 6.55, "9 Docker Services  |  92 Trained Bundles / 98 Heads (8 Selected / 10 Evaluated)  |  Software Ready; Gate 10 & Gate 15 BLOCKED", ha="center", va="center", fontsize=8.8, color="#486581")

    def box(x, y, w, h, title, body, fc, ec, ls="-"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.35, linestyle=ls))
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#102a43")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.0, color="#243b53", linespacing=1.26)

    # Row 1: Clients & UI
    box(0.3, 4.55, 2.9, 1.5, "Next.js Web UI (:3000)", "OpenFarm Tabs + AI Soil Tab\nGoogle OAuth / NextAuth\nEN/ES | MapLibre | Disclaimer\nZero Fake Confidence %", "#eff6ff", "#1d4ed8")
    box(3.55, 4.55, 2.8, 1.5, "Streamlit Dashboard (:8501)", "Model Performance v2.0\n92 Bundles / 98 Heads\nMAE / RMSE / R2 / Bias\n0 Crop Disease Classifiers", "#f0f9ff", "#0369a1")
    box(6.75, 4.55, 3.55, 1.5, "FastAPI Backend (:8000 /v1)", "81 OpenAPI Paths | JWT + X-Org-Id\nRBAC | Rate Limits | Idempotency\n6 AI Soil Routes (live_gee=403)\nPreserved Existing Routers", "#e6fffa", "#0f766e")
    box(10.75, 4.55, 3.7, 1.5, "TiTiler (:8080) & Silo MinIO (:9000)", "Cloud-Optimized GeoTIFF Tiles\nSentinel-2 / S1 / Landsat C2 L2\nField Boundaries & Assets\nS3-Compatible Local Storage", "#f8fafc", "#475569")

    # Row 2: Queues & Workers
    box(0.3, 2.40, 2.8, 1.55, "Redis 7 (:6379)", "default, celery | ml\nai_soil_inference (JSON list)\nHeartbeat TTL 30s\nCancel & Idempotency Locks", "#fef3c7", "#b45309")
    box(3.55, 2.40, 3.25, 1.55, "Celery & ML Workers", "processor: S2, S1, LS, Weather, Soil\nml-processor: FTW Boundary Det.\nPlanetary Computer / Open-Meteo\nExisting Pipeline Intact", "#f1f5f9", "#334155")
    box(7.25, 2.40, 3.85, 1.55, "ai-soil-inference Worker (Opt-In)", "python:3.11-slim | torch 2.10+cpu\nNon-Root 10001 | RO FS | 2 GiB / 1 CPU\nSHA-256 Pre-Load | LRU(1) | Zero Ports\nStep 2-5 Packages + 7-Pillar Policy", "#f0fdf4", "#15803d", "--")
    box(11.55, 2.40, 2.9, 1.55, "Frozen Artifacts (:ro)", "8 Selected Bundles / 10 Heads\nStep 5 Train Ref Profiles\nDev-128 Fixture (No Targets)\nNO .env / NO test / NO confirm.", "#fdf4ff", "#7e22ce")

    # Row 3: Storage & Scientific Governance
    box(0.3, 0.38, 8.3, 1.52, "PostgreSQL 16 + PostGIS (:5432, Alembic 0020 — Non-Destructive)",
        "Existing: orgs (1) | farms (3) | fields (24) | soil_profiles (2) | shc_samples (5,181,660) | shc_village_aggregates (374,146)\nWoSIS: sites (142) | profiles (221) | observations (9,456) | ml_horizons (1,192)\nIsolated AI Tables: ai_soil_prediction_jobs & ai_soil_predictions\nDB CheckConstraints: experimental_only=true | prod_auth=false | conf=NULL | PI=NULL", "#f8fafc", "#1e293b")
    box(9.0, 0.38, 5.45, 1.52, "Scientific Governance & Open Blockers",
        "16 Historical Checksum Suites: 668/668 (673 raw entries)\nGate 10 (Conformal Intervals): BLOCKED (NULL)\nGate 15 (Independent Field Lab Validation): BLOCKED\nFresh Field 11/43 GEE: WAITING_FOR_AUTHORIZATION", "#fef2f2", "#b91c1c")

    # Clean orthogonal/routed arrows (zero text overlaps!)
    arrow = dict(arrowstyle="->", lw=1.25, color="#475569")
    # Next.js -> FastAPI (routed cleanly above Streamlit box)
    ax.annotate("", xy=(8.52, 6.13), xytext=(1.75, 6.13),
                arrowprops=dict(arrowstyle="->", lw=1.25, color="#1d4ed8", connectionstyle="arc3,rad=-0.045"))
    # Next.js -> Streamlit (short horizontal arrow)
    ax.annotate("", xy=(3.47, 5.30), xytext=(3.28, 5.30), arrowprops=arrow)
    # FastAPI -> TiTiler/MinIO
    ax.annotate("", xy=(10.67, 5.30), xytext=(10.38, 5.30), arrowprops=arrow)
    # FastAPI -> ai-soil-inference worker
    ax.annotate("", xy=(9.15, 4.03), xytext=(9.15, 4.47), arrowprops=arrow)
    # FastAPI -> Redis (routed cleanly in the gap between Row 1 and Row 2)
    ax.plot([7.25, 7.25, 1.70, 1.70], [4.47, 4.24, 4.24, 4.03], color="#475569", lw=1.25)
    ax.annotate("", xy=(1.70, 3.98), xytext=(1.70, 4.10), arrowprops=arrow)
    # Redis -> Celery & ML Workers
    ax.annotate("", xy=(3.47, 3.18), xytext=(3.18, 3.18), arrowprops=arrow)
    # Redis -> ai-soil-inference Worker (routed cleanly in the gap between Row 2 and Row 3)
    ax.plot([1.70, 1.70, 7.95, 7.95], [2.32, 2.13, 2.13, 2.32], color="#15803d", lw=1.25)
    ax.annotate("", xy=(7.95, 2.37), xytext=(7.95, 2.22), arrowprops=dict(arrowstyle="->", lw=1.25, color="#15803d"))
    # Frozen Artifacts -> ai-soil-inference Worker
    ax.annotate("", xy=(11.18, 3.18), xytext=(11.47, 3.18), arrowprops=arrow)
    # Celery -> PostgreSQL
    ax.annotate("", xy=(5.17, 1.98), xytext=(5.17, 2.32), arrowprops=arrow)
    # ai-soil-inference Worker -> PostgreSQL (cleanly into right side of PG box)
    ax.annotate("", xy=(7.55, 1.98), xytext=(8.55, 2.32), arrowprops=arrow)
    _save(fig, DIAG_DIR, "diag_01_final_system_architecture")

    # Chart 1: Authoritative 10-Head Confirmatory (Cohort A n=948) vs Retrospective Test MAE
    d = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json").read_text(encoding="utf-8"))
    rows = d["corrected_historical_comparison_10_heads"]
    short = lambda s: s.replace("S4_opt_xgboost_ph_clean", "S4 XGB").replace("S6_D01_ph_clean", "D01 pH").replace("S6_D01_oc_pct_clean", "D01 OC").replace("S6_D05_moddrop15_ph_clean", "D05 md15").replace("S5_A10_random_forest_oc_pct_clean", "A10 RF").replace("S1_ridge_oc_pct_clean", "S1 Ridge")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    for ax_i, tgt, ttl in [(axes[0], "ph_clean", "Soil pH (MAE, pH units — Lower is Better)"), (axes[1], "oc_pct_clean", "Organic Carbon (MAE, % OC — Lower is Better)")]:
        sub = [r for r in rows if r["target_name"] == tgt]
        lbls = [short(r["model_id"]) for r in sub]
        x = np.arange(len(sub))
        val_m = [float(r["dev_val_mae_1500"]) for r in sub]
        ret_m = [float(r["retro_test_mae_1500"]) for r in sub]
        con_m = [float(r["confirmatory_cohortA_mae_948"]) for r in sub]
        ax_i.bar(x - 0.25, val_m, 0.24, color="#0284c7", label="Dev Val (n=1,500)")
        ax_i.bar(x, ret_m, 0.24, color="#d97706", label="Retro Test (n=1,500)")
        ax_i.bar(x + 0.25, con_m, 0.24, color="#0f766e", label="Confirmatory A (n=948)")
        ymax = max(val_m + ret_m + con_m)
        ax_i.set_ylim(0, ymax * 1.18)
        ax_i.set_xticks(x); ax_i.set_xticklabels(lbls, rotation=18, fontsize=8.0)
        ax_i.set_ylabel("Mean Absolute Error (MAE)")
        ax_i.set_title(ttl, fontsize=9.8, fontweight="bold")
        ax_i.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("AgriFusion Authoritative 10-Head Regression Comparison (Dev Val vs Retrospective Test vs Confirmatory Cohort A)", fontsize=10.8, fontweight="bold", y=1.03)
    plt.subplots_adjust(top=0.82)
    _save(fig, CHARTS_DIR, "chart_01_final_10head_mae_comparison")
    print("GENERATED FINAL ARCHITECTURE DIAGRAM + 10-HEAD MAE CHART (4 PNG/SVG FILES)")


if __name__ == "__main__":
    main()
