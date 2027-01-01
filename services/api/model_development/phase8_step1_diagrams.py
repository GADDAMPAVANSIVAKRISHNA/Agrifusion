"""Phase 8 Step 1 — Existing vs Proposed Architecture Diagrams (PNG + SVG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DIAG_DIR = Path(r"C:\OpenFarm\OpenFarm\services\api\model_development\phase8_step1_output\diagrams")


def _box(ax, x, y, w, h, title, sub="", fc="#FFFFFF", ec="#166534", lw=1.4, tc="#111827", sc="#374151", ft=8.6, fs=7.1, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.016",
                       linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=3)
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=ft, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=fs, color=sc, zorder=4, linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ft, fontweight="bold", color=tc, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.35, ls="-", label=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.5,head_width=3.5",
                                 color=color, linewidth=lw, linestyle=ls, zorder=2, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.015, label, ha="center", va="bottom", fontsize=6.5, color=color, fontweight="bold")


def _save(fig, stem):
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIAG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="#FAFDF9")
    fig.savefig(DIAG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="#FAFDF9")
    plt.close(fig)


def draw_existing() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 7.6))
    fig.patch.set_facecolor("#FAFDF9"); ax.set_facecolor("#FAFDF9")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.96, "EXISTING APPLICATION ARCHITECTURE — OpenFarm + AgriFusion Data Layers (Verified Phase 8 Step 1)",
            ha="center", va="center", fontsize=12.8, fontweight="bold", color="#14532D")
    ax.text(0.5, 0.922, "Current Live Production/Dev Stack: 8 Healthy Docker Services  |  0 Custom Research Models Deployed  |  6.70 GiB Docker RAM (~1.59 GiB used)",
            ha="center", va="center", fontsize=8.2, color="#334155")

    # Client & Frontend
    _box(ax, 0.02, 0.65, 0.19, 0.20, "Next.js Web UI (:3000)",
         "openfarm-web (98 MiB)\nMapLibre GL + DrawMap\nField Tabs: NDVI, SAR, LS,\nSoilGrids, Weather, Alerts\nLinks -> Streamlit (:8501)", fc="#E0F2FE", ec="#0369A1")
    _box(ax, 0.02, 0.36, 0.19, 0.18, "Streamlit Dashboards (:8501)",
         "app_v2.py (Step 6 read-only)\napp.py (v1 preserved)\nHost Py3.14 (manual launcher)\nNO live field DB connection", fc="#ECFDF5", ec="#15803D")

    # Backend API
    _box(ax, 0.26, 0.56, 0.21, 0.30, "FastAPI Backend (:8000)",
         "openfarm-api (Py3.12, 183 MiB)\nPrefix: /v1/* (17 routers)\nfields, farms, monitoring, soil,\nweather, sar, landsat, shc, wosis\nAuth/Org/RBAC + SlowAPI\nNO sklearn/xgboost/torch", fc="#F0FDF4", ec="#166534")

    # Workers
    _box(ax, 0.52, 0.67, 0.21, 0.19, "Celery Processor",
         "openfarm-processor (373 MiB)\nS2 COGs (NDVI/EVI/SAVI/NDWI/NDMI)\nS1 PC RTC gamma0 + 3x3 Lee\nLS C2 L2 | SoilGrids | Weather IFS/Arch\nD8 3x3 km TWI proxy", fc="#FFFBEB", ec="#B45309")
    _box(ax, 0.52, 0.42, 0.21, 0.19, "ML Processor (External FTW)",
         "openfarm-ml-processor (441 MiB)\nPy3.12 | torch 2.6+cpu\nPretrained FTW U-Net boundary\nseg. (inference-only, 0 India IoU)\nNO sklearn/xgboost/joblib", fc="#FEF3C7", ec="#B45309")

    # Data stores
    _box(ax, 0.78, 0.70, 0.20, 0.16, "PostgreSQL 16 + PostGIS",
         "openfarm-db (147 MiB)\nshc_samples: 5,181,660\nwosis_obs: 9,456 | horizons: 1,192\nfields, sar_obs, ls_obs, weather", fc="#F3E8FF", ec="#7E22CE")
    _box(ax, 0.78, 0.49, 0.20, 0.14, "Silo S3 Storage (:9000/9001)",
         "openfarm-minio (pgsty/silo)\n130 MiB | S2/S1/LS COGs\nField raster artifacts", fc="#F3E8FF", ec="#7E22CE")
    _box(ax, 0.78, 0.30, 0.20, 0.13, "Redis 7 + TiTiler (:8080)",
         "redis (12 MiB) Celery broker\ntiler (208 MiB) COG map tiles", fc="#F1F5F9", ec="#475569")

    # Offline research island
    _box(ax, 0.26, 0.08, 0.72, 0.17, "OFFLINE RESEARCH ISLAND (Completely Disconnected From Live API)",
         "92 Saved Model Bundles (98 heads)  |  8 Selected Models (Py3.11 sklearn/XGB + Py3.14 Torch 2.15)  |  GEE S1 sigma0 / S2 / LS / ERA5-Land / MERIT Hydro\n"
         "948 Confirmatory Sites (59 blocks) PERMANENTLY EVALUATED  |  Retro Test (1,500) EXPOSED 2026-12-17  |  0 Models Deployed Live",
         fc="#FEE2E2", ec="#991B1B", ls="--", tc="#7F1D1D", sc="#7F1D1D")

    _arrow(ax, 0.21, 0.75, 0.26, 0.75, color="#0369A1", label="REST /v1")
    _arrow(ax, 0.115, 0.65, 0.115, 0.54, color="#15803D", ls="--", label="external link")
    _arrow(ax, 0.47, 0.74, 0.52, 0.76, color="#B45309", label="tasks")
    _arrow(ax, 0.47, 0.63, 0.52, 0.52, color="#B45309", label="FTW jobs")
    _arrow(ax, 0.47, 0.79, 0.78, 0.79, color="#7E22CE")
    _arrow(ax, 0.73, 0.76, 0.78, 0.78, color="#7E22CE")
    _arrow(ax, 0.73, 0.71, 0.78, 0.56, color="#7E22CE")
    _arrow(ax, 0.73, 0.48, 0.78, 0.37, color="#475569")

    ax.text(0.5, 0.025, "Legend: Blue=Web/UI | Green=Core API/Dash | Amber=Workers/External Pretrained FTW | Purple=Storage | Red Dashed=Offline Research Only (Zero Live Calls)",
            ha="center", va="center", fontsize=7.6, color="#475569", style="italic")
    _save(fig, "existing_01_application_architecture")


def draw_proposed() -> None:
    fig, ax = plt.subplots(figsize=(15.2, 7.8))
    fig.patch.set_facecolor("#FAFDF9"); ax.set_facecolor("#FAFDF9")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.96, "PROPOSED FUTURE INTEGRATION ARCHITECTURE — Phase 8+ (NOT YET IMPLEMENTED)",
            ha="center", va="center", fontsize=12.8, fontweight="bold", color="#1E3A8A")
    ax.text(0.5, 0.922, "Recommended Option D/B: Isolated CPU Inference Worker (Redis Queue) + Schema-Aligned Feature Adapter + SHA-256 Artifact Mount (Read-Only)",
            ha="center", va="center", fontsize=8.2, color="#334155")

    _box(ax, 0.02, 0.60, 0.19, 0.25, "Next.js Web UI (:3000)\n[PROPOSED PANEL]",
         "Keep existing SoilGrids tab!\nAdd separate section:\n'AgriFusion AI Soil Intelligence'\n• AI pH | Exp. OC | Dates\n• OOD & Missing-Mod Warnings\n• Lab Testing Advice | Link :8501", fc="#EFF6FF", ec="#1D4ED8", ls="--")

    _box(ax, 0.26, 0.60, 0.20, 0.25, "FastAPI Backend (:8000)\n[PROPOSED /v1 ROUTES]",
         "GET /v1/fields/{id}/ai-soil-predictions\nPOST .../run  |  GET .../status\nOrg/Field Auth + Rate Limit\nIdempotent Job ID | No ML deps\nadded to openfarm-api!", fc="#EFF6FF", ec="#1D4ED8", ls="--")

    _box(ax, 0.51, 0.66, 0.22, 0.20, "Dedicated Redis Queue\n& Feature Adapter [PROPOSED]",
         "Queue: ai_soil_inference\n• Archive ERA5-Land ONLY (weather_features.py)\n• ET0 bias fix | MERIT Hydro TWI\n• Aligned S1/S2/LS features & seqs\n• Strict obs_date < ref_date cutoff", fc="#FFFBEB", ec="#D97706", ls="--")

    _box(ax, 0.51, 0.34, 0.22, 0.25, "Isolated CPU Inference Worker\n[PROPOSED MICROSERVICE]",
         "Pinned runtime (NO API bloat):\n• Tabular (Py3.11-compat): XGB/RF\n• Temporal (PyTorch CPU): D01/M03/M05\n• Read-only SHA-256 verified weights\n• Mem limit: 1.5 GiB | Timeout: 60s\n• Unclipped Ridge BLOCKED for live", fc="#ECFDF5", ec="#15803D", ls="--")

    _box(ax, 0.78, 0.64, 0.20, 0.22, "PostgreSQL [PROPOSED TABLE]",
         "ai_soil_predictions (future migration)\n• model_id, version, schema_ver\n• ref_date, missing_modalities[]\n• ood_flag, reliability_warnings[]\n• uncertainty_status='NOT_CALIBRATED'\n  until Gate 10 passes!", fc="#F3E8FF", ec="#7E22CE", ls="--")

    _box(ax, 0.78, 0.36, 0.20, 0.20, "Read-Only Frozen Registry\n+ OOD Envelope Gate",
         "8 selected bundles (25 files)\nSHA-256 checked at startup\nTraining min/max & |z|>5 detector\nSafe WARN/ABSTAIN on OOD\nNO fake confidence %!", fc="#FEF2F2", ec="#991B1B", ls="--")

    _box(ax, 0.02, 0.10, 0.96, 0.16, "EXISTING OPENFARM SERVICES — UNTOUCHED & ISOLATED",
         "Google OAuth  •  Field Creation & FTW Boundary Detection  •  Live SoilGrids / WoSIS / SHC Lookup  •  NDVI/EVI/SAVI/NDWI/NDMI COGs  •  S1/LS Maps  •  7-Day Weather Forecast\n"
         "Prerequisite Gates Before Turning On Live Predictions:  Gate 2 (Schema Parity) • Gate 3 (S1/S2/LS Alignment) • Gate 7 (Point-to-Polygon Validation) • Gate 10 (Independent Conformal Calibration)",
         fc="#F0FDF4", ec="#166534")

    _arrow(ax, 0.21, 0.725, 0.26, 0.725, color="#1D4ED8", ls="--", label="REST /v1")
    _arrow(ax, 0.46, 0.75, 0.51, 0.75, color="#D97706", ls="--", label="enqueue")
    _arrow(ax, 0.62, 0.66, 0.62, 0.59, color="#15803D", ls="--", label="verified vector/seq")
    _arrow(ax, 0.73, 0.46, 0.78, 0.46, color="#991B1B", ls="--", label="SHA-256 + OOD")
    _arrow(ax, 0.73, 0.54, 0.78, 0.72, color="#7E22CE", ls="--", label="persist result")
    _arrow(ax, 0.46, 0.67, 0.78, 0.75, color="#7E22CE", ls=":", label="GET cached")

    ax.text(0.5, 0.028, "PROPOSED ARCHITECTURE ONLY — Dashed boxes do NOT exist yet. Phase 8 Step 1 makes zero code, route, container, or database changes.",
            ha="center", va="center", fontsize=7.8, color="#1E3A8A", fontweight="bold", style="italic")
    _save(fig, "proposed_01_future_integration_architecture")


def main() -> None:
    draw_existing()
    draw_proposed()
    print("Generated 2 architecture diagrams (4 files PNG+SVG) in", DIAG_DIR)


if __name__ == "__main__":
    main()
