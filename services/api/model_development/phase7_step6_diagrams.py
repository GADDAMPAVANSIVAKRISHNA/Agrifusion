"""Phase 7 Step 6 — Publication-Quality Architecture Diagrams (PNG + SVG).

Accurately depicts the ACTUAL implemented PyTorch 1D temporal sequence models:
- M03 (`S7_M03`, 54,405 params, 262.5 KB, 150.21 ms recorded CPU batch over n=948)
- M05 (`S7_M05`, 88,709 params, 405.5 KB, 106.94 ms recorded CPU batch over n=948)
- End-to-end AgriFusion research vs live OpenFarm separation diagram.

Strictly NO 2D satellite image CNNs depicted!
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(r"C:\OpenFarm\OpenFarm")
DIAG_DIR = ROOT / "services" / "api" / "model_development" / "phase7_step6_output" / "diagrams"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#FFFFFF",
    ec: str = "#166534",
    lw: float = 1.5,
    title_color: str = "#111827",
    sub_color: str = "#374151",
    fontsize_t: float = 9.0,
    fontsize_s: float = 7.4,
    ls: str = "-",
    alpha: float = 1.0,
) -> tuple[float, float, float, float]:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.018",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle=ls,
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fontsize_t,
                fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize_s,
                color=sub_color, zorder=4, linespacing=1.22)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize_t,
                fontweight="bold", color=title_color, zorder=4)
    return (x, y, w, h)


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#334155", lw: float = 1.4, label: str = "", ls: str = "-") -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color=color, linewidth=lw, linestyle=ls, zorder=2,
        shrinkA=2, shrinkB=2,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.016, label, ha="center", va="bottom", fontsize=6.8, color=color, fontweight="semibold")


def _save_both(fig: plt.Figure, stem: str) -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIAG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="#FAFDF9")
    fig.savefig(DIAG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="#FAFDF9")
    plt.close(fig)


def draw_m03() -> None:
    fig, ax = plt.subplots(figsize=(14.5, 7.2))
    fig.patch.set_facecolor("#FAFDF9")
    ax.set_facecolor("#FAFDF9")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.955, "AgriFusion M03 Architecture — Shared 1D Temporal CNN Multitask Regressor (S7_M03)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#14532D")
    ax.text(0.5, 0.915,
            "Actual Implemented Class: MultitaskSoilRegressor (multitask_models.py)  |  54,405 trainable params  |  262.5 KB bundle  |  "
            "150.21 ms CPU batch (n=948; single local timing)  |  Cross-Task Attention: OFF  |  Modality Dropout: 0.0",
            ha="center", va="center", fontsize=8.4, color="#334155")

    # Column 1: Raw Sequence + Static Inputs
    _box(ax, 0.02, 0.69, 0.17, 0.15, "Sentinel-1 1D Sequence",
         "vv_db, vh_db, rvi (45d lookback)\n[norm(3), ch_mask(3), t_rel(1)] = 7-d\n+ pad_mask, avail_mask", fc="#E0F2FE", ec="#0369A1")
    _box(ax, 0.02, 0.49, 0.17, 0.15, "Sentinel-2 1D Sequence",
         "ndvi, ndmi, bsi (45d lookback)\n[norm(3), ch_mask(3), t_rel(1)] = 7-d\n+ pad_mask, avail_mask", fc="#DCFCE7", ec="#15803D")
    _box(ax, 0.02, 0.29, 0.17, 0.15, "Landsat 8/9 1D Sequence",
         "lst_c, ndvi (60d lookback)\n[norm(2), ch_mask(2), t_rel(1)] = 5-d\n+ pad_mask, avail_mask", fc="#FEF3C7", ec="#B45309")
    _box(ax, 0.02, 0.08, 0.17, 0.15, "Static Weather + Terrain",
         "ERA5-Land (34) + DEM/MERIT (10)\nPreprocessor (+4 miss flags)\nstatic_dim = 48 features", fc="#F3E8FF", ec="#7E22CE")

    # Column 2: Encoders (strictly 1D Conv1d!)
    _box(ax, 0.24, 0.69, 0.21, 0.15, "1D Temporal CNN Encoder (S1)",
         "Linear(7->32)+LN+GELU + TimeEnc(4 freqs)\n2× MaskedTemporalConvBlock (Conv1d k=3)\nMaskAwarePooling -> 32-d + avail(1) = 33-d", fc="#F0F9FF", ec="#0369A1", fontsize_t=8.6)
    _box(ax, 0.24, 0.49, 0.21, 0.15, "1D Temporal CNN Encoder (S2)",
         "Linear(7->32)+LN+GELU + TimeEnc(4 freqs)\n2× MaskedTemporalConvBlock (Conv1d k=3)\nMaskAwarePooling -> 32-d + avail(1) = 33-d", fc="#F0FDF4", ec="#15803D", fontsize_t=8.6)
    _box(ax, 0.24, 0.29, 0.21, 0.15, "1D Temporal CNN Encoder (LS)",
         "Linear(5->32)+LN+GELU + TimeEnc(4 freqs)\n2× MaskedTemporalConvBlock (Conv1d k=3)\nMaskAwarePooling -> 32-d + avail(1) = 33-d", fc="#FFFBEB", ec="#B45309", fontsize_t=8.6)
    _box(ax, 0.24, 0.08, 0.21, 0.15, "Static MLP Branch",
         "Linear(48->64)+LN+GELU+Drop(0.15)\nLinear(64->32)+LN+GELU+Drop(0.15)\nOutput: 32-d embedding", fc="#FAF5FF", ec="#7E22CE", fontsize_t=8.6)

    # Column 3: Concat & Shared Fusion
    _box(ax, 0.50, 0.34, 0.15, 0.28, "Concat + Shared\nFusion Layer",
         "Concat: 33 + 33 + 33 + 32\n= 131-d vector\n\nLinear(131 -> 64)\nLayerNorm + GELU\nDropout(0.15)\nOutput z_shared: 64-d", fc="#ECFEFF", ec="#0F766E", fontsize_t=9.0)

    # Column 4: Separate Task Towers (No Attention)
    _box(ax, 0.70, 0.54, 0.145, 0.22, "pH Task Tower\n(No Attention)",
         "Linear(64->32)+LN+GELU\nDropout(0.15)\nLinear(32->32)+LN+GELU\nOutput h_ph: 32-d", fc="#ECFDF5", ec="#166534", fontsize_t=8.6)
    _box(ax, 0.70, 0.20, 0.145, 0.22, "OC Task Tower\n(No Attention)",
         "Linear(64->32)+LN+GELU\nDropout(0.15)\nLinear(32->32)+LN+GELU\nOutput h_oc: 32-d", fc="#FFF7ED", ec="#C2410C", fontsize_t=8.6)

    # Column 5: Independent Regression Heads
    _box(ax, 0.885, 0.57, 0.095, 0.16, "pH Head", "Linear(32->1)\nph_clean\n(pH units)", fc="#166534", ec="#14532D", title_color="#FFFFFF", sub_color="#DCFCE7")
    _box(ax, 0.885, 0.23, 0.095, 0.16, "OC Head", "Linear(32->1)\noc_pct_clean\n(% OC)", fc="#C2410C", ec="#9A3412", title_color="#FFFFFF", sub_color="#FFEDD5")

    # Arrows
    for y in (0.765, 0.565, 0.365, 0.155):
        _arrow(ax, 0.19, y, 0.24, y)
    _arrow(ax, 0.45, 0.765, 0.50, 0.56, color="#0369A1")
    _arrow(ax, 0.45, 0.565, 0.50, 0.50, color="#15803D")
    _arrow(ax, 0.45, 0.365, 0.50, 0.45, color="#B45309")
    _arrow(ax, 0.45, 0.155, 0.50, 0.39, color="#7E22CE")

    _arrow(ax, 0.65, 0.52, 0.70, 0.65, color="#166534", label="z_shared (64)")
    _arrow(ax, 0.65, 0.43, 0.70, 0.31, color="#C2410C", label="z_shared (64)")

    _arrow(ax, 0.845, 0.65, 0.885, 0.65, color="#166534")
    _arrow(ax, 0.845, 0.31, 0.885, 0.31, color="#C2410C")

    # Footer note
    ax.text(0.5, 0.025,
            "Note: Strictly 1D temporal sequences over irregular satellite observation dates — NO 2D spatial image CNN patches exist. "
            "Training loss: equal-weighted masked Huber (delta=1.0, weight_ph=0.5, weight_oc=0.5) on z-scored targets. "
            "Cohort A confirmatory (n=948): pH MAE 0.618444 (R² 0.452730) | OC MAE 0.302750 (R² 0.219204, RMSE 0.524030).",
            ha="center", va="center", fontsize=7.6, color="#475569", style="italic")

    _save_both(fig, "arch01_multitask_m03_temporal_cnn")


def draw_m05() -> None:
    fig, ax = plt.subplots(figsize=(15.4, 7.6))
    fig.patch.set_facecolor("#FAFDF9")
    ax.set_facecolor("#FAFDF9")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.958, "AgriFusion M05 Architecture — 1D Temporal CNN + Bidirectional Cross-Task Attention + Modality Dropout (S7_M05)",
            ha="center", va="center", fontsize=12.8, fontweight="bold", color="#14532D")
    ax.text(0.5, 0.918,
            "88,709 trainable params (+34,304 / +63.05% vs M03)  |  405.5 KB bundle  |  106.94 ms CPU batch (n=948; single local timing)  |  "
            "Modality Dropout: p=0.15 (training only)  |  Cross-Task Attn: K=4 tokens, d=32, 4 heads",
            ha="center", va="center", fontsize=8.3, color="#334155")

    # Inputs
    _box(ax, 0.015, 0.70, 0.145, 0.14, "Sentinel-1 (1D Seq)", "vv_db, vh_db, rvi (45d)\n7-d + pad/avail masks", fc="#E0F2FE", ec="#0369A1", fontsize_t=8.3)
    _box(ax, 0.015, 0.50, 0.145, 0.14, "Sentinel-2 (1D Seq)", "ndvi, ndmi, bsi (45d)\n7-d + pad/avail masks", fc="#DCFCE7", ec="#15803D", fontsize_t=8.3)
    _box(ax, 0.015, 0.30, 0.145, 0.14, "Landsat 8/9 (1D Seq)", "lst_c, ndvi (60d)\n5-d + pad/avail masks", fc="#FEF3C7", ec="#B45309", fontsize_t=8.3)
    _box(ax, 0.015, 0.09, 0.145, 0.14, "Static Wx + Terrain", "44 raw + 4 miss flags\nstatic_dim = 48", fc="#F3E8FF", ec="#7E22CE", fontsize_t=8.3)

    # Modality dropout gate (dashed box around S1/S2/LS only!)
    drop_zone = FancyBboxPatch((0.175, 0.275), 0.088, 0.585, boxstyle="round,pad=0.01,rounding_size=0.015",
                               linewidth=1.5, edgecolor="#DC2626", facecolor="#FEF2F2", linestyle="--", zorder=1)
    ax.add_patch(drop_zone)
    ax.text(0.219, 0.845, "Training-Only\nDropout p=0.15", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#991B1B", zorder=4)
    _box(ax, 0.183, 0.71, 0.072, 0.09, "Drop\nS1?", "zero x,\navail=0", fc="#FFFFFF", ec="#DC2626", lw=1.0, fontsize_t=7.3, fontsize_s=6.5)
    _box(ax, 0.183, 0.51, 0.072, 0.09, "Drop\nS2?", "zero x,\navail=0", fc="#FFFFFF", ec="#DC2626", lw=1.0, fontsize_t=7.3, fontsize_s=6.5)
    _box(ax, 0.183, 0.31, 0.072, 0.09, "Drop\nLS?", "zero x,\navail=0", fc="#FFFFFF", ec="#DC2626", lw=1.0, fontsize_t=7.3, fontsize_s=6.5)

    # Encoders
    _box(ax, 0.285, 0.70, 0.165, 0.14, "1D Temporal CNN (S1)", "TimeEnc(4) + 2× Conv1d(k=3)\nMaskAwarePool -> 33-d", fc="#F0F9FF", ec="#0369A1", fontsize_t=8.1)
    _box(ax, 0.285, 0.50, 0.165, 0.14, "1D Temporal CNN (S2)", "TimeEnc(4) + 2× Conv1d(k=3)\nMaskAwarePool -> 33-d", fc="#F0FDF4", ec="#15803D", fontsize_t=8.1)
    _box(ax, 0.285, 0.30, 0.165, 0.14, "1D Temporal CNN (LS)", "TimeEnc(4) + 2× Conv1d(k=3)\nMaskAwarePool -> 33-d", fc="#FFFBEB", ec="#B45309", fontsize_t=8.1)
    _box(ax, 0.285, 0.09, 0.165, 0.14, "Static MLP Branch", "48->64->32 (LN+GELU+Drop)\nOutput: 32-d", fc="#FAF5FF", ec="#7E22CE", fontsize_t=8.1)

    # Shared Fusion
    _box(ax, 0.48, 0.35, 0.105, 0.26, "Shared\nFusion", "Cat 131-d\n-> 64-d\nLN+GELU\nDrop(0.15)\nz_shared", fc="#ECFEFF", ec="#0F766E", fontsize_t=8.4)

    # Bidirectional Cross-Task Attention block
    cta_bg = FancyBboxPatch((0.612, 0.255), 0.158, 0.455, boxstyle="round,pad=0.012,rounding_size=0.016",
                            linewidth=1.6, edgecolor="#1D4ED8", facecolor="#EFF6FF", zorder=1)
    ax.add_patch(cta_bg)
    ax.text(0.691, 0.695, "Bidirectional Cross-Task\nAttention (K=4, d=32, 4h)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#1E3A8A", zorder=4)
    _box(ax, 0.625, 0.505, 0.132, 0.125, "pH Token Bank (K=4)", "tok_ph + slot_emb\nQ=pH attends K,V=OC\n+LN + FFN + mean -> 32-d", fc="#FFFFFF", ec="#1D4ED8", lw=1.1, fontsize_t=7.5, fontsize_s=6.4)
    _box(ax, 0.625, 0.285, 0.132, 0.125, "OC Token Bank (K=4)", "tok_oc + slot_emb\nQ=OC attends K,V=pH\n+LN + FFN + mean -> 32-d", fc="#FFFFFF", ec="#1D4ED8", lw=1.1, fontsize_t=7.5, fontsize_s=6.4)
    # Bidirectional exchange arrows
    _arrow(ax, 0.668, 0.415, 0.668, 0.502, color="#1D4ED8", lw=1.2)
    _arrow(ax, 0.714, 0.502, 0.714, 0.415, color="#1D4ED8", lw=1.2)

    # Task Towers (concat z_shared 64 + ctx 32 = 96)
    _box(ax, 0.798, 0.515, 0.098, 0.16, "pH Tower", "Cat [z_sh, ctx_ph]\n96 -> 32\nLN+GELU+Drop", fc="#ECFDF5", ec="#166534", fontsize_t=8.1, fontsize_s=6.8)
    _box(ax, 0.798, 0.265, 0.098, 0.16, "OC Tower", "Cat [z_sh, ctx_oc]\n96 -> 32\nLN+GELU+Drop", fc="#FFF7ED", ec="#C2410C", fontsize_t=8.1, fontsize_s=6.8)

    # Heads
    _box(ax, 0.916, 0.528, 0.072, 0.135, "pH\nHead", "32->1\nph_clean", fc="#166534", ec="#14532D", title_color="#FFFFFF", sub_color="#DCFCE7", fontsize_t=8.0, fontsize_s=6.6)
    _box(ax, 0.916, 0.278, 0.072, 0.135, "OC\nHead", "32->1\noc_pct", fc="#C2410C", ec="#9A3412", title_color="#FFFFFF", sub_color="#FFEDD5", fontsize_t=8.0, fontsize_s=6.6)

    # Arrows
    for y in (0.755, 0.555, 0.355):
        _arrow(ax, 0.16, y, 0.183, y, color="#334155")
        _arrow(ax, 0.255, y, 0.285, y, color="#334155")
    _arrow(ax, 0.16, 0.16, 0.285, 0.16, color="#7E22CE")

    _arrow(ax, 0.45, 0.77, 0.48, 0.55, color="#0369A1")
    _arrow(ax, 0.45, 0.57, 0.48, 0.50, color="#15803D")
    _arrow(ax, 0.45, 0.37, 0.48, 0.45, color="#B45309")
    _arrow(ax, 0.45, 0.16, 0.48, 0.39, color="#7E22CE")

    _arrow(ax, 0.585, 0.52, 0.625, 0.565, color="#1D4ED8")
    _arrow(ax, 0.585, 0.43, 0.625, 0.35, color="#1D4ED8")
    # Skip z_shared arcs to towers
    ax.annotate("", xy=(0.847, 0.678), xytext=(0.532, 0.612),
                arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.1, ls=":", connectionstyle="arc3,rad=-0.26"), zorder=2)
    ax.text(0.691, 0.753, "skip: z_shared (64-d)", ha="center", va="center", fontsize=6.7, color="#0F766E", fontweight="semibold")
    ax.annotate("", xy=(0.847, 0.262), xytext=(0.532, 0.348),
                arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.1, ls=":", connectionstyle="arc3,rad=0.26"), zorder=2)
    ax.text(0.691, 0.193, "skip: z_shared (64-d)", ha="center", va="center", fontsize=6.7, color="#0F766E", fontweight="semibold")

    _arrow(ax, 0.757, 0.567, 0.798, 0.59, color="#166534")
    _arrow(ax, 0.757, 0.347, 0.798, 0.34, color="#C2410C")
    _arrow(ax, 0.896, 0.595, 0.916, 0.595, color="#166534")
    _arrow(ax, 0.896, 0.345, 0.916, 0.345, color="#C2410C")

    ax.text(0.5, 0.032,
            "Attribution Caution: M05 bundles (1) bidirectional cross-task attention + (2) p=0.15 modality dropout + (3) +34,304 extra params (+63.05%). "
            "Performance differences vs M03 reflect this combined package — NOT attention alone. Strictly 1D temporal sequences (zero 2D spatial image CNNs). "
            "Cross-task attention operates ONLY on latent input tokens (never ground-truth targets).",
            ha="center", va="center", fontsize=7.5, color="#7F1D1D", style="italic")

    _save_both(fig, "arch02_multitask_m05_cross_attn_moddrop")


def draw_system_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 7.8))
    fig.patch.set_facecolor("#FAFDF9")
    ax.set_facecolor("#FAFDF9")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.955, "AgriFusion End-to-End Research & Platform Separation Architecture (Phase 7 Final)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#14532D")
    ax.text(0.5, 0.915,
            "Clear separation of (1) Deterministic indices & OpenFarm live platform, (2) Externally pretrained FTW, and (3) Custom-trained offline research models (0 deployed)",
            ha="center", va="center", fontsize=8.3, color="#334155")

    # Swimlane 1: Data & Feature Layer (Phase 4-5)
    l1 = FancyBboxPatch((0.02, 0.61), 0.96, 0.25, boxstyle="round,pad=0.01,rounding_size=0.015",
                        linewidth=1.3, edgecolor="#0369A1", facecolor="#F0F9FF", zorder=1)
    ax.add_patch(l1)
    ax.text(0.035, 0.84, "A. Offline Research Data & Feature Engineering (Phase 4–5)", fontsize=8.8, fontweight="bold", color="#075985")
    _box(ax, 0.04, 0.64, 0.20, 0.16, "Soil Ground Truth", "SHC/SLUSI GPS: 5,181,660 raw\nCanonical: 5,124,657\nISRIC WoSIS: 9,456 obs / 1,192 horiz.", fc="#FFFFFF", ec="#0369A1", fontsize_t=8.2)
    _box(ax, 0.275, 0.64, 0.22, 0.16, "GEE Satellite Extraction", "S1 GRD sigma0 (45d seq)\nS2 SR Harmonized (45d seq)\nLandsat 8/9 C2 L2 (60d seq)", fc="#FFFFFF", ec="#0369A1", fontsize_t=8.2)
    _box(ax, 0.53, 0.64, 0.20, 0.16, "Weather & Terrain", "ERA5-Land Daily (34 feat)\nCopernicus DEM + MERIT\nHydro TWI (10 feat)", fc="#FFFFFF", ec="#0369A1", fontsize_t=8.2)
    _box(ax, 0.765, 0.64, 0.195, 0.16, "Spatial Split Governance", "50 km EPSG:7755 blocks\n10k Dev/Retro (1,156 blk)\n948 Confirmatory (59 blk)", fc="#FFFFFF", ec="#0F766E", fontsize_t=8.2)

    # Swimlane 2: Custom Research Models & Evaluation (Phase 6-7)
    l2 = FancyBboxPatch((0.02, 0.30), 0.96, 0.27, boxstyle="round,pad=0.01,rounding_size=0.015",
                        linewidth=1.3, edgecolor="#166534", facecolor="#F0FDF4", zorder=1)
    ax.add_patch(l2)
    ax.text(0.035, 0.55, "B. Offline Custom AI/ML Training & Confirmatory Evaluation (Phase 6–7) — ZERO Live Deployment", fontsize=8.8, fontweight="bold", color="#166534")
    _box(ax, 0.04, 0.33, 0.21, 0.18, "92 Trained Model Bundles", "86 single-target + 6 multitask\n= 98 heads (49 pH + 49 OC)\nPy3.11 sklearn/XGB | Py3.14 Torch", fc="#FFFFFF", ec="#166534", fontsize_t=8.2)
    _box(ax, 0.285, 0.33, 0.21, 0.18, "Phase 6 Step 8 Selection", "Dev-only selection (CV+Val)\nRetro Test n=1,500 exposed\n2026-12-17 | 8 bundles frozen", fc="#FFFFFF", ec="#166534", fontsize_t=8.2)
    _box(ax, 0.53, 0.33, 0.21, 0.18, "Phase 7 Steps 1–4 Eval", "948 unseen SHC sites (59 blk)\nTwo-stage sealed predictions\n9,480 primary | 33,180 total", fc="#FFFFFF", ec="#15803D", fontsize_t=8.2)
    _box(ax, 0.775, 0.33, 0.185, 0.18, "Step 5–6 Stats & UI", "1k/5k Block Bootstrap\n10k Sign-Flip + Holm\nMoran's I | Streamlit v2", fc="#DCFCE7", ec="#14532D", fontsize_t=8.2)

    # Swimlane 3: Live OpenFarm Stack (Untouched)
    l3 = FancyBboxPatch((0.02, 0.05), 0.96, 0.21, boxstyle="round,pad=0.01,rounding_size=0.015",
                        linewidth=1.3, edgecolor="#B45309", facecolor="#FFFBEB", zorder=1)
    ax.add_patch(l3)
    ax.text(0.035, 0.24, "C. Live OpenFarm Web Application (8 Healthy Docker Services) — Separate From Research Weights", fontsize=8.8, fontweight="bold", color="#92400E")
    _box(ax, 0.04, 0.075, 0.21, 0.13, "Next.js Web UI (:3000)", "Links 'Model Performance'\n-> Streamlit (:8501)\nNEXT_PUBLIC_MODEL_PERF...", fc="#FFFFFF", ec="#B45309", fontsize_t=8.0)
    _box(ax, 0.285, 0.075, 0.21, 0.13, "FastAPI + Celery + DB", "PostGIS, Redis, Silo S3,\nTiTiler COGs, OAuth,\nSHC/WoSIS/SoilGrids APIs", fc="#FFFFFF", ec="#B45309", fontsize_t=8.0)
    _box(ax, 0.53, 0.075, 0.21, 0.13, "Pretrained FTW (External)", "ml-processor boundary seg.\nInference-only upstream\n0 India IoU labels (Not Eval.)", fc="#FEF3C7", ec="#B45309", fontsize_t=8.0)
    _box(ax, 0.775, 0.075, 0.185, 0.13, "Deterministic Pipelines", "NDVI/EVI/SAVI/NDWI/NDMI\nS1 gamma0 Lee | Open-Meteo\nD8 3×3 km TWI (No custom ML)", fc="#FEF3C7", ec="#B45309", fontsize_t=8.0)

    # Arrows between layers
    _arrow(ax, 0.24, 0.72, 0.275, 0.72, color="#0369A1")
    _arrow(ax, 0.495, 0.72, 0.53, 0.72, color="#0369A1")
    _arrow(ax, 0.73, 0.72, 0.765, 0.72, color="#0369A1")
    _arrow(ax, 0.86, 0.64, 0.86, 0.515, color="#0F766E", label="frozen splits")
    _arrow(ax, 0.25, 0.42, 0.285, 0.42, color="#166534")
    _arrow(ax, 0.495, 0.42, 0.53, 0.42, color="#166534")
    _arrow(ax, 0.74, 0.42, 0.775, 0.42, color="#166534")
    # Link Web UI -> Streamlit v2 (dashed)
    _arrow(ax, 0.145, 0.205, 0.86, 0.328, color="#B45309", ls="--", label="external browser link :8501")

    ax.text(0.5, 0.018,
            "Phase 8 Boundary: Production deployment remains BLOCKED pending schema adapters (sigma0/gamma0, ET0 bias, MERIT TWI, S2/LS seqs), "
            "point-to-polygon validation, and independent field-level prediction-interval calibration.",
            ha="center", va="center", fontsize=7.6, color="#7C2D12", style="italic")

    _save_both(fig, "arch03_agrifusion_system_pipeline")


def main() -> None:
    draw_m03()
    draw_m05()
    draw_system_pipeline()
    print("Generated 3 architecture diagrams (6 files PNG+SVG) in", DIAG_DIR)


if __name__ == "__main__":
    main()
