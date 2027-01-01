"""Phase 8 Step 3 — Generate research-quality PNG & SVG visualizations (normalized local coordinates ONLY).

Zero raw WGS84 GPS coordinates, zero private owner/UID info, zero fabricated charts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MplPath
from shapely.geometry import shape

OUT_DIR = Path(__file__).resolve().parent / "phase8_step3_output"
LOGS_DIR = OUT_DIR / "logs"
CHARTS_DIR = OUT_DIR / "charts"
DIAG_DIR = OUT_DIR / "diagrams"


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_shapely_poly(ax, geom, fc="#d1fae5", ec="#065f46", lw=1.6, alpha=0.85):
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for poly in polys:
        verts = []
        codes = []
        for ring in [poly.exterior] + list(poly.interiors):
            coords = np.asarray(ring.coords)
            verts.extend(coords.tolist())
            codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(coords) - 2) + [MplPath.CLOSEPOLY])
        patch = PathPatch(MplPath(verts, codes), facecolor=fc, edgecolor=ec, lw=lw, alpha=alpha)
        ax.add_patch(patch)


def main() -> None:
    geoms = json.loads((LOGS_DIR / "normalized_geoms_local.json").read_text(encoding="utf-8"))
    step3_sum = json.loads((LOGS_DIR / "phase8_step3_summary.json").read_text(encoding="utf-8"))
    ood = json.loads((LOGS_DIR / "step2_ood_reaudit.json").read_text(encoding="utf-8"))
    geom_df = pd.read_csv(OUT_DIR / "AGRIFUSION_FIELD_GEOMETRY_METRICS.csv")
    sup_df = pd.read_csv(OUT_DIR / "AGRIFUSION_NATIVE_PIXEL_SUPPORT.csv")
    samp_df = pd.read_csv(OUT_DIR / "AGRIFUSION_SPATIAL_SAMPLING_COMPARISON.csv")
    buf_df = pd.read_csv(OUT_DIR / "AGRIFUSION_BUFFER_CONTAINMENT_ANALYSIS.csv")
    het_df = pd.read_csv(OUT_DIR / "AGRIFUSION_SPATIAL_FEATURE_HETEROGENEITY.csv")
    date_df = pd.read_csv(OUT_DIR / "AGRIFUSION_OPERATIONAL_DATE_SENSITIVITY.csv")

    for alias, stem, title_lbl in [
        ("Field_11_populated", "fig_01_field11_normalized_geometry", "Field 11 (Populated, Normalized Local Meters)"),
        ("Field_43_populated", "fig_02_field43_normalized_geometry", "Field 43 (Populated, Normalized Local Meters)"),
    ]:
        info = geoms[alias]
        g = shape(info["geom_local_geojson"])
        fig, ax = plt.subplots(figsize=(7.6, 5.8))
        _plot_shapely_poly(ax, g, fc="#bbf7d0", ec="#14532d", lw=1.7)
        cx, cy = info["centroid_local"]
        rx, ry = info["rep_local"]
        px, py = info["pole_local"]
        ax.scatter([cx], [cy], c="#dc2626" if not info["centroid_inside"] else "#ea580c", marker="X", s=110, zorder=5,
                   label=f"Method A Centroid ({'INSIDE' if info['centroid_inside'] else 'OUTSIDE/HOLE!'})")
        ax.scatter([rx], [ry], c="#2563eb", marker="s", s=70, zorder=5, label="Shapely representative_point()")
        ax.scatter([px], [py], c="#7c3aed", marker="*", s=160, zorder=6, label=f"Method B Max-Interior (clr={info['pole_clearance_m']:.1f} m)")
        ax.add_patch(Circle((px, py), info["pole_clearance_m"], fill=False, ec="#7c3aed", ls="--", lw=1.3, label="Max Inscribed Circle"))
        ax.set_aspect("equal", adjustable="box")
        minx, miny, maxx, maxy = g.bounds
        pad = max(maxx - minx, maxy - miny) * 0.14
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        ax.set_xlabel("Local Easting Offset (m, SW corner = 0)")
        ax.set_ylabel("Local Northing Offset (m, SW corner = 0)")
        ax.set_title(f"{title_lbl}\nArea={info['area_ha_utm']:.4f} ha | Compactness={info['compactness']:.4f} | Holes={info['interior_holes']}", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=7.8, loc="best", frameon=True)
        ax.grid(alpha=0.25)
        _save(fig, CHARTS_DIR, stem)

    # Fig 3: Distributed Sampling & Hybrid Adaptive Comparison (side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))
    for ax, alias, lbl in zip(axes, ["Field_11_populated", "Field_43_populated"], ["Field 11 (0.98 ha)", "Field 43 (4.47 ha)"]):
        info = geoms[alias]
        g = shape(info["geom_local_geojson"])
        _plot_shapely_poly(ax, g, fc="#e0f2fe", ec="#0c4a6e", lw=1.5)
        c9 = info["method_c_k"]["9"]
        me = info["method_e_points"]
        if c9:
            ax.scatter([p[0] for p in c9], [p[1] for p in c9], c="#0284c7", s=45, zorder=4, label=f"Method C (k=9 req, {len(c9)} achieved)")
        if me:
            ax.scatter([p[0] for p in me], [p[1] for p in me], c="#dc2626", marker="^", s=95, zorder=5, label=f"Method E Hybrid (k={len(me)})")
        ax.set_aspect("equal", adjustable="box")
        minx, miny, maxx, maxy = g.bounds
        pad = max(maxx - minx, maxy - miny) * 0.14
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        ax.set_title(f"{lbl} — Methods C & E (Local m)", fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Local Easting (m)")
        ax.set_ylabel("Local Northing (m)")
        ax.legend(fontsize=8.0, loc="best")
        ax.grid(alpha=0.25)
    _save(fig, CHARTS_DIR, "fig_03_distributed_and_hybrid_sampling")

    # Fig 4: Research Buffer Containment Overlays (20m S1/S2, 30m LS, 45m Ter at Max-Interior Point)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))
    for ax, alias, lbl in zip(axes, ["Field_11_populated", "Field_43_populated"], ["Field 11 (0.98 ha)", "Field 43 (4.47 ha)"]):
        info = geoms[alias]
        g = shape(info["geom_local_geojson"])
        _plot_shapely_poly(ax, g, fc="#f0fdf4", ec="#166534", lw=1.6)
        px, py = info["pole_local"]
        for r, col, name in [(45, "#c2410c", "Terrain 45 m buf"), (30, "#ca8a04", "Landsat 30 m buf"), (20, "#2563eb", "S1/S2 20 m buf")]:
            ax.add_patch(Circle((px, py), r, fill=False, ec=col, lw=1.6, ls="--" if r > 20 else "-", label=name))
        ax.scatter([px], [py], c="#111827", s=40, zorder=6)
        ax.set_aspect("equal", adjustable="box")
        minx, miny, maxx, maxy = g.bounds
        pad = max(55.0, max(maxx - minx, maxy - miny) * 0.16)
        ax.set_xlim(min(minx, px - 50) - 10, max(maxx, px + 50) + 10)
        ax.set_ylim(min(miny, py - 50) - 10, max(maxy, py + 50) + 10)
        ax.set_title(f"{lbl} — Unclipped Research Buffers at Max-Interior Pt", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Local Easting (m)")
        ax.set_ylabel("Local Northing (m)")
        ax.legend(fontsize=7.8, loc="best")
        ax.grid(alpha=0.25)
    _save(fig, CHARTS_DIR, "fig_04_research_buffer_containment_overlay")

    # Fig 5: Buffer Inside-Field % & Boundary Contamination (Method B vs Method A vs Method C k=5)
    sub_b = buf_df[(buf_df["field_alias"].isin(["Field_11_populated", "Field_43_populated"])) & (buf_df["strategy"].isin(["A_centroid", "B_max_interior_point", "C_distributed_k5", "E_hybrid_adaptive"]))]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), sharey=True)
    mods = ["sentinel1", "sentinel2", "landsat", "terrain"]
    mlbls = ["S1 (20m)", "S2 (20m)", "LS (30m)", "Ter (45m)"]
    x = np.arange(len(mods))
    for ax, alias in zip(axes, ["Field_11_populated", "Field_43_populated"]):
        for idx_s, (st, col) in enumerate([("A_centroid", "#ef4444"), ("B_max_interior_point", "#2563eb"), ("C_distributed_k5", "#059669"), ("E_hybrid_adaptive", "#7c3aed")]):
            ys = [float(sub_b[(sub_b["field_alias"] == alias) & (sub_b["strategy"] == st) & (sub_b["modality"] == m)]["mean_inside_field_pct"].iloc[0]) for m in mods]
            ax.bar(x + (idx_s - 1.5) * 0.19, ys, 0.18, color=col, label=st)
        ax.axhline(100.0, color="#0f172a", ls=":", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(mlbls)
        ax.set_ylim(0, 112)
        ax.set_title(alias.replace("_", " "), fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean % of Research Buffer Inside Field (Unclipped)")
    axes[1].legend(fontsize=8.0, loc="lower left")
    fig.suptitle("Research Buffer Containment vs Boundary Leakage (Higher = Less Neighbor Contamination)", fontsize=11.0, fontweight="bold")
    _save(fig, CHARTS_DIR, "fig_05_buffer_containment_and_leakage")

    # Fig 6: Native Satellite Pixel Support (Area-Equivalent Pixels, log scale)
    s_real = sup_df[(sup_df["field_alias"].isin(["Field_11_populated", "Field_43_populated"])) & (sup_df["native_res_m"] < 1000)]
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    mod_names = s_real[s_real["field_alias"] == "Field_11_populated"]["modality"].tolist()
    short_m = ["S1 10m", "S2 10m", "S2 20m", "LS Opt 30m", "LS TIRS 100m", "DEM 30m", "MERIT 90m"]
    xm = np.arange(len(short_m))
    y11 = s_real[s_real["field_alias"] == "Field_11_populated"]["area_native_pixel_equivalents"].tolist()
    y43 = s_real[s_real["field_alias"] == "Field_43_populated"]["area_native_pixel_equivalents"].tolist()
    b1 = ax.bar(xm - 0.19, y11, 0.36, label="Field 11 (0.98 ha)", color="#0284c7")
    b2 = ax.bar(xm + 0.19, y43, 0.36, label="Field 43 (4.47 ha)", color="#059669")
    for b, v in list(zip(b1, y11)) + list(zip(b2, y43)):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.1f}", ha="center", fontsize=7.6)
    ax.axhline(1.0, color="#dc2626", ls="--", lw=1.2, label="1.0 native pixel threshold")
    ax.set_yscale("log")
    ax.set_xticks(xm)
    ax.set_xticklabels(short_m, fontsize=9)
    ax.set_ylabel("Area-Equivalent Native Pixels (log scale)")
    ax.set_title("Native Pixel Support by Modality (ERA5-Land 11.1 km = 0.00008 / 0.00036 px equiv — Omitted from Log Axis)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "fig_06_native_pixel_support")

    # Fig 7: Sampling Density (k) vs Boundary Clearance & Achievable Count
    c_df = samp_df[samp_df["strategy"].str.startswith("C_distributed_") & samp_df["field_alias"].isin(["Field_11_populated", "Field_43_populated"])]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for alias, col in [("Field_11_populated", "#0284c7"), ("Field_43_populated", "#059669")]:
        sub = c_df[c_df["field_alias"] == alias].sort_values("k_requested")
        axes[0].plot(sub["k_requested"], sub["k_achieved"], marker="o", lw=2.0, color=col, label=alias)
        axes[1].plot(sub["k_requested"], sub["mean_boundary_clearance_m"], marker="s", lw=2.0, color=col, label=alias)
    axes[0].plot([1, 25], [1, 25], color="#94a3b8", ls=":", label="1:1 requested = achieved")
    axes[0].set_xlabel("Requested Sample Budget k (min spacing = 20 m)")
    axes[0].set_ylabel("Achieved Interior Points")
    axes[0].set_title("Feasible Interior Sample Count vs Budget k", fontsize=10.2, fontweight="bold")
    axes[0].legend(fontsize=8.2)
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("Requested Sample Budget k")
    axes[1].set_ylabel("Mean Clearance to Nearest Boundary/Hole (m)")
    axes[1].set_title("Geometric Clearance Decay as Density k Increases", fontsize=10.2, fontweight="bold")
    axes[1].legend(fontsize=8.2)
    axes[1].grid(alpha=0.25)
    _save(fig, CHARTS_DIR, "fig_07_sampling_density_vs_clearance")

    # Fig 8: Within-Field Feature Heterogeneity (Live PC/Element84 Exploratory Only!)
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    vars_plot = ["NDVI", "EVI", "SAVI", "NDMI", "NDWI", "LANDSAT_NDVI", "LANDSAT_NDMI", "RVI"]
    xv = np.arange(len(vars_plot))
    h11 = [float(het_df[(het_df["field_alias"] == "Field_11_populated") & (het_df["variable"] == v)]["avg_within_field_std"].iloc[0]) for v in vars_plot]
    h43 = [float(het_df[(het_df["field_alias"] == "Field_43_populated") & (het_df["variable"] == v)]["avg_within_field_std"].iloc[0]) for v in vars_plot]
    ax.bar(xv - 0.19, h11, 0.36, color="#0284c7", label="Field 11 (0.98 ha)")
    ax.bar(xv + 0.19, h43, 0.36, color="#059669", label="Field 43 (4.47 ha)")
    ax.set_xticks(xv)
    ax.set_xticklabels(vars_plot, rotation=20, fontsize=8.8)
    ax.set_ylabel("Mean Within-Field Std Dev (dimensionless)")
    ax.set_title("Exploratory Live DB Within-Field Heterogeneity (PC/Element84 — INCOMPATIBLE w/ GEE Research Models!)\nNOT Soil pH / OC Variation; Reflects Mixed Pixels, Holes & Canopy", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "fig_08_live_db_exploratory_heterogeneity")

    # Fig 9: Operational Date Shift Sensitivity (Scenarios B & C vs A, n=160 matched dev rows)
    key_feats = ["wx_7d_temp_mean_c", "wx_7d_precip_sum_mm", "wx_30d_temp_mean_c", "wx_30d_precip_sum_mm", "wx_30d_et0_sum_mm", "wx_90d_temp_mean_c", "wx_90d_precip_sum_mm", "wx_90d_et0_sum_mm"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    for ax, sub_feats, unit_lbl in [
        (axes[0], ["wx_7d_temp_mean_c", "wx_30d_temp_mean_c", "wx_90d_temp_mean_c"], "Mean |Δ| (°C)"),
        (axes[1], ["wx_7d_precip_sum_mm", "wx_30d_precip_sum_mm", "wx_90d_precip_sum_mm", "wx_30d_et0_sum_mm", "wx_90d_et0_sum_mm"], "Mean |Δ| (mm)"),
    ]:
        xf = np.arange(len(sub_feats))
        yb = [float(date_df[(date_df["feature_name"] == f) & (date_df["comparison"] == "B_minus_A_shortened_89d")]["mean_abs_diff"].iloc[0]) for f in sub_feats]
        yc = [float(date_df[(date_df["feature_name"] == f) & (date_df["comparison"] == "C_minus_A_shifted_90d")]["mean_abs_diff"].iloc[0]) for f in sub_feats]
        ax.bar(xf - 0.19, yb, 0.36, color="#d97706", label="B−A (Day-0 dropped, shortened)")
        ax.bar(xf + 0.19, yc, 0.36, color="#2563eb", label="C−A (Strict shifted -1d full len)")
        ax.set_xticks(xf)
        ax.set_xticklabels([f.replace("wx_", "") for f in sub_feats], rotation=18, fontsize=8.0)
        ax.set_ylabel(unit_lbl)
        ax.legend(fontsize=8.0)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Operational Date-Shift Feature Sensitivity (n=160 Matched Dev Fixtures, Raw Daily ERA5-Land)", fontsize=10.6, fontweight="bold")
    _save(fig, CHARTS_DIR, "fig_09_operational_date_shift_sensitivity")

    # Fig 10: Historical Satellite Day-0 Incidence Across ALL 8,500 Dev Rows + OOD Re-Audit
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    d0 = step3_sum["date_shift"]["sat_day0_in_full_8500_dev"]["rows_with_day0"]
    lost = step3_sum["date_shift"]["sat_day0_in_full_8500_dev"]["rows_losing_entire_modality"]
    sens = ["s1", "s2", "ls"]
    slbl = ["Sentinel-1 (45d)", "Sentinel-2 (45d)", "Landsat (60d)"]
    xs = np.arange(3)
    axes[0].bar(xs - 0.19, [d0[s] for s in sens], 0.36, color="#f59e0b", label="Rows w/ Day-0 obs (n=8,500)")
    axes[0].bar(xs + 0.19, [lost[s] for s in sens], 0.36, color="#dc2626", label="Rows losing entire modality if dropped")
    for i, s in enumerate(sens):
        axes[0].text(i - 0.19, d0[s] + 15, str(d0[s]), ha="center", fontsize=8.2, fontweight="bold")
        axes[0].text(i + 0.19, lost[s] + 15, str(lost[s]), ha="center", fontsize=8.2, color="#991b1b")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(slbl)
    axes[0].set_ylabel("Development Rows (of 8,500)")
    axes[0].set_title("Satellite Day-0 Observation Incidence (Dev n=8,500)", fontsize=10.0, fontweight="bold")
    axes[0].legend(fontsize=7.8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Corrected Step 2 OOD counts (n=1,500 validation)
    fl_labels = ["Any OOD\n(151 / 10.07%)", "EXTREME_Z_GT_5\n(137)", "OUTSIDE_ENV\n(22)", "MULTI-FLAG\n(" + str(ood["rows_with_multiple_ood_reasons"]) + ")", "MISSING>=50%\n(3)"]
    fl_vals = [ood["validation_rows_flagged_any"], ood["flag_counts"]["EXTREME_Z_GT_5"], ood["flag_counts"]["OUTSIDE_TRAIN_ENVELOPE"], ood["rows_with_multiple_ood_reasons"], ood["flag_counts"]["EXCESSIVE_MISSINGNESS"]]
    axes[1].bar(fl_labels, fl_vals, color=["#1d4ed8", "#d97706", "#7c3aed", "#0f766e", "#dc2626"])
    for i, v in enumerate(fl_vals):
        axes[1].text(i, v + 3, str(v), ha="center", fontsize=8.6, fontweight="bold")
    axes[1].set_ylabel("Validation Rows (of 1,500)")
    axes[1].set_title("Corrected Step 2 OOD Counts (NOT '345' — Re-Audited)", fontsize=10.0, fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=7.5)
    axes[1].grid(axis="y", alpha=0.25)
    _save(fig, CHARTS_DIR, "fig_10_day0_incidence_and_corrected_ood")

    # Diagram 1: Recommended Spatial Extraction Architecture
    fig, ax = plt.subplots(figsize=(12.6, 4.9))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.1)
    ax.axis("off")
    ax.text(6.5, 4.78, "Recommended Provisional Spatial Extraction Architecture (Requires Owner Auth + Ground Truth)", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#102a43")

    def box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.3))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#102a43")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.4, color="#243b53", linespacing=1.3)

    box(0.3, 1.5, 2.5, 2.5, "1. Geometry Gate", "UTM Projection\nCheck validity / holes\nCentroid safe?\nMax-interior clearance\nCompactness / width", "#e0f2fe", "#0369a1")
    box(3.35, 1.5, 2.75, 2.5, "2. Adaptive Strategy (E)", "Small/Narrow: max-int 1-3\nMedium/Elong: 3-5 pts\nLarge: 5-9 pts\nPolylabel seed (holes safe)\nFlag <1.5 TIRS px!", "#f0fdf4", "#15803d")
    box(6.65, 1.5, 2.8, 2.5, "3. Feature Adapter (Step 2)", "Shared 11.1 km ERA5 cell\n(fetched ONCE per field!)\nPer-point S1/S2/LS/Ter\nExplicit status taxonomy\nOperational date gate", "#eef2ff", "#4338ca")
    box(10.0, 1.5, 2.65, 2.5, "4. Gating & Reporting", "SPATIAL_SUPPORT_*\nWEATHER_PUB_PENDING\nTrain-only OOD flags\nNO confidence %!\nFIELD_VALIDATION_REQD", "#fef3c7", "#b45309")
    for x1, x2 in [(2.85, 3.30), (6.15, 6.60), (9.50, 9.95)]:
        ax.annotate("", xy=(x2, 2.75), xytext=(x1, 2.75), arrowprops=dict(arrowstyle="->", lw=1.6, color="#334e68"))
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 0.3), 12.35, 0.72, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor="#fee2e2", edgecolor="#991b1b", lw=1.1))
    ax.text(6.48, 0.66, "SCIENTIFIC BOUNDARY: Provisional engineering workflow ONLY. Field 11/43 fresh GEE extraction = WAITING_FOR_AUTHORIZATION.\nGate 7 (Point-to-Polygon), Gate 10 (Conformal Intervals), Gate 15 (Independent Field Lab Validation) remain BLOCKED/PARTIAL until ground truth exists.", ha="center", va="center", fontsize=7.6, color="#7f1d1d", fontweight="bold")
    _save(fig, DIAG_DIR, "diag_01_recommended_spatial_extraction_arch")

    print("GENERATED 10 CHARTS + 1 ARCHITECTURE DIAGRAM (PNG + SVG = 22 FILES)")


if __name__ == "__main__":
    main()
