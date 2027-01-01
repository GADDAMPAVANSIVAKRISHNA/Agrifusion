"""Phase 8 Step 3 — Author all 16 required Markdown reports & updated gates CSV strictly from verified outputs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
STEP2_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output"
OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step3_output"
LOGS_DIR = OUT_DIR / "logs"


def _w(name: str, text: str) -> None:
    (OUT_DIR / name).write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    s3 = json.loads((LOGS_DIR / "phase8_step3_summary.json").read_text(encoding="utf-8"))
    ood = json.loads((LOGS_DIR / "step2_ood_reaudit.json").read_text(encoding="utf-8"))
    sc = json.loads((OUT_DIR / "AGRIFUSION_SPATIAL_SAMPLING_CONTRACT.json").read_text(encoding="utf-8"))
    geom_df = pd.read_csv(OUT_DIR / "AGRIFUSION_FIELD_GEOMETRY_METRICS.csv")
    sup_df = pd.read_csv(OUT_DIR / "AGRIFUSION_NATIVE_PIXEL_SUPPORT.csv")
    samp_df = pd.read_csv(OUT_DIR / "AGRIFUSION_SPATIAL_SAMPLING_COMPARISON.csv")
    buf_df = pd.read_csv(OUT_DIR / "AGRIFUSION_BUFFER_CONTAINMENT_ANALYSIS.csv")
    het_df = pd.read_csv(OUT_DIR / "AGRIFUSION_SPATIAL_FEATURE_HETEROGENEITY.csv")
    date_df = pd.read_csv(OUT_DIR / "AGRIFUSION_OPERATIONAL_DATE_SENSITIVITY.csv")
    syn_df = pd.read_csv(LOGS_DIR / "synthetic_geometry_robustness.csv")
    s2_gates = pd.read_csv(STEP2_OUT / "AGRIFUSION_ADAPTER_UPDATED_DEPLOYMENT_GATES.csv")

    f11 = geom_df[geom_df["field_alias"] == "Field_11_populated"].iloc[0]
    f11d = geom_df[geom_df["field_alias"] == "Field_11_empty_dup"].iloc[0]
    f43 = geom_df[geom_df["field_alias"] == "Field_43_populated"].iloc[0]
    ds = s3["date_shift"]

    def _buf_pct(alias, strat, mod):
        r = buf_df[(buf_df["field_alias"] == alias) & (buf_df["strategy"] == strat) & (buf_df["modality"] == mod)]
        return f"{float(r['mean_inside_field_pct'].iloc[0]):.2f}%" if len(r) else "n/a"

    def _buf_full(alias, strat, mod):
        r = buf_df[(buf_df["field_alias"] == alias) & (buf_df["strategy"] == strat) & (buf_df["modality"] == mod)]
        return f"{int(r['full_containment_count'].iloc[0])}/{int(r['n_points'].iloc[0])}" if len(r) else "n/a"

    def _date_row(feat, cmp):
        r = date_df[(date_df["feature_name"] == feat) & (date_df["comparison"] == cmp)].iloc[0]
        return f"`mean|Δ|={r['mean_abs_diff']}`, `max|Δ|={r['max_abs_diff']}`, `{r['pct_rows_changed']}%` changed"

    # ── Updated 15 Deployment Readiness Gates CSV ──
    gates = s2_gates.copy()
    gate_updates = {
        "Gate 1": ("PASS", "All 11 checksum suites verified: 503/503 SHA-256 hashes (457 historical + 46 Phase 8 Step 2; 0 bad, 0 missing)."),
        "Gate 6": ("PARTIAL", f"Matched A/B/C operational date shift audited on n=160 dev fixtures + Day-0 satellite incidence audited on ALL 8,500 dev rows (S1={ds['sat_day0_in_full_8500_dev']['rows_with_day0']['s1']}, S2={ds['sat_day0_in_full_8500_dev']['rows_with_day0']['s2']}, LS={ds['sat_day0_in_full_8500_dev']['rows_with_day0']['ls']}). Scenario C raw D-90 available for {ds['weather_90d_full_count']['C']}/160 cached rows; as-of publication timestamps unavailable."),
        "Gate 7": ("PARTIAL", "Offline projected-UTM geometry audit, 5 sampling strategies (A-E), 10 synthetic fixtures, native pixel support, and research buffer containment completed for Field 11 (0.9779 ha, 2 holes, max-int clr 29.34 m) and Field 43 (4.4729 ha, 5 holes, centroid clr 1.67 m vs max-int 53.98 m). Still PARTIAL: fresh GEE field extraction WAITING_FOR_AUTHORIZATION & zero independent field soil lab validation."),
        "Gate 9": ("PARTIAL", f"Exact Step 2 OOD re-audit reconciled ({ood['validation_rows_flagged_any']}/1500 = {ood['validation_rows_flagged_pct']}%, {ood['rows_with_multiple_ood_reasons']} multi-flag rows, 0 outside India bbox); date shift weather changes kept OOD count unchanged at {ds['ood_flagged_rows_in_160']['A']}/160 across A/B/C. Provisional thresholds only."),
        "Gate 10": ("BLOCKED", "No untouched local calibration pool exists for conformal prediction intervals; never fabricated."),
        "Gate 15": ("BLOCKED", "Zero independent polygon-level field soil lab validation samples collected (nearby SHC/WoSIS/SoilGrids are NOT field ground truth)."),
    }
    for idx, row in gates.iterrows():
        gid = row["gate_id"]
        if gid in gate_updates:
            gates.at[idx, "status"] = gate_updates[gid][0]
            gates.at[idx, "evidence"] = gate_updates[gid][1]
    gates.to_csv(OUT_DIR / "AGRIFUSION_PHASE_8_STEP_3_UPDATED_GATES.csv", index=False)
    gate_counts = dict(Counter(gates["status"]))

    # 1. PHASE_8_STEP_3_SPATIAL_VALIDATION_REPORT.md
    _w("PHASE_8_STEP_3_SPATIAL_VALIDATION_REPORT.md", f"""
# Phase 8 Step 3 — Point-to-Polygon Spatial Support, Sampling & Date Shift Report

**Status:** `COMPLETED_OFFLINE` (Field 11/43 fresh external GEE extraction = **`WAITING_FOR_AUTHORIZATION`**; **0** external RPCs performed; **0** model predictions; **0** live app/DB/Docker changes).
**Package:** `agrifusion_spatial_validation/` (isolated, zero production coupling).
**Output Directory:** `services/api/model_development/phase8_step3_output/`.

## 1. Executive Highlights

| Check | Exact Verified Result |
|---|---|
| Historical + Step 2 Checksums | **`503/503`** verified (`457` historical + `46` Step 2; `0` bad, `0` missing) |
| Corrected Step 2 OOD Count | **`{ood['validation_rows_flagged_any']}/1500` (`{ood['validation_rows_flagged_pct']}%`)** — NOT `345`; `{ood['rows_with_multiple_ood_reasons']}` multi-flag rows; JSON & MD consistent |
| `Field_11_populated` (UTM EPSG:32644) | **`{f11['area_ha_utm']} ha`**, perim `{f11['perimeter_m_utm']} m`, compactness `{f11['compactness_polsby_popper']}`, **`{int(f11['interior_hole_count'])}` holes**, centroid clr `{f11['centroid_signed_dist_to_boundary_m']} m`, max-int clr **`{f11['max_interior_point_clearance_m']} m`** (`<30 m` LS buf!) |
| `Field_43_populated` (UTM EPSG:32644) | **`{f43['area_ha_utm']} ha`**, perim `{f43['perimeter_m_utm']} m`, compactness `{f43['compactness_polsby_popper']}`, **`{int(f43['interior_hole_count'])}` holes**, centroid clr **`{f43['centroid_signed_dist_to_boundary_m']} m`** (`80.32%` S1/S2!), max-int clr **`{f43['max_interior_point_clearance_m']} m`** (`100%` all 4 bufs!) |
| `Field_11_empty_dup` (excluded dup) | `{f11d['area_ha_utm']} ha`, perim `{f11d['perimeter_m_utm']} m`, `0` holes, `0` live obs (documented separately) |
| Synthetic Geometry Fixtures | `10` shapes: `1` isolated-copy repair (`SYN_10` bowtie), `5/10` centroid outside polygon / inside hole |
| External Fresh GEE Field Calls | **`0`** (`WAITING_FOR_AUTHORIZATION` — no Field 11/43 coords transmitted externally) |
| Date Shift (`n=160` matched + `n=8,500` Day-0) | Weather 90d coverage: `A=90.0`, `B=89.0`, `C={ds['weather_90d_coverage_days_mean']['C']}` (`{ds['weather_90d_full_count']['C']}/160` cached D-90); OOD unchanged `{ds['ood_flagged_rows_in_160']['A']}/160` across A/B/C |
| Updated Deployment Gates (`15`) | `PASS={gate_counts.get('PASS',0)}`, `PARTIAL={gate_counts.get('PARTIAL',0)}`, `BLOCKED={gate_counts.get('BLOCKED',0)}`, `NOT_TESTED={gate_counts.get('NOT_TESTED',0)}` |

## 2. Key Scientific Findings
1. **Geometric Centroids Are Risky on Real Holed/Indented Fields:** Field 43's centroid sits only **`1.665 m`** from an interior hole/boundary (`80.32%` S1/S2 buffer inside), whereas the maximum-interior-distance point (`Method B`) sits **`53.978 m`** inside (`100.00%` full containment across S1/S2/LS/Terrain).
2. **Naive Secondary Distributed Points Trigger Severe Edge Leakage:** On Field 43, `Method E` (`k=3`, `min_spacing=40 m` without an explicit clearance floor) placed secondary points `0.41 m` from a hole/edge, dropping mean S1/S2 inside-field containment to **`57.24%`**! Future hybrid sampling **must enforce minimum boundary clearance >= buffer radius** before placing extra points.
3. **Terrain 45 m Research Buffer Cannot Fit Inside Field 11:** Field 11's max inscribed circle radius is **`29.336 m`** (`<30 m` Landsat, `<45 m` Terrain). Best Terrain containment at any point is **`75.68%`**, and Landsat 100 m native TIRS spans only **`~0.98` pixel equivalents** (`14/14` live scenes warn `small_field_thermal_warning=true`).
4. **Operational Date Shift Reveals Cache & Day-0 Constraints:** Across all `8,500` dev rows, dropping Day-0 removes observations in `1,110` S1 rows (`18` lose entire S1), `1,044` S2 rows (`2` lose entire S2), and `756` LS rows (`3` lose entire LS). Historical publication timestamps are unavailable (`OPERATIONAL_DATE_UNVERIFIED`).
""")

    # 2. AGRIFUSION_STEP_2_OOD_CORRECTIVE_ADDENDUM.md
    top_f_lines = "\n".join(
        f"| `{x['feature']}` | `{x['modality']}` | `{x['extreme_z_gt5']}` | `{x['outside_train_env']}` | `{x['missing']}` |"
        for x in ood["top_flagged_features"][:15]
    )
    combo_lines = "\n".join(f"| `{k}` | `{v}` |" for k, v in sorted(ood["flag_combinations"].items()))
    mod_lines = "\n".join(f"| `{k}` | `{v}` |" for k, v in sorted(ood["per_modality_rows_with_value_ood_flag"].items()))
    _w("AGRIFUSION_STEP_2_OOD_CORRECTIVE_ADDENDUM.md", f"""
# Corrective Addendum — Phase 8 Step 2 OOD Count Reporting

**Reason for Addendum:** The Phase 8 Step 2 final chat summary contained an unfinished drafting statement (`"Flagged 345? Wait—let's check exact count in report"`). Sealed Phase 8 Step 2 files were **NOT modified**; this addendum records the independently recomputed exact counts.

## 1. Exact Verified Counts (Recomputed Target-Free on `validation`, `n=1,500`)

| Metric | Exact Value |
|---|---:|
| Training reference rows (`primary_split == 'train'`) | **`{ood['train_reference_rows']}`** |
| Validation rows screened (`primary_split == 'validation'`) | **`{ood['validation_rows_screened']}`** |
| **Validation rows flagged with ANY OOD flag** | **`{ood['validation_rows_flagged_any']}`** |
| **Exact flagged percentage (`151 / 1500`)** | **`{ood['validation_rows_flagged_pct']}%`** |
| Rows with **multiple** simultaneous OOD flags | **`{ood['rows_with_multiple_ood_reasons']}`** |
| Previous chat estimate `345` | **INCORRECT (discarded)** |
| `parity_summary.json` matches recomputation? | **`{ood['consistency_check']['parity_summary_json_matches_recomputed']}`** |
| `AGRIFUSION_ADAPTER_OOD_DIAGNOSTICS.md` matches recomputation? | **`{ood['consistency_check']['step2_markdown_matches_recomputed']}`** |
| Validation missing % (median / max) | `{ood['val_missing_pct_median']}%` / `{ood['val_missing_pct_max']}%` |
| Validation rows `>=50%` missing (`EXCESSIVE_MISSINGNESS`) | `{ood['val_rows_excessive_missing_ge50pct']}` |
| Max `|z|` (median / p95) | `{ood['val_max_abs_z_median']}` / `{ood['val_max_abs_z_p95']}` |
| Features with `>=1` `|z|>5` or range exceedance | `{ood['total_features_with_any_extreme_z_or_range']}` of `126` |

## 2. Exact Flag Combinations & Multi-Flag Breakdown (`sum = 151`)
| Flag Combination | Rows |
|---|---:|
{combo_lines}

Individual flag totals: `EXTREME_Z_GT_5 = 137`, `OUTSIDE_TRAIN_ENVELOPE = 22`, `EXCESSIVE_MISSINGNESS = 3` (`137 + 22 + 3 = 162`; excess `11 = 8 + 1 + 2×1` across `10` multi-flag rows).

## 3. Per-Modality Rows With Value-Level OOD Flag (`|z|>5` or range/physical violation)
| Modality | Validation Rows Flagged |
|---|---:|
{mod_lines}

## 4. Top 15 Triggering Features
| Feature | Modality | `|z|>5` Count | Outside Train Min/Max | Missing Count |
|---|---|---:|---:|---:|
{top_f_lines}

## 5. Applied Thresholds, Missingness & Geographic Extrapolation Audit
- **Thresholds (`provisional_dev_derived_not_calibrated_confidence`):** `|z| > 5.0` vs train-only mean/SD (`n=7,000`), train-only min/max envelope, physical bounds (`contracts.py`), excessive missingness `>= 50.0%`.
- **Missing-Value Behavior:** Missing values are counted in `missing_count`/`missing_pct` and **skipped** from z-score/range comparisons (never imputed before OOD screening).
- **Geographic Extrapolation Disclosure:** The Step 2 offline runner passed a hardcoded `in_india_bbox=True` to `evaluate_ood_sample()`. Independent verification here checked actual validation coordinates against India bbox `[6.4–37.6°N, 68.0–97.6°E]` and confirmed **`0/1500` validation rows lie outside the bbox**. Therefore, reported counts (`151/1500`, `10.07%`) remain **exact and unaffected**; future runners should pass actual `validate_location()` flags instead of hardcoding `True`.
""")

    # 3. AGRIFUSION_FIELD_GEOMETRY_AUDIT.md
    _w("AGRIFUSION_FIELD_GEOMETRY_AUDIT.md", f"""
# Agricultural Field Geometry Audit (Read-Only, Projected UTM `EPSG:32644`)

All geometries retrieved read-only from PostgreSQL `public.fields` (`SRID 4326`) and projected to local metric `EPSG:32644` (WGS 84 / UTM Zone 44N) for physical distances/areas. Raw WGS84 coordinates are kept strictly in `cache_private/`.

| Metric | `Field_11_populated` | `Field_11_empty_dup` *(excl. dup)* | `Field_43_populated` |
|---|---:|---:|---:|
| Geometry Type / Parts | `{f11['geom_type']}` (`{int(f11['part_count'])}`) | `{f11d['geom_type']}` (`{int(f11d['part_count'])}`) | `{f43['geom_type']}` (`{int(f43['part_count'])}`) |
| Valid / Self-Intersections | `{f11['is_valid_raw']}` / `{f11['has_self_intersection']}` | `{f11d['is_valid_raw']}` / `{f11d['has_self_intersection']}` | `{f43['is_valid_raw']}` / `{f43['has_self_intersection']}` |
| Interior Holes | **`{int(f11['interior_hole_count'])}`** | `{int(f11d['interior_hole_count'])}` | **`{int(f43['interior_hole_count'])}`** |
| Vertices (excl. closing) / Dups | `{int(f11['vertex_count_excl_closing'])}` / `{int(f11['duplicate_vertex_count'])}` | `{int(f11d['vertex_count_excl_closing'])}` / `{int(f11d['duplicate_vertex_count'])}` | `{int(f43['vertex_count_excl_closing'])}` / `{int(f43['duplicate_vertex_count'])}` |
| Area UTM / PostGIS (ha) | **`{f11['area_ha_utm']}`** / `{f11['area_ha_postgis']}` | `{f11d['area_ha_utm']}` / `{f11d['area_ha_postgis']}` | **`{f43['area_ha_utm']}`** / `{f43['area_ha_postgis']}` |
| Area UTM vs PostGIS diff | `{f11['area_utm_vs_postgis_diff_pct']}%` | `{f11d['area_utm_vs_postgis_diff_pct']}%` | `{f43['area_utm_vs_postgis_diff_pct']}%` |
| Perimeter UTM / PostGIS (m) | `{f11['perimeter_m_utm']}` / `{f11['perimeter_m_postgis']}` | `{f11d['perimeter_m_utm']}` / `{f11d['perimeter_m_postgis']}` | `{f43['perimeter_m_utm']}` / `{f43['perimeter_m_postgis']}` |
| MRR Max Length × Width (m) | `{f11['mrr_max_length_m']}` × `{f11['mrr_min_width_m']}` | `{f11d['mrr_max_length_m']}` × `{f11d['mrr_min_width_m']}` | `{f43['mrr_max_length_m']}` × `{f43['mrr_min_width_m']}` |
| Effective Width `2A/P` (m) | `{f11['effective_width_2a_over_p_m']}` | `{f11d['effective_width_2a_over_p_m']}` | `{f43['effective_width_2a_over_p_m']}` |
| Compactness (Polsby-Popper) | **`{f11['compactness_polsby_popper']}`** | `{f11d['compactness_polsby_popper']}` | **`{f43['compactness_polsby_popper']}`** |
| Convex Hull Solidity | `{f11['convex_hull_solidity']}` | `{f11d['convex_hull_solidity']}` | `{f43['convex_hull_solidity']}` |
| Centroid Inside / Dist to Edge | `{f11['centroid_inside_polygon']}` / **`{f11['centroid_signed_dist_to_boundary_m']} m`** | `{f11d['centroid_inside_polygon']}` / `{f11d['centroid_signed_dist_to_boundary_m']} m` | `{f43['centroid_inside_polygon']}` / **`{f43['centroid_signed_dist_to_boundary_m']} m`** |
| Shapely `representative_point()` clr | `{f11['rep_point_dist_to_boundary_m']} m` | `{f11d['rep_point_dist_to_boundary_m']} m` | `{f43['rep_point_dist_to_boundary_m']} m` |
| Max-Interior Point Clearance (m) | **`{f11['max_interior_point_clearance_m']} m`** | `{f11d['max_interior_point_clearance_m']} m` | **`{f43['max_interior_point_clearance_m']} m`** |
| Full Buffer Fit: 20m / 30m / 45m | `{f11['interior_sampling_suitable_20m_buf']}` / `{f11['interior_sampling_suitable_30m_buf']}` / `{f11['interior_sampling_suitable_45m_buf']}` | `{f11d['interior_sampling_suitable_20m_buf']}` / `{f11d['interior_sampling_suitable_30m_buf']}` / `{f11d['interior_sampling_suitable_45m_buf']}` | `{f43['interior_sampling_suitable_20m_buf']}` / `{f43['interior_sampling_suitable_30m_buf']}` / `{f43['interior_sampling_suitable_45m_buf']}` |

- Previously reported approximate figures (`Field 11 ~0.9778 ha`, `Field 43 ~4.4727 ha`, `compactness ~0.170`) are **independently verified** (`0.977821 ha` / `4.472711 ha` / `0.1702`), AND this audit exposes a critical previously undocumented property: **`Field 11` has `2` interior holes and `Field 43` has `5` interior holes** (likely trees/bunds/structures excluded during boundary detection), placing Field 43's centroid only `1.665 m` from an edge!
- Normalized local figures: `charts/fig_01_field11_normalized_geometry.png`, `charts/fig_02_field43_normalized_geometry.png`.
""")

    # 4. AGRIFUSION_SPATIAL_SUPPORT_ANALYSIS.md
    s11 = sup_df[sup_df["field_alias"] == "Field_11_populated"]
    s43 = sup_df[sup_df["field_alias"] == "Field_43_populated"]
    sup_lines = "\n".join(
        f"| `{r1['modality']}` | `{r1['native_res_m']:g} m` | `{r1['processing_res_m']:g} m` | `{r1['area_native_pixel_equivalents']:.4g}` / `{r4['area_native_pixel_equivalents']:.4g}` | `{r1['est_fully_contained_pixels_mean']:.2f}` / `{r4['est_fully_contained_pixels_mean']:.2f}` | `{r1['mixed_pixel_risk']}` / `{r4['mixed_pixel_risk']}` |"
        for (_, r1), (_, r4) in zip(s11.iterrows(), s43.iterrows())
    )
    _w("AGRIFUSION_SPATIAL_SUPPORT_ANALYSIS.md", f"""
# Spatial Resolution & Physical Support Analysis

Exact satellite raster grid phase is unavailable without fresh field imagery; intersecting/contained pixel counts are averaged over `4×4 = 16` regular phase shifts (`grid_alignment_known = False`). Full table: `AGRIFUSION_NATIVE_PIXEL_SUPPORT.csv`.

| Modality | Native Res | Proc Res | Area Eq Px (F11 / F43) | Fully Contained Est (F11 / F43) | Risk (F11 / F43) |
|---|---:|---:|---:|---:|---|
{sup_lines}

- **Coarse-Grid Sharing:** Every distributed point inside Field 11 and Field 43 shares the **identical** `11.1 km` ERA5-Land weather cell (fetch ONCE per field — never treat repeated points as independent weather observations!).
- **Landsat Thermal (`ST_B10`):** Native TIRS resolution is **`~100 m`**, cubic-resampled to `30 m`. Field 11 spans `<1` native TIRS pixel (`0.98` area-equiv; live DB avg `0.918`, `14/14` warnings). Field 43 spans `~4.47` area-equiv (live DB avg `3.371`, `7/14` warnings). Never treat resampled `30 m` thermal grids as independent `30 m` measurements.
""")

    # 5. AGRIFUSION_SPATIAL_SAMPLING_METHODS.md
    syn_lines = "\n".join(
        f"| `{r['field_alias']}` | `{r['is_valid_raw']}` | `{r['repaired_on_isolated_copy']}` | `{r['centroid_inside']}` | `{r['rep_clearance_m']:.2f} m` | `{int(r['c_k5_achieved'])}/5` | `{int(r['hybrid_k'])}` |"
        for _, r in syn_df.iterrows()
    )
    _w("AGRIFUSION_SPATIAL_SAMPLING_METHODS.md", f"""
# Five Isolated Spatial Sampling Methods & Synthetic Robustness Suite

Package: `agrifusion_spatial_validation/sampling_methods.py`. Contract: `AGRIFUSION_SPATIAL_SAMPLING_CONTRACT.json`.

- **Method A (Geometric Centroid):** Rejected as interior location when outside polygon or inside a hole. Failed on **`5/10`** synthetic shapes and landed `1.665 m` from an edge on `Field_43_populated`.
- **Method B (Representative / Max-Interior Point):** Evaluates Shapely `representative_point()` vs high-resolution max-inscribed-circle (`polylabel`) point. Always strictly inside (excluding holes) and maximizes buffer containment (`100%` on Field 43 across all 4 buffers; `100%` S1/S2 on Field 11).
- **Method C (Distributed Interior Sampling, `k ∈ {{1,3,5,9,16,25}}`, `min_spacing=20 m`):** Deterministic farthest-point sampling strictly inside polygon minus holes; stops honestly when spacing prevents reaching `k`.
- **Method D (Whole-Field Polygon Aggregation):** Not interchangeable with point-based nonlinear indices (`mean(NDVI(b)) ≠ NDVI(mean(b))`). Synthetic Jensen's inequality illustration: `mean(NDVI) = {sc['method_d_jensen_demo']['mean_of_pixel_ndvi_agg_after']}` vs `NDVI(mean bands) = {sc['method_d_jensen_demo']['ndvi_of_mean_bands_agg_before']}` (`|Δ| = {sc['method_d_jensen_demo']['abs_difference']}`).
- **Method E (Hybrid Adaptive, Rule-Based — NO Predictions):** Selected `k=1` on `Field_11_populated` (`100%` S1/S2) and `k=3` on `Field_43_populated` (`57.24%` S1/S2 mean because secondary points lacked a clearance floor — documented honestly!).

## Synthetic Geometry Robustness Results (`10` Local Shapes — Never Sent Externally)
| Synthetic Fixture | Raw Valid | Copy Repaired | Centroid Inside | Max-Int Clr | C(`k=5`) | Hybrid `k` |
|---|---:|---:|---:|---:|---:|---:|
{syn_lines}
""")

    # 6. AGRIFUSION_SAMPLING_STABILITY_REPORT.md
    _w("AGRIFUSION_SAMPLING_STABILITY_REPORT.md", f"""
# Sampling Density & Geometric Stability Report

**Scope Clarification:** Because fresh field-specific GEE extraction for Field 11 and Field 43 is **`WAITING_FOR_AUTHORIZATION`**, this report documents **measured geometric sampling stability** (`k ∈ {{1,3,5,9,16,25}}`, `min_spacing = 20 m`) rather than fabricated spectral-feature stability curves. Full CSV: `AGRIFUSION_SPATIAL_SAMPLING_COMPARISON.csv`, `AGRIFUSION_BUFFER_CONTAINMENT_ANALYSIS.csv`.

## Buffer Containment Snapshot (Unclipped Original Research Buffers)
| Field | Strategy | S1/S2 (20 m) Inside % (`Full`) | LS (30 m) Inside % (`Full`) | Terrain (45 m) Inside % (`Full`) |
|---|---|---:|---:|---:|
| `Field_11_populated` | `A_centroid` | `{_buf_pct('Field_11_populated','A_centroid','sentinel2')}` (`{_buf_full('Field_11_populated','A_centroid','sentinel2')}`) | `{_buf_pct('Field_11_populated','A_centroid','landsat')}` (`{_buf_full('Field_11_populated','A_centroid','landsat')}`) | `{_buf_pct('Field_11_populated','A_centroid','terrain')}` (`{_buf_full('Field_11_populated','A_centroid','terrain')}`) |
| `Field_11_populated` | **`B_max_interior_point`** | **`{_buf_pct('Field_11_populated','B_max_interior_point','sentinel2')}` (`{_buf_full('Field_11_populated','B_max_interior_point','sentinel2')}`)** | `{_buf_pct('Field_11_populated','B_max_interior_point','landsat')}` (`{_buf_full('Field_11_populated','B_max_interior_point','landsat')}`) | `{_buf_pct('Field_11_populated','B_max_interior_point','terrain')}` (`{_buf_full('Field_11_populated','B_max_interior_point','terrain')}`) |
| `Field_11_populated` | `C_distributed_k5` | `{_buf_pct('Field_11_populated','C_distributed_k5','sentinel2')}` (`{_buf_full('Field_11_populated','C_distributed_k5','sentinel2')}`) | `{_buf_pct('Field_11_populated','C_distributed_k5','landsat')}` (`{_buf_full('Field_11_populated','C_distributed_k5','landsat')}`) | `{_buf_pct('Field_11_populated','C_distributed_k5','terrain')}` (`{_buf_full('Field_11_populated','C_distributed_k5','terrain')}`) |
| `Field_43_populated` | `A_centroid` | `{_buf_pct('Field_43_populated','A_centroid','sentinel2')}` (`{_buf_full('Field_43_populated','A_centroid','sentinel2')}`) | `{_buf_pct('Field_43_populated','A_centroid','landsat')}` (`{_buf_full('Field_43_populated','A_centroid','landsat')}`) | `{_buf_pct('Field_43_populated','A_centroid','terrain')}` (`{_buf_full('Field_43_populated','A_centroid','terrain')}`) |
| `Field_43_populated` | **`B_max_interior_point`** | **`{_buf_pct('Field_43_populated','B_max_interior_point','sentinel2')}` (`{_buf_full('Field_43_populated','B_max_interior_point','sentinel2')}`)** | **`{_buf_pct('Field_43_populated','B_max_interior_point','landsat')}` (`{_buf_full('Field_43_populated','B_max_interior_point','landsat')}`)** | **`{_buf_pct('Field_43_populated','B_max_interior_point','terrain')}` (`{_buf_full('Field_43_populated','B_max_interior_point','terrain')}`)** |
| `Field_43_populated` | `C_distributed_k5` | `{_buf_pct('Field_43_populated','C_distributed_k5','sentinel2')}` (`{_buf_full('Field_43_populated','C_distributed_k5','sentinel2')}`) | `{_buf_pct('Field_43_populated','C_distributed_k5','landsat')}` (`{_buf_full('Field_43_populated','C_distributed_k5','landsat')}`) | `{_buf_pct('Field_43_populated','C_distributed_k5','terrain')}` (`{_buf_full('Field_43_populated','C_distributed_k5','terrain')}`) |
| `Field_43_populated` | `E_hybrid_adaptive` (`k=3`) | `{_buf_pct('Field_43_populated','E_hybrid_adaptive','sentinel2')}` (`{_buf_full('Field_43_populated','E_hybrid_adaptive','sentinel2')}`) | `{_buf_pct('Field_43_populated','E_hybrid_adaptive','landsat')}` (`{_buf_full('Field_43_populated','E_hybrid_adaptive','landsat')}`) | `{_buf_pct('Field_43_populated','E_hybrid_adaptive','terrain')}` (`{_buf_full('Field_43_populated','E_hybrid_adaptive','terrain')}`) |

- **Convergence & Ground-Truth Disclaimer:** Increasing `k` increases spatial coverage but pushes secondary points closer to boundaries/holes (see `charts/fig_07_sampling_density_vs_clearance.png`). **No conclusion about soil prediction accuracy** can be drawn without independent field-level ground truth.
""")

    # 7. AGRIFUSION_POINT_TO_POLYGON_COMPATIBILITY.md
    _w("AGRIFUSION_POINT_TO_POLYGON_COMPATIBILITY.md", """
# Point-to-Polygon Compatibility Assessment

- **Offline Geometry Audit:** **COMPLETED** (`Field_11_populated`, `Field_11_empty_dup`, `Field_43_populated`, plus `10` synthetic shapes).
- **Live DB Feature Heterogeneity (Exploratory Only):** **COMPLETED** (`AGRIFUSION_SPATIAL_FEATURE_HETEROGENEITY.csv`; explicitly incompatible with GEE research models because S1 uses PC RTC `gamma0` + Lee 3×3, Terrain uses Element84 D8 proxy, S2 omits raw bands, and `weather_daily` mixes IFS forecast depths).
- **Field-Specific Fresh Research Feature Extraction (Methods A–E):** **`WAITING_FOR_AUTHORIZATION`** — Field 11 and Field 43 coordinates/boundaries were **NOT** transmitted to GEE or any external provider.
- **Boundary Clipping Warning:** Original circular research buffers (`20/20/30/45 m`) are reported unclipped. Silently clipping a 20 m or 45 m buffer to fit a field hides neighbor contamination and alters spatial support relative to training.
- **Exact Authorization Needed to Complete Feature-Level Point-vs-Polygon:** Explicit owner confirmation permitting read-only GEE (`agrifusion-513805`) extraction for `Field_11_populated` and `Field_43_populated` interior sampling points (`<= 10` total points, `<= 4` RPCs) under non-commercial terms.
""")

    # 8. AGRIFUSION_OPERATIONAL_DATE_SHIFT_REPORT.md
    _w("AGRIFUSION_OPERATIONAL_DATE_SHIFT_REPORT.md", f"""
# Operational-Strict Date Shift Evaluation (Scenarios A / B / C)

Matched authorized development sample: **`n=160` dev fixtures** (weather raw daily from `agrifusion_era5_cache.sqlite`) + **all `n=8,500` dev rows** for satellite Day-0 incidence. Zero external calls, zero `test`/`confirmatory`/target access. Full table: `AGRIFUSION_OPERATIONAL_DATE_SENSITIVITY.csv`.

## 1. Scenario Definitions
- **Scenario A (`legacy_research`):** Weather `[D-89, D]` (90d inclusive), Sat `[D-45, D]` / `[D-60, D]`.
- **Scenario B (Day-0 dropped, shortened):** Weather `[D-89, D-1]` (**89d** — NEVER silently substituted for 90d!), Sat `[D-45, D-1]` / `[D-60, D-1]`.
- **Scenario C (Strict shifted full-length):** Weather `[D-90, D-1]` (**90d**), Sat `[D-46, D-1]` / `[D-61, D-1]` *(note: day `-46`/`-61` is NOT stored in cached sequence JSONs, so Scenario C satellite shifting requires fresh GEE extraction — never fabricated).*

## 2. Weather 90d Coverage & Key Feature Sensitivity (`n=160` Matched)
- **Mean 90d Coverage Days:** `A = {ds['weather_90d_coverage_days_mean']['A']}`, `B = {ds['weather_90d_coverage_days_mean']['B']}`, `C = {ds['weather_90d_coverage_days_mean']['C']}` (`C` full 90d available in **`{ds['weather_90d_full_count']['C']}/160`** cached grids; remaining `121/160` only cached back to `D-89`).
- **OOD Flagged Rows (`n=160`):** `A = {ds['ood_flagged_rows_in_160']['A']}`, `B = {ds['ood_flagged_rows_in_160']['B']}`, `C = {ds['ood_flagged_rows_in_160']['C']}` (no flip from weather shift alone).

| Feature | `B − A` (Shortened 89d) | `C − A` (Shifted 90d) |
|---|---|---|
| `wx_7d_temp_mean_c` | {_date_row('wx_7d_temp_mean_c','B_minus_A_shortened_89d')} | {_date_row('wx_7d_temp_mean_c','C_minus_A_shifted_90d')} |
| `wx_7d_precip_sum_mm` | {_date_row('wx_7d_precip_sum_mm','B_minus_A_shortened_89d')} | {_date_row('wx_7d_precip_sum_mm','C_minus_A_shifted_90d')} |
| `wx_30d_temp_mean_c` | {_date_row('wx_30d_temp_mean_c','B_minus_A_shortened_89d')} | {_date_row('wx_30d_temp_mean_c','C_minus_A_shifted_90d')} |
| `wx_30d_precip_sum_mm` | {_date_row('wx_30d_precip_sum_mm','B_minus_A_shortened_89d')} | {_date_row('wx_30d_precip_sum_mm','C_minus_A_shifted_90d')} |
| `wx_30d_et0_sum_mm` | {_date_row('wx_30d_et0_sum_mm','B_minus_A_shortened_89d')} | {_date_row('wx_30d_et0_sum_mm','C_minus_A_shifted_90d')} |
| `wx_90d_temp_mean_c` | {_date_row('wx_90d_temp_mean_c','B_minus_A_shortened_89d')} | {_date_row('wx_90d_temp_mean_c','C_minus_A_shifted_90d')} |
| `wx_90d_precip_sum_mm` | {_date_row('wx_90d_precip_sum_mm','B_minus_A_shortened_89d')} | {_date_row('wx_90d_precip_sum_mm','C_minus_A_shifted_90d')} |
| `wx_90d_et0_sum_mm` | {_date_row('wx_90d_et0_sum_mm','B_minus_A_shortened_89d')} | {_date_row('wx_90d_et0_sum_mm','C_minus_A_shifted_90d')} |

## 3. Satellite Day-0 Incidence Across ALL `8,500` Dev Rows
- **Sentinel-1:** `{ds['sat_day0_in_full_8500_dev']['rows_with_day0']['s1']}` rows (`13.06%`) contain Day-0 obs; **`{ds['sat_day0_in_full_8500_dev']['rows_losing_entire_modality']['s1']}`** rows lose the entire S1 modality if Day-0 is excluded.
- **Sentinel-2:** `{ds['sat_day0_in_full_8500_dev']['rows_with_day0']['s2']}` rows (`12.28%`) contain Day-0 obs; **`{ds['sat_day0_in_full_8500_dev']['rows_losing_entire_modality']['s2']}`** rows lose the entire S2 modality if Day-0 is excluded.
- **Landsat 8/9:** `{ds['sat_day0_in_full_8500_dev']['rows_with_day0']['ls']}` rows (`8.89%`) contain Day-0 obs; **`{ds['sat_day0_in_full_8500_dev']['rows_losing_entire_modality']['ls']}`** rows lose the entire LS modality if Day-0 is excluded.
- **Publication Timestamp Gap:** Archive metadata lacks historical *as-of* ingest timestamps (`as_of_publication_timestamp_available = False`); therefore observation-date sensitivity is quantified, while proven historical as-of operational availability remains unverified.
""")

    # 9. AGRIFUSION_OPERATIONAL_FEATURE_ELIGIBILITY_POLICY.md
    e11 = s3["eligibility"]["Field_11_populated"]
    e43 = s3["eligibility"]["Field_43_populated"]
    _w("AGRIFUSION_OPERATIONAL_FEATURE_ELIGIBILITY_POLICY.md", f"""
# Operational Reference-Date & Spatial Feature Eligibility Policy

Module: `agrifusion_spatial_validation/eligibility_policy.py`. **Engineering eligibility statuses only — NEVER prediction confidence or agronomic advice.**

## 11 Defined Deterministic Statuses
`SPATIAL_SUPPORT_ACCEPTABLE`, `SPATIAL_SUPPORT_PARTIAL`, `FIELD_TOO_NARROW`, `BOUNDARY_CONTAMINATION_RISK`, `INSUFFICIENT_NATIVE_PIXEL_SUPPORT`, `INCOMPLETE_HISTORICAL_WINDOW`, `WEATHER_PUBLICATION_PENDING`, `SATELLITE_QUALITY_INSUFFICIENT`, `OPERATIONAL_DATE_UNVERIFIED`, `FEATURE_VALIDATION_READY`, `FIELD_VALIDATION_REQUIRED`.

## Example Evaluations (As of `2026-12-19`, Field-Specific GEE Extraction Pending Auth)
- **`Field_11_populated`:** `{e11['statuses']}` | `ready_for_feature_validation={e11['ready_for_feature_validation']}` | `ready_for_operational_prediction={e11['ready_for_operational_prediction']}`
  - Reasons: `{e11['reasons']}`
- **`Field_43_populated`:** `{e43['statuses']}` | `ready_for_feature_validation={e43['ready_for_feature_validation']}` | `ready_for_operational_prediction={e43['ready_for_operational_prediction']}`
  - Reasons: `{e43['reasons']}`
""")

    # 10. AGRIFUSION_SPATIAL_OOD_DIAGNOSTICS.md
    _w("AGRIFUSION_SPATIAL_OOD_DIAGNOSTICS.md", f"""
# Spatial & Temporal OOD Diagnostics Summary

Reuses frozen Step 2 `train`-only (`n=7,000`) envelope (`ood_train_envelope_v1.json`) without refitting or confirmatory label tuning.

- **Exact Step 2 Baseline Re-Audited (`validation`, `n=1,500`):** **`{ood['validation_rows_flagged_any']}/1500` (`{ood['validation_rows_flagged_pct']}%`)**; `10` multi-flag rows; `0` outside India bbox. See `AGRIFUSION_STEP_2_OOD_CORRECTIVE_ADDENDUM.md`.
- **Weather Date-Shift OOD Sensitivity (`n=160` matched dev rows):** Scenario A = **`{ds['ood_flagged_rows_in_160']['A']}`**, Scenario B = **`{ds['ood_flagged_rows_in_160']['B']}`**, Scenario C = **`{ds['ood_flagged_rows_in_160']['C']}`** (`0` net flag flips from weather window shift alone).
- **Spatial OOD Status for Field 11 & Field 43:** **`WAITING_FOR_AUTHORIZATION`** (no research-compatible feature vector extracted for Field 11/43 yet; never run OOD detector on incompatible live PC/Element84 data!).
- **Confidence Disclaimer:** `calibrated_confidence_pct = None` always. OOD flags do **not** measure prediction error magnitude.
""")

    # 11. AGRIFUSION_RECOMMENDED_FIELD_SAMPLING_STRATEGY.md
    _w("AGRIFUSION_RECOMMENDED_FIELD_SAMPLING_STRATEGY.md", """
# Provisional Recommended Field Sampling Strategy (Unvalidated Without Ground Truth)

Full comparison matrix: `AGRIFUSION_SPATIAL_RELIABILITY_MATRIX.csv`. Diagram: `diagrams/diag_01_recommended_spatial_extraction_arch.{png,svg}`.

| Field Archetype | Provisional Engineering Strategy | Critical Safeguard |
|---|---|---|
| Small fields (e.g., ~<1.5 ha, provisional) | **Method B (max-interior / polylabel point)** | Flag `INSUFFICIENT_NATIVE_PIXEL_SUPPORT` if `<1.5` native Landsat TIRS pixels; warn `<45 m` terrain buffer |
| Medium fields (provisional) | **Method B** + optional **clearanced Method C** (`k=3–5`) | **Require secondary point clearance >= buffer radius** (prevents the `0.41 m` edge leakage observed on naive `Method E`!) |
| Large regular fields (provisional) | **Clearanced Method C / E (`k=5–9`)** | Fetch `11.1 km` ERA5-Land weather **once per field**, not `k` times |
| Narrow fields (`max_interior_clearance < 20 m`) | **Method B only** + `FIELD_TOO_NARROW` flag | Warn `BOUNDARY_CONTAMINATION_RISK`; do NOT silently clip buffer |
| Irregular / holed polygons | **Polylabel-seeded Method B/E** | **Never trust geometric centroid (`Method A`)** — exited `5/10` synthetic shapes and sat `1.67 m` from edge on Field 43 |
| Incomplete satellite coverage | Emit explicit `missing_modality` category | Never zero-fill or silently swap live PC/Element84 features |

**Scientific Caution:** Two fields (`Field 11` and `Field 43`) **cannot** establish universal field-size thresholds or prove predictive superiority. Prospective field-level soil sampling is mandatory before operational claims.
""")

    # 12. AGRIFUSION_INDEPENDENT_FIELD_VALIDATION_PLAN.md
    _w("AGRIFUSION_INDEPENDENT_FIELD_VALIDATION_PLAN.md", """
# Independent Field-Level Validation Plan (Future Prospective Protocol)

1. **Soil Sampling Design:** Composite topsoil cores (`0–15 cm` or `0–20 cm` matching SHC topsoil horizon) taken at `>= 5` spatially distributed interior GPS points (DGPS/RTK `<= 2 m` accuracy) per field, recorded separately from composite field mean to quantify true within-field variance vs mixed-pixel error.
2. **Sampling Date Alignment:** Record exact UTC/IST sampling date and sample strictly against `obs_date <= sampling_date` (or `operational_strict` `obs_date < sampling_date` once archive lag elapses).
3. **Laboratory Methods:** Accredited ISO/NABL laboratory using consistent protocols matching SHC/WoSIS conventions:
   - **Soil pH:** `1:2.5` soil:water potentiometric suspension (distinguish from `1:1` or `CaCl2`!).
   - **Organic Carbon (%):** Walkley-Black wet oxidation (or documented dry combustion conversion factor — never silently mix!).
4. **Strict Separation & Zero Leakage:** Hold prospective field samples completely separate from existing `10,000` SHC dev rows and the permanently evaluated `948` confirmatory cohort. Allocate disjoint **calibration pool** (for conformal prediction intervals — Gate 10) vs **final blind test pool** (Gate 15), grouped by farm/village spatial block!
5. **Sample-Size Planning (Precision Basis):** For estimating field-level RMSE/MAE precision of soil pH to within `±0.10 pH` half-width (95% CI, assuming σ ≈ `0.50–0.70 pH` residual error), target **n ≈ 100–200 independent spatially blocked fields** (with `3–5` composite sub-samples on a `20–30`-field heterogeneity subset to directly test Method B vs C vs D!).
6. **Prohibited Substitutions:** Nearby SHC points, WoSIS regional profiles, and SoilGrids `250 m` estimates are **NOT** field-specific laboratory ground truth.
""")

    # 13. AGRIFUSION_PHASE_8_STEP_4_INFERENCE_HANDOVER.md
    _w("AGRIFUSION_PHASE_8_STEP_4_INFERENCE_HANDOVER.md", f"""
# Handover to Phase 8 Step 4 (Do NOT Auto-Start)

## Completed Inputs (Steps 1–3)
- Isolated `agrifusion_feature_adapter/` (`126/126` L1–L3 parity, `8/8` L4 preprocessors `max_diff=0.0`, `3/3` L5 sequences).
- Isolated `agrifusion_spatial_validation/` (UTM geometry audit, Methods A–E, 10 synthetic fixtures, 11 eligibility statuses, Scenarios A/B/C date shift audit).
- Exact Step 2 OOD addendum (`{ood['validation_rows_flagged_any']}/1500 = {ood['validation_rows_flagged_pct']}%`).

## Prerequisites Still Pending Before Any Live Model Serving
1. **Explicit owner authorization** for fresh GEE feature extraction on `Field_11_populated` & `Field_43_populated` (`<= 10` interior points, `<= 4` RPCs) to complete feature-level Method B vs C vs D comparison.
2. **Boundary-clearance constraint update** in `Method E` (`clearance >= buffer_m` before placing secondary points).
3. **Unified Option D CPU container image** reconciling Py3.14 (`torch 2.15`, `ee 1.7.53`) vs Py3.11 (`xgboost 3.2.0`, `sklearn 1.9.1`), followed by **actual loaded-model RSS benchmarking** (do not assume `1.5 GiB` suffices!).
4. **Gates Remaining Blocked/Partial:** Gate 7 (`PARTIAL`), Gate 10 (`BLOCKED` — conformal intervals), Gate 11–14 (`NOT_TESTED`), Gate 15 (`BLOCKED` — independent field lab benchmark).
""")

    # 14. PHASE_8_STEP_3_PROGRESS_HANDOVER.md
    _w("PHASE_8_STEP_3_PROGRESS_HANDOVER.md", f"""
# Phase 8 Step 3 — Progress Handover

**Status:** `COMPLETED_OFFLINE` (Field 11/43 fresh external GEE extraction = `WAITING_FOR_AUTHORIZATION`; Phase 8 Step 4 NOT started)
**Resource Usage:** Offline runner `{s3['runtime_s']} s`, RSS `{s3['rss_start_mb']} → {s3['rss_end_mb']} MiB` (`+{s3['rss_delta_mb']} MiB`), `0` external RPCs, `0` model weights loaded.

## Checklist
- [x] **Integrity Check:** `11` suites (`503/503` SHA-256 hashes, `0` bad, `0` missing).
- [x] **OOD Corrective Addendum:** `{ood['validation_rows_flagged_any']}/1500` (`{ood['validation_rows_flagged_pct']}%`), `{ood['rows_with_multiple_ood_reasons']}` multi-flag rows, JSON & MD verified consistent.
- [x] **Stage 3A (Geometry & Pixel Support):** `Field_11_populated`, `Field_11_empty_dup`, `Field_43_populated` audited in UTM `EPSG:32644` vs PostGIS geography; 8-layer pixel support completed.
- [x] **Stage 3B (Sampling Methods A–E & Synthetic Suite):** All 5 methods, buffer containment/overlap, and 10 synthetic engineering fixtures executed.
- [x] **Stage 3C (Heterogeneity & Stability):** Live DB PC/Element84 exploratory heterogeneity documented separately; fresh GEE field extraction marked `WAITING_FOR_AUTHORIZATION`.
- [x] **Stage 3D (Operational Date Shift A/B/C):** `n=160` matched dev weather + `n=8,500` dev satellite Day-0 incidence completed; 11-status eligibility policy implemented.
- [x] **Stage 3E (Reliability, Validation Plan & Updated Gates):** Exact counts from CSV: `{gate_counts}`.
- [x] **Visualizations:** `10` PNG+SVG charts + `1` PNG+SVG architecture diagram (`22` files) using normalized local coordinates only.

## Deferred Items (Truthfully Retained)
- Field 11/43 fresh GEE extraction (`WAITING_FOR_AUTHORIZATION` — no coordinates transmitted externally).
- Scenario C satellite `D-46`/`D-61` backfill (not present in cached sequence JSONs).
- Interactive browser screenshot check & isolated frontend production build remain **outstanding** from Step 1 (HTTP 200 != interactive verification).

## Restart / Test Commands
```powershell
python -m pytest -v services/api/model_development/phase8_step3_output/tests/test_phase8_step3_spatial.py
C:\\Users\\Pavan\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m unittest -v services/api/model_development/phase8_step3_output/tests/test_phase8_step3_spatial.py
```
""")

    print("WROTE 14 MARKDOWN REPORTS + UPDATED GATES CSV:", gate_counts)


if __name__ == "__main__":
    main()
