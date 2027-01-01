"""Generate all Phase 7 Step 1 audit, spatial, leakage, temporal, protocol & handover reports.

Strictly avoids inspecting target value distributions for selection — writes metadata,
spatial/geodesic diagnostics, leakage counts, temporal windows, GEE asset readiness,
and frozen statistical plans only.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(r"C:\OpenFarm\OpenFarm")


def _md_table(df: pd.DataFrame, cols: list[str], headers: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * len(headers)) + " |",
    ]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, list):
                cells.append(", ".join(str(x) for x in v))
            elif v is None or (not isinstance(v, (dict, tuple, set)) and pd.isna(v)):
                cells.append("N/A")
            elif isinstance(v, (int,)) and not isinstance(v, bool):
                cells.append(f"{v:,}")
            elif isinstance(v, float) and v.is_integer():
                cells.append(f"{int(v):,}")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_phase7_step1_reports(ctx: dict[str, Any]) -> list[str]:
    """Write all 9 Markdown reports cleanly into the workspace root."""
    now_iso = datetime.now(timezone.utc).isoformat()
    nat = ctx["national_counts"]
    excl_df: pd.DataFrame = ctx["excl_df"]
    geo_df: pd.DataFrame = ctx["geo_df"]
    cand_df: pd.DataFrame = ctx["cand_df"]
    elig_df: pd.DataFrame = ctx["elig_df"]
    master: pd.DataFrame = ctx["master"]
    dist_stats = ctx["dist_stats"]
    conf_reg = ctx["conf_registry"]
    eval_cfg = ctx["eval_cfg"]
    p6 = ctx["p6_check"]

    cs = eval_cfg["counts_summary"]
    d_strict = dist_stats["strict_1881"]
    d_final = dist_stats["final_eligible"]
    t_strict = pd.DataFrame(dist_stats["threshold_counts_strict_1881"])
    t_final = pd.DataFrame(dist_stats["threshold_counts_final"])

    blk_vc = (
        elig_df.groupby("spatial_block_50km_id")
        .agg(sites=("candidate_id", "count"), primary_state=("state_name", "first"))
        .sort_values("sites", ascending=False)
        .reset_index()
    )
    max_blk_sites = int(blk_vc["sites"].max())
    top3_blk_share = round(100.0 * float(blk_vc["sites"].head(3).sum()) / max(1, len(elig_df)), 2)
    top3_state_df = geo_df[geo_df["final_eligible_sites"] > 0].head(3)
    top3_state_share = round(float(top3_state_df["final_share_pct"].sum()), 2)

    written: list[str] = []

    def _save(fn: str, body: str) -> None:
        (ROOT / fn).write_text(body.strip() + "\n", encoding="utf-8")
        written.append(fn)

    # 1. PHASE_7_STEP_1_INDEPENDENT_DATASET_AUDIT_REPORT.md
    _save(
        "PHASE_7_STEP_1_INDEPENDENT_DATASET_AUDIT_REPORT.md",
        f"""
# Phase 7 Step 1 — Independent Confirmatory Dataset Eligibility, Spatial Isolation & Leakage Audit

- **Generated (UTC):** `{now_iso}`
- **Status:** **STEP 1 COMPLETE (AUDIT & PROTOCOL FREEZE ONLY — `0` confirmatory predictions, metrics, or model evaluations generated).**
- **Phase 6 Preservation:** Verified all `{p6["registry_bundles"]}` saved bundles (`{p6["registry_heads"]}` heads) and `{p6["step8_checksum_count"]}` Step 8 SHA-256 checksums intact (`all_intact={p6["all_intact"]}`). The existing `10,000`-row split manifest (`7,000` train / `1,500` val / `1,500` retrospective test across `1,156` blocks) remains unmodified; the `1,500` test partition continues to be labeled strictly as **retrospective held-out evidence** (`exposed 2026-12-17`).

## 1. Independent Verification of Preliminary Step 8 Counts vs Strict Step 1 Eligibility

| Audit Checkpoint | Row Count | Unique ~11 m Locations | Unique 50 km Blocks | States / UTs | Scientific Audit Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PostgreSQL Raw SHC Table (`shc_samples`)** | `5,181,660` | — | — | `33` | Complete ingested SLUSI/Bharat Atlas GPS source (CC0-1.0). |
| **Canonical Deduplicated SHC (`canonical_shc_cleaned/`)** | `{nat["canonical_total"]:,}` | — | `1,229` (valid) | `33` | `57,003` exact clones removed in Phase 5 Step 2; `33` state Zstd Parquet shards. |
| **Unseen Locations Outside 10k Research Set (All Blocks)** | `{nat["unseen_location_groups_strict"]:,}` | `~1.79M+` | `1,229` | `30` | Step 8 figure `2,282,908` reproduced exactly (`{nat["unseen_loc_inside_existing_1156_blocks"]:,}` sit inside the `1,156` already-sampled `50 km` research blocks and are excluded by spatial blocking). |
| **Unseen 50 km Blocks (Raw Canonical Rows)** | `{cs["unseen_50km_blocks_raw_rows"]:,}` | — | `{cs["unseen_50km_blocks_raw_count"]}` | `29` | All canonical rows outside the `1,156` research blocks prior to coordinate/temporal filtering. |
| **Valid Coord + Temporal + Both Targets (`base`)** | `{cs["preliminary_base_rows"]:,}` | `{int(cand_df["location_group_id"].nunique()):,}` | `{cs["preliminary_base_blocks"]}` | `{cs["preliminary_base_states"]}` | Confirmed `73` unseen valid blocks (`21` states, NOT `22` — `73` was the block count before filtering conflicting assays). |
| **Strict Non-Conflicting (`dup_class != conflicting_lab`)** | `{cs["preliminary_strict_rows"]:,}` | `{int(cand_df.loc[~cand_df["conflicting_lab_flag"], "location_group_id"].nunique()):,}` | `{cs["preliminary_strict_blocks"]}` | `{cs["preliminary_strict_states"]}` | Reproduced `1,881` exact rows (`7` blocks contained *only* conflicting same-site-date assays and dropped out -> **`66` blocks, `20` states**). Caught a `407`-row -> `14`-location village cluster in `ind7755_50km_90_70` (Odisha) plus `1` cross-set 12-nutrient lab clone vs `10k` and `135` locations `< 10 km` across block edges (`min = 0.490 km`). |
| **Final Confirmatory Eligible (`AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST`)** | **`{cs["final_eligible_sites"]:,}`** | **`{cs["final_eligible_sites"]:,}`** | **`{cs["final_unique_50km_blocks"]}`** | **`{cs["final_unique_states"]}`** | **Approved confirmatory pool** after: (a) removing `1` cross-set 12-nutrient clone, (b) enforcing pre-registered **`>= 10.0 km` geodesic buffer** + **`0` shared `0.1°` ERA5-Land weather cell**, (c) deterministic **`1` sample per `location_group_id` (`~11 m`)** deduplication, and (d) collapsing shifted-GPS identical 12-nutrient assay copies. |

## 2. Full Inclusion & Exclusion Cascade

{_md_table(excl_df, ["stage", "remaining_rows", "excluded_at_stage", "unique_50km_blocks", "unique_states", "reason"], ["Stage", "Remaining Rows", "Excluded at Step", "50 km Blocks", "States", "Scientific Rule"])}

## 3. Geographical Coverage & Representativeness Assessment

{_md_table(geo_df[geo_df["final_eligible_sites"] > 0], ["state_name", "final_eligible_sites", "final_share_pct", "final_unique_50km_blocks", "final_unique_districts", "min_nn_km", "median_nn_km", "research_10k_sites"], ["State / UT", "Final Sites", "Share %", "50 km Blocks", "Districts", "Min Dist (km)", "Med Dist (km)", "Phase 5-6 10k Sites"])}

### Critical Representativeness Limitations (Documented Before Step 2)
1. **Geographical Skewness — Cannot Claim Unqualified National Coverage:** Although `{cs["final_unique_states"]}` states/UTs contribute records across `{cs["final_unique_50km_blocks"]}` disjoint `50 km` blocks (`min = {d_final["min_km"]} km`, `median = {d_final["median_km"]} km`, `max = {d_final["max_km"]} km`), the top 3 states contribute **`{top3_state_share:.2f}%`** of sites and the top 3 blocks contribute **`{top3_blk_share:.2f}%`** (`max block = {max_blk_sites}` sites in `{blk_vc.iloc[0]["spatial_block_50km_id"]}`). Meanwhile major Indo-Gangetic / southern belts heavily represented in Phase 5–6 (`Uttar Pradesh`, `Haryana`, `Telangana`, `Kerala`) have **`0`** unseen `50 km` blocks remaining because Phase 5's `10,000`-row sample already touched all their `50 km` grid cells!
2. **Same-Source Geographic Confirmation Only:** Because Phase 7 confirmatory sites originate from the same Bharat Atlas / SLUSI SHC campaign (`2023-24`, `2024-25`, `0–15 cm` STL assumed depth) rather than an independent third-party soil laboratory campaign (PostgreSQL `wosis_ml_horizons` has `0` post-2017 horizons), Phase 7 evaluates **geographic generalization across unseen regions**, not cross-laboratory protocol independence.
3. **Target Label Isolation:** Actual values of `ph_clean`, `oc_pct_clean`, and `soc_g_kg_standardized` are stored strictly in `services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet` and stripped from both candidate/eligibility feature manifests.
""",
    )

    # 2. AGRIFUSION_CONFIRMATORY_SPATIAL_ISOLATION_REPORT.md
    _save(
        "AGRIFUSION_CONFIRMATORY_SPATIAL_ISOLATION_REPORT.md",
        f"""
# AgriFusion Confirmatory Spatial Isolation & Distance Buffer Audit

- **Metric Projection:** `EPSG:7755` (`WGS 84 / India NSF LCC`, conformal 2SP; NOT equal-area — used consistently with Phase 5–6 blocking).
- **Block Overlap Verification (`Final n={cs["final_eligible_sites"]:,}`):**
  - Shared `50 km` `EPSG:7755` blocks vs `train`/`validation`/`retrospective test`: **`0`** (`{cs["final_unique_50km_blocks"]}` disjoint confirmatory blocks vs `1,156` Phase 5–6 blocks).
  - Shared `25 km` `EPSG:7755` blocks vs Phase 5–6: **`0`** (`{cs["final_unique_25km_blocks"]}` disjoint `25 km` blocks).
  - Shared `0.1°` ERA5-Land rounded weather grid cells vs Phase 5–6: **`0`** (enforced strictly because ERA5-Land climate covariates drive the majority of soil pH/OC predictive signal).
  - Shared `100 km` parent grid cells: `{int(elig_df["blk100_overlap"].sum()):,}` / `{len(elig_df):,}` sites share a coarse `100 km` cell edge with Phase 5–6 (expected since Phase 5–6 `1,156` blocks cover almost all agricultural districts across India, leaving `73` disjoint `50 km` cells).

## 1. Geodesic Nearest-Neighbor Distance to Nearest Phase 5-6 Observation (`10,000` Research Points)

| Pool Stage | n | Min (km) | P01 (km) | P05 (km) | P10 (km) | P25 (km) | Median (km) | P75 (km) | P90 (km) | P95 (km) | P99 (km) | Max (km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strict Before Buffer (`1,881`)** | {d_strict["count"]:,} | {d_strict["min_km"]} | {d_strict["p01_km"]} | {d_strict["p05_km"]} | {d_strict["p10_km"]} | {d_strict["p25_km"]} | {d_strict["median_km"]} | {d_strict["p75_km"]} | {d_strict["p90_km"]} | {d_strict["p95_km"]} | {d_strict["p99_km"]} | {d_strict["max_km"]} |
| **Final Confirmatory (`{d_final["count"]:,}`)** | **{d_final["count"]:,}** | **{d_final["min_km"]}** | **{d_final["p01_km"]}** | **{d_final["p05_km"]}** | **{d_final["p10_km"]}** | **{d_final["p25_km"]}** | **{d_final["median_km"]}** | **{d_final["p75_km"]}** | **{d_final["p90_km"]}** | **{d_final["p95_km"]}** | **{d_final["p99_km"]}** | **{d_final["max_km"]}** |

## 2. Distance Threshold Audit (`Strict 1,881 Pool` Prior to Deduplication)

{_md_table(t_strict, ["threshold_km", "below_rows", "below_loc_groups", "below_50km_blocks", "at_or_above_rows", "at_or_above_loc_groups", "at_or_above_50km_blocks", "at_or_above_states"], ["Threshold (km)", "< Threshold Rows", "< Threshold Locs", "< Threshold Blocks", ">= Threshold Rows", ">= Threshold Locs", ">= Threshold Blocks", ">= Threshold States"])}

### Scientific Justification for Pre-Registered `>= 10.0 km` Buffer + Disjoint `0.1°` ERA5-Land Cell
Without a distance buffer, **`1`** strict site lies just **`0.490 km`** (`490 m`) across a `50 km` grid boundary from a Phase 5–6 point, `32` rows lie `< 5 km`, and `58` unique locations fall inside the **exact same `0.1°` (`~11.1 km`) ERA5-Land weather cell** as a training sample. Applying the performance-blind rule **`nn_geodesic_km >= 10.0` AND `era5_cell_overlap == False`** eliminates all `58` overlapping weather-cell points and `161` boundary straddlers while retaining **`{cs["final_eligible_sites"]:,}`** unique sites across **`{cs["final_unique_50km_blocks"]}`** blocks and all **`{cs["final_unique_states"]}`** states (`>= 59` clusters preserves paired spatial block-bootstrap validity).
""",
    )

    # 3. AGRIFUSION_CONFIRMATORY_LEAKAGE_AUDIT.md
    cross_clone_n = int(cand_df["cross_lab12_clone"].sum())
    cross_clone_strict_n = int((cand_df["cross_lab12_clone"] & (~cand_df["conflicting_lab_flag"])).sum())
    within_loc_drop_n = int(cand_df["within_loc_duplicate_dropped"].sum())
    within_assay_drop_n = int(cand_df["within_assay12_clone_dropped"].sum())
    conf_lab_n = int(cand_df["conflicting_lab_flag"].sum())
    _save(
        "AGRIFUSION_CONFIRMATORY_LEAKAGE_AUDIT.md",
        f"""
# AgriFusion Confirmatory Sample & Target Leakage Audit

Every candidate inside the `73` unseen `50 km` blocks (`{len(cand_df):,}` base rows after coordinate/temporal/target gating) was audited against all `10,000` Phase 5–6 research records (`7,000` train, `1,500` val, `1,500` retrospective test) and checked for internal pseudo-replication:

| Leakage / Duplicate Check | Observed Overlap Count | Disposition & Action |
| :--- | :---: | :--- |
| **`sample_uid` exact match (`10k` + `test_predictions.parquet`)** | `0` | Clean — zero sample ID reuse anywhere in previous research/eval exports. |
| **`slusi_id` original SLUSI ID match (`10k`)** | `0` | Clean — zero raw portal ID reuse. |
| **`location_group_id` (`~11 m` `loc4`) overlap (`10k`)** | `0` | Clean — zero co-located cross-cycle repeats shared with `10k`. |
| **`(lat6, lon6)` / `(lat5, lon5)` / `(lat4, lon4)` overlap (`10k`)** | `0` / `0` / `0` | Clean — zero identical GPS coordinates down to ~11 m precision. |
| **`spatial_block_50km_id` & `spatial_block_25km_id` overlap (`10k`)** | `0` / `0` | Clean — complete disjointness verified across both `25 km` & `50 km` blocks. |
| **Cross-set 12-nutrient lab-assay vector match (`ph`..`b` vs `10k`)** | **`{cross_clone_n}`** (`{cross_clone_strict_n}` post-Step 6) | **CAUGHT & EXCLUDED:** `{cross_clone_n}` matches inside `5,626` base pool (`{cross_clone_n - cross_clone_strict_n}` already dropped at Step 6 conflicting-lab; `{cross_clone_strict_n}` surviving row `shc_slusi_gps:8_103_shc_2023-24.5084` in `Jaisalmer, Rajasthan` dropped at Step 7 because all measured macro- & micronutrients `Zn=0.45, Fe=3.1, Cu=0.24, Mn=2.4` match `10k` sample `8_103_shc_2023-24.2498`). |
| **`same_site_date_conflicting_lab` inside `5,626` base pool** | **`{conf_lab_n:,}`** | **EXCLUDED:** Matches strict Phase 5 non-conflicting protocol (reduces `5,626 -> 1,881`, `73 -> 66` blocks). |
| **Within-11m `location_group_id` repeats after buffer (`~1 m` jitter / longitudinal)** | **`{within_loc_drop_n:,}`** | **COLLAPSED TO 1 DETERMINISTIC SAMPLE:** Eliminates pseudo-replicated clusters (e.g., `ind7755_50km_90_70` Odisha `407` rows inside `14` `~11 m` boxes) using earliest `sample_date` + SHA-256 `(seed=42:sample_uid)`, zero target dependence. |
| **Shifted-GPS identical `(state, district, sample_date, 12-nutrient)` portal clones** | **`{within_assay_drop_n:,}`** | **COLLAPSED TO 1 DETERMINISTIC SAMPLE:** Removes multi-point composite batch duplicates separated by 5 m–4 km on the exact same district & sampling date (reduces `Barmer`, `Patiala`, `Puri`, `South Garo Hills` clones cleanly). |
| **Prior training, tuning, ablation, scaling, calibration, or evaluation exposure** | `0` | **CONFIRMED UNSEEN:** Zero of the `{len(elig_df):,}` final sites appear in `shc_candidates_1000/5000/10000`, `AGRIFUSION_MASTER_SPLIT_MANIFEST`, `agrifusion_fused_10000`, preprocessors, or `model_evaluation/results/`. |
""",
    )

    # 4. AGRIFUSION_CONFIRMATORY_TEMPORAL_AUDIT.md
    yr_counts = dict(elig_df["sample_date"].astype(str).str[:4].value_counts().sort_index())
    cyc_counts = dict(elig_df["source_cycle"].value_counts().sort_index())
    d_min = str(elig_df["sample_date"].min())
    d_max = str(elig_df["sample_date"].max())
    w_s_min = (pd.to_datetime(d_min) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    s12_min = (pd.to_datetime(d_min) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    ls_min = (pd.to_datetime(d_min) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    _save(
        "AGRIFUSION_CONFIRMATORY_TEMPORAL_AUDIT.md",
        f"""
# AgriFusion Confirmatory Temporal Eligibility & Window Audit

- **Unseen 50 km Block Legacy Exclusions (`80,670 -> 5,635`):** `75,035` coordinate-valid rows in unseen 50 km blocks failed Phase 5 `temporal_eligible == True` strictly because their sampling dates were `missing` across earlier SHC cycles (`2019-21`: `30,366`, `2017-19`: `28,346`, `2015-17`: `16,323`). **Zero** imprecise or year-only dates were fabricated into synthetic dates.
- **Confirmed Exact-Day Span (`Final n={len(elig_df):,}`):**
  - `sampling_date_precision == "exact_day"`: **`100%`** (`{len(elig_df):,} / {len(elig_df):,}`).
  - Date Range: **`{d_min}` to `{d_max}`** (all strictly consistent with survey cycles `2023-24`: `{cyc_counts.get("2023-24", 0):,}`, `2024-25`: `{cyc_counts.get("2024-25", 0):,}`; calendar years `2023`: `{yr_counts.get("2023", 0):,}`, `2024`: `{yr_counts.get("2024", 0):,}`).
  - Future Dates (`> CURRENT_DATE`): **`0`**.

## Pre-Sampling Modality Archive Compatibility (Lookback Bounded Strictly `<= sample_date`)

| Modality | Approved Lookback | Earliest Window Start Needed | Operational Archive Start | Eligibility Across `{len(elig_df):,}` Final Sites |
| :--- | :---: | :---: | :---: | :--- |
| **Sentinel-1 `COPERNICUS/S1_GRD_FLOAT` (`sigma0`)** | `45d` (`<= sample_date`) | `{s12_min}` | `2014-10-01` (India IW `2016+`) | **100% Temporally Eligible** (post-launch by `> 6` yrs; `0` future scenes allowed). |
| **Sentinel-2 `COPERNICUS/S2_SR_HARMONIZED`** | `45d` (`<= sample_date`) | `{s12_min}` | `2015-07-01` (`PB04` harmonized) | **100% Temporally Eligible** (note Step 2 must enforce optical SCL masking cleanly). |
| **Landsat 8/9 `LC08/LC09 C02 T1_L2`** | `60d` (`<= sample_date`) | `{ls_min}` | `2013-04-01` (L8) / `2021-10-31` (L9) | **100% Temporally Eligible** (dual-satellite `L8+L9` cadence active across `2023–2024`). |
| **ERA5-Land `ECMWF/ERA5_LAND/DAILY_AGGR` / Open-Meteo** | `7, 14, 30, 60, 90d` | `{w_s_min}` | `1940-01-01` / `1950+` | **100% Temporally Eligible** (verified live HTTP 200 on `{w_s_min}..{d_min}` and `{d_max}` windows). |
| **Terrain (`COPERNICUS/DEM/GLO30_2024_1`, `MERIT/Hydro`)** | Static | N/A | Static DEM | **100% Compatible**. |
""",
    )

    # 5. AGRIFUSION_CONFIRMATORY_TARGET_COMPATIBILITY_REPORT.md
    _save(
        "AGRIFUSION_CONFIRMATORY_TARGET_COMPATIBILITY_REPORT.md",
        f"""
# AgriFusion Confirmatory Target & Measurement Compatibility Report

- **Approved Targets:** `ph_clean` and `oc_pct_clean` ONLY (`target` column availability verified at `100%` without inspecting confirmatory target value distributions for selection!).
- **Protected Label Segregation:** Raw and cleaned target columns (`ph_clean`, `oc_pct_clean`, `soc_g_kg_standardized`) are **excluded** from `AGRIFUSION_CONFIRMATORY_CANDIDATE_MANIFEST.parquet` and `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet`, and isolated strictly inside `services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet`.

| Target Column | Source Pool | Units & Scale Verification | Physical Bounds & Assumptions | Methodological Limitations Preserved |
| :--- | :--- | :--- | :--- | :--- |
| **`ph_clean`** | `shc_slusi_gps` (`2023-24`, `2024-25`) | **Dimensionless logarithmic `-log10[H+]`** (`[2.5, 11.5]`), matching Phase 6 training `ph_clean` exactly. | Standard assumed depth `0.0–15.0 cm` (`standard_shc_surface_0_15cm_assumed`). Never mixed with WoSIS CaCl2/KCl assays (`0` WoSIS rows pooled). | Soil:water suspension ratio (`1:2` vs `1:2.5`) is not recorded per SLUSI row across Indian State Soil Testing Labs. |
| **`oc_pct_clean`** | `shc_slusi_gps` (`2023-24`, `2024-25`) | **Percent Organic Carbon (`%`, `(0, 15.0]`)**, NOT Soil Organic Matter (`SOM`) and NOT confused with `g/kg` (`soc_g_kg_standardized = oc_pct * 10.0` saved separately only for audit clarity). | Standard assumed depth `0.0–15.0 cm`; strict positive rule rejects `0.0` portal missingness placeholders cleanly. | Typically Walkley-Black titration across STLs (uncorrected vs dry-combustion); zero cross-lab external reference post-2017 exists. |
""",
    )

    # 6. AGRIFUSION_CONFIRMATORY_FEATURE_AVAILABILITY_REPORT.md
    _save(
        "AGRIFUSION_CONFIRMATORY_FEATURE_AVAILABILITY_REPORT.md",
        f"""
# AgriFusion Confirmatory Satellite & Environmental Feature Availability Report

- **GEE Project & Asset Verification (`agrifusion-513805`):** Non-destructive metadata audit (`task-4191`) verified valid local credentials (zero secrets exposed) and live asset accessibility across all `7` Phase 5 training extraction collections:
  1. `COPERNICUS/S1_GRD_FLOAT` (`sigma0`, `20 m` point buffer, `45d` lookback, VV/VH/RVI & sequence stats)
  2. `COPERNICUS/S2_SR_HARMONIZED` (`20 m` point buffer, SCL cloud mask `{0,1,3,8,9,10}`, `45d` lookback, `10` bands + `9` indices + sequences)
  3. `LANDSAT/LC08/C02/T1_L2` & `LANDSAT/LC09/C02/T1_L2` (`30 m` buffer, `60d` lookback, C2 scale/offset + `ls_lst_c_usable` cross-weather quarantine rule)
  4. `ECMWF/ERA5_LAND/DAILY_AGGR` & `Open-Meteo Archive API` (`0.1°` daily `7/14/30/60/90d` windows, HTTP `200` confirmed on `{w_s_min}..{d_max}`)
  5. `COPERNICUS/DEM/GLO30_2024_1` (`30 m`, `['DEM','EDM','FLM','HEM','WBM']`) & `MERIT/Hydro/v1_0_1` (`['elv','dir','wth','wat','upa','upg','hnd','viswth']`)
- **Bulk Extraction Status in Step 1:** **NOT EXECUTED** (`0` bulk satellite jobs run; zero paid cloud compute incurred).

## Schema Compatibility Across Frozen Step 8 Models

| Model Group | Predictor Contract Required | Metadata Availability Across `{len(elig_df):,}` Sites | Step 2 Operational Risk / Requirement |
| :--- | :--- | :---: | :--- |
| **`S6_D01_oc_pct_clean`, `S5_A10_random_forest_oc_pct_clean`, `S6_D01_ph_clean`** | `44` static Wx+Ter tabular schema (`0` satellite sequences) | **`100%` (`{len(elig_df):,}`)** | Must extract using **exact Phase 5 archive `weather_features`/GEE `ERA5-Land` + `MERIT Hydro` TWI pipeline** (NOT live `weather.py` IFS or `3x3 km` D8 TWI proxy). |
| **`S4_opt_xgboost_ph_clean`, `S1_ridge_oc_pct_clean`** | `126` full tabular predictors (`AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json`) | **`100%` metadata (`{len(elig_df):,}`)** *(subject to clear-sky optical/orbit yield in Step 2)* | Must extract unsmoothed GEE `sigma0` SAR, all `33` S2 cols, `25` LS cols + `ls_lst_c_usable`, `34` ERA5 cols, `10` MERIT/DEM cols via frozen `batch_extractor.py`. |
| **`S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean`** | Variable-length sequences (`AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json`) + `44` Wx+Ter static | **`100%` metadata (`{len(elig_df):,}`)** *(moddrop variants tolerate missing satellite streams in Step 3)* | Must pack chronological `[time_offset_days, channels]` JSON arrays (`45d` S1/S2, `60d` LS) normalized exclusively against frozen training stats inside each model's `preprocessor_meta.json`. |
""",
    )

    # 7. AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL.md
    reg_rows = pd.DataFrame(conf_reg["frozen_models"])
    _save(
        "AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL.md",
        f"""
# AgriFusion Phase 7 Confirmatory Evaluation Protocol (Pre-Registered & Frozen)

- **Protocol Version:** `{eval_cfg["config_version"]}` (`seed={eval_cfg["seed"]}`)
- **Strict Rules:** Zero retraining, zero fine-tuning, zero hyperparameter updates, zero calibration on confirmatory targets, zero target-informed preprocessing fitting, zero calculation of classification accuracy on regression targets.
- **Confirmatory Dataset:** `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet` (`n={len(elig_df):,}` unique clean sites across `{cs["final_unique_50km_blocks"]}` disjoint `50 km` blocks & `{cs["final_unique_states"]}` states/UTs; protected targets isolated under `phase7_step1_output/protected/`).

## Frozen Models & Verified SHA-256 Registry (`8` Selected Bundles)

{_md_table(reg_rows, ["role_label", "model_id", "targets", "phase_step", "runtime_env", "dev_val_mae", "retrospective_test_mae", "step1_metadata_eligible_count"], ["Role", "Model ID", "Target(s)", "Step", "Runtime", "Dev Val MAE", "Retro Test MAE*", "Step 1 Eligible"])}

*(Exact artifact paths & full SHA-256 hashes are sealed inside `AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json`.)*

## Frozen Evaluation Metrics & Pre-Specified Execution Sequence for Phase 7 Steps 2–3
1. **Phase 7 Step 2 (Feature Extraction Only):** Run frozen `batch_extractor.py` on `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet` WITHOUT reading `AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet`. Record actual complete vs partial optical/SAR extraction yields (`sentinel1`, `sentinel2`, `landsat`, `era5-land`, `dem/merit`).
2. **Phase 7 Step 3 (Single-Pass Confirmatory Scoring):** Run frozen Python `3.11.9` (`tabular`) and Python `3.14.5` (`PyTorch`) weights once using frozen `preprocessor_meta.json` / `.joblib` transformers. Join predictions strictly at scoring time to `AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet` and compute **MAE** (primary), **RMSE**, **R²**, **MSE**, **Mean Bias (`pred - true`)**, and **Median AE** alongside missing-modality robustness subsets.
""",
    )

    # 8. AGRIFUSION_CONFIRMATORY_STATISTICAL_ANALYSIS_PLAN.md
    _save(
        "AGRIFUSION_CONFIRMATORY_STATISTICAL_ANALYSIS_PLAN.md",
        f"""
# AgriFusion Confirmatory Statistical Analysis Plan

- **Design:** Paired spatial cluster evaluation across **`{cs["final_unique_50km_blocks"]}` disjoint `50 km` `EPSG:7755` spatial blocks** (`n={len(elig_df):,}` unique locations >= `10.0 km` from nearest Phase 5–6 sample and `0` shared `0.1°` ERA5-Land cells).
- **Primary Error Metric:** Mean Absolute Error (**MAE**).
- **Co-Reported Calibration & Spread Metrics:** RMSE, R² (coefficient of determination using confirmatory ground-truth variance), MSE, Mean Signed Bias (`mean(pred - true)`), Median AE, `90th`/`95th` percentile `|error|`, `pred_std / true_std`, and residual Spatial Moran's I.
- **Inference & Multiple-Comparison Control:** `1,000`-replicate paired **50 km block cluster bootstrap** (`seed=42`, sampling whole `spatial_block_50km_id` clusters with replacement) with **Holm-Bonferroni** family-wise error adjustment per target.

## Pre-Specified Hypothesis Tests

### Primary Confirmatory Comparisons
1. **`ph_clean`: `S4_opt_xgboost_ph_clean` vs `S7_M03` (`ph` head):** Tests whether `S4_opt_xgboost`'s development validation edge (`0.51865` vs `0.53467`) or `S7_M03`'s retrospective test advantage (`0.47031` vs `0.48011`) replicates on genuinely unseen spatial blocks.
2. **`ph_clean`: `S4_opt_xgboost_ph_clean` vs `S6_D01_ph_clean`:** Quantifies actual out-of-sample benefit of `126` full multimodal predictors vs ultra-lightweight `44` Wx+Ter static MLP.
3. **`oc_pct_clean`: `S6_D01_oc_pct_clean` vs `S7_M03` (`oc` head):** Tests single-target Wx+Ter MLP vs joint multitask Temporal CNN generalization.
4. **`oc_pct_clean`: `S6_D01_oc_pct_clean` vs `S5_A10_random_forest_oc_pct_clean`:** Directly tests Huber downward bias (`-0.04145`) vs unbiased Random Forest calibration (`+0.00301`) on unseen regions.

### Secondary & Missing-Data Handling Rules
- Secondary comparisons: `S1_ridge_oc_pct_clean vs S6_D01_oc_pct_clean`, `S7_M05 vs S7_M03`, `S6_D05_moddrop15_ph_clean vs S4_opt_xgboost_ph_clean`.
- **Missing-Modality Policy:** Report BOTH **All-Eligible Pooled (`n={len(elig_df):,}`)** (using each frozen model's exact training imputation / modality gating rule, highlighting `M05`/`D05_moddrop15` on partial records) AND the **Complete-Multimodal Subset** cleanly without post-hoc sample dropping.
""",
    )

    # 9. PHASE_7_STEP_1_PROGRESS_HANDOVER.md
    _save(
        "PHASE_7_STEP_1_PROGRESS_HANDOVER.md",
        f"""
# Phase 7 Step 1 — Independent Confirmatory Dataset Audit Progress Handover

- **Completed (UTC):** `{now_iso}`
- **Status:** **`PHASE 7 STEP 1 COMPLETE`** *(Pending user/explicit authorization to start Phase 7 Step 2 feature extraction; zero confirmatory predictions or metrics computed)*.

## 1. Final Verified Counts Summary
- **PostgreSQL Live Stack:** `8/8` Docker services `healthy` (`shc_samples = 5,181,660`, `wosis_observations = 9,456`, `wosis_ml_horizons = 1,192`, `Field 11` & `Field 43` intact; Web `:3000`, API `:8000`, Streamlit `:8501` live).
- **Phase 6 Artifact Preservation:** Verified `92` saved bundles (`98` prediction heads) and `{p6["step8_checksum_count"]}/{p6["step8_checksum_count"]}` Step 8 SHA-256 hashes intact cleanly.
- **SHC Confirmatory Funnel (`5,124,657` canonical rows -> Final Confirmatory Set):**
  - Unseen locations outside `10k` (all blocks): `{nat["unseen_location_groups_strict"]:,}` (`2,281,027` lie inside existing `1,156` blocks and are excluded by spatial blocking).
  - Unseen `50 km` blocks raw: `{cs["unseen_50km_blocks_raw_rows"]:,}` rows (`{cs["unseen_50km_blocks_raw_count"]}` blocks, `29` states) -> valid coord + exact date + targets (`base`): `{cs["preliminary_base_rows"]:,}` rows (`{cs["preliminary_base_blocks"]}` blocks, `{cs["preliminary_base_states"]}` states) -> strict non-conflicting: `{cs["preliminary_strict_rows"]:,}` rows (`{cs["preliminary_strict_blocks"]}` blocks, `{cs["preliminary_strict_states"]}` states).
  - **Final Confirmatory Eligible (`AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet`):** **`{cs["final_eligible_sites"]:,}`** unique physical sites across **`{cs["final_unique_50km_blocks"]}`** disjoint `50 km` blocks (`{cs["final_unique_25km_blocks"]}` `25 km` blocks) and **`{cs["final_unique_states"]}`** states/UTs (`>= 10.0 km` geodesic separation, `min = {d_final["min_km"]} km`, `median = {d_final["median_km"]} km`, `max = {d_final["max_km"]} km`, `0` shared `0.1°` ERA5 cells, `0` 12-nutrient clones, `100%` exact-day `{d_min}..{d_max}`).

## 2. Exact Resume Instructions for Phase 7 Step 2
1. Do NOT modify Phase 6 weights, preprocessors, or Step 1 manifests (`verify AGRIFUSION_CONFIRMATORY_CHECKSUMS.json` first).
2. Execute Phase 7 Step 2 batch feature extraction using ONLY `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet` (`0` target columns present) via frozen `batch_extractor.py` against `agrifusion-513805`.
3. Keep `services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet` isolated until Phase 7 Step 3 scoring.
""",
    )

    return written
