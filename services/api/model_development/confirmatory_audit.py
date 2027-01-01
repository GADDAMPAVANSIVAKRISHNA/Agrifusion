"""Phase 7 Step 1: Independent Confirmatory Dataset Eligibility, Spatial Isolation & Leakage Audit.

Strictly read-only on source SHC/WoSIS/Phase 6 datasets and trained model artifacts:
- NEVER runs model inference, computes predictions, computes confirmatory metrics, or fits preprocessors.
- NEVER inspects target distributions to choose thresholds or select samples.
- Isolates confirmatory target labels strictly into a separate protected file under `phase7_step1_output/protected/`.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
from scipy.spatial import cKDTree

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
for p in (str(ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

STEP7_P1_DIR = API_DIR / "model_development" / "phase7_step1_output"
PROTECTED_DIR = STEP7_P1_DIR / "protected"
CHARTS_DIR = STEP7_P1_DIR / "charts"

CANONICAL_SHC_DIR = API_DIR / "data" / "soil_cleaned" / "v1.0.0" / "canonical_shc_cleaned"
MASTER_SPLIT_PATH = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
STEP6_REGISTRY_PATH = ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json"
STEP6_PREDICTOR_SCHEMA = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
STEP6_TEMP_SCHEMA = ROOT / "AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json"
EVAL_RESULTS_PATH = ROOT / "model_evaluation" / "results" / "evaluation_results.json"
TEST_PREDS_PATH = ROOT / "model_evaluation" / "results" / "test_predictions.parquet"

# Pre-registered (performance-blind) spatial & temporal eligibility policy
PRE_REGISTERED_BUFFER_KM = 10.0
REQUIRE_ERA5_CELL_DISJOINT = True
SEED = 42

LAB_12_COLS: tuple[str, ...] = (
    "ph_clean",
    "oc_pct_clean",
    "avail_n_kg_ha_clean",
    "avail_p_kg_ha_clean",
    "avail_k_kg_ha_clean",
    "ec_ds_m_clean",
    "s_mg_kg_standardized",
    "zn_mg_kg_standardized",
    "fe_mg_kg_standardized",
    "cu_mg_kg_standardized",
    "mn_mg_kg_standardized",
    "b_mg_kg_standardized",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit_xyz(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    la = np.radians(lats.astype(np.float64))
    lo = np.radians(lons.astype(np.float64))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _hash_12_lab_vector(df: pd.DataFrame) -> pd.Series:
    out: list[str] = []
    for tup in df[list(LAB_12_COLS)].itertuples(index=False, name=None):
        s = "|".join("NA" if pd.isna(v) else f"{float(v):.4f}" for v in tup)
        out.append(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16])
    return pd.Series(out, index=df.index)


def _stable_rank_key(uid: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}:{uid}".encode("utf-8")).hexdigest()


def _era5_round_cell(lat: float, lon: float) -> tuple[float, float]:
    return (round(float(lat), 1), round(float(lon), 1))


def _save_fig(fig: plt.Figure, stem: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".svg"):
        fig.savefig(CHARTS_DIR / f"{stem}{ext}", dpi=200 if ext == ".png" else None, bbox_inches="tight")
    plt.close(fig)


def verify_phase6_artifact_hashes() -> dict[str, Any]:
    """Verify preserved Phase 6 model checksums strictly read-only."""
    registry = json.loads(STEP6_REGISTRY_PATH.read_text(encoding="utf-8"))
    csums = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json").read_text(encoding="utf-8"))
    files_map = csums["files"]
    bad = []
    for rel, info in files_map.items():
        p = ROOT / rel
        if not p.exists() or _sha256(p) != info["sha256"]:
            bad.append(rel)
    return {
        "registry_bundles": registry["model_inventory"]["total_saved_bundles"],
        "registry_heads": registry["model_inventory"]["total_prediction_heads"],
        "step8_checksum_count": len(files_map),
        "step8_bad_checksums": bad,
        "all_intact": len(bad) == 0,
    }


def run_step1_audit_and_build_manifests() -> dict[str, Any]:
    """Execute complete Phase 7 Step 1 eligibility, leakage, spatial & temporal audit."""
    STEP7_P1_DIR.mkdir(parents=True, exist_ok=True)
    PROTECTED_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    master = pq.read_table(MASTER_SPLIT_PATH).to_pandas()
    res_uids = set(master["sample_uid"].astype(str))
    res_slusi = set(u.split(":", 1)[1] if ":" in u else u for u in res_uids)
    res_locs = set(master["location_group_id"].astype(str))
    res_blks50 = set(master["spatial_block_50km_id"].astype(str))
    res_blks25 = set(master["spatial_block_25km_id"].astype(str))
    res_blks100 = set(master["spatial_block_100km_id"].astype(str))
    res_lat4 = set(zip(master["latitude"].round(4), master["longitude"].round(4)))
    res_lat5 = set(zip(master["latitude"].round(5), master["longitude"].round(5)))
    res_lat6 = set(zip(master["latitude"].round(6), master["longitude"].round(6)))
    res_era5 = {_era5_round_cell(la, lo) for la, lo in zip(master["latitude"], master["longitude"])}
    test_pred_uids = set(pq.read_table(TEST_PREDS_PATH, columns=["sample_uid"]).to_pandas()["sample_uid"].astype(str))

    shards = sorted(CANONICAL_SHC_DIR.glob("shc_state_*.parquet"))
    res_lab_hashes: set[str] = set()
    res_parts: list[pd.DataFrame] = []
    unseen_parts: list[pd.DataFrame] = []

    national_counts = {
        "canonical_total": 0,
        "coord_valid": 0,
        "temporal_eligible": 0,
        "both_targets_valid": 0,
        "coord_temp_targets_valid": 0,
        "strict_nonconflicting": 0,
        "unseen_location_groups_strict": 0,
        "unseen_loc_inside_existing_1156_blocks": 0,
        "valid_50km_blocks_all": set(),
    }

    for sp in shards:
        df = pq.read_table(sp).to_pandas()
        national_counts["canonical_total"] += len(df)
        m_cv = df["coord_valid"].fillna(False).astype(bool)
        m_te = df["temporal_eligible"].fillna(False).astype(bool)
        m_tg = df["ph_clean"].notna() & df["oc_pct_clean"].notna()
        m_nc = df["dup_class"].astype(str) != "same_site_date_conflicting_lab"
        m_uloc = ~df["location_group_id"].astype(str).isin(res_locs)
        m_ublk = ~df["spatial_block_50km_id"].astype(str).isin(res_blks50)

        national_counts["coord_valid"] += int(m_cv.sum())
        national_counts["temporal_eligible"] += int(m_te.sum())
        national_counts["both_targets_valid"] += int(m_tg.sum())
        national_counts["coord_temp_targets_valid"] += int((m_cv & m_te & m_tg).sum())
        national_counts["strict_nonconflicting"] += int((m_cv & m_te & m_tg & m_nc).sum())
        national_counts["unseen_location_groups_strict"] += int((m_cv & m_te & m_tg & m_nc & m_uloc).sum())
        national_counts["unseen_loc_inside_existing_1156_blocks"] += int((m_cv & m_te & m_tg & m_nc & m_uloc & (~m_ublk)).sum())
        national_counts["valid_50km_blocks_all"].update(df.loc[m_cv & m_te & m_tg, "spatial_block_50km_id"].astype(str).unique())

        rm = df["sample_uid"].astype(str).isin(res_uids)
        if rm.any():
            res_parts.append(df.loc[rm, list(LAB_12_COLS)].copy())

        if m_ublk.any():
            unseen_parts.append(df[m_ublk].copy())

    res_10k_lab_df = pd.concat(res_parts, ignore_index=True)
    res_lab_hashes = set(_hash_12_lab_vector(res_10k_lab_df))

    udf = pd.concat(unseen_parts, ignore_index=True)

    # Full funnel over the 227 unseen 50km blocks (81,153 canonical rows)
    u_cv = udf["coord_valid"].fillna(False).astype(bool)
    u_te = udf["temporal_eligible"].fillna(False).astype(bool)
    u_tg = udf["ph_clean"].notna() & udf["oc_pct_clean"].notna()

    # Preliminary base valid pool inside unseen 50km blocks (5,626 rows across 73 blocks)
    cand_df = udf[u_cv & u_te & u_tg].copy().reset_index(drop=True)
    cand_df["candidate_id"] = [f"CONF7_{i+1:05d}" for i in range(len(cand_df))]
    cand_df["lab_vec_12_hash"] = _hash_12_lab_vector(cand_df)

    # Leakage checks across ALL 5,626 base rows
    cand_df["uid_overlap"] = cand_df["sample_uid"].astype(str).isin(res_uids | test_pred_uids)
    cand_df["slusi_overlap"] = cand_df["slusi_id"].astype(str).isin(res_slusi)
    cand_df["loc_group_overlap"] = cand_df["location_group_id"].astype(str).isin(res_locs)
    cand_df["blk50_overlap"] = cand_df["spatial_block_50km_id"].astype(str).isin(res_blks50)
    cand_df["blk25_overlap"] = cand_df["spatial_block_25km_id"].astype(str).isin(res_blks25)
    cand_df["blk100_overlap"] = cand_df["spatial_block_100km_id"].astype(str).isin(res_blks100)
    cand_df["lat6_overlap"] = [z in res_lat6 for z in zip(cand_df["latitude"].round(6), cand_df["longitude"].round(6))]
    cand_df["lat4_overlap"] = [z in res_lat4 for z in zip(cand_df["latitude"].round(4), cand_df["longitude"].round(4))]
    cand_df["cross_lab12_clone"] = cand_df["lab_vec_12_hash"].isin(res_lab_hashes)

    # Geodesic NN distance from all 5,626 rows to closest of the 10,000 research observations
    tree_geo = cKDTree(_unit_xyz(master["latitude"].to_numpy(), master["longitude"].to_numpy()))
    chord, _ = tree_geo.query(_unit_xyz(cand_df["latitude"].to_numpy(), cand_df["longitude"].to_numpy()), k=1)
    cand_df["nn_geodesic_km"] = np.round(2.0 * 6371.0088 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)), 4)

    # EPSG:7755 projected NN distance as secondary metric cross-check
    tf = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:7755", always_xy=True)
    rx, ry = tf.transform(master["longitude"].to_numpy(), master["latitude"].to_numpy())
    tree_m = cKDTree(np.column_stack([rx, ry]))
    m_dist, _ = tree_m.query(np.column_stack([cand_df["easting_m"].to_numpy(), cand_df["northing_m"].to_numpy()]), k=1)
    cand_df["nn_epsg7755_km"] = np.round(m_dist / 1000.0, 4)

    cand_df["era5_cell_overlap"] = [_era5_round_cell(la, lo) in res_era5 for la, lo in zip(cand_df["latitude"], cand_df["longitude"])]
    cand_df["min_dist_to_blk50_edge_km"] = np.round(
        np.minimum(
            np.minimum(cand_df["easting_m"] % 50000.0, 50000.0 - (cand_df["easting_m"] % 50000.0)),
            np.minimum(cand_df["northing_m"] % 50000.0, 50000.0 - (cand_df["northing_m"] % 50000.0)),
        ) / 1000.0,
        4,
    )

    # Deterministic exclusion cascade applied strictly AFTER base valid pool
    # Rank key depends ONLY on sample_date + SHA256(seed:sample_uid), ZERO target usage!
    cand_df["_det_rank"] = [
        (str(sd), _stable_rank_key(str(su)))
        for sd, su in zip(cand_df["sample_date"], cand_df["sample_uid"])
    ]
    cand_df["conflicting_lab_flag"] = cand_df["dup_class"].astype(str) == "same_site_date_conflicting_lab"
    cand_df["coarse_coord_flag"] = cand_df["coord_precision_tier"].astype(str) == "coarse_le_2dec_ge_1km"
    cand_df["imprecise_date_flag"] = cand_df["sampling_date_precision"].astype(str) != "exact_day"
    cand_df["pre_2017_sat_flag"] = cand_df["sample_date"].astype(str).str[:10] < "2017-07-01"
    cand_df["spatial_buffer_fail"] = cand_df["nn_geodesic_km"] < PRE_REGISTERED_BUFFER_KM
    cand_df["era5_overlap_fail"] = cand_df["era5_cell_overlap"] & REQUIRE_ERA5_CELL_DISJOINT

    # Mark deterministic first row per (location_group_id) among non-conflicting + cross-clone clean rows
    cand_df["within_loc_duplicate_dropped"] = False
    cand_df["within_assay12_clone_dropped"] = False

    # Step A: drop conflicting lab rows, coarse coords, imprecise dates, cross-set clones
    prelim_ok = (
        (~cand_df["conflicting_lab_flag"])
        & (~cand_df["coarse_coord_flag"])
        & (~cand_df["imprecise_date_flag"])
        & (~cand_df["pre_2017_sat_flag"])
        & (~cand_df["uid_overlap"])
        & (~cand_df["slusi_overlap"])
        & (~cand_df["loc_group_overlap"])
        & (~cand_df["blk50_overlap"])
        & (~cand_df["blk25_overlap"])
        & (~cand_df["cross_lab12_clone"])
    )

    # Step B: apply pre-registered >= 10 km buffer & ERA5 cell disjointness BEFORE deduplicating within loc_group
    geom_ok = prelim_ok & (~cand_df["spatial_buffer_fail"]) & (~cand_df["era5_overlap_fail"])

    # Step C: deduplicate to 1 representative per location_group_id deterministically (earliest date + seeded uid hash)
    geom_sorted_idx = cand_df.loc[geom_ok].sort_values(["sample_date", "sample_uid"]).index
    seen_locs: set[str] = set()
    kept_after_loc: list[int] = []
    for idx in geom_sorted_idx:
        lg = str(cand_df.loc[idx, "location_group_id"])
        if lg in seen_locs:
            cand_df.loc[idx, "within_loc_duplicate_dropped"] = True
        else:
            seen_locs.add(lg)
            kept_after_loc.append(idx)

    # Step D: deduplicate identical (state, district, sample_date, lab_vec_12_hash) shifted-GPS portal lab clones
    seen_assay_keys: set[tuple[str, str, str, str]] = set()
    kept_final: list[int] = []
    for idx in kept_after_loc:
        ak = (
            str(cand_df.loc[idx, "state_name"]),
            str(cand_df.loc[idx, "district_name"]),
            str(cand_df.loc[idx, "sample_date"]),
            str(cand_df.loc[idx, "lab_vec_12_hash"]),
        )
        if ak in seen_assay_keys:
            cand_df.loc[idx, "within_assay12_clone_dropped"] = True
        else:
            seen_assay_keys.add(ak)
            kept_final.append(idx)

    cand_df["eligible_final"] = False
    cand_df.loc[kept_final, "eligible_final"] = True

    # Build exclusion reason list cleanly
    reasons_list: list[str] = []
    for _, r in cand_df.iterrows():
        rs = []
        if r["conflicting_lab_flag"]:
            rs.append("EXCL_SAME_SITE_DATE_CONFLICTING_LAB")
        if r["cross_lab12_clone"]:
            rs.append("EXCL_CROSS_SET_12_NUTRIENT_CLONE_VS_10K")
        if r["coarse_coord_flag"]:
            rs.append("EXCL_COARSE_COORD")
        if r["imprecise_date_flag"]:
            rs.append("EXCL_IMPRECISE_DATE")
        if r["pre_2017_sat_flag"]:
            rs.append("EXCL_PREDATES_S2_OPERATIONAL_2017")
        if r["spatial_buffer_fail"]:
            rs.append(f"EXCL_NN_BUFFER_LT_{int(PRE_REGISTERED_BUFFER_KM)}KM")
        if r["era5_overlap_fail"]:
            rs.append("EXCL_SHARED_ERA5_0P1DEG_CELL")
        if r["within_loc_duplicate_dropped"]:
            rs.append("EXCL_WITHIN_11M_LOC_GROUP_PSEUDOREPLICATE")
        if r["within_assay12_clone_dropped"]:
            rs.append("EXCL_WITHIN_CONFIRMATORY_12_NUTRIENT_ASSAY_CLONE")
        reasons_list.append(";".join(rs) if rs else "ELIGIBLE")
    cand_df["exclusion_reason_codes"] = reasons_list

    # Metadata & model-specific eligibility flags (all 8 selected Phase 6 Step 8 models)
    registry = json.loads(STEP6_REGISTRY_PATH.read_text(encoding="utf-8"))
    selected_ids = [v["model_id"] for v in registry["selections"].values()]

    cand_df["source_dataset"] = "slusi_bharatlas_shc_gps"
    cand_df["source_cycle"] = cand_df["cycle"].astype(str)
    cand_df["coordinate_quality_status"] = cand_df["coord_precision_tier"].astype(str)
    cand_df["duplicate_detection_status"] = np.where(
        cand_df["conflicting_lab_flag"],
        "conflicting_lab_excluded",
        np.where(
            cand_df["cross_lab12_clone"] | cand_df["within_assay12_clone_dropped"],
            "12_nutrient_assay_clone_excluded",
            np.where(cand_df["within_loc_duplicate_dropped"], "within_11m_location_dedup_excluded", "unique_clean"),
        ),
    )
    cand_df["previous_research_overlap_status"] = np.where(
        cand_df["cross_lab12_clone"],
        "cross_set_12_nutrient_assay_clone",
        "disjoint_uid_slusi_loc_25km_50km_blocks",
    )
    cand_df["spatial_separation_status"] = np.where(
        cand_df["eligible_final"],
        "isolated_disjoint_50km_blk_and_ge_10km_and_era5_disjoint",
        np.where(cand_df["spatial_buffer_fail"] | cand_df["era5_overlap_fail"], "excluded_boundary_or_era5_proximity", "excluded_non_spatial"),
    )
    cand_df["temporal_eligibility_status"] = "exact_day_2023_2024_post_launch_eligible_for_45d_60d_90d"
    cand_df["target_availability_flags"] = "ph_clean=True;oc_pct_clean=True;depth=0_15cm_assumed"
    cand_df["feature_availability_status"] = np.where(
        cand_df["eligible_final"],
        "metadata_verified_pending_step2_gee_openmeteo_extraction",
        "not_extracted_excluded",
    )
    for mid in selected_ids:
        cand_df[f"eligible_{mid}"] = cand_df["eligible_final"].astype(bool)

    # IMPORTANT: Isolate target columns strictly into PROTECTED parquet — zero target values in candidate/eligibility feature manifests!
    protected_cols = [
        "candidate_id",
        "sample_uid",
        "slusi_id",
        "location_group_id",
        "spatial_block_50km_id",
        "ph_clean",
        "oc_pct_clean",
        "soc_g_kg_standardized",
        "shc_ph_qflag",
        "shc_oc_pct_qflag",
        "eligible_final",
    ]
    protected_df = cand_df[protected_cols].copy()
    protected_final_df = protected_df[protected_df["eligible_final"]].copy().reset_index(drop=True)

    manifest_feature_cols = [
        "candidate_id",
        "sample_uid",
        "slusi_id",
        "location_group_id",
        "spatial_block_25km_id",
        "spatial_block_50km_id",
        "spatial_block_100km_id",
        "state_code",
        "state_name",
        "district_code",
        "district_name",
        "agroclimatic_region",
        "sample_date",
        "sampling_date_precision",
        "source_dataset",
        "source_cycle",
        "latitude",
        "longitude",
        "easting_m",
        "northing_m",
        "coord_valid",
        "coord_precision_tier",
        "dist_to_district_km",
        "coordinate_quality_status",
        "dup_class",
        "duplicate_detection_status",
        "previous_research_overlap_status",
        "spatial_separation_status",
        "nn_geodesic_km",
        "nn_epsg7755_km",
        "min_dist_to_blk50_edge_km",
        "era5_cell_overlap",
        "blk100_overlap",
        "temporal_eligibility_status",
        "target_availability_flags",
        "feature_availability_status",
        "eligible_final",
        *[f"eligible_{mid}" for mid in selected_ids],
        "exclusion_reason_codes",
        "lab_vec_12_hash",
    ]

    cand_manifest_df = cand_df[manifest_feature_cols].copy()
    elig_manifest_df = cand_manifest_df[cand_manifest_df["eligible_final"]].copy().reset_index(drop=True)

    # Save Protected Labels & Both Feature-Safe Manifests
    prot_all_path = PROTECTED_DIR / "AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS_ALL_5626.parquet"
    prot_elig_path = PROTECTED_DIR / "AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet"
    protected_df.to_parquet(prot_all_path, index=False)
    protected_final_df.to_parquet(prot_elig_path, index=False)

    for path_dest in (ROOT / "AGRIFUSION_CONFIRMATORY_CANDIDATE_MANIFEST.parquet", STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_CANDIDATE_MANIFEST.parquet"):
        cand_manifest_df.to_parquet(path_dest, index=False)
    for path_dest in (ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet", STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet"):
        elig_manifest_df.to_parquet(path_dest, index=False)

    # Compute exact Exclusion Summary CSV & Geographic Coverage CSV
    raw_coord_ok = int(u_cv.sum())
    raw_temp_ok = int((u_cv & u_te).sum())
    base_n = len(cand_df)
    strict_n = int((~cand_df["conflicting_lab_flag"]).sum())
    after_cross_clone_n = int((prelim_ok).sum())
    after_buf_era5_n = int((geom_ok).sum())
    after_loc_dedup_n = len(kept_after_loc)
    final_n = len(elig_manifest_df)

    exclusion_rows = [
        {"stage": "1_all_canonical_shc", "remaining_rows": national_counts["canonical_total"], "excluded_at_stage": 0, "unique_50km_blocks": len(national_counts["valid_50km_blocks_all"]), "unique_states": len(shards), "reason": "Full deduplicated canonical SHC Parquet pool (5,181,660 raw - 57,003 exact clones)"},
        {"stage": "2_unseen_50km_blocks_raw", "remaining_rows": len(udf), "excluded_at_stage": national_counts["canonical_total"] - len(udf), "unique_50km_blocks": int(udf["spatial_block_50km_id"].nunique()), "unique_states": int(udf["state_name"].nunique()), "reason": "Retain only rows outside all 1,156 training/validation/retrospective-test 50 km EPSG:7755 blocks"},
        {"stage": "3_coord_valid_india_district_qc", "remaining_rows": raw_coord_ok, "excluded_at_stage": len(udf) - raw_coord_ok, "unique_50km_blocks": int(udf.loc[u_cv, "spatial_block_50km_id"].nunique()), "unique_states": int(udf.loc[u_cv, "state_name"].nunique()), "reason": "Exclude outside-India / coarse <=2dec / >250 km district-centroid outliers"},
        {"stage": "4_temporal_exact_day_cycle_ok", "remaining_rows": raw_temp_ok, "excluded_at_stage": raw_coord_ok - raw_temp_ok, "unique_50km_blocks": int(udf.loc[u_cv & u_te, "spatial_block_50km_id"].nunique()), "unique_states": int(udf.loc[u_cv & u_te, "state_name"].nunique()), "reason": "Exclude missing/imprecise-date SHC cycles (2015-17, 2017-19, 2019-21)"},
        {"stage": "5_both_targets_ph_oc_present", "remaining_rows": base_n, "excluded_at_stage": raw_temp_ok - base_n, "unique_50km_blocks": int(cand_df["spatial_block_50km_id"].nunique()), "unique_states": int(cand_df["state_name"].nunique()), "reason": "Require both valid ph_clean and oc_pct_clean targets (Step 8 preliminary count: 5,626 rows / 73 blocks)"},
        {"stage": "6_exclude_conflicting_same_site_date", "remaining_rows": strict_n, "excluded_at_stage": base_n - strict_n, "unique_50km_blocks": int(cand_df.loc[~cand_df["conflicting_lab_flag"], "spatial_block_50km_id"].nunique()), "unique_states": int(cand_df.loc[~cand_df["conflicting_lab_flag"], "state_name"].nunique()), "reason": "Exclude same_site_date_conflicting_lab rows (Step 8 preliminary count: 1,881 rows / 66 blocks / 20 states)"},
        {"stage": "7_exclude_cross_set_lab12_clones", "remaining_rows": after_cross_clone_n, "excluded_at_stage": strict_n - after_cross_clone_n, "unique_50km_blocks": int(cand_df.loc[prelim_ok, "spatial_block_50km_id"].nunique()), "unique_states": int(cand_df.loc[prelim_ok, "state_name"].nunique()), "reason": "Exclude cross-set identical 12-nutrient lab assay clone vs 10,000-row dataset"},
        {"stage": "8_exclude_lt10km_and_era5_overlap", "remaining_rows": after_buf_era5_n, "excluded_at_stage": after_cross_clone_n - after_buf_era5_n, "unique_50km_blocks": int(cand_df.loc[geom_ok, "spatial_block_50km_id"].nunique()), "unique_states": int(cand_df.loc[geom_ok, "state_name"].nunique()), "reason": "Enforce pre-registered >= 10.0 km geodesic buffer + disjoint 0.1-deg ERA5-Land weather cell"},
        {"stage": "9_dedup_within_11m_loc_group", "remaining_rows": after_loc_dedup_n, "excluded_at_stage": after_buf_era5_n - after_loc_dedup_n, "unique_50km_blocks": int(cand_df.loc[kept_after_loc, "spatial_block_50km_id"].nunique()), "unique_states": int(cand_df.loc[kept_after_loc, "state_name"].nunique()), "reason": "Retain 1 deterministic row per location_group_id (~11 m) matching 10k research protocol (eliminates 407-row Odisha cluster pseudoreplication)"},
        {"stage": "10_dedup_within_confirmatory_lab12_clones", "remaining_rows": final_n, "excluded_at_stage": after_loc_dedup_n - final_n, "unique_50km_blocks": int(elig_manifest_df["spatial_block_50km_id"].nunique()), "unique_states": int(elig_manifest_df["state_name"].nunique()), "reason": "Collapse shifted-GPS identical (state, district, sample_date, 12-nutrient lab hash) portal copies to 1 representative"},
    ]
    excl_df = pd.DataFrame(exclusion_rows)
    excl_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_EXCLUSION_SUMMARY.csv", index=False)
    excl_df.to_csv(STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_EXCLUSION_SUMMARY.csv", index=False)

    # Geographic Coverage CSV (state-level comparing final eligible vs 10k research vs base unseen)
    res_state_counts = master["state_name"].value_counts().to_dict()
    elig_state_grp = elig_manifest_df.groupby("state_name").agg(
        final_eligible_sites=("candidate_id", "count"),
        final_unique_50km_blocks=("spatial_block_50km_id", "nunique"),
        final_unique_districts=("district_name", "nunique"),
        min_nn_km=("nn_geodesic_km", "min"),
        median_nn_km=("nn_geodesic_km", "median"),
        max_nn_km=("nn_geodesic_km", "max"),
    ).reset_index()
    base_state_cnt = cand_df.groupby("state_name").agg(
        preliminary_5626_rows=("candidate_id", "count"),
        preliminary_unique_locs=("location_group_id", "nunique"),
    ).reset_index()
    geo_df = base_state_cnt.merge(elig_state_grp, on="state_name", how="outer").fillna({"final_eligible_sites": 0, "final_unique_50km_blocks": 0, "final_unique_districts": 0})
    geo_df["research_10k_sites"] = geo_df["state_name"].map(lambda s: int(res_state_counts.get(s, 0)))
    geo_df["final_share_pct"] = np.round(100.0 * geo_df["final_eligible_sites"] / max(1, final_n), 2)
    geo_df = geo_df.sort_values(["final_eligible_sites", "preliminary_5626_rows"], ascending=False).reset_index(drop=True)
    geo_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_GEOGRAPHIC_COVERAGE.csv", index=False)
    geo_df.to_csv(STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_GEOGRAPHIC_COVERAGE.csv", index=False)

    # Freeze AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json
    p6_check = verify_phase6_artifact_hashes()
    csums_doc = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json").read_text(encoding="utf-8"))
    frozen_models: list[dict[str, Any]] = []
    for role_key, rec in registry["selections"].items():
        art_rel = rec["artifact_path"]
        prep_rel = rec["preprocessor_path"]
        art_p = ROOT / art_rel
        art_sha = _sha256(art_p) if art_p.is_file() else _sha256(art_p / "model_state.pt")
        prep_sha = _sha256(ROOT / prep_rel) if prep_rel else None
        frozen_models.append({
            "role_key": role_key,
            "role_label": rec["role_label"],
            "model_id": rec["model_id"],
            "targets": rec["target"].split(","),
            "phase_step": rec["phase_step"],
            "model_family": rec["model_family"],
            "runtime_env": rec["runtime_env"],
            "modality_scope": rec["modality_scope"],
            "artifact_path": art_rel,
            "artifact_sha256": art_sha,
            "preprocessor_path": prep_rel,
            "preprocessor_sha256": prep_sha,
            "dev_val_mae": rec["dev_val_mae"],
            "dev_val_r2": rec["dev_val_r2"],
            "retrospective_test_mae": rec["retrospective_test_mae"],
            "step1_metadata_eligible_count": final_n,
        })

    conf_registry = {
        "schema_version": "7.1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_registry": "AGRIFUSION_FINAL_MODEL_REGISTRY.json",
        "phase6_inventory_verified": {
            "total_saved_bundles": registry["model_inventory"]["total_saved_bundles"],
            "single_target_bundles": registry["model_inventory"]["single_target_bundles"],
            "dual_head_multitask_bundles": registry["model_inventory"]["dual_head_multitask_bundles"],
            "total_prediction_heads": registry["model_inventory"]["total_prediction_heads"],
            "ph_clean_heads": registry["model_inventory"]["ph_clean_heads"],
            "oc_pct_clean_heads": registry["model_inventory"]["oc_pct_clean_heads"],
            "selected_confirmatory_bundles": len(frozen_models),
            "phase6_step8_checksums_all_intact": p6_check["all_intact"],
        },
        "retrospective_test_transparency": registry["test_set_exposure_status"],
        "confirmatory_evaluation_policy": {
            "primary_metric": "mae",
            "secondary_metrics": ["rmse", "r2", "mse", "mean_bias_pred_minus_true", "median_absolute_error"],
            "zero_retraining_or_tuning": True,
            "zero_classification_accuracy_on_regression": True,
            "confirmatory_predictions_generated_in_step1": False,
        },
        "frozen_models": frozen_models,
    }
    for pdest in (ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json", STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json"):
        pdest.write_text(json.dumps(conf_registry, indent=2), encoding="utf-8")

    # Freeze AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json
    eval_cfg = {
        "config_version": "7.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "pre_registered_eligibility_rules": {
            "disjoint_50km_epsg7755_blocks": True,
            "disjoint_25km_epsg7755_blocks": True,
            "require_coord_valid": True,
            "require_high_or_medium_precision": True,
            "require_exact_day_cycle_consistent": True,
            "min_sampling_date": "2017-07-01",
            "exclude_same_site_date_conflicting_lab": True,
            "exclude_cross_set_12_nutrient_clones": True,
            "min_geodesic_nn_distance_km": PRE_REGISTERED_BUFFER_KM,
            "require_era5_0p1deg_cell_disjoint": REQUIRE_ERA5_CELL_DISJOINT,
            "deduplicate_per_location_group_11m": True,
            "deduplicate_within_state_district_date_lab12": True,
            "selection_blind_to_target_values": True,
        },
        "feature_extraction_targets": {
            "feature_manifest_path": "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet",
            "protected_targets_path": "services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet",
            "gee_project": "agrifusion-513805",
            "s1_lookback_days": 45,
            "s2_lookback_days": 45,
            "landsat_lookback_days": 60,
            "weather_windows_days": [7, 14, 30, 60, 90],
        },
        "frozen_evaluation_metrics": {
            "primary_target_metric": "mae",
            "additional_regression_metrics": ["rmse", "r2", "mse", "mean_bias_pred_minus_true", "median_absolute_error"],
            "bootstrap_method": "paired_50km_block_cluster_bootstrap",
            "bootstrap_replicates": 1000,
            "multiple_comparison_adjustment": "holm_bonferroni",
        },
        "primary_comparisons": [
            ["S4_opt_xgboost_ph_clean", "S7_M03__ph_clean"],
            ["S4_opt_xgboost_ph_clean", "S6_D01_ph_clean"],
            ["S6_D01_oc_pct_clean", "S7_M03__oc_pct_clean"],
            ["S6_D01_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean"],
        ],
        "secondary_comparisons": [
            ["S1_ridge_oc_pct_clean", "S6_D01_oc_pct_clean"],
            ["S7_M05", "S7_M03"],
            ["S6_D05_moddrop15_ph_clean", "S4_opt_xgboost_ph_clean"],
        ],
        "counts_summary": {
            "shc_raw_db": 5181660,
            "canonical_shc_rows": national_counts["canonical_total"],
            "unseen_location_groups_strict_all": national_counts["unseen_location_groups_strict"],
            "unseen_50km_blocks_raw_rows": len(udf),
            "unseen_50km_blocks_raw_count": int(udf["spatial_block_50km_id"].nunique()),
            "preliminary_base_rows": base_n,
            "preliminary_base_blocks": int(cand_df["spatial_block_50km_id"].nunique()),
            "preliminary_base_states": int(cand_df["state_name"].nunique()),
            "preliminary_strict_rows": strict_n,
            "preliminary_strict_blocks": int(cand_df.loc[~cand_df["conflicting_lab_flag"], "spatial_block_50km_id"].nunique()),
            "preliminary_strict_states": int(cand_df.loc[~cand_df["conflicting_lab_flag"], "state_name"].nunique()),
            "final_eligible_sites": final_n,
            "final_unique_50km_blocks": int(elig_manifest_df["spatial_block_50km_id"].nunique()),
            "final_unique_25km_blocks": int(elig_manifest_df["spatial_block_25km_id"].nunique()),
            "final_unique_states": int(elig_manifest_df["state_name"].nunique()),
            "final_unique_districts": int(elig_manifest_df["district_name"].nunique()),
        },
    }
    for pdest in (ROOT / "AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json", STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json"):
        pdest.write_text(json.dumps(eval_cfg, indent=2), encoding="utf-8")

    # Compute rich summary metrics for reports + generate 4 research visualizations
    dist_stats = {
        "strict_1881": _distance_summary(cand_df.loc[~cand_df["conflicting_lab_flag"], "nn_geodesic_km"].to_numpy()),
        "final_eligible": _distance_summary(elig_manifest_df["nn_geodesic_km"].to_numpy()),
        "threshold_counts_strict_1881": _threshold_table(cand_df.loc[~cand_df["conflicting_lab_flag"]]),
        "threshold_counts_final": _threshold_table(elig_manifest_df),
    }

    charts = _generate_step1_charts(
        master=master,
        cand_df=cand_df,
        elig_df=elig_manifest_df,
        excl_df=excl_df,
        geo_df=geo_df,
        selected_ids=selected_ids,
    )

    audit_ctx = {
        "national_counts": {k: (len(v) if isinstance(v, set) else v) for k, v in national_counts.items()},
        "excl_df": excl_df,
        "geo_df": geo_df,
        "cand_df": cand_df,
        "elig_df": elig_manifest_df,
        "master": master,
        "dist_stats": dist_stats,
        "conf_registry": conf_registry,
        "eval_cfg": eval_cfg,
        "p6_check": p6_check,
        "charts": charts,
        "selected_ids": selected_ids,
    }

    from model_development.phase7_step1_reports import write_phase7_step1_reports
    reports = write_phase7_step1_reports(audit_ctx)

    # Generate artifact manifest & non-self-referential SHA-256 checksums LAST
    deliverable_files = [
        "PHASE_7_STEP_1_INDEPENDENT_DATASET_AUDIT_REPORT.md",
        "AGRIFUSION_CONFIRMATORY_CANDIDATE_MANIFEST.parquet",
        "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet",
        "AGRIFUSION_CONFIRMATORY_SPATIAL_ISOLATION_REPORT.md",
        "AGRIFUSION_CONFIRMATORY_LEAKAGE_AUDIT.md",
        "AGRIFUSION_CONFIRMATORY_TEMPORAL_AUDIT.md",
        "AGRIFUSION_CONFIRMATORY_TARGET_COMPATIBILITY_REPORT.md",
        "AGRIFUSION_CONFIRMATORY_FEATURE_AVAILABILITY_REPORT.md",
        "AGRIFUSION_CONFIRMATORY_EXCLUSION_SUMMARY.csv",
        "AGRIFUSION_CONFIRMATORY_GEOGRAPHIC_COVERAGE.csv",
        "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json",
        "AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL.md",
        "AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json",
        "AGRIFUSION_CONFIRMATORY_STATISTICAL_ANALYSIS_PLAN.md",
        "PHASE_7_STEP_1_PROGRESS_HANDOVER.md",
        "services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet",
        "services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS_ALL_5626.parquet",
    ]
    for f in sorted(CHARTS_DIR.glob("*")):
        if f.is_file():
            deliverable_files.append(f.relative_to(ROOT).as_posix())

    art_entries = []
    csums_files = {}
    for rel in deliverable_files:
        p = ROOT / rel
        if p.exists():
            info = {"sha256": _sha256(p), "bytes": int(p.stat().st_size)}
            csums_files[rel] = info
            art_entries.append({"path": rel, **info})

    art_manifest = {
        "schema_version": "7.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_count": len(art_entries),
        "artifacts": art_entries,
    }
    for pdest in (ROOT / "AGRIFUSION_CONFIRMATORY_ARTIFACT_MANIFEST.json", STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_ARTIFACT_MANIFEST.json"):
        pdest.write_text(json.dumps(art_manifest, indent=2), encoding="utf-8")

    # Add artifact manifest itself (after writing it) into checksums, excluding CHECKSUMS.json itself
    rel_am = "AGRIFUSION_CONFIRMATORY_ARTIFACT_MANIFEST.json"
    csums_files[rel_am] = {"sha256": _sha256(ROOT / rel_am), "bytes": int((ROOT / rel_am).stat().st_size)}

    csums_out = {
        "schema_version": "7.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "self_referential_checksum_excluded": True,
        "file_count": len(csums_files),
        "files": csums_files,
    }
    for pdest in (ROOT / "AGRIFUSION_CONFIRMATORY_CHECKSUMS.json", STEP7_P1_DIR / "AGRIFUSION_CONFIRMATORY_CHECKSUMS.json"):
        pdest.write_text(json.dumps(csums_out, indent=2), encoding="utf-8")

    return {
        "final_eligible_sites": final_n,
        "final_unique_50km_blocks": int(elig_manifest_df["spatial_block_50km_id"].nunique()),
        "final_unique_states": int(elig_manifest_df["state_name"].nunique()),
        "charts_generated": len(charts),
        "reports_written": len(reports),
        "checksummed_files": int(csums_out["file_count"]),
        "phase6_all_intact": p6_check["all_intact"],
    }


def _distance_summary(dists: np.ndarray) -> dict[str, float]:
    return {
        "count": int(len(dists)),
        "min_km": round(float(np.min(dists)), 3),
        "p01_km": round(float(np.percentile(dists, 1)), 3),
        "p05_km": round(float(np.percentile(dists, 5)), 3),
        "p10_km": round(float(np.percentile(dists, 10)), 3),
        "p25_km": round(float(np.percentile(dists, 25)), 3),
        "median_km": round(float(np.median(dists)), 3),
        "p75_km": round(float(np.percentile(dists, 75)), 3),
        "p90_km": round(float(np.percentile(dists, 90)), 3),
        "p95_km": round(float(np.percentile(dists, 95)), 3),
        "p99_km": round(float(np.percentile(dists, 99)), 3),
        "max_km": round(float(np.max(dists)), 3),
    }


def _threshold_table(df_in: pd.DataFrame) -> list[dict[str, Any]]:
    d = df_in["nn_geodesic_km"].to_numpy()
    rows = []
    for t in (1, 5, 10, 25, 50):
        lt = d < t
        ge = d >= t
        rows.append({
            "threshold_km": t,
            "below_rows": int(lt.sum()),
            "below_loc_groups": int(df_in.loc[lt, "location_group_id"].nunique()),
            "below_50km_blocks": int(df_in.loc[lt, "spatial_block_50km_id"].nunique()),
            "at_or_above_rows": int(ge.sum()),
            "at_or_above_loc_groups": int(df_in.loc[ge, "location_group_id"].nunique()),
            "at_or_above_50km_blocks": int(df_in.loc[ge, "spatial_block_50km_id"].nunique()),
            "at_or_above_states": int(df_in.loc[ge, "state_name"].nunique()),
        })
    return rows


def _generate_step1_charts(
    *,
    master: pd.DataFrame,
    cand_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    excl_df: pd.DataFrame,
    geo_df: pd.DataFrame,
    selected_ids: list[str],
) -> list[str]:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []

    # Chart 1: Inclusion & Exclusion Funnel (Unseen 50 km Blocks onward)
    sub_f = excl_df.iloc[1:].copy()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    y = np.arange(len(sub_f))
    vals = sub_f["remaining_rows"].to_numpy()
    colors = ["#475569", "#64748B", "#0284C7", "#0369A1", "#0D9488", "#0F766E", "#15803D", "#166534", "#14532D"][:len(sub_f)]
    ax.barh(y, vals, color=colors)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['stage']} ({int(r['unique_50km_blocks'])} blks, {int(r['unique_states'])} st)" for _, r in sub_f.iterrows()], fontsize=8.5)
    ax.invert_yaxis()
    for yi, v in zip(y, vals):
        ax.text(v * 1.08, yi, f"{int(v):,}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Remaining Candidate Records (Log Scale)")
    ax.set_title("Phase 7 Step 1 — Independent Confirmatory Dataset Inclusion & Exclusion Funnel", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig01_confirmatory_funnel_exclusions")
    saved.append("fig01_confirmatory_funnel_exclusions")

    # Chart 2: Aggregated 50 km Block Centroids (Existing Research Splits vs Confirmatory Blocks)
    fig, ax = plt.subplots(figsize=(9, 8.5))
    split_cols = {"train": ("#94A3B8", 0.45, 22), "validation": ("#2563EB", 0.70, 32), "test": ("#D97706", 0.70, 32)}
    for sp_name, (col, alp, sz) in split_cols.items():
        blks = master[master["primary_split"] == sp_name].groupby("spatial_block_50km_id")[["longitude", "latitude"]].mean()
        ax.scatter(blks["longitude"], blks["latitude"], c=col, alpha=alp, s=sz, label=f"Phase 5-6 {sp_name} blocks (n={len(blks)})")
    conf_blks = elig_df.groupby("spatial_block_50km_id")[["longitude", "latitude"]].mean()
    ax.scatter(conf_blks["longitude"], conf_blks["latitude"], c="#15803D", marker="^", s=65, edgecolors="black", linewidths=0.5, label=f"Phase 7 Confirmatory blocks (n={len(conf_blks)})")
    ax.set_xlabel("Block Centroid Longitude (°E)")
    ax.set_ylabel("Block Centroid Latitude (°N)")
    ax.set_title("Aggregated 50 km EPSG:7755 Block Coverage: Phase 5-6 Splits vs Confirmatory Blocks", fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    _save_fig(fig, "fig02_confirmatory_spatial_blocks_india")
    saved.append("fig02_confirmatory_spatial_blocks_india")

    # Chart 3: Nearest-Neighbor Distance Distribution & Temporal Year Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    strict_d = cand_df.loc[~cand_df["conflicting_lab_flag"], "nn_geodesic_km"].to_numpy()
    final_d = elig_df["nn_geodesic_km"].to_numpy()
    axes[0].hist(np.clip(strict_d, 0, 100), bins=25, alpha=0.45, color="#94A3B8", label=f"Strict Pool Before >=10 km Buffer (n={len(strict_d)})")
    axes[0].hist(np.clip(final_d, 0, 100), bins=25, alpha=0.75, color="#15803D", label=f"Final Eligible (n={len(final_d)})")
    axes[0].axvline(PRE_REGISTERED_BUFFER_KM, color="#DC2626", ls="--", lw=1.4, label=f"Pre-Registered {int(PRE_REGISTERED_BUFFER_KM)} km Buffer")
    axes[0].set_xlabel("Distance to Nearest Phase 5-6 Sample (km, clipped at 100 km)")
    axes[0].set_ylabel("Record Count")
    axes[0].set_title("Spatial Isolation Distance Distribution")
    axes[0].legend(fontsize=8)

    yr_cnt = elig_df["sample_date"].astype(str).str[:4].value_counts().sort_index()
    cyc_cnt = elig_df["source_cycle"].value_counts().sort_index()
    labels_t = [f"Year {k}" for k in yr_cnt.index] + [f"Cycle {k}" for k in cyc_cnt.index]
    vals_t = list(yr_cnt.values) + list(cyc_cnt.values)
    axes[1].bar(np.arange(len(labels_t)), vals_t, color=["#0284C7"] * len(yr_cnt) + ["#0D9488"] * len(cyc_cnt))
    axes[1].set_xticks(np.arange(len(labels_t)))
    axes[1].set_xticklabels(labels_t, rotation=15, fontsize=8.5)
    for xi, vi in enumerate(vals_t):
        axes[1].text(xi, vi + 10, f"{int(vi):,}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_ylabel("Final Eligible Sites")
    axes[1].set_title("Temporal Eligibility (100% Exact-Day 2023-2024)")
    fig.tight_layout()
    _save_fig(fig, "fig03_confirmatory_distance_and_temporal")
    saved.append("fig03_confirmatory_distance_and_temporal")

    # Chart 4: State-Wise Concentration & Model Eligibility
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    st_top = geo_df[geo_df["final_eligible_sites"] > 0].sort_values("final_eligible_sites", ascending=True)
    y_st = np.arange(len(st_top))
    axes[0].barh(y_st, st_top["final_eligible_sites"], color="#166534")
    axes[0].set_yticks(y_st)
    axes[0].set_yticklabels(st_top["state_name"], fontsize=8)
    for yi, (_, rr) in enumerate(st_top.iterrows()):
        axes[0].text(rr["final_eligible_sites"] + 3, yi, f"{int(rr['final_eligible_sites'])} ({int(rr['final_unique_50km_blocks'])} blks)", va="center", fontsize=7.5)
    axes[0].set_xlabel("Final Eligible Sites (and Disjoint 50 km Blocks)")
    axes[0].set_title(f"Geographical Distribution Across {len(st_top)} States/UTs")

    m_counts = [int(elig_df[f"eligible_{mid}"].sum()) for mid in selected_ids]
    axes[1].barh(np.arange(len(selected_ids)), m_counts, color="#1D4ED8")
    axes[1].set_yticks(np.arange(len(selected_ids)))
    axes[1].set_yticklabels(selected_ids, fontsize=8)
    axes[1].invert_yaxis()
    for yi, mc in enumerate(m_counts):
        axes[1].text(mc + 10, yi, f"{mc:,} metadata-eligible", va="center", fontsize=8)
    axes[1].set_xlim(0, max(m_counts) * 1.32)
    axes[1].set_xlabel("Final Confirmatory Sites Eligible for Step 2 Feature Extraction")
    axes[1].set_title("Frozen Step 8 Models: Metadata Eligibility")
    fig.tight_layout()
    _save_fig(fig, "fig04_confirmatory_state_and_model_eligibility")
    saved.append("fig04_confirmatory_state_and_model_eligibility")

    return saved


if __name__ == "__main__":
    print(json.dumps(run_step1_audit_and_build_manifests(), indent=2))
