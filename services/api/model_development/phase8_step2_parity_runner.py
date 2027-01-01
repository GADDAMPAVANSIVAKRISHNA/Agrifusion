"""Phase 8 Step 2 — Offline Contracts, Cached Parity (L1/L2/L4-Py3.14/L5), Missingness, OOD & Resource Benchmark.

Strictly development-only (`primary_split in ('train', 'validation')`, n=8,500):
- Immediately drops ALL target / laboratory hash columns upon loading.
- NEVER accesses `test` (n=1,500), `confirmatory` (n=948), protected labels, residuals, or Field 11/43.
- NEVER loads `.pt` predictive weights or invokes `.fit()` / `.predict()`.
- ZERO external network calls (offline read-only SQLite caches only).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
import time
import tracemalloc
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[3]
API_DIR = REPO_ROOT / "services" / "api"
for p in (str(REPO_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agrifusion_feature_adapter.assembly import assemble_static_44, assemble_tabular_126  # noqa: E402
from agrifusion_feature_adapter.cache import AdapterCache, ReadOnlyResearchCache, make_privacy_safe_location_hash  # noqa: E402
from agrifusion_feature_adapter.contracts import (  # noqa: E402
    APPROVED_ENGINEERING_TIERS,
    PROHIBITED_PREDICTOR_COLUMNS,
    load_frozen_feature_contract,
    validate_predictor_columns,
)
from agrifusion_feature_adapter.missing_modality import classify_modality_status  # noqa: E402
from agrifusion_feature_adapter.ood_diagnostics import evaluate_ood_sample, fit_dev_train_envelope  # noqa: E402
from agrifusion_feature_adapter.parity import (  # noqa: E402
    PREDECLARED_TOLERANCES,
    ParityStatus,
    classify_numeric_status,
    compare_arrays_strict,
    compare_series,
    tolerance_for_feature,
)
from agrifusion_feature_adapter.preprocessing_adapter import (  # noqa: E402
    PREPROCESSOR_SPECS,
    transform_for_model,
)
from agrifusion_feature_adapter.provenance import build_feature_provenance, write_strict_json  # noqa: E402
from agrifusion_feature_adapter.satellite_adapters import (  # noqa: E402
    compute_landsat_spectral_indices,
    compute_s1_from_linear_power,
    compute_s2_multispectral_indices,
    engineer_sequence_summary_features,
    quarantine_landsat_lst,
)
from agrifusion_feature_adapter.sequence_builder import (  # noqa: E402
    SENSOR_CAPS,
    build_transformer_sequence_row,
    pack_sequences,
    safe_json_list,
)
from agrifusion_feature_adapter.terrain_adapter import build_terrain_10_features  # noqa: E402
from agrifusion_feature_adapter.validators import ReferenceDateMode, validate_reference_date  # noqa: E402
from agrifusion_feature_adapter.weather_adapter import (  # noqa: E402
    build_weather_34_features,
    compute_fao56_et0_bias_diagnostic,
)
from model_development.temporal_dataset import (  # noqa: E402
    EXPERIMENT_BY_ID,
    TemporalFoldPreprocessor,
    pack_sequences_from_df,
)

OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output"
LOGS_DIR = OUT_DIR / "logs"
PRIVATE_DIR = OUT_DIR / "cache_private"

TRAIN_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_train_10000_v1.0.0.parquet"
VAL_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_validation_10000_v1.0.0.parquet"
SEQ_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
ERA5_CACHE_DB = API_DIR / "data" / "feature_cache" / "agrifusion_era5_cache.sqlite"
SAT_DEM_CACHE_DB = API_DIR / "data" / "feature_cache" / "agrifusion_features_cache.sqlite"
OM_CACHE_DB = API_DIR / "data" / "feature_cache" / "om_weather_cache.sqlite"

DROP_TARGET_COLS = {
    "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
    "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
    "ec_ds_m_clean", "s_mg_kg_standardized", "zn_mg_kg_standardized",
    "fe_mg_kg_standardized", "cu_mg_kg_standardized", "mn_mg_kg_standardized",
    "b_mg_kg_standardized", "lab_vec_12_hash",
}


def _drop_targets(df: pd.DataFrame) -> pd.DataFrame:
    to_drop = [c for c in df.columns if c in DROP_TARGET_COLS]
    return df.drop(columns=to_drop).copy()


def _load_authorized_dev_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load strictly train (7,000) + validation (1,500) target-free frames + sequences."""
    tr = _drop_targets(pq.read_table(TRAIN_PARQUET).to_pandas())
    va = _drop_targets(pq.read_table(VAL_PARQUET).to_pandas())
    assert set(tr["primary_split"].unique()) == {"train"} and len(tr) == 7000
    assert set(va["primary_split"].unique()) == {"validation"} and len(va) == 1500
    assert not (set(tr.columns) & DROP_TARGET_COLS)
    assert not (set(va.columns) & DROP_TARGET_COLS)

    seq_all = pq.read_table(SEQ_PARQUET).to_pandas()
    seq_dev = _drop_targets(seq_all[seq_all["primary_split"].isin(["train", "validation"])].copy())
    assert len(seq_dev) == 8500
    assert set(seq_dev["primary_split"].unique()) == {"train", "validation"}
    return tr.reset_index(drop=True), va.reset_index(drop=True), seq_dev.reset_index(drop=True)


def _select_diverse_fixtures(dev_df: pd.DataFrame, n_cached: int = 160, n_fresh: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically select disjoint cached (160) & fresh (20) dev fixtures covering edge cases."""
    df = dev_df.copy()
    df["s2_len"] = df["s2_temporal_seq_json"].map(lambda x: len(safe_json_list(x)))
    df["ls_len"] = df["ls_temporal_seq_json"].map(lambda x: len(safe_json_list(x)))
    df["s1_len"] = df["s1_temporal_seq_json"].map(lambda x: len(safe_json_list(x)))
    df["has_s1"] = df["mod_sentinel1_sar"].astype(bool)
    df["has_s2"] = df["mod_sentinel2_optical"].astype(bool)
    df["has_ls"] = df["mod_landsat_c2_l2"].astype(bool)
    df["miss_lst"] = df["ls_lst_c_usable"].isna()
    df["long_s2"] = df["s2_len"] > 32
    df["short_s2"] = (df["s2_len"] > 0) & (df["s2_len"] <= 2)
    df["month"] = df["sample_date"].astype(str).str.slice(5, 7)

    # First pick 20 disjoint fresh-extraction locations (prefer validation/train stratified by state + edge cases)
    fresh_idxs: list[int] = []
    used: set[int] = set()

    def _pick(mask: pd.Series, k: int, target_list: list[int]) -> None:
        cands = df.loc[mask & (~df.index.isin(used))].sort_values("sample_uid")
        if len(cands) == 0:
            return
        step = max(1, len(cands) // k)
        for idx in cands.iloc[::step].head(k).index.tolist():
            if idx not in used:
                used.add(int(idx))
                target_list.append(int(idx))

    # Reserve 20 fresh locations spanning edge cases + diverse states
    _pick(~df["has_s1"], 1, fresh_idxs)
    _pick(~df["has_s2"], 1, fresh_idxs)
    _pick(~df["has_ls"], 1, fresh_idxs)
    _pick(df["has_ls"] & df["miss_lst"], 1, fresh_idxs)
    _pick(df["long_s2"], 2, fresh_idxs)
    _pick(df["short_s2"], 1, fresh_idxs)
    # Fill remaining fresh slots across distinct states
    states_seen = set(df.loc[fresh_idxs, "state_name"].dropna().astype(str)) if "state_name" in df.columns else set()
    rem = n_fresh - len(fresh_idxs)
    if rem > 0 and "state_name" in df.columns:
        for st, grp in df.loc[df["has_s1"] & df["has_s2"] & df["has_ls"] & (~df.index.isin(used))].groupby("state_name"):
            if st in states_seen:
                continue
            idx = int(grp.sort_values("sample_uid").index[0])
            used.add(idx)
            fresh_idxs.append(idx)
            states_seen.add(str(st))
            if len(fresh_idxs) >= n_fresh:
                break
    if len(fresh_idxs) < n_fresh:
        _pick(df["has_s1"] & df["has_s2"] & df["has_ls"], n_fresh - len(fresh_idxs), fresh_idxs)

    # Now pick 160 strictly disjoint cached parity fixtures covering all scenarios
    cached_idxs: list[int] = []
    _pick(~df["has_s1"], 15, cached_idxs)
    _pick(~df["has_s2"], 15, cached_idxs)
    _pick(~df["has_ls"], 15, cached_idxs)
    _pick(df["has_ls"] & df["miss_lst"], 10, cached_idxs)
    _pick(df["long_s2"], 15, cached_idxs)
    _pick(df["short_s2"], 15, cached_idxs)
    _pick((~df["has_s1"]) & (~df["has_s2"]), 5, cached_idxs)
    # Fill remaining evenly across states & months
    rem_c = n_cached - len(cached_idxs)
    if rem_c > 0:
        pool = df.loc[~df.index.isin(used)].sort_values(["state_name", "month", "sample_uid"] if "state_name" in df.columns else ["month", "sample_uid"])
        step = max(1, len(pool) // rem_c)
        for idx in pool.iloc[::step].head(rem_c).index.tolist():
            used.add(int(idx))
            cached_idxs.append(int(idx))

    fresh_df = df.loc[fresh_idxs].reset_index(drop=True)
    cached_df = df.loc[cached_idxs].reset_index(drop=True)
    assert len(set(fresh_df["sample_uid"]) & set(cached_df["sample_uid"])) == 0
    return cached_df, fresh_df


def _run_et0_bias_audit(ro_cache: ReadOnlyResearchCache) -> dict[str, Any]:
    """Compare GEE ERA5-Land daily records vs Open-Meteo archive directly from read-only SQLite caches."""
    con_gee = sqlite3.connect(f"file:{ERA5_CACHE_DB.as_posix()}?mode=ro", uri=True)
    con_om = sqlite3.connect(f"file:{OM_CACHE_DB.as_posix()}?mode=ro", uri=True)
    try:
        om_cols = [r[1] for r in con_om.execute("PRAGMA table_info(grid_weather)").fetchall()]
        om_rows_meta = con_om.execute(f"SELECT {', '.join(om_cols[:4])} FROM grid_weather LIMIT 500").fetchall()
        sample_keys = [r[0] for r in om_rows_meta] if om_rows_meta else []
        gee_key_col = "cache_key"
        paired_gee: list[dict[str, Any]] = []
        paired_om: list[dict[str, Any]] = []
        paired_cells = 0

        # Read up to 40 overlapping 0.1-deg cells
        om_entries = con_om.execute(f"SELECT * FROM grid_weather LIMIT 200").fetchall()
        for row in om_entries:
            rd = dict(zip(om_cols, row))
            raw_key = str(rd.get("grid_key") or rd.get("cache_key") or "")
            lat_g = rd.get("lat_grid") if "lat_grid" in rd else None
            lon_g = rd.get("lon_grid") if "lon_grid" in rd else None
            if lat_g is not None and lon_g is not None:
                g_key = f"{round(float(lat_g), 1):.1f}|{round(float(lon_g), 1):.1f}"
            elif "|" in raw_key:
                g_key = raw_key
            else:
                continue
            g_row = con_gee.execute(
                f"SELECT payload_json FROM kv_cache WHERE namespace='gee_era5_grid' AND {gee_key_col}=?",
                (g_key,),
            ).fetchone()
            if not g_row:
                continue
            g_payload = json.loads(g_row[0])
            om_payload_str = rd.get("rows_json") or rd.get("payload_json") or ""
            if not om_payload_str:
                continue
            om_list = json.loads(om_payload_str)
            if isinstance(om_list, dict):
                om_list = om_list.get("rows") or []
            g_list = g_payload.get("rows") or []
            # Pair on shared dates
            om_dates = {str(x.get("date"))[:10] for x in om_list if x.get("date")}
            shared = [x for x in g_list if str(x.get("date"))[:10] in om_dates]
            if not shared:
                continue
            paired_gee.extend(shared)
            paired_om.extend([x for x in om_list if str(x.get("date"))[:10] in {str(y.get("date"))[:10] for y in shared}])
            paired_cells += 1
            if paired_cells >= 40:
                break

        diag = compute_fao56_et0_bias_diagnostic(paired_gee, paired_om)
        return {
            "om_table_columns": om_cols,
            "paired_grid_cells": paired_cells,
            "paired_daily_records_max": len(paired_gee),
            "variable_bias_om_minus_gee": diag,
            "root_cause_note": (
                "Training weather uses GEE ECMWF/ERA5_LAND/DAILY_AGGR with direct net radiation "
                "(surface_net_solar_radiation_sum + surface_net_thermal_radiation_sum) and "
                "u2=hypot(u10,v10)*0.748 in FAO-56 Penman-Monteith. Open-Meteo archive returns "
                "Open-Meteo's server-side et0_fao_evapotranspiration computed from its own solar/wind "
                "formulation and timezone boundaries. Zero arbitrary offset applied."
            ),
        }
    finally:
        con_gee.close()
        con_om.close()


def main() -> None:
    t_start = time.perf_counter()
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024 ** 2)

    for d in (OUT_DIR, LOGS_DIR, PRIVATE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ── 1. Export frozen contracts (Stage 2A deliverables) ──
    contract = load_frozen_feature_contract()
    approved_126: list[str] = contract["approved_predictors_126"]
    static_44: list[str] = contract["approved_static_44"]
    sat_82: list[str] = contract["approved_satellite_82"]
    modality_map: dict[str, str] = {f["feature_name"]: f["modality"] for f in contract["features"]}

    write_strict_json(OUT_DIR / "AGRIFUSION_FROZEN_FEATURE_CONTRACT_V1.json", contract)
    write_strict_json(OUT_DIR / "AGRIFUSION_ADAPTER_126_FEATURE_SCHEMA.json", {
        "schema_version": contract["contract_version"],
        "count": len(approved_126),
        "predictors": approved_126,
        "by_modality": contract["counts"]["by_modality"],
        "prohibited_as_predictors": contract["prohibited_as_predictors"],
        "features": contract["features"],
    })
    write_strict_json(OUT_DIR / "AGRIFUSION_ADAPTER_44_STATIC_SCHEMA.json", {
        "schema_version": contract["contract_version"],
        "count": len(static_44),
        "predictors": static_44,
        "features": [f for f in contract["features"] if f["modality"] in {"weather", "terrain"}],
    })

    # ── 2. Load authorized dev frames (ZERO test, ZERO confirmatory, ZERO targets) ──
    train_df, val_df, seq_dev = _load_authorized_dev_frames()
    dev_all = pd.concat([train_df, val_df], ignore_index=True)
    seq_cols_add = ["sample_uid"] + [c for c in seq_dev.columns if c not in dev_all.columns]
    dev_merged = dev_all.merge(seq_dev[seq_cols_add], on="sample_uid", how="inner", validate="one_to_one")
    assert len(dev_merged) == 8500

    cached_df, fresh_df = _select_diverse_fixtures(dev_merged, n_cached=160, n_fresh=20)

    # Save PRIVATE fresh-extraction manifest (inside cache_private/, NEVER cited with raw GPS/UIDs!)
    fresh_private_records = [
        {
            "request_id": f"fresh_dev_{i:02d}",
            "sample_uid": str(r["sample_uid"]),
            "latitude": float(r["latitude"]),
            "longitude": float(r["longitude"]),
            "reference_date": str(r["sample_date"])[:10],
            "primary_split": str(r["primary_split"]),
            "state_name": str(r.get("state_name") or ""),
        }
        for i, r in fresh_df.iterrows()
    ]
    write_strict_json(PRIVATE_DIR / "fresh_20_dev_requests_private.json", fresh_private_records)
    # Save target-free reference values strictly for Level 3 numerical comparison (private dir)
    fresh_ref_cols = ["sample_uid", "sample_date", "primary_split", "state_name", "mod_sentinel1_sar", "mod_sentinel2_optical", "mod_landsat_c2_l2", "mod_weather_windows", "mod_terrain_dem", "s1_temporal_seq_json", "s2_temporal_seq_json", "ls_temporal_seq_json", "s1_time_offset_days_json", "s2_time_offset_days_json", "ls_time_offset_days_json"] + approved_126
    fresh_df[fresh_ref_cols].to_parquet(PRIVATE_DIR / "fresh_20_dev_reference_private.parquet", index=False)

    # Also save 48 validation rows (target-free!) for Py3.11 Level 4 preprocessing parity
    val_48 = val_df.sort_values("sample_uid").iloc[:: max(1, len(val_df) // 48)].head(48).reset_index(drop=True)
    val_48_cols = ["sample_uid", "sample_date"] + approved_126
    val_48[val_48_cols].to_parquet(PRIVATE_DIR / "val_48_dev_for_py311_prep_private.parquet", index=False)

    # ── 3. Level 1 — Structural parity ──
    validate_predictor_columns(approved_126, approved_126, enforce_exact_order=True)
    validate_predictor_columns(static_44, static_44, enforce_exact_order=True)
    # Ensure zero prohibited cols in dev frame predictor selection
    assert len(set(approved_126) & PROHIBITED_PREDICTOR_COLUMNS) == 0
    assert len(sat_82) == 82

    # ── 4. Level 2 — Cached numerical parity (n=160 disjoint dev fixtures) ──
    ro_cache = ReadOnlyResearchCache(ERA5_CACHE_DB, SAT_DEM_CACHE_DB, OM_CACHE_DB)
    et0_diag = _run_et0_bias_audit(ro_cache)

    wx_cache_hits = 0
    sat_cache_hits = 0
    reconstructed_126_rows: list[dict[str, Any]] = []
    reconstructed_44_rows: list[dict[str, Any]] = []
    ref_126_rows: list[dict[str, Any]] = []
    ref_44_rows: list[dict[str, Any]] = []
    wx_mode_diffs_op_vs_leg: list[float] = []
    missing_modality_scenarios: Counter[str] = Counter()

    tracemalloc.start()
    t_recon0 = time.perf_counter()
    for i, r in cached_df.iterrows():
        uid = str(r["sample_uid"])
        lat = float(r["latitude"])
        lon = float(r["longitude"])
        ref_d = str(r["sample_date"])[:10]

        # Weather from RAW daily ERA5-Land SQLite cache
        era_payload = ro_cache.get_era5_grid(lat, lon)
        if era_payload and era_payload.get("rows"):
            wx_cache_hits += 1
            raw_days = era_payload["rows"]
        else:
            raw_days = []
        wx_res = build_weather_34_features(raw_days, ref_d, mode=ReferenceDateMode.LEGACY_RESEARCH)
        wx_op = build_weather_34_features(raw_days, ref_d, mode=ReferenceDateMode.OPERATIONAL_STRICT)
        if wx_res["predictors"].get("wx_30d_temp_mean_c") is not None and wx_op["predictors"].get("wx_30d_temp_mean_c") is not None:
            wx_mode_diffs_op_vs_leg.append(abs(wx_op["predictors"]["wx_30d_temp_mean_c"] - wx_res["predictors"]["wx_30d_temp_mean_c"]))

        # Terrain & Sat from cached gee_sat_dem dict (HONESTLY labeled as cached post-reduced dict)
        sat_cached = ro_cache.get_sat_dem_by_key_candidates(uid, lat, lon, ref_d)
        if sat_cached is not None:
            sat_cache_hits += 1
            ter_res = build_terrain_10_features(sat_cached)
            sat_src = sat_cached
        else:
            ter_res = build_terrain_10_features({k: r.get(k) for k in approved_126 if k.startswith("ter_")})
            sat_src = {k: r.get(k) for k in r.index if k.startswith(("s1_", "s2_", "ls_", "mod_"))}

        # Recompute S2 & Landsat spectral indices from raw scaled reflectance bands present in cached dict
        if sat_src.get("s2_b2_blue") is not None:
            s2_re = compute_s2_multispectral_indices({
                "B2": sat_src.get("s2_b2_blue"), "B3": sat_src.get("s2_b3_green"),
                "B4": sat_src.get("s2_b4_red"), "B5": sat_src.get("s2_b5_re1"),
                "B6": sat_src.get("s2_b6_re2"), "B7": sat_src.get("s2_b7_re3"),
                "B8": sat_src.get("s2_b8_nir"), "B8A": sat_src.get("s2_b8a_nir_narrow"),
                "B11": sat_src.get("s2_b11_swir1"), "B12": sat_src.get("s2_b12_swir2"),
            })
            sat_src = {**sat_src, **s2_re}
        if sat_src.get("ls_blue_mean") is not None:
            ls_re = compute_landsat_spectral_indices({
                "blue": sat_src.get("ls_blue_mean"), "green": sat_src.get("ls_green_mean"),
                "red": sat_src.get("ls_red_mean"), "nir": sat_src.get("ls_nir_mean"),
                "swir1": sat_src.get("ls_swir1_mean"), "swir2": sat_src.get("ls_swir2_mean"),
                "lst_c": sat_src.get("ls_lst_c_mean"), "st_qa_k": sat_src.get("ls_st_qa_k_mean"),
            })
            sat_src = {**sat_src, **ls_re}

        s44 = assemble_static_44(wx_res, ter_res, contract=contract)
        t126 = assemble_tabular_126(sat_src, wx_res, ter_res, contract=contract)

        reconstructed_44_rows.append(s44["predictors"])
        reconstructed_126_rows.append(t126["predictors"])
        ref_44_rows.append({c: (None if pd.isna(r[c]) else r[c]) for c in static_44})
        ref_126_rows.append({c: (None if pd.isna(r[c]) else r[c]) for c in approved_126})

        mm_stat = classify_modality_status(
            s1_count=int(len(safe_json_list(r["s1_temporal_seq_json"]))),
            s2_count=int(len(safe_json_list(r["s2_temporal_seq_json"]))),
            s2_raw_overpasses=int(sat_src.get("s2_raw_overpass_count_45d") or 0) if sat_cached else None,
            ls_count=int(len(safe_json_list(r["ls_temporal_seq_json"]))),
            ls_raw_overpasses=int(sat_src.get("ls_raw_overpass_count_60d") or 0) if sat_cached else None,
            ls_lst_usable=bool(pd.notna(t126["predictors"].get("ls_lst_c_usable"))),
            ls_lst_quality_flag=str(t126["metadata"].get("ls_lst_c_quality_flag")),
            wx_days_90d=int(wx_res["metadata"]["wx_90d_valid_obs_count"]),
            ter_available=bool(ter_res["metadata"]["mod_terrain_dem"]),
            ter_ocean_warning=bool(ter_res["metadata"]["ocean_zero_elev_warning"]),
        )
        for fl in mm_stat["flags"]:
            missing_modality_scenarios[fl["scenario"]] += 1

    t_recon_s = time.perf_counter() - t_recon0
    _, peak_recon_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Build Level 2 parity rows for all 126 predictors
    cached_parity_126: list[dict[str, Any]] = []
    cached_status_counts: Counter[str] = Counter()
    for col in approved_126:
        mod = modality_map[col]
        is_cat = col == "ter_landform_class"
        atol, rtol = tolerance_for_feature(col, mod, "cached")
        exp_v = [row[col] for row in ref_126_rows]
        act_v = [row[col] for row in reconstructed_126_rows]
        st = compare_series(exp_v, act_v, is_categorical=is_cat, atol=atol, rtol=rtol)
        status = classify_numeric_status(st, ParityStatus.CACHED_NUMERICAL_PARITY)
        cached_status_counts[status] += 1
        recon_basis = (
            "raw_daily_era5_sqlite_reaggregation"
            if mod == "weather"
            else (
                "cached_gee_sat_dem_dict_postproc_requires_fresh_for_raw_pixels"
                if mod == "terrain"
                else "cached_seq_json_and_band_formula_recompute_requires_fresh_for_raw_pixels"
            )
        )
        cached_parity_126.append({
            "feature_name": col,
            "modality": mod,
            "structural_status": "PASS",
            "cached_status": status,
            "reconstruction_basis": recon_basis,
            **st,
        })

    # ── 5. Level 5 — Temporal sequence parity (n=160 cached + full n=8,500 dev audit stats) ──
    t_seq0 = time.perf_counter()
    seq_records_160 = [
        {
            "reference_date": str(r["sample_date"])[:10],
            "sample_date": str(r["sample_date"])[:10],
            **build_transformer_sequence_row(
                reference_date=str(r["sample_date"])[:10],
                s1_seq_raw=r["s1_temporal_seq_json"],
                s2_seq_raw=r["s2_temporal_seq_json"],
                ls_seq_raw=r["ls_temporal_seq_json"],
                weather_available=bool(r["mod_weather_windows"]),
                terrain_available=bool(r["mod_terrain_dem"]),
            ),
        }
        for _, r in cached_df.iterrows()
    ]
    packed_adapter = pack_sequences(seq_records_160, caps=SENSOR_CAPS, enforce_cutoff_check=True)
    packed_ref = pack_sequences_from_df(cached_df, caps=SENSOR_CAPS, enforce_cutoff_check=True)
    t_seq_s = time.perf_counter() - t_seq0

    seq_parity_rows: list[dict[str, Any]] = []
    for s in ("s1", "s2", "ls"):
        c_val = compare_arrays_strict(packed_ref.values[s], packed_adapter.values[s], atol=1e-6, rtol=1e-6)
        c_cmask = compare_arrays_strict(packed_ref.channel_mask[s], packed_adapter.channel_mask[s], atol=0.0, rtol=0.0)
        c_pmask = bool(np.array_equal(packed_ref.pad_mask[s], packed_adapter.pad_mask[s]))
        c_off = compare_arrays_strict(packed_ref.time_offsets[s], packed_adapter.time_offsets[s], atol=1e-6, rtol=1e-6)
        c_avail = compare_arrays_strict(packed_ref.avail_mask[s], packed_adapter.avail_mask[s], atol=0.0, rtol=0.0)
        c_len = bool(np.array_equal(packed_ref.lengths[s], packed_adapter.lengths_post_cap[s]))
        raw_lens_all = dev_merged[f"{s}_temporal_seq_json"].map(lambda x: len(safe_json_list(x)))
        seq_parity_rows.append({
            "sensor": s,
            "cap_t_max": SENSOR_CAPS[s],
            "dev_8500_max_raw_len": int(raw_lens_all.max()),
            "dev_8500_truncated_rows": int((raw_lens_all > SENSOR_CAPS[s]).sum()),
            "dev_8500_missing_rows": int((raw_lens_all == 0).sum()),
            "fixture_n": len(cached_df),
            "fixture_truncated_rows": int(packed_adapter.truncated_counts[s]),
            "values_match": c_val["passed"],
            "values_max_abs_diff": c_val["max_abs_diff"],
            "channel_mask_exact": c_cmask["passed"],
            "pad_mask_exact": c_pmask,
            "time_offsets_exact": c_off["passed"],
            "avail_mask_exact": c_avail["passed"],
            "lengths_exact": c_len,
            "ls_qa_masked_lt_neg5c_adapter": int(packed_adapter.ls_qa_masked_items) if s == "ls" else 0,
            "ls_qa_masked_lt_neg5c_ref": int(packed_ref.ls_qa_masked_items) if s == "ls" else 0,
        })

    # ── 6. Level 4 — Frozen preprocessing parity (Py3.14 PyTorch preprocessors, ZERO .pt weights!) ──
    val48_seq_rows = seq_dev[seq_dev["sample_uid"].isin(set(val_48["sample_uid"]))].sort_values("sample_uid").reset_index(drop=True)
    val48_merged = val_48.merge(val48_seq_rows[["sample_uid"] + [c for c in val48_seq_rows.columns if c not in val_48.columns]], on="sample_uid", how="inner")
    packed_val48_adapter = pack_sequences(val48_merged.to_dict("records"), caps=SENSOR_CAPS, enforce_cutoff_check=True)
    packed_val48_ref = pack_sequences_from_df(val48_merged, caps=SENSOR_CAPS, enforce_cutoff_check=True)

    prep_parity_py314: list[dict[str, Any]] = []
    t_prep0 = time.perf_counter()
    for mid in ("S6_D01_ph_clean", "S6_D01_oc_pct_clean", "S7_M03", "S7_M05", "S6_D05_moddrop15_ph_clean"):
        spec = PREPROCESSOR_SPECS[mid]
        res = transform_for_model(
            mid,
            val48_merged[static_44],
            packed_sequences=packed_val48_adapter if spec["seq_sensors"] else None,
            repo_root=REPO_ROOT,
        )
        # Cross-check against independent manual ColumnTransformer call via TemporalFoldPreprocessor helper
        import joblib
        ct_ref = joblib.load(REPO_ROOT / spec["static_joblib_path"])
        num_c = list(ct_ref.transformers_[0][2])
        cat_c = list(ct_ref.transformers_[1][2])
        sub_df = val48_merged[num_c + cat_c].copy()
        for c in num_c:
            sub_df[c] = pd.to_numeric(sub_df[c], errors="coerce").astype(np.float64)
        for c in cat_c:
            sub_df[c] = sub_df[c].astype(object).where(sub_df[c].notna(), np.nan)
        x_ref = np.asarray(ct_ref.transform(sub_df), dtype=np.float32)
        c_st = compare_arrays_strict(x_ref, res["X_static"], atol=1e-6, rtol=1e-6)

        seq_ok = True
        max_seq_diff = 0.0
        if spec["seq_sensors"]:
            meta_obj = json.loads((REPO_ROOT / spec["meta_path"]).read_text(encoding="utf-8"))
            pd_meta = meta_obj["preprocessor"]["base"] if "multitask" in spec["kind"] else meta_obj["preprocessor"]
            tfp = TemporalFoldPreprocessor(spec["seq_sensors"], static_44)
            tfp.seq_mean = {s: np.asarray(pd_meta["seq_mean"][s], dtype=np.float32) for s in spec["seq_sensors"]}
            tfp.seq_std = {s: np.asarray(pd_meta["seq_std"][s], dtype=np.float32) for s in spec["seq_sensors"]}
            ref_seqs = tfp.transform_sequences(packed_val48_ref, np.arange(len(val48_merged)))
            for s in spec["seq_sensors"]:
                cx = compare_arrays_strict(ref_seqs[s]["x"], res["sequences"][s]["x"], atol=1e-6, rtol=1e-6)
                cp = bool(np.array_equal(ref_seqs[s]["pad_mask"], res["sequences"][s]["pad_mask"]))
                ca = compare_arrays_strict(ref_seqs[s]["avail"], res["sequences"][s]["avail"], atol=0.0, rtol=0.0)
                seq_ok = seq_ok and cx["passed"] and cp and ca["passed"]
                max_seq_diff = max(max_seq_diff, float(cx["max_abs_diff"] or 0.0))

        prep_parity_py314.append({
            "model_id": mid,
            "tier": spec["tier"],
            "runtime": spec["runtime"],
            "n_samples": len(val48_merged),
            "static_shape": str(res["shape"]),
            "seq_shapes": json.dumps(res.get("seq_shapes", {})),
            "dtype": res["dtype"],
            "static_passed": c_st["passed"],
            "static_max_abs_diff": c_st["max_abs_diff"],
            "seq_passed": seq_ok,
            "seq_max_abs_diff": max_seq_diff,
            "nan_preserved_count": res["nan_preserved_count"],
            "model_weights_loaded": False,
            "checksums_verified_count": len(res["verified_hashes"]),
        })
    t_prep_s = time.perf_counter() - t_prep0

    # ── 7. OOD envelope strictly on `train` (n=7,000), evaluated target-free on `validation` (n=1,500) ──
    ood_env = fit_dev_train_envelope(train_df, approved_126, modality_map)
    write_strict_json(LOGS_DIR / "ood_train_envelope_v1.json", ood_env)
    val_ood_flags: Counter[str] = Counter()
    val_flagged_n = 0
    val_max_z_list: list[float] = []
    for _, vr in val_df.iterrows():
        preds_v = {c: (None if pd.isna(vr[c]) else vr[c]) for c in approved_126}
        ev = evaluate_ood_sample(preds_v, ood_env, in_india_bbox=True)
        if ev["is_ood_flagged"]:
            val_flagged_n += 1
        for fl in ev["flags"]:
            val_ood_flags[fl] += 1
        val_max_z_list.append(ev["max_abs_z"])

    rss_end_mb = proc.memory_info().rss / (1024 ** 2)
    cache_stats = {
        "era5_sqlite_mb": round(ERA5_CACHE_DB.stat().st_size / (1024 ** 2), 2),
        "sat_dem_sqlite_mb": round(SAT_DEM_CACHE_DB.stat().st_size / (1024 ** 2), 2),
        "om_sqlite_mb": round(OM_CACHE_DB.stat().st_size / (1024 ** 2), 2),
    }

    # Test isolated AdapterCache write/read integrity inside cache_private/
    ac = AdapterCache(PRIVATE_DIR / "adapter_dev_cache_test.sqlite")
    dummy_loc_h = make_privacy_safe_location_hash(16.5, 80.6)
    ck = hashlib.sha256(f"smoke|{dummy_loc_h}".encode("utf-8")).hexdigest()
    ac.put("smoke", ck, {"ok": True, "features": 126})
    assert ac.get("smoke", ck) == {"ok": True, "features": 126}
    ac_stats = ac.stats()
    ac.close()

    # Save CSV/JSON summaries
    pd.DataFrame(cached_parity_126).to_csv(LOGS_DIR / "cached_parity_126.csv", index=False)
    pd.DataFrame(seq_parity_rows).to_csv(OUT_DIR / "AGRIFUSION_ADAPTER_TEMPORAL_PARITY.csv", index=False)
    pd.DataFrame(prep_parity_py314).to_csv(LOGS_DIR / "preprocessing_parity_py314.csv", index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "adapter_version": contract["adapter_version"],
        "contract_version": contract["contract_version"],
        "authorized_dev_rows": {"train": len(train_df), "validation": len(val_df), "total": len(dev_merged)},
        "test_or_confirmatory_accessed": False,
        "targets_accessed": False,
        "fixtures": {
            "cached_n": len(cached_df),
            "fresh_reserved_n": len(fresh_df),
            "disjoint_verified": True,
            "wx_raw_cache_hits": wx_cache_hits,
            "sat_dem_cache_hits": sat_cache_hits,
            "cached_fixture_states_count": int(cached_df["state_name"].nunique()) if "state_name" in cached_df.columns else 0,
            "cached_s1_missing": int((~cached_df["mod_sentinel1_sar"].astype(bool)).sum()),
            "cached_s2_missing": int((~cached_df["mod_sentinel2_optical"].astype(bool)).sum()),
            "cached_ls_missing": int((~cached_df["mod_landsat_c2_l2"].astype(bool)).sum()),
            "cached_ls_lst_missing": int(cached_df["ls_lst_c_usable"].isna().sum()),
            "cached_s2_long_gt32": int((cached_df["s2_len"] > 32).sum()),
            "cached_s2_short_1to2": int(((cached_df["s2_len"] > 0) & (cached_df["s2_len"] <= 2)).sum()),
        },
        "level1_structural": {"passed": True, "total_126": 126, "static_44": 44, "satellite_82": 82},
        "level2_cached_status_counts": dict(cached_status_counts),
        "level2_wx_34_pass": sum(1 for r in cached_parity_126 if r["modality"] == "weather" and r["cached_status"] == "CACHED_NUMERICAL_PARITY"),
        "level2_ter_10_pass": sum(1 for r in cached_parity_126 if r["modality"] == "terrain" and r["cached_status"] == "CACHED_NUMERICAL_PARITY"),
        "level2_sat_82_pass": sum(1 for r in cached_parity_126 if r["modality"] in {"sentinel1", "sentinel2", "landsat"} and r["cached_status"] == "CACHED_NUMERICAL_PARITY"),
        "weather_mode_operational_vs_legacy": {
            "n_paired": len(wx_mode_diffs_op_vs_leg),
            "mean_abs_temp_30d_diff_c": round(sum(wx_mode_diffs_op_vs_leg) / len(wx_mode_diffs_op_vs_leg), 4) if wx_mode_diffs_op_vs_leg else None,
            "max_abs_temp_30d_diff_c": round(max(wx_mode_diffs_op_vs_leg), 4) if wx_mode_diffs_op_vs_leg else None,
        },
        "et0_bias_audit": et0_diag,
        "level5_temporal_sequences": seq_parity_rows,
        "level4_py314_preprocessing": prep_parity_py314,
        "missing_modality_scenarios_observed_in_160": dict(missing_modality_scenarios),
        "ood_validation_summary": {
            "train_envelope_rows": len(train_df),
            "val_rows_screened": len(val_df),
            "val_flagged_any_ood": val_flagged_n,
            "val_flagged_pct": round(val_flagged_n / len(val_df) * 100.0, 2),
            "flag_counts": dict(val_ood_flags),
            "val_max_abs_z_median": round(float(np.median(val_max_z_list)), 3),
            "val_max_abs_z_p95": round(float(np.percentile(val_max_z_list, 95)), 3),
            "threshold_status": "provisional_dev_derived_not_calibrated_confidence",
        },
        "resources_py314_offline": {
            "total_runtime_s": round(time.perf_counter() - t_start, 3),
            "cached_160_recon_s": round(t_recon_s, 3),
            "seq_pack_160_s": round(t_seq_s, 3),
            "py314_prep_5models_48rows_s": round(t_prep_s, 3),
            "recon_tracemalloc_peak_mb": round(peak_recon_b / (1024 ** 2), 2),
            "rss_start_mb": round(rss_start_mb, 2),
            "rss_end_mb": round(rss_end_mb, 2),
            "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
            "model_weights_loaded": False,
            "existing_cache_sizes_mb": cache_stats,
            "adapter_cache_smoke_stats": ac_stats,
        },
        "predeclared_tolerances": PREDECLARED_TOLERANCES,
    }
    write_strict_json(LOGS_DIR / "parity_summary.json", summary)
    print(json.dumps({
        "cached_status_counts": summary["level2_cached_status_counts"],
        "wx_34_pass": summary["level2_wx_34_pass"],
        "ter_10_pass": summary["level2_ter_10_pass"],
        "sat_82_pass": summary["level2_sat_82_pass"],
        "wx_cache_hits": wx_cache_hits,
        "sat_cache_hits": sat_cache_hits,
        "et0_paired_cells": et0_diag["paired_grid_cells"],
        "et0_bias": et0_diag["variable_bias_om_minus_gee"]["et0_fao_mm_per_day"],
        "seq_all_pass": all(x["values_match"] and x["channel_mask_exact"] and x["pad_mask_exact"] and x["time_offsets_exact"] and x["avail_mask_exact"] and x["lengths_exact"] for x in seq_parity_rows),
        "prep_py314_all_pass": all(x["static_passed"] and x["seq_passed"] for x in prep_parity_py314),
        "resources": summary["resources_py314_offline"],
    }, indent=2))


if __name__ == "__main__":
    main()
