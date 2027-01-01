"""Phase 7 Step 4 — Historical Weather (sample_date - 90) GEE Supplement & Sensitivity Builder.

Extracts ONLY the missing sample_date - 90 daily ECMWF/ERA5_LAND/DAILY_AGGR records
for the 403 terrestrial confirmatory locations across 122 unique 0.1-degree ERA5-Land cells,
reusing existing Step 2 cached observations inside a separate Step 4 checkpoint database.

Never modifies Step 2 artifacts or accesses protected confirmatory targets.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.api.model_development.confirmatory_extraction import (
    _build_gee_weather_fn,
    _fetch_era5_cell_batch,
    _init_gee,
    engineer_weather_differences,
    flatten_weather_row,
)

STEP2_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase7_step2_output"
STEP4_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase7_step4_output"
STEP2_SQLITE = STEP2_DIR / "checkpoints" / "confirmatory_era5_cache.sqlite"
STEP4_SQLITE = STEP4_DIR / "checkpoints" / "confirmatory_era5_step4_supplement.sqlite"
RPC_LOG_PATH = STEP4_DIR / "checkpoints" / "era5_supplement_rpc_log.json"
SENS_DIR = STEP4_DIR / "sensitivity"


def load_cache(sqlite_path: Path) -> Dict[str, Dict[str, Any]]:
    conn = sqlite3.connect(str(sqlite_path))
    try:
        rows = conn.execute("SELECT cache_key, payload_json FROM kv_cache WHERE namespace = 'gee_era5_grid'").fetchall()
        out: Dict[str, Dict[str, Any]] = {}
        for k, pj in rows:
            out[str(k)] = json.loads(pj)
        return out
    finally:
        conn.close()


def save_grid_payload(sqlite_path: Path, grid_key: str, payload: Dict[str, Any]) -> None:
    conn = sqlite3.connect(str(sqlite_path))
    try:
        conn.execute(
            """
            INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(namespace, cache_key) DO UPDATE SET
              payload_json = excluded.payload_json,
              updated_at = excluded.updated_at
            """,
            ("gee_era5_grid", grid_key, json.dumps(payload), datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def merge_daily_rows(existing_rows: List[Dict[str, Any]], new_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_date: Dict[str, Dict[str, Any]] = {}
    for r in existing_rows:
        d = str(r.get("date", ""))[:10]
        if d:
            by_date[d] = r
    for r in new_rows:
        d = str(r.get("date", ""))[:10]
        if d and r.get("temperature_2m_mean") is not None:
            by_date[d] = r
    return [by_date[d] for d in sorted(by_date)]


def build_missing_requests(meta_df: pd.DataFrame, cache: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    missing_by_grid: Dict[str, set] = {}
    sites_missing_d90 = 0
    for _, r in meta_df.iterrows():
        if bool(r["is_offshore_ocean_point"]):
            continue
        gk = str(r["wx_grid_key"])
        sd = datetime.strptime(str(r["sample_date"]), "%Y-%m-%d").date()
        grid_dates = {str(x["date"])[:10] for x in cache.get(gk, {}).get("rows", [])}
        need = [sd - timedelta(days=k) for k in range(1, 91) if (sd - timedelta(days=k)).isoformat() not in grid_dates]
        if need:
            sites_missing_d90 += 1
            missing_by_grid.setdefault(gk, set()).update(need)

    reqs: List[Dict[str, Any]] = []
    for gk in sorted(missing_by_grid):
        glat_s, glon_s = gk.split("|")
        dates_needed = sorted(missing_by_grid[gk])
        reqs.append(
            {
                "req_id": gk,
                "lat": float(glat_s),
                "lon": float(glon_s),
                "min_d": dates_needed[0],
                "max_d": dates_needed[-1],
                "expected_dates": [d.isoformat() for d in dates_needed],
            }
        )
    return reqs, sites_missing_d90


def compute_window_weather(
    meta_df: pd.DataFrame,
    cache: Dict[str, Dict[str, Any]],
    wx_cols: List[str],
    mode: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute Step-2-identical weather features under:
    - 'inclusive_parity': [d-89, d] with ref_date=d (must match STATIC_44 to 0.0)
    - 'shifted_90d': [d-90, d-1] with ref_date=d-1 (full shifted 90d historical window)
    - 'truncated_89d': [d-89, d-1] with ref_date=d and rows <= d-1 (Day-0 removed fixed window)
    """
    records: List[Dict[str, Any]] = []
    valid_90d_counts: List[int] = []
    valid_30d_counts: List[int] = []
    max_obs_date_violation = 0

    for _, r in meta_df.iterrows():
        uid = str(r["sample_uid"])
        sd_str = str(r["sample_date"])
        sd = datetime.strptime(sd_str, "%Y-%m-%d").date()
        is_offshore = bool(r["is_offshore_ocean_point"])

        if is_offshore:
            row_dict = {c: np.nan for c in wx_cols}
            row_dict["sample_uid"] = uid
            row_dict["sample_date"] = sd_str
            row_dict["is_offshore_ocean_point"] = True
            row_dict["wx_window_mode"] = mode
            row_dict["wx_valid_obs_90d_or_89d"] = 0
            row_dict["wx_latest_obs_date_used"] = None
            records.append(row_dict)
            continue

        gk = str(r["wx_grid_key"])
        all_rows = cache[gk]["rows"]
        cutoff_str = sd_str if mode == "inclusive_parity" else (sd - timedelta(days=1)).isoformat()
        filtered_rows = [x for x in all_rows if str(x["date"])[:10] <= cutoff_str]
        ref_for_fn = (sd - timedelta(days=1)).isoformat() if mode == "shifted_90d" else sd_str

        w90_start = (sd - timedelta(days=90)).isoformat() if mode == "shifted_90d" else (sd - timedelta(days=89)).isoformat()
        used_in_90 = [x for x in filtered_rows if w90_start <= str(x["date"])[:10] <= cutoff_str]
        if any(str(x["date"])[:10] >= sd_str for x in used_in_90) and mode != "inclusive_parity":
            max_obs_date_violation += 1

        base = flatten_weather_row(
            uid,
            float(r["latitude"]),
            float(r["longitude"]),
            ref_for_fn,
            filtered_rows,
            rpc_ok=True,
            ocean_masked=False,
        )
        diffs = engineer_weather_differences(base)
        merged = {**base, **diffs}
        row_out = {c: merged.get(c, np.nan) for c in wx_cols}
        row_out["sample_uid"] = uid
        row_out["sample_date"] = sd_str
        row_out["is_offshore_ocean_point"] = False
        row_out["wx_window_mode"] = mode
        row_out["wx_valid_obs_90d_or_89d"] = len(used_in_90)
        row_out["wx_latest_obs_date_used"] = max((str(x["date"])[:10] for x in used_in_90), default=None)
        valid_90d_counts.append(len(used_in_90))
        w30_start = (sd - timedelta(days=30)).isoformat() if mode == "shifted_90d" else (sd - timedelta(days=29)).isoformat()
        valid_30d_counts.append(sum(1 for x in filtered_rows if w30_start <= str(x["date"])[:10] <= cutoff_str))
        records.append(row_out)

    df = pd.DataFrame(records)
    assert list(df["sample_uid"]) == list(meta_df["sample_uid"]), f"Ordering mismatch in mode {mode}"
    stats = {
        "mode": mode,
        "total_rows": len(df),
        "terrestrial_rows": int((~df["is_offshore_ocean_point"]).sum()),
        "offshore_rows": int(df["is_offshore_ocean_point"].sum()),
        "valid_obs_90d_or_89d_min": int(min(valid_90d_counts)),
        "valid_obs_90d_or_89d_max": int(max(valid_90d_counts)),
        "valid_obs_30d_min": int(min(valid_30d_counts)),
        "valid_obs_30d_max": int(max(valid_30d_counts)),
        "future_or_day0_violations": max_obs_date_violation,
        "nan_cells_terrestrial_34cols": int(df.loc[~df["is_offshore_ocean_point"], wx_cols].isna().sum().sum()),
    }
    return df, stats


def main() -> int:
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    (STEP4_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
    if not STEP4_SQLITE.exists():
        shutil.copy2(STEP2_SQLITE, STEP4_SQLITE)

    elig = pd.read_parquet(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet")
    wx_raw = pd.read_parquet(STEP2_DIR / "raw" / "weather" / "confirmatory_weather_raw.parquet")
    cm = pd.read_parquet(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet")
    s44 = pd.read_parquet(STEP2_DIR / "features" / "static" / "AGRIFUSION_CONFIRMATORY_STATIC_44.parquet")
    wx_cols = [c for c in s44.columns if c.startswith("wx_")]
    assert len(wx_cols) == 34

    meta = (
        cm[["sample_uid", "is_offshore_ocean_point", "cohort_D_wx89_avail", "cohort_D_wx90_cached_avail"]]
        .merge(elig[["sample_uid", "latitude", "longitude", "sample_date"]], on="sample_uid", how="inner")
        .merge(wx_raw[["sample_uid", "wx_grid_key"]], on="sample_uid", how="inner")
        .sort_values("sample_uid")
        .reset_index(drop=True)
    )
    assert len(meta) == 948

    cache = load_cache(STEP4_SQLITE)
    reqs, initial_missing_sites = build_missing_requests(meta, cache)

    rpc_logs: List[Dict[str, Any]] = []
    if RPC_LOG_PATH.exists():
        rpc_logs = json.loads(RPC_LOG_PATH.read_text(encoding="utf-8"))

    total_rpcs_now = 0
    total_days_fetched = 0
    if reqs:
        ee = _init_gee(project="agrifusion-513805")
        gee_fn = _build_gee_weather_fn(ee)
        batch_size = 10
        for start in range(0, len(reqs), batch_size):
            chunk = reqs[start : start + batch_size]
            res_map, rpc_cnt = _fetch_era5_cell_batch(chunk, ee, gee_fn, max_retries=4)
            total_rpcs_now += rpc_cnt
            batch_days = 0
            for r in chunk:
                gk = r["req_id"]
                _, _, new_rows, rpc_ok = res_map[gk]
                if not rpc_ok:
                    raise RuntimeError(f"GEE RPC failed for ERA5 grid {gk}")
                prev_payload = cache.get(gk, {"start_date": None, "end_date": None, "rows": []})
                merged_rows = merge_daily_rows(prev_payload.get("rows", []), new_rows)
                new_payload = {
                    "start_date": merged_rows[0]["date"] if merged_rows else prev_payload.get("start_date"),
                    "end_date": merged_rows[-1]["date"] if merged_rows else prev_payload.get("end_date"),
                    "rows": merged_rows,
                }
                save_grid_payload(STEP4_SQLITE, gk, new_payload)
                cache[gk] = new_payload
                batch_days += len(new_rows)
            total_days_fetched += batch_days
            rpc_logs.append(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "batch_start": start,
                    "batch_size": len(chunk),
                    "rpcs": rpc_cnt,
                    "records_returned": batch_days,
                }
            )
            RPC_LOG_PATH.write_text(json.dumps(rpc_logs, indent=2), encoding="utf-8")

    # Reload cache and assert zero missing d-90..d-1 days remain
    cache = load_cache(STEP4_SQLITE)
    rem_reqs, rem_missing_sites = build_missing_requests(meta, cache)
    if rem_reqs or rem_missing_sites != 0:
        raise RuntimeError(f"Missing weather days still remain: sites={rem_missing_sites}, grids={len(rem_reqs)}")

    # 1. Verify bit-for-bit parity against Step 2 STATIC_44 on inclusive [d-89, d]
    df_parity, stats_parity = compute_window_weather(meta, cache, wx_cols, "inclusive_parity")
    m_par = df_parity.merge(s44, on="sample_uid", suffixes=("_new", "_orig"))
    ter_mask = ~m_par["is_offshore_ocean_point"]
    max_parity_diff = max(
        float(np.nanmax(np.abs(m_par.loc[ter_mask, f"{c}_new"] - m_par.loc[ter_mask, f"{c}_orig"]))) for c in wx_cols
    )
    if max_parity_diff > 1e-12:
        raise RuntimeError(f"Parity check failed against STATIC_44: max_abs_diff={max_parity_diff}")

    # 2. Compute strictly shifted full [d-90, d-1] and fixed Day-0-removed [d-89, d-1]
    df_90d, stats_90d = compute_window_weather(meta, cache, wx_cols, "shifted_90d")
    df_89d, stats_89d = compute_window_weather(meta, cache, wx_cols, "truncated_89d")

    assert stats_90d["valid_obs_90d_or_89d_min"] == 90 and stats_90d["valid_obs_90d_or_89d_max"] == 90
    assert stats_90d["valid_obs_30d_min"] == 30 and stats_90d["valid_obs_30d_max"] == 30
    assert stats_90d["future_or_day0_violations"] == 0
    assert stats_90d["nan_cells_terrestrial_34cols"] == 0

    assert stats_89d["valid_obs_90d_or_89d_min"] == 89 and stats_89d["valid_obs_90d_or_89d_max"] == 89
    assert stats_89d["valid_obs_30d_min"] == 29 and stats_89d["valid_obs_30d_max"] == 29
    assert stats_89d["future_or_day0_violations"] == 0
    assert stats_89d["nan_cells_terrestrial_34cols"] == 0

    p90 = SENS_DIR / "confirmatory_wx_90d_shifted.parquet"
    p89 = SENS_DIR / "confirmatory_wx_89d_truncated.parquet"
    df_90d.to_parquet(p90, index=False)
    df_89d.to_parquet(p89, index=False)

    # Quantify impact of Day-0 removal + d-90 addition vs inclusive primary wx
    wx_delta = {}
    for c in ["wx_7d_temp_mean_c", "wx_30d_temp_mean_c", "wx_90d_temp_mean_c", "wx_90d_precip_sum_mm", "wx_30d_precip_sum_mm"]:
        orig = s44.sort_values("sample_uid").loc[ter_mask.values, c].astype(float).to_numpy()
        s90 = df_90d.loc[ter_mask.values, c].astype(float).to_numpy()
        s89 = df_89d.loc[ter_mask.values, c].astype(float).to_numpy()
        wx_delta[c] = {
            "shifted90_minus_inclusive_mae": float(np.mean(np.abs(s90 - orig))),
            "shifted90_minus_inclusive_max_abs": float(np.max(np.abs(s90 - orig))),
            "truncated89_minus_inclusive_mae": float(np.mean(np.abs(s89 - orig))),
            "truncated89_minus_inclusive_max_abs": float(np.max(np.abs(s89 - orig))),
        }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gee_project": "agrifusion-513805",
        "dataset": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "protected_targets_accessed": False,
        "initial_terrestrial_sites_previously_cached_90d": int((~meta["is_offshore_ocean_point"] & meta["cohort_D_wx90_cached_avail"]).sum()),
        "initial_terrestrial_sites_missing_d90": initial_missing_sites,
        "unique_grids_queried": len(reqs),
        "rpcs_executed_this_run": total_rpcs_now,
        "records_fetched_this_run": total_days_fetched,
        "rpc_log_entries_total": len(rpc_logs),
        "remaining_missing_terrestrial_sites": rem_missing_sites,
        "inclusive_parity_max_abs_diff": max_parity_diff,
        "stats_shifted_90d": stats_90d,
        "stats_truncated_89d": stats_89d,
        "feature_shift_vs_inclusive": wx_delta,
        "outputs": {
            "sqlite_checkpoint": str(STEP4_SQLITE.relative_to(REPO_ROOT)),
            "wx_90d_shifted_parquet": str(p90.relative_to(REPO_ROOT)),
            "wx_89d_truncated_parquet": str(p89.relative_to(REPO_ROOT)),
        },
    }
    (SENS_DIR / "weather_supplement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
