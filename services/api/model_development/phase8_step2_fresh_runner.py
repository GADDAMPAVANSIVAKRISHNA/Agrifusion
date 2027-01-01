"""Phase 8 Step 2 — Controlled Fresh GEE Extraction Parity Runner (Level 3).

Strict scientific & budget guardrails:
- Reads ONLY `cache_private/fresh_20_dev_requests_private.json` (authorized train/val rows,
  strictly disjoint from the 160 cached parity fixtures; ZERO test/confirmatory/targets).
- Two-stage budget execution:
  - `--stage pilot` (first 5 locations: 1 SAT+DEM RPC + 1 ERA5 RPC = 2 RPCs)
  - `--stage expand` (remaining 15 locations: 1 SAT+DEM RPC + 1 ERA5 RPC = 2 RPCs)
  - Total hard cap = 20 unique authorized development locations (<= 4 RPCs total).
- Caches raw outputs locally in `cache_private/fresh_dev_cache.sqlite` using hashed keys.
- Never prints or writes raw lat/lon or `sample_uid` to public logs/CSVs/reports.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agrifusion_feature_adapter.assembly import assemble_tabular_126  # noqa: E402
from agrifusion_feature_adapter.cache import (  # noqa: E402
    AdapterCache,
    build_cache_key,
    hash_config,
    make_privacy_safe_location_hash,
)
from agrifusion_feature_adapter.contracts import load_frozen_feature_contract  # noqa: E402
from agrifusion_feature_adapter.gee_extractor import MAX_FRESH_LOCATIONS_CAP, extract_fresh_batch  # noqa: E402
from agrifusion_feature_adapter.parity import (  # noqa: E402
    ParityStatus,
    classify_numeric_status,
    compare_series,
    tolerance_for_feature,
)
from agrifusion_feature_adapter.provenance import write_strict_json  # noqa: E402
from agrifusion_feature_adapter.sequence_builder import safe_json_list  # noqa: E402
from agrifusion_feature_adapter.terrain_adapter import build_terrain_10_features  # noqa: E402
from agrifusion_feature_adapter.validators import ReferenceDateMode  # noqa: E402
from agrifusion_feature_adapter.weather_adapter import build_weather_34_features  # noqa: E402

OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output"
LOGS_DIR = OUT_DIR / "logs"
PRIVATE_DIR = OUT_DIR / "cache_private"
REQ_PATH = PRIVATE_DIR / "fresh_20_dev_requests_private.json"
REF_PATH = PRIVATE_DIR / "fresh_20_dev_reference_private.parquet"
CACHE_DB = PRIVATE_DIR / "fresh_dev_cache.sqlite"
LEDGER_PATH = LOGS_DIR / "fresh_extraction_summary.json"


def _run_stage(stage: str) -> None:
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024 ** 2)

    all_reqs = json.loads(REQ_PATH.read_text(encoding="utf-8"))
    assert len(all_reqs) <= MAX_FRESH_LOCATIONS_CAP, f"Expected <= {MAX_FRESH_LOCATIONS_CAP} requests"

    if stage == "pilot":
        batch = all_reqs[:5]
    elif stage == "expand":
        batch = all_reqs[5:20]
    else:
        raise ValueError(f"Unknown stage: {stage}")

    cache = AdapterCache(CACHE_DB)
    cfg_h = hash_config({"gee_project": "agrifusion-513805", "s1": "GRD_FLOAT", "s2": "SR_HARMONIZED", "ls": "C2_L2", "wx": "ERA5_LAND_DAILY_AGGR", "ter": "COP_DEM_MERIT"})

    to_fetch: list[dict[str, Any]] = []
    cached_hits = 0
    for r in batch:
        loc_h = make_privacy_safe_location_hash(r["latitude"], r["longitude"])
        ck = build_cache_key(
            source_dataset_id="gee_multimodal_all5",
            extraction_config_hash=cfg_h,
            reference_date=r["reference_date"],
            spatial_sampling_spec="s1:20m|s2:20m|ls:30m|ter:45m|wx:11132m_25km",
            processing_method="legacy_research_exact",
            location_hash=loc_h,
        )
        if cache.get("fresh_raw", ck) is not None:
            cached_hits += 1
        else:
            to_fetch.append({**r, "_cache_key": ck, "_loc_hash": loc_h})

    rpc_counts = {"sat_dem": 0, "era5": 0, "total": 0}
    latency_s = {"sat_dem_rpc_s": 0.0, "era5_rpc_s": 0.0, "total_s": 0.0}
    if to_fetch:
        res = extract_fresh_batch(to_fetch, max_locations_cap=MAX_FRESH_LOCATIONS_CAP)
        rpc_counts = res["rpc_counts"]
        latency_s = res["latency_s"]
        for r in to_fetch:
            rid = r["request_id"]
            payload = {
                "request_id": rid,
                "reference_date": r["reference_date"],
                "sat_dem": res["sat_dem"][rid],
                "era5_daily": res["era5_daily"][rid],
            }
            cache.put("fresh_raw", r["_cache_key"], payload)

    # Evaluate cumulative Level 3 parity across all cached fresh records so far
    contract = load_frozen_feature_contract()
    approved_126 = contract["approved_predictors_126"]
    modality_map = {f["feature_name"]: f["modality"] for f in contract["features"]}
    ref_df = pq.read_table(REF_PATH).to_pandas().set_index("sample_uid")

    actual_rows: list[dict[str, Any]] = []
    expected_rows: list[dict[str, Any]] = []
    seq_exact = {"s1": 0, "s2": 0, "ls": 0}
    seq_total = 0
    states_covered: set[str] = set()
    used_ids: list[str] = []

    for r in all_reqs:
        loc_h = make_privacy_safe_location_hash(r["latitude"], r["longitude"])
        ck = build_cache_key(
            source_dataset_id="gee_multimodal_all5",
            extraction_config_hash=cfg_h,
            reference_date=r["reference_date"],
            spatial_sampling_spec="s1:20m|s2:20m|ls:30m|ter:45m|wx:11132m_25km",
            processing_method="legacy_research_exact",
            location_hash=loc_h,
        )
        got = cache.get("fresh_raw", ck)
        if got is None:
            continue
        uid = r["sample_uid"]
        ref_r = ref_df.loc[uid]
        states_covered.add(str(r.get("state_name") or ""))
        used_ids.append(r["request_id"])

        sat_norm = got["sat_dem"]
        wx_res = build_weather_34_features(got["era5_daily"], r["reference_date"], mode=ReferenceDateMode.LEGACY_RESEARCH)
        ter_res = build_terrain_10_features(sat_norm.get("ter") or {})
        t126 = assemble_tabular_126(sat_norm, wx_res, ter_res, contract=contract)

        actual_rows.append(t126["predictors"])
        expected_rows.append({c: (None if pd.isna(ref_r[c]) else ref_r[c]) for c in approved_126})

        seq_total += 1
        for s in ("s1", "s2", "ls"):
            a_seq = safe_json_list(sat_norm.get(f"{s}_temporal_seq_json"))
            e_seq = safe_json_list(ref_r.get(f"{s}_temporal_seq_json"))
            if a_seq == e_seq:
                seq_exact[s] += 1

    cache.close()
    rss_end_mb = proc.memory_info().rss / (1024 ** 2)

    parity_rows: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for col in approved_126:
        mod = modality_map[col]
        atol, rtol = tolerance_for_feature(col, mod, "fresh")
        st = compare_series(
            [row[col] for row in expected_rows],
            [row[col] for row in actual_rows],
            is_categorical=(col == "ter_landform_class"),
            atol=atol,
            rtol=rtol,
        )
        status = classify_numeric_status(st, ParityStatus.FRESH_EXTRACTION_PARITY)
        status_counts[status] += 1
        parity_rows.append({"feature_name": col, "modality": mod, "fresh_status": status, **st})

    # Load previous RPC totals if expanding
    prev_rpcs = {"sat_dem": 0, "era5": 0, "total": 0}
    prev_stages: list[dict[str, Any]] = []
    if stage == "expand" and LEDGER_PATH.is_file():
        old = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        prev_rpcs = old.get("cumulative_rpcs", prev_rpcs)
        prev_stages = old.get("stage_runs", [])

    stage_entry = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "batch_size": len(batch),
        "cache_hits": cached_hits,
        "newly_fetched": len(to_fetch),
        "rpcs": rpc_counts,
        "latency_s": latency_s,
        "rss_start_mb": round(rss_start_mb, 2),
        "rss_end_mb": round(rss_end_mb, 2),
        "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
    }
    cum_rpcs = {
        "sat_dem": prev_rpcs["sat_dem"] + rpc_counts["sat_dem"],
        "era5": prev_rpcs["era5"] + rpc_counts["era5"],
        "total": prev_rpcs["total"] + rpc_counts["total"],
    }
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gee_project": "agrifusion-513805",
        "max_authorized_locations": MAX_FRESH_LOCATIONS_CAP,
        "cumulative_locations_verified": len(actual_rows),
        "distinct_states_covered": len([s for s in states_covered if s]),
        "states_covered": sorted([s for s in states_covered if s]),
        "opaque_request_ids": used_ids,
        "cumulative_rpcs": cum_rpcs,
        "stage_runs": prev_stages + [stage_entry],
        "fresh_status_counts_126": dict(status_counts),
        "by_modality_pass": {
            mod: sum(1 for r in parity_rows if r["modality"] == mod and r["fresh_status"] == "FRESH_EXTRACTION_PARITY")
            for mod in ("sentinel1", "sentinel2", "landsat", "weather", "terrain")
        },
        "sequence_exact_match": {s: f"{seq_exact[s]}/{seq_total}" for s in ("s1", "s2", "ls")},
        "max_abs_diff_non_cat": round(max((r["max_abs_diff"] for r in parity_rows if r["feature_name"] != "ter_landform_class"), default=0.0), 8),
        "cache_db_mb": round(CACHE_DB.stat().st_size / (1024 ** 2), 3) if CACHE_DB.is_file() else 0.0,
        "contains_raw_gps": False,
        "contains_sample_uid": False,
    }
    pd.DataFrame(parity_rows).to_csv(LOGS_DIR / "fresh_parity_126.csv", index=False)
    write_strict_json(LEDGER_PATH, summary)
    print(json.dumps({
        "stage": stage,
        "locations_verified": summary["cumulative_locations_verified"],
        "states": summary["distinct_states_covered"],
        "rpcs_this_stage": rpc_counts,
        "cum_rpcs": cum_rpcs,
        "latency_s": latency_s,
        "fresh_status_counts_126": summary["fresh_status_counts_126"],
        "by_modality_pass": summary["by_modality_pass"],
        "sequence_exact_match": summary["sequence_exact_match"],
        "max_abs_diff_non_cat": summary["max_abs_diff_non_cat"],
    }, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["pilot", "expand"], required=True)
    args = p.parse_args()
    _run_stage(args.stage)
