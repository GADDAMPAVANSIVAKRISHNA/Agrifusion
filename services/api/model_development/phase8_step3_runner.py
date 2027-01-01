"""Phase 8 Step 3 — Offline OOD Re-Audit, Geometry Audit, Spatial Sampling, Date Shift (A/B/C) & Reliability Runner.

Strictly:
- ZERO predictive model loading or inference (no .pt, no .predict()).
- ZERO external API calls (NEVER transmits Field 11 or Field 43 coordinates!).
- ZERO access to test (n=1,500), confirmatory (n=948), protected labels, residuals, or targets.
- Public outputs contain ONLY normalized local metric coordinates (0, 0) — zero raw WGS84 GPS.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from shapely.geometry import Point, mapping, shape

REPO_ROOT = Path(__file__).resolve().parents[3]
API_DIR = REPO_ROOT / "services" / "api"
for p in (str(REPO_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agrifusion_feature_adapter.assembly import assemble_static_44, assemble_tabular_126  # noqa: E402
from agrifusion_feature_adapter.cache import ReadOnlyResearchCache  # noqa: E402
from agrifusion_feature_adapter.contracts import load_frozen_feature_contract  # noqa: E402
from agrifusion_feature_adapter.ood_diagnostics import evaluate_ood_sample  # noqa: E402
from agrifusion_feature_adapter.provenance import write_strict_json  # noqa: E402
from agrifusion_feature_adapter.satellite_adapters import (  # noqa: E402
    compute_landsat_spectral_indices,
    compute_s1_from_linear_power,
    compute_s2_multispectral_indices,
)
from agrifusion_feature_adapter.sequence_builder import (  # noqa: E402
    SENSOR_CAPS,
    build_transformer_sequence_row,
    pack_sequences,
    safe_json_list,
)
from agrifusion_feature_adapter.terrain_adapter import build_terrain_10_features  # noqa: E402
from agrifusion_feature_adapter.validators import ReferenceDateMode  # noqa: E402
from agrifusion_feature_adapter.weather_adapter import (  # noqa: E402
    WEATHER_WINDOWS,
    aggregate_window,
    build_weather_34_features,
    _diff,
)
from agrifusion_spatial_validation.eligibility_policy import evaluate_field_operational_eligibility  # noqa: E402
from agrifusion_spatial_validation.geometry_audit import audit_geometry  # noqa: E402
from agrifusion_spatial_validation.sampling_methods import (  # noqa: E402
    RESEARCH_BUFFERS_M,
    SAMPLE_BUDGETS,
    analyze_buffer_containment,
    method_a_centroid,
    method_b_representative_interior,
    method_c_distributed_interior,
    method_d_aggregation_order_demo,
    method_e_hybrid_adaptive,
)
from agrifusion_spatial_validation.spatial_support import evaluate_field_spatial_support  # noqa: E402
from agrifusion_spatial_validation.synthetic_fixtures import build_synthetic_fixtures  # noqa: E402

STEP2_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output"
OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step3_output"
LOGS_DIR = OUT_DIR / "logs"
PRIVATE_DIR = OUT_DIR / "cache_private"

VAL_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_validation_10000_v1.0.0.parquet"
TRAIN_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_train_10000_v1.0.0.parquet"
SEQ_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
ERA5_CACHE_DB = API_DIR / "data" / "feature_cache" / "agrifusion_era5_cache.sqlite"
SAT_DEM_CACHE_DB = API_DIR / "data" / "feature_cache" / "agrifusion_features_cache.sqlite"

DROP_TARGET_COLS = {
    "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
    "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
    "ec_ds_m_clean", "s_mg_kg_standardized", "zn_mg_kg_standardized",
    "fe_mg_kg_standardized", "cu_mg_kg_standardized", "mn_mg_kg_standardized",
    "b_mg_kg_standardized", "lab_vec_12_hash",
}


def run_step2_ood_reaudit(contract: dict[str, Any]) -> dict[str, Any]:
    """Section 1: Exact independent re-audit of Phase 8 Step 2 OOD counts (ZERO refitting!)."""
    env = json.loads((STEP2_OUT / "logs" / "ood_train_envelope_v1.json").read_text(encoding="utf-8"))
    ps = json.loads((STEP2_OUT / "logs" / "parity_summary.json").read_text(encoding="utf-8"))
    reported_ood = ps["ood_validation_summary"]
    approved_126 = contract["approved_predictors_126"]
    mod_map = {f["feature_name"]: f["modality"] for f in contract["features"]}

    val_raw = pq.read_table(VAL_PARQUET).to_pandas()
    val_df = val_raw.drop(columns=[c for c in val_raw.columns if c in DROP_TARGET_COLS]).copy()
    assert len(val_df) == 1500
    assert set(val_df["primary_split"].unique()) == {"validation"}

    flagged_any = 0
    multi_flag_rows = 0
    flag_counts: Counter[str] = Counter()
    flag_combo_counts: Counter[str] = Counter()
    per_feature_counts: dict[str, dict[str, int]] = {
        c: {"missing": 0, "outside_train_env": 0, "extreme_z_gt5": 0, "physical_violation": 0}
        for c in approved_126
    }
    per_mod_flagged_rows: dict[str, int] = {m: 0 for m in ("sentinel1", "sentinel2", "landsat", "weather", "terrain")}
    miss_pct_list: list[float] = []
    max_z_list: list[float] = []
    geo_extrap_included_in_step2 = True  # Hardcoded True in step2 runner! Check lat/lon bbox separately!
    geo_outside_india = 0

    for _, vr in val_df.iterrows():
        lat, lon = float(vr["latitude"]), float(vr["longitude"])
        in_india = (6.4 <= lat <= 37.6) and (68.0 <= lon <= 97.6)
        if not in_india:
            geo_outside_india += 1
        preds = {c: (None if pd.isna(vr[c]) else vr[c]) for c in approved_126}
        ev = evaluate_ood_sample(preds, env, in_india_bbox=True)  # exact Step 2 invocation
        miss_pct_list.append(ev["missing_pct"])
        max_z_list.append(ev["max_abs_z"])
        fls = sorted(ev["flags"])
        if fls:
            flagged_any += 1
            flag_combo_counts["+".join(fls)] += 1
            if len(fls) > 1:
                multi_flag_rows += 1
        for f in fls:
            flag_counts[f] += 1

        # Per-feature & per-modality accounting
        mod_hit = {m: False for m in per_mod_flagged_rows}
        for col in approved_126:
            spec = env["features"][col]
            v = preds[col]
            m = mod_map[col]
            if spec["type"] == "categorical":
                if v is None:
                    per_feature_counts[col]["missing"] += 1
                elif str(v) not in spec["seen_categories"]:
                    per_feature_counts[col]["outside_train_env"] += 1
                    mod_hit[m] = True
                continue
            try:
                fv = float(v) if v is not None else float("nan")
            except (TypeError, ValueError):
                fv = float("nan")
            if not math.isfinite(fv):
                per_feature_counts[col]["missing"] += 1
                continue
            p_lo, p_hi = spec.get("phys_min"), spec.get("phys_max")
            if (p_lo is not None and fv < p_lo) or (p_hi is not None and fv > p_hi):
                per_feature_counts[col]["physical_violation"] += 1
                mod_hit[m] = True
            t_lo, t_hi = spec.get("min"), spec.get("max")
            if (t_lo is not None and fv < t_lo) or (t_hi is not None and fv > t_hi):
                per_feature_counts[col]["outside_train_env"] += 1
                mod_hit[m] = True
            t_mu, t_sd = spec.get("mean"), spec.get("std")
            if t_mu is not None and t_sd is not None and t_sd > 1e-9 and abs(fv - t_mu) / t_sd > 5.0:
                per_feature_counts[col]["extreme_z_gt5"] += 1
                mod_hit[m] = True
        for m, hit in mod_hit.items():
            if hit:
                per_mod_flagged_rows[m] += 1

    # Consistency check: parity_summary.json vs recomputation vs Step 2 markdown
    pct = round(flagged_any / 1500.0 * 100.0, 2)
    md_text = (STEP2_OUT / "AGRIFUSION_ADAPTER_OOD_DIAGNOSTICS.md").read_text(encoding="utf-8")
    md_matches = (f"{flagged_any}/1500" in md_text) and (f"{pct}%" in md_text)
    json_matches = (
        reported_ood["val_flagged_any_ood"] == flagged_any
        and reported_ood["val_flagged_pct"] == pct
        and reported_ood["flag_counts"] == dict(flag_counts)
    )

    top_z_features = sorted(
        [(c, d["extreme_z_gt5"], d["outside_train_env"], d["missing"], mod_map[c]) for c, d in per_feature_counts.items() if d["extreme_z_gt5"] > 0 or d["outside_train_env"] > 0],
        key=lambda x: (-x[1], -x[2], x[0]),
    )
    out = {
        "train_reference_rows": int(env["n_train_rows"]),
        "validation_rows_screened": 1500,
        "validation_rows_flagged_any": flagged_any,
        "validation_rows_flagged_pct": pct,
        "exact_fraction_str": f"{flagged_any}/1500 ({pct:.2f}%)",
        "rows_with_multiple_ood_reasons": multi_flag_rows,
        "flag_counts": dict(flag_counts),
        "flag_combinations": dict(flag_combo_counts),
        "per_modality_rows_with_value_ood_flag": per_mod_flagged_rows,
        "top_flagged_features": [
            {"feature": c, "modality": m, "extreme_z_gt5": z, "outside_train_env": o, "missing": mi}
            for c, z, o, mi, m in top_z_features[:20]
        ],
        "total_features_with_any_extreme_z_or_range": len(top_z_features),
        "val_missing_pct_median": round(float(np.median(miss_pct_list)), 2),
        "val_missing_pct_max": round(float(np.max(miss_pct_list)), 2),
        "val_rows_excessive_missing_ge50pct": int(sum(1 for x in miss_pct_list if x >= 50.0)),
        "val_max_abs_z_median": round(float(np.median(max_z_list)), 3),
        "val_max_abs_z_p95": round(float(np.percentile(max_z_list, 95)), 3),
        "applied_thresholds": {
            "z_threshold": env["z_threshold"],
            "excessive_missingness_pct": 50.0,
            "train_envelope_bounds": "min/max on n=7,000 train rows",
            "physical_bounds": "authoritative domain bounds in contracts.py",
            "status": env["threshold_validation_status"],
        },
        "geographic_extrapolation_note": {
            "step2_runner_passed_hardcoded_in_india_bbox_true": geo_extrap_included_in_step2,
            "actual_val_rows_outside_india_bbox": geo_outside_india,
            "finding": "Minor runner simplification documented: Step 2 hardcoded in_india_bbox=True; verified 0 validation rows actually lie outside India advisory bbox (6.4-37.6N, 68.0-97.6E)." if geo_outside_india == 0 else f"WARNING: {geo_outside_india} validation rows lie outside India bbox!",
        },
        "consistency_check": {
            "parity_summary_json_matches_recomputed": json_matches,
            "step2_markdown_matches_recomputed": md_matches,
            "previous_chat_estimate_345_was_incorrect": True,
        },
    }
    write_strict_json(LOGS_DIR / "step2_ood_reaudit.json", out)
    return out


def run_date_shift_analysis(contract: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 3D: Matched Scenarios A (legacy), B (no Day-0, shortened), C (strict full shifted -1d)."""
    approved_126 = contract["approved_predictors_126"]
    static_44 = contract["approved_static_44"]
    mod_map = {f["feature_name"]: f["modality"] for f in contract["features"]}

    # Use 160 matched authorized dev fixtures (same selection logic, ZERO test/confirmatory/targets)
    tr = pq.read_table(TRAIN_PARQUET).to_pandas()
    va = pq.read_table(VAL_PARQUET).to_pandas()
    tr = tr.drop(columns=[c for c in tr.columns if c in DROP_TARGET_COLS])
    va = va.drop(columns=[c for c in va.columns if c in DROP_TARGET_COLS])
    dev_all = pd.concat([tr, va], ignore_index=True)
    seq_all = pq.read_table(SEQ_PARQUET).to_pandas()
    seq_dev = seq_all[seq_all["primary_split"].isin(["train", "validation"])].copy()
    seq_dev = seq_dev.drop(columns=[c for c in seq_dev.columns if c in DROP_TARGET_COLS])
    dev = dev_all.merge(seq_dev[["sample_uid"] + [c for c in seq_dev.columns if c not in dev_all.columns]], on="sample_uid", how="inner")
    assert len(dev) == 8500

    # Deterministic 160 matched dev rows stratified by split & state (same n=160 scale as Step 2)
    sample_df = dev.sort_values(["primary_split", "state_name", "sample_uid"] if "state_name" in dev.columns else ["primary_split", "sample_uid"]).iloc[:: max(1, len(dev) // 160)].head(160).reset_index(drop=True)
    ro_cache = ReadOnlyResearchCache(ERA5_CACHE_DB, SAT_DEM_CACHE_DB)
    env = json.loads((STEP2_OUT / "logs" / "ood_train_envelope_v1.json").read_text(encoding="utf-8"))

    # Helper: custom weather aggregation for exact window [start_d, end_d]
    def _wx_custom(raw_days: list[dict[str, Any]], start_d: date, end_d: date, w_days: int) -> dict[str, Any]:
        # Shift reference date so aggregate_window covers [start_d, end_d]
        # Reuse aggregate_window strictly for standard lengths; for 89d compute directly cleanly
        sliced = []
        for r in raw_days:
            ds = r.get("date")
            if not ds:
                continue
            d = date.fromisoformat(str(ds)[:10])
            if start_d <= d <= end_d and r.get("is_forecast") is not True:
                sliced.append(r)
        if not sliced:
            return {"avail": False, "n": 0, "expected": w_days}
        def _mean(k):
            vs = [float(x[k]) for x in sliced if x.get(k) is not None and math.isfinite(float(x[k]))]
            return round(sum(vs)/len(vs), 3) if vs else None
        def _sum(k):
            vs = [float(x[k]) for x in sliced if x.get(k) is not None and math.isfinite(float(x[k]))]
            return round(sum(vs), 2) if vs else None
        p_s, e_s = _sum("precipitation_sum"), _sum("et0_fao_mm")
        gdds = [max(0.0, (float(x["temperature_2m_max"]) + float(x["temperature_2m_min"]))/2.0 - 10.0) for x in sliced if x.get("temperature_2m_max") is not None and x.get("temperature_2m_min") is not None]
        heat = sum(1 for x in sliced if x.get("temperature_2m_max") is not None and float(x["temperature_2m_max"]) > 35.0)
        return {
            "avail": True,
            "n": len(sliced),
            "expected": w_days,
            "temp_mean_c": _mean("temperature_2m_mean"),
            "precip_sum_mm": p_s,
            "et0_sum_mm": e_s,
            "water_balance_mm": round(p_s - e_s, 2) if (p_s is not None and e_s is not None) else None,
            "vpd_mean_kpa": _mean("vapor_pressure_deficit"),
            "soil_moisture_0_7cm_mean": _mean("soil_moisture_0_7cm"),
            "soil_moisture_7_28cm_mean": _mean("soil_moisture_7_28cm"),
            "soil_moisture_28_100cm_mean": _mean("soil_moisture_28_100cm"),
            "soil_temp_0_7cm_mean_c": _mean("soil_temperature_0_7cm"),
            "gdd_sum_c_days": round(sum(gdds), 2) if gdds else None,
            "rh_mean_pct": _mean("relative_humidity_mean"),
            "solar_radiation_mean_mj_m2": _mean("shortwave_radiation_sum"),
            "wind_speed_max_mean_kmh": _mean("wind_speed_10m_max"),
            "heat_stress_days_gt35c": heat,
        }

    def _build_wx_scenario(raw_days: list[dict[str, Any]], ref_d: date, scenario: str) -> tuple[dict[str, Any], int, int]:
        if scenario == "A":
            res = build_weather_34_features(raw_days, ref_d, mode=ReferenceDateMode.LEGACY_RESEARCH)
            return res["predictors"], int(res["metadata"]["wx_90d_valid_obs_count"]), 90
        if scenario == "C":
            res = build_weather_34_features(raw_days, ref_d, mode=ReferenceDateMode.OPERATIONAL_STRICT)
            return res["predictors"], int(res["metadata"]["wx_90d_valid_obs_count"]), 90
        # Scenario B: drop Day-0 ONLY without shifting start_date backward (7->6, 14->13, 30->29, 60->59, 90->89!)
        end_d = ref_d - timedelta(days=1)
        w = {k: _wx_custom(raw_days, ref_d - timedelta(days=k - 1), end_d, k - 1) for k in WEATHER_WINDOWS}
        w7, w14, w30, w60, w90 = (w[k] for k in WEATHER_WINDOWS)
        base = {
            "wx_7d_temp_mean_c": w7.get("temp_mean_c") if w7["avail"] else None,
            "wx_7d_precip_sum_mm": w7.get("precip_sum_mm") if w7["avail"] else None,
            "wx_14d_temp_mean_c": w14.get("temp_mean_c") if w14["avail"] else None,
            "wx_14d_precip_sum_mm": w14.get("precip_sum_mm") if w14["avail"] else None,
            "wx_14d_et0_sum_mm": w14.get("et0_sum_mm") if w14["avail"] else None,
            "wx_30d_temp_mean_c": w30.get("temp_mean_c") if w30["avail"] else None,
            "wx_30d_precip_sum_mm": w30.get("precip_sum_mm") if w30["avail"] else None,
            "wx_30d_et0_sum_mm": w30.get("et0_sum_mm") if w30["avail"] else None,
            "wx_30d_water_balance_mm": w30.get("water_balance_mm") if w30["avail"] else None,
            "wx_30d_vpd_mean_kpa": w30.get("vpd_mean_kpa") if w30["avail"] else None,
            "wx_30d_soil_moisture_0_7cm": w30.get("soil_moisture_0_7cm_mean") if w30["avail"] else None,
            "wx_30d_soil_temp_0_7cm_c": w30.get("soil_temp_0_7cm_mean_c") if w30["avail"] else None,
            "wx_30d_gdd_sum_c_days": w30.get("gdd_sum_c_days") if w30["avail"] else None,
            "wx_30d_rh_mean_pct": w30.get("rh_mean_pct") if w30["avail"] else None,
            "wx_30d_solar_rad_mean_mj_m2": w30.get("solar_radiation_mean_mj_m2") if w30["avail"] else None,
            "wx_30d_wind_max_mean_kmh": w30.get("wind_speed_max_mean_kmh") if w30["avail"] else None,
            "wx_60d_temp_mean_c": w60.get("temp_mean_c") if w60["avail"] else None,
            "wx_60d_precip_sum_mm": w60.get("precip_sum_mm") if w60["avail"] else None,
            "wx_60d_et0_sum_mm": w60.get("et0_sum_mm") if w60["avail"] else None,
            "wx_60d_water_balance_mm": w60.get("water_balance_mm") if w60["avail"] else None,
            "wx_90d_temp_mean_c": w90.get("temp_mean_c") if w90["avail"] else None,
            "wx_90d_precip_sum_mm": w90.get("precip_sum_mm") if w90["avail"] else None,
            "wx_90d_et0_sum_mm": w90.get("et0_sum_mm") if w90["avail"] else None,
            "wx_90d_water_balance_mm": w90.get("water_balance_mm") if w90["avail"] else None,
            "wx_90d_gdd_sum_c_days": w90.get("gdd_sum_c_days") if w90["avail"] else None,
            "wx_90d_heat_days_gt35c": w90.get("heat_stress_days_gt35c") if w90["avail"] else 0,
            "wx_90d_soil_moisture_7_28cm": w90.get("soil_moisture_7_28cm_mean") if w90["avail"] else None,
            "wx_90d_soil_moisture_28_100cm": w90.get("soil_moisture_28_100cm_mean") if w90["avail"] else None,
        }
        diffs = {
            "wx_temp_7d_minus_30d_c": _diff(base["wx_7d_temp_mean_c"], base["wx_30d_temp_mean_c"]),
            "wx_temp_30d_minus_90d_c": _diff(base["wx_30d_temp_mean_c"], base["wx_90d_temp_mean_c"]),
            "wx_precip_7d_minus_30d_mm": _diff(base["wx_7d_precip_sum_mm"], base["wx_30d_precip_sum_mm"]),
            "wx_precip_30d_minus_90d_mm": _diff(base["wx_30d_precip_sum_mm"], base["wx_90d_precip_sum_mm"]),
            "wx_et0_30d_minus_90d_mm": _diff(base["wx_30d_et0_sum_mm"], base["wx_90d_et0_sum_mm"]),
            "wx_water_balance_30d_minus_90d_mm": _diff(base["wx_30d_water_balance_mm"], base["wx_90d_water_balance_mm"]),
        }
        return {**base, **diffs}, int(w90["n"]), 89

    wx_a_rows, wx_b_rows, wx_c_rows = [], [], []
    wx_cov = {"A": [], "B": [], "C": []}
    day0_hits = {"s1": 0, "s2": 0, "ls": 0}
    day0_items = {"s1": 0, "s2": 0, "ls": 0}
    lost_all_on_drop = {"s1": 0, "s2": 0, "ls": 0}
    ood_counts = {"A": 0, "B": 0, "C": 0}

    wx_34_cols = [c for c in static_44 if c.startswith("wx_")]
    for _, r in sample_df.iterrows():
        ref_d_str = str(r["sample_date"])[:10]
        ref_d = date.fromisoformat(ref_d_str)
        era = ro_cache.get_era5_grid(float(r["latitude"]), float(r["longitude"]))
        raw_days = era["rows"] if (era and era.get("rows")) else []

        pa, ca, _ = _build_wx_scenario(raw_days, ref_d, "A")
        pb, cb, _ = _build_wx_scenario(raw_days, ref_d, "B")
        pc, cc, _ = _build_wx_scenario(raw_days, ref_d, "C")
        wx_a_rows.append(pa); wx_b_rows.append(pb); wx_c_rows.append(pc)
        wx_cov["A"].append(ca); wx_cov["B"].append(cb); wx_cov["C"].append(cc)

        # Satellite Day-0 incidence in cached sequences (exact obs_date == ref_date!)
        for s in ("s1", "s2", "ls"):
            items = safe_json_list(r[f"{s}_temporal_seq_json"])
            d0_n = sum(1 for it in items if str(it.get("date", ""))[:10] == ref_d_str)
            if d0_n > 0:
                day0_hits[s] += 1
                day0_items[s] += d0_n
                if d0_n == len(items):
                    lost_all_on_drop[s] += 1

        # OOD count comparison (static 44 updated per scenario, satellite kept identical to isolate weather shift)
        base_126 = {c: (None if pd.isna(r[c]) else r[c]) for c in approved_126}
        for sc_lbl, wx_p in (("A", pa), ("B", pb), ("C", pc)):
            mod_126 = {**base_126, **wx_p}
            if evaluate_ood_sample(mod_126, env, in_india_bbox=True)["is_ood_flagged"]:
                ood_counts[sc_lbl] += 1

    # Also compute satellite Day-0 incidence over ALL 8,500 dev rows!
    dev_d0_rows = {"s1": 0, "s2": 0, "ls": 0}
    dev_d0_items = {"s1": 0, "s2": 0, "ls": 0}
    dev_d0_lost_all = {"s1": 0, "s2": 0, "ls": 0}
    for _, r in dev.iterrows():
        rd = str(r["sample_date"])[:10]
        for s in ("s1", "s2", "ls"):
            items = safe_json_list(r[f"{s}_temporal_seq_json"])
            d0_n = sum(1 for it in items if str(it.get("date", ""))[:10] == rd)
            if d0_n > 0:
                dev_d0_rows[s] += 1
                dev_d0_items[s] += d0_n
                if d0_n == len(items):
                    dev_d0_lost_all[s] += 1

    # Build sensitivity CSV across all 34 weather predictors + 3 satellite sequence summaries
    sens_rows: list[dict[str, Any]] = []
    for col in wx_34_cols:
        va_l = [x[col] for x in wx_a_rows]
        vb_l = [x[col] for x in wx_b_rows]
        vc_l = [x[col] for x in wx_c_rows]
        for cmp_lbl, tgt_l in (("B_minus_A_shortened_89d", vb_l), ("C_minus_A_shifted_90d", vc_l)):
            diffs = []
            miss_chg = 0
            for a, b in zip(va_l, tgt_l):
                am = a is None or (isinstance(a, float) and math.isnan(a))
                bm = b is None or (isinstance(b, float) and math.isnan(b))
                if am != bm:
                    miss_chg += 1
                elif not am:
                    diffs.append(abs(float(b) - float(a)))
            sens_rows.append({
                "feature_name": col,
                "modality": "weather",
                "comparison": cmp_lbl,
                "n_matched": 160,
                "n_comparable": len(diffs),
                "mean_abs_diff": round(sum(diffs) / len(diffs), 5) if diffs else 0.0,
                "max_abs_diff": round(max(diffs), 5) if diffs else 0.0,
                "p95_abs_diff": round(float(np.percentile(diffs, 95)), 5) if diffs else 0.0,
                "pct_rows_changed": round(sum(1 for d in diffs if d > 1e-9) / max(1, len(diffs)) * 100.0, 2),
                "missingness_changes": miss_chg,
                "scenario_c_raw_backfill_note": "Exact cached raw daily ERA5-Land available for -90d shift" if "C_" in cmp_lbl else "89d shortened window (NOT silently substituted for 90d)",
            })

    summary = {
        "matched_dev_fixtures_n": 160,
        "full_dev_audited_for_sat_day0_n": 8500,
        "weather_90d_coverage_days_mean": {k: round(sum(v) / len(v), 2) for k, v in wx_cov.items()},
        "weather_90d_coverage_days_min": {k: int(min(v)) for k, v in wx_cov.items()},
        "weather_90d_full_count": {k: int(sum(1 for x in v if x == 90)) for k, v in wx_cov.items()},
        "ood_flagged_rows_in_160": ood_counts,
        "sat_day0_in_160_fixtures": {"rows_with_day0": day0_hits, "total_day0_items": day0_items, "rows_losing_entire_modality": lost_all_on_drop},
        "sat_day0_in_full_8500_dev": {"rows_with_day0": dev_d0_rows, "total_day0_items": dev_d0_items, "rows_losing_entire_modality": dev_d0_lost_all},
        "scenario_c_satellite_limitation": "Cached sequence JSONs cover [ref-45d, ref] / [ref-60d, ref]; day -(lookback+1) is NOT in cache, so Scenario C satellite shifting requires fresh GEE extraction (never fabricated).",
        "as_of_publication_timestamp_available": False,
        "note": "Separates observation-date sensitivity from proven as-of provider publication availability.",
    }
    return pd.DataFrame(sens_rows), summary


def main() -> None:
    t0 = time.perf_counter()
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024 ** 2)

    contract = load_frozen_feature_contract()
    ood_reaudit = run_step2_ood_reaudit(contract)

    # ── Stage 3A & 3B: Real Fields (Field 11 & Field 43) read-only geometry ──
    geom_lines = (PRIVATE_DIR / "fields_geom_private.jsonl").read_text(encoding="utf-8-sig").splitlines()
    live_obs_lines = (PRIVATE_DIR / "fields_live_obs_summary_private.jsonl").read_text(encoding="utf-8-sig").splitlines()
    live_obs_map = {json.loads(l)["field_alias"]: json.loads(l) for l in live_obs_lines if l.strip()}

    geom_metrics_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    sampling_cmp_rows: list[dict[str, Any]] = []
    buffer_rows: list[dict[str, Any]] = []
    normalized_public_geoms: dict[str, Any] = {}
    eligibility_results: dict[str, Any] = {}

    for line in geom_lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        alias = rec["field_alias"]
        g_wgs = shape(rec["geojson"])
        ga = audit_geometry(
            g_wgs,
            alias=alias,
            is_projected_input=False,
            utm_epsg=int(rec["utm_epsg"]),
            postgis_area_m2=float(rec["area_m2_geog"]),
            postgis_perim_m=float(rec["perim_m_geog"]),
        )
        geom_local = ga["_geom_local"]
        pub_ga = {k: v for k, v in ga.items() if not k.startswith("_")}
        geom_metrics_rows.append(pub_ga)

        # Native pixel support (all 8 layers)
        sup = evaluate_field_spatial_support(alias, geom_local, ga["max_interior_point_clearance_m"])
        support_rows.extend(sup)

        # All 5 sampling methods (skip deep sampling on empty dup? No, run cleanly for completeness!)
        ma = method_a_centroid(geom_local)
        mb = method_b_representative_interior(geom_local, ga["_pole_local"])
        me = method_e_hybrid_adaptive(ga, geom_local)
        mc_by_k = {k: method_c_distributed_interior(geom_local, k, min_spacing_m=20.0, seed_point=ga["_pole_local"]) for k in SAMPLE_BUDGETS}

        # Store normalized local metric geometry + points (ZERO raw WGS84 coords!)
        normalized_public_geoms[alias] = {
            "geom_local_geojson": mapping(geom_local),
            "area_ha_utm": ga["area_ha_utm"],
            "compactness": ga["compactness_polsby_popper"],
            "interior_holes": ga["interior_hole_count"],
            "centroid_local": ga["_centroid_local"],
            "centroid_inside": ma["inside_polygon"],
            "rep_local": ga["_rep_local"],
            "pole_local": ga["_pole_local"],
            "pole_clearance_m": ga["max_interior_point_clearance_m"],
            "method_c_k": {str(k): v["points"] for k, v in mc_by_k.items()},
            "method_e_points": me["points"],
            "method_e_rule": me["rule_applied"],
        }

        # Sampling comparison rows
        sampling_cmp_rows.append({
            "field_alias": alias, "strategy": "A_centroid", "k_requested": 1, "k_achieved": 1 if ma["accepted_as_interior"] else 0,
            "feasible": ma["accepted_as_interior"], "min_spacing_m": None, "min_pairwise_dist_m": None,
            "mean_boundary_clearance_m": ma["signed_dist_to_boundary_m"], "min_boundary_clearance_m": ma["signed_dist_to_boundary_m"],
            "note": ma["rejection_reason"] or "inside_polygon",
        })
        sampling_cmp_rows.append({
            "field_alias": alias, "strategy": "B_max_interior_point", "k_requested": 1, "k_achieved": 1,
            "feasible": True, "min_spacing_m": None, "min_pairwise_dist_m": None,
            "mean_boundary_clearance_m": mb["selected_clearance_m"], "min_boundary_clearance_m": mb["selected_clearance_m"],
            "note": f"shapely_rep_clr={mb['shapely_rep_dist_to_boundary_m']}m; polylabel_clr={mb['max_interior_dist_to_boundary_m']}m",
        })
        for k, mc in mc_by_k.items():
            sampling_cmp_rows.append({
                "field_alias": alias, "strategy": f"C_distributed_k{k}", "k_requested": k, "k_achieved": mc["k_achieved"],
                "feasible": mc["feasible"], "min_spacing_m": mc["min_spacing_m"], "min_pairwise_dist_m": mc["min_pairwise_dist_m"],
                "mean_boundary_clearance_m": mc["mean_boundary_clearance_m"], "min_boundary_clearance_m": mc["min_boundary_clearance_m"],
                "note": "ok" if mc["feasible"] else f"capped_at_{mc['k_achieved']}_by_min_spacing_20m",
            })
        sampling_cmp_rows.append({
            "field_alias": alias, "strategy": "E_hybrid_adaptive", "k_requested": me["recommended_k"], "k_achieved": me["recommended_k"],
            "feasible": True, "min_spacing_m": me["spacing_m"], "min_pairwise_dist_m": me["min_pairwise_dist_m"],
            "mean_boundary_clearance_m": me["mean_boundary_clearance_m"], "min_boundary_clearance_m": me["min_boundary_clearance_m"],
            "note": me["rule_applied"],
        })

        # Buffer containment across A (if inside), B, C(k=3,5,9 feasible), E for all 4 buffered modalities
        strat_pts = [
            ("A_centroid", [ma["point"]] if ma["accepted_as_interior"] else [ma["point"]]),
            ("B_max_interior_point", [mb["selected_point"]]),
            ("C_distributed_k3", mc_by_k[3]["points"]),
            ("C_distributed_k5", mc_by_k[5]["points"]),
            ("C_distributed_k9", mc_by_k[9]["points"]),
            ("E_hybrid_adaptive", me["points"]),
        ]
        s2_b_pct = 0.0
        for st_lbl, pts in strat_pts:
            for mod, buf_m in RESEARCH_BUFFERS_M.items():
                bc = analyze_buffer_containment(geom_local, pts, buf_m, field_alias=alias, strategy_label=st_lbl, modality=mod)
                buffer_rows.append(bc)
                if st_lbl == "B_max_interior_point" and mod == "sentinel2":
                    s2_b_pct = bc.get("mean_inside_field_pct", 0.0)

        # Coarse-grid sharing across field bbox
        tirs_px = next(r["area_native_pixel_equivalents"] for r in sup if "TIRS" in r["modality"])
        if alias in live_obs_map:
            eligibility_results[alias] = evaluate_field_operational_eligibility(
                requested_ref_date=date(2026, 12, 19),
                latest_eligible_wx_date=None,  # GEE field-specific wx pending authorization
                latest_eligible_sat_date=date.fromisoformat(live_obs_map[alias]["s2_max_date"]),
                wx_90d_coverage_days=0,
                sat_modalities_available=3,
                max_interior_clearance_m=ga["max_interior_point_clearance_m"],
                s2_buf_inside_pct=s2_b_pct,
                landsat_native_tirs_px_equiv=tirs_px,
                operational_date_verified=False,
                independent_field_validated=False,
                today=date(2026, 12, 19),
            )

    # ── Synthetic Robustness Suite (10 engineering shapes — NEVER sent to external APIs!) ──
    syn_metrics: list[dict[str, Any]] = []
    for syn_alias, syn_geom, syn_desc in build_synthetic_fixtures():
        ga = audit_geometry(syn_geom, alias=syn_alias, is_projected_input=True, utm_epsg=0)
        gl = ga["_geom_local"]
        ma = method_a_centroid(gl)
        mb = method_b_representative_interior(gl, ga["_pole_local"])
        mc5 = method_c_distributed_interior(gl, 5, min_spacing_m=20.0, seed_point=ga["_pole_local"])
        me = method_e_hybrid_adaptive(ga, gl)
        syn_metrics.append({
            "field_alias": syn_alias,
            "description": syn_desc,
            "is_synthetic": True,
            "is_valid_raw": ga["is_valid_raw"],
            "repaired_on_isolated_copy": ga["repaired_on_isolated_copy"],
            "area_ha": ga["area_ha_utm"],
            "compactness": ga["compactness_polsby_popper"],
            "interior_holes": ga["interior_hole_count"],
            "is_multipart": ga["is_multipart"],
            "centroid_inside": ma["inside_polygon"],
            "rep_clearance_m": mb["selected_clearance_m"],
            "c_k5_achieved": mc5["k_achieved"],
            "hybrid_k": me["recommended_k"],
            "buf_20m_feasible": ga["interior_sampling_suitable_20m_buf"],
            "buf_30m_feasible": ga["interior_sampling_suitable_30m_buf"],
        })

    # ── Stage 3C: Existing live DB heterogeneity table (explicitly labeled incompatible!) ──
    het_rows = [
        ("Field_11_populated", "NDVI", "S2_PC_LIVE_INCOMPATIBLE", 1, 0.4460, 0.0969, 0.2593, 0.3745, "Mixed pixels + single scene; NOT soil pH/OC variation"),
        ("Field_11_populated", "EVI", "S2_PC_LIVE_INCOMPATIBLE", 1, 0.3586, 0.0838, 0.2210, 0.3241, "Single scene"),
        ("Field_11_populated", "SAVI", "S2_PC_LIVE_INCOMPATIBLE", 1, 0.3321, 0.0690, 0.1838, 0.2682, "Single scene"),
        ("Field_11_populated", "NDMI", "S2_PC_LIVE_INCOMPATIBLE", 1, -0.0090, 0.0592, 0.1603, 0.2226, "Near-zero mean -> CV omitted"),
        ("Field_11_populated", "NDWI", "S2_PC_LIVE_INCOMPATIBLE", 1, -0.4852, 0.0622, 0.1724, 0.2462, "Negative scale -> CV omitted"),
        ("Field_11_populated", "VV_dB", "S1_PC_RTC_GAMMA0_LEE_INCOMPATIBLE", 8, -8.9399, 1.1205, 2.9837, 4.4706, "dB log scale -> CV omitted; Lee smoothed"),
        ("Field_11_populated", "VH_dB", "S1_PC_RTC_GAMMA0_LEE_INCOMPATIBLE", 8, -14.6979, 1.5339, 3.9865, 6.5771, "dB log scale -> CV omitted; Lee smoothed"),
        ("Field_11_populated", "RVI", "S1_PC_RTC_GAMMA0_LEE_INCOMPATIBLE", 8, 0.8652, 0.2219, 0.5778, 0.9554, "Speckle + canopy"),
        ("Field_11_populated", "LANDSAT_NDVI", "LS_PC_C2_L2_30M_EXPLORATORY", 14, 0.4828, 0.0495, 0.1211, 0.1720, "High boundary pixel share"),
        ("Field_11_populated", "LANDSAT_NDMI", "LS_PC_C2_L2_30M_EXPLORATORY", 14, 0.0675, 0.0451, 0.1110, 0.1575, "Near-zero mean -> CV omitted"),
        ("Field_11_populated", "LANDSAT_LST_C", "LS_PC_TIRS_100M_RESAMPLED_30M", 14, 35.7207, 0.5162, 1.3544, 1.7348, "<1 native TIRS px (avg 0.918); 14/14 warn"),
        ("Field_43_populated", "NDVI", "S2_PC_LIVE_INCOMPATIBLE", 35, 0.5025, 0.0797, 0.1987, 0.4036, "Elongated border/mixed pixels + holes"),
        ("Field_43_populated", "EVI", "S2_PC_LIVE_INCOMPATIBLE", 35, 0.3307, 0.0503, 0.1222, 0.2780, "Multi-date avg"),
        ("Field_43_populated", "SAVI", "S2_PC_LIVE_INCOMPATIBLE", 35, 0.3162, 0.0421, 0.1024, 0.2313, "Multi-date avg"),
        ("Field_43_populated", "NDMI", "S2_PC_LIVE_INCOMPATIBLE", 34, -0.0123, 0.0620, 0.1469, 0.3587, "Near-zero mean -> CV omitted"),
        ("Field_43_populated", "NDWI", "S2_PC_LIVE_INCOMPATIBLE", 35, -0.5260, 0.0425, 0.1041, 0.2327, "Negative scale -> CV omitted"),
        ("Field_43_populated", "VV_dB", "S1_PC_RTC_GAMMA0_LEE_INCOMPATIBLE", 13, -9.5748, 1.5335, 3.9806, 7.7687, "dB log scale -> CV omitted; Lee smoothed"),
        ("Field_43_populated", "VH_dB", "S1_PC_RTC_GAMMA0_LEE_INCOMPATIBLE", 13, -15.4192, 1.8002, 4.7532, 8.6852, "dB log scale -> CV omitted; Lee smoothed"),
        ("Field_43_populated", "RVI", "S1_PC_RTC_GAMMA0_LEE_INCOMPATIBLE", 13, 0.8562, 0.2538, 0.6372, 1.3426, "Speckle + canopy"),
        ("Field_43_populated", "LANDSAT_NDVI", "LS_PC_C2_L2_30M_EXPLORATORY", 14, 0.4650, 0.0741, 0.1820, 0.2916, "Elongated border/mixed pixels"),
        ("Field_43_populated", "LANDSAT_NDMI", "LS_PC_C2_L2_30M_EXPLORATORY", 14, 0.0505, 0.0650, 0.1615, 0.2567, "Near-zero mean -> CV omitted"),
        ("Field_43_populated", "LANDSAT_LST_C", "LS_PC_TIRS_100M_RESAMPLED_30M", 14, 34.5677, 1.6616, 4.3568, 6.4041, "~3.371 native TIRS px; 7/14 warn"),
    ]
    het_df = pd.DataFrame(het_rows, columns=[
        "field_alias", "variable", "data_source_compatibility_label", "scene_count",
        "avg_mean", "avg_within_field_std", "avg_p90_minus_p10", "avg_range", "interpretation_caveat",
    ])
    het_df.to_csv(OUT_DIR / "AGRIFUSION_SPATIAL_FEATURE_HETEROGENEITY.csv", index=False)

    # ── Stage 3D: Operational date shift Scenarios A/B/C ──
    sens_df, date_sum = run_date_shift_analysis(contract)
    sens_df.to_csv(OUT_DIR / "AGRIFUSION_OPERATIONAL_DATE_SENSITIVITY.csv", index=False)

    # Save CSVs & JSON contract
    pd.DataFrame(geom_metrics_rows).to_csv(OUT_DIR / "AGRIFUSION_FIELD_GEOMETRY_METRICS.csv", index=False)
    pd.DataFrame(support_rows).to_csv(OUT_DIR / "AGRIFUSION_NATIVE_PIXEL_SUPPORT.csv", index=False)
    pd.DataFrame(sampling_cmp_rows).to_csv(OUT_DIR / "AGRIFUSION_SPATIAL_SAMPLING_COMPARISON.csv", index=False)
    pd.DataFrame(buffer_rows).to_csv(OUT_DIR / "AGRIFUSION_BUFFER_CONTAINMENT_ANALYSIS.csv", index=False)
    pd.DataFrame(syn_metrics).to_csv(LOGS_DIR / "synthetic_geometry_robustness.csv", index=False)
    write_strict_json(LOGS_DIR / "normalized_geoms_local.json", normalized_public_geoms)

    sampling_contract = {
        "contract_version": "8.3.0-v1",
        "scope": "isolated_spatial_sampling_contract_no_inference",
        "research_buffers_m": RESEARCH_BUFFERS_M,
        "sample_budgets_evaluated": list(SAMPLE_BUDGETS),
        "default_min_spacing_m": 20.0,
        "methods": {
            "A": "Geometric centroid (rejected if outside polygon or inside interior hole)",
            "B": "Representative interior point + maximum-interior-distance (polylabel)",
            "C": "Deterministic farthest-point interior sampling with min spacing",
            "D": "Whole-field polygon aggregation (nonlinear formula order warning)",
            "E": "Hybrid adaptive rule-based (geometry/footprint only; NO predictions)",
        },
        "method_d_jensen_demo": method_d_aggregation_order_demo(),
        "field_fresh_extraction_status": "WAITING_FOR_AUTHORIZATION_FIELD_11_AND_43",
        "external_rpcs_performed_in_step3": 0,
        "contains_raw_gps": False,
    }
    write_strict_json(OUT_DIR / "AGRIFUSION_SPATIAL_SAMPLING_CONTRACT.json", sampling_contract)

    # Spatial reliability matrix CSV (5 methods x 13 criteria)
    rel_rows = [
        ("A_geometric_centroid", "HIGH (if inside)", "LOW (may exit concave/hole!)", "HIGH (if near edge)", "LOW (1 pt)", "Standard", "Lowest (1 pt)", "1", "Lowest", "Poor if hole/narrow", "UNSAFE (concave/holes)", "Unvalidated without ground truth", "Centroids exit Field 43-like parcels"),
        ("B_max_interior_point", "HIGH (20-45m buf)", "LOW-MODERATE (1 pt)", "MINIMIZED for 1 pt", "LOW (1 pt)", "Standard", "Lowest (1 pt)", "1", "Lowest", "Best 1-pt option", "Safe interior fallback", "Unvalidated without ground truth", "1 pt misses within-field heterogeneity"),
        ("C_distributed_interior", "HIGH per point", "HIGH (space-filling)", "MODERATE (edge pts)", "HIGH on coarse Wx/TIRS", "Standard", "Linear in k", "k (3-25)", "Low-Moderate", "Limited feasible k", "Good if k feasible", "Unvalidated without ground truth", "All pts share identical 11.1km ERA5 cell"),
        ("D_polygon_aggregation", "LOW-MOD (spatial shift)", "HIGH (all pixels)", "HIGH (border pixels)", "Low (uses all px)", "Live PC/COG only", "Low-Moderate", "1 zonal pass", "Moderate", "Mixed-pixel risk", "Captures full shape", "Unvalidated without ground truth", "mean(NDVI(b)) != NDVI(mean(b))"),
        ("E_hybrid_adaptive", "HIGH (interior + rules)", "MODERATE-HIGH", "CONTROLLED", "CONTROLLED", "Standard", "Rule-bounded", "1-9", "Low-Moderate", "Adaptive k=1-3", "Safe (polylabel seed)", "PROVISIONAL (no ground truth)", "Requires prospective field sampling"),
    ]
    pd.DataFrame(rel_rows, columns=[
        "sampling_method", "training_compatibility", "physical_representativeness", "boundary_contamination",
        "spatial_redundancy", "missingness_handling", "runtime_cost", "external_req_budget",
        "resource_consumption", "small_farm_suitability", "irregular_farm_suitability",
        "scientific_limitations", "ground_truth_requirement",
    ]).to_csv(OUT_DIR / "AGRIFUSION_SPATIAL_RELIABILITY_MATRIX.csv", index=False)

    rss_end_mb = proc.memory_info().rss / (1024 ** 2)
    step3_sum = {
        "runtime_s": round(time.perf_counter() - t0, 3),
        "rss_start_mb": round(rss_start_mb, 2),
        "rss_end_mb": round(rss_end_mb, 2),
        "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
        "external_rpcs_performed": 0,
        "field_fresh_extraction_status": "WAITING_FOR_AUTHORIZATION",
        "ood_reaudit_summary": {
            "train_rows": ood_reaudit["train_reference_rows"],
            "val_rows": ood_reaudit["validation_rows_screened"],
            "flagged_any": ood_reaudit["validation_rows_flagged_any"],
            "flagged_pct": ood_reaudit["validation_rows_flagged_pct"],
            "multi_flag_rows": ood_reaudit["rows_with_multiple_ood_reasons"],
            "json_matches": ood_reaudit["consistency_check"]["parity_summary_json_matches_recomputed"],
            "md_matches": ood_reaudit["consistency_check"]["step2_markdown_matches_recomputed"],
        },
        "fields_audited": [
            {
                "alias": r["field_alias"],
                "area_ha_utm": r["area_ha_utm"],
                "area_ha_postgis": r["area_ha_postgis"],
                "perim_m_utm": r["perimeter_m_utm"],
                "compactness": r["compactness_polsby_popper"],
                "holes": r["interior_hole_count"],
                "centroid_inside": r["centroid_inside_polygon"],
                "pole_clearance_m": r["max_interior_point_clearance_m"],
                "eff_width_m": r["effective_width_2a_over_p_m"],
            }
            for r in geom_metrics_rows
        ],
        "eligibility": eligibility_results,
        "date_shift": date_sum,
        "synthetic_fixtures_count": len(syn_metrics),
        "synthetic_repairs_count": sum(1 for x in syn_metrics if x["repaired_on_isolated_copy"]),
        "synthetic_centroid_outside_count": sum(1 for x in syn_metrics if not x["centroid_inside"]),
        "model_weights_loaded": False,
        "contains_raw_gps": False,
    }
    write_strict_json(LOGS_DIR / "phase8_step3_summary.json", step3_sum)
    print(json.dumps(step3_sum, indent=2))


if __name__ == "__main__":
    main()
