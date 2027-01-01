"""Expanded stratified multimodal pilot extraction and Parquet flattening helpers.

Supports Phase 4 Step 6 validation across up to 1,000 representative soil records
(India Soil Health Card SLUSI GPS points + ISRIC WoSIS India soil horizons) with:
- Fast per-state/per-cycle indexed DB stratification (no full scan of 5.18M SHC rows).
- Intentional boundary-audit coverage (missing dates, future-date typos, coarse uncertainty)
  so exclusion and temporal-leakage logic is empirically verified on real DB records.
- JSONL incremental checkpointing & resumable batch execution.
- Standardized flat feature flattening preserving source separation, native units,
  null missingness (never zero-filling), and spatial/profile grouping IDs.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.multimodal_features import (
    SENSOR_HARMONIZATION_NOTE,
    _process_single_pilot_point,
    parse_exact_sampling_date,
    parse_shc_sampling_date,
)
from app.core.soil_standardization import STATE_AGRO_REGION, infer_shc_region_info
from app.models.tables import ShcSample, WosisMlHorizon
from app.tasks.landsat import _get_landsat_sas_token
from app.tasks.sar import _get_pc_sas_token

_URL_QUERY_RE = re.compile(r"(?i)(https?://[^\s'\"<>?]+)\?[^\s'\"<>#]*")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(authorization|(?:api[_-]?)?key|(?:access[_-]?)?token|"
    r"client[_-]?secret|credential|password|signature|sig)\b\s*[:=]\s*"
    r"(?:bearer\s+)?(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+=*")


def sanitize_pilot_status(value: Any) -> str | None:
    """Redact credentials and signed URL query strings from persisted status text."""
    if value is None:
        return None
    text = str(value)
    text = _URL_QUERY_RE.sub(r"\1?[REDACTED]", text)
    text = _SECRET_ASSIGNMENT_RE.sub(r"\1=[REDACTED]", text)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    return text[:500]


def sanitize_flat_pilot_row(row: dict[str, Any]) -> dict[str, Any]:
    """Redact persisted status fields when resuming older checkpoints."""
    safe_row = dict(row)
    for key in (
        "s1_status_or_reason",
        "s2_status_or_reason",
        "landsat_status_or_reason",
        "weather_status_or_reason",
    ):
        safe_row[key] = sanitize_pilot_status(safe_row.get(key))
    for key in ("suitability_warnings_json", "exclusion_reasons_json"):
        try:
            values = json.loads(safe_row.get(key) or "[]")
        except json.JSONDecodeError:
            continue
        if isinstance(values, list):
            safe_row[key] = json.dumps(
                [sanitize_pilot_status(value) for value in values if value is not None]
            )
    return safe_row


def compute_spatial_block_10km_id(lat: float, lon: float) -> str:
    """Assign deterministic ~0.1 deg (~11.1 km) spatial block ID for leakage-safe CV."""
    b_lat = math.floor(float(lat) * 10.0)
    b_lon = math.floor(float(lon) * 10.0)
    return f"blk10km_{b_lat}_{b_lon}"


def compute_spatial_block_50km_id(lat: float, lon: float) -> str:
    """Assign deterministic ~0.5 deg (~55 km) regional block ID for spatial holdouts."""
    b_lat = math.floor(float(lat) * 2.0)
    b_lon = math.floor(float(lon) * 2.0)
    return f"blk50km_{b_lat}_{b_lon}"


def compute_profile_or_survey_group_id(
    sample_type: str,
    sample_id: str,
    region_info: str | None,
    lat: float,
    lon: float,
) -> str:
    """Group horizons from the same soil profile or duplicate SHC site coordinates."""
    if sample_type == "wosis_india_horizon" and region_info:
        m = re.search(r"profile=(\d+)", region_info)
        if m:
            return f"wosis_prof_{m.group(1)}"
    if sample_type == "shc_slusi_gps":
        return f"shc_coord_{round(float(lat), 5):.5f}_{round(float(lon), 5):.5f}"
    return f"{sample_type}_{sample_id}"


async def select_stratified_pilot_points(
    db: AsyncSession,
    *,
    shc_target: int = 700,
    wosis_target: int = 300,
) -> list[dict[str, Any]]:
    """Select up to 1,000 representative stratified soil locations quickly via indexed queries."""
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Reserve ~50 SHC slots for real boundary-condition edge cases (missing dates, future typos, outliers)
    shc_audit_quota = min(50, max(0, shc_target // 14))
    shc_valid_quota = max(0, shc_target - shc_audit_quota)

    # 1A. Valid dated, base-eligible SHC records stratified across cycles and states
    cycle_state_rows = (
        await db.execute(
            select(ShcSample.cycle, ShcSample.state_code, ShcSample.state_name)
            .where(
                ShcSample.ml_base_eligible.is_(True),
                ShcSample.sample_date.is_not(None),
                ShcSample.sample_date <= date.today(),
            )
            .distinct()
            .order_by(ShcSample.cycle.asc(), ShcSample.state_code.asc())
        )
    ).all()

    state_buckets: list[list[ShcSample]] = []
    for cycle, st_code, _st_name in cycle_state_rows:
        candidates = (
            await db.execute(
                select(ShcSample)
                .where(
                    ShcSample.cycle == cycle,
                    ShcSample.state_code == st_code,
                    ShcSample.ml_base_eligible.is_(True),
                    ShcSample.sample_date.is_not(None),
                    ShcSample.sample_date <= date.today(),
                )
                .order_by(
                    ShcSample.cycle.asc(),
                    ShcSample.district_code.asc(),
                    ShcSample.sample_date.asc(),
                    ShcSample.slusi_id.asc(),
                )
                .limit(60)
            )
        ).scalars().all()
        if candidates:
            candidates = [
                row for row in candidates
                if parse_shc_sampling_date(row.sample_date.isoformat(), row.cycle)[1] == "exact_day"
            ]
        if candidates:
            # Spread within each state/cycle bucket to retain district/date diversity.
            step = max(1, len(candidates) // 30)
            picked = [candidates[i] for i in range(0, len(candidates), step)]
            state_buckets.append(picked)

    # Round-robin across state/cycle buckets until the SHC quota is reached.
    valid_shc: list[ShcSample] = []
    idx = 0
    while len(valid_shc) < shc_valid_quota and any(idx < len(b) for b in state_buckets):
        for b in state_buckets:
            if idx < len(b) and len(valid_shc) < shc_valid_quota:
                row = b[idx]
                if row.slusi_id not in seen_ids:
                    seen_ids.add(row.slusi_id)
                    valid_shc.append(row)
        idx += 1

    # 1B. Boundary-condition / real exclusion audit SHC records
    audit_shc: list[ShcSample] = []
    if shc_audit_quota > 0:
        missing_d = (
            await db.execute(
                select(ShcSample)
                .where(ShcSample.sample_date.is_(None))
                .order_by(ShcSample.state_code.asc(), ShcSample.slusi_id.asc())
                .limit(20)
            )
        ).scalars().all()
        future_d = (
            await db.execute(
                select(ShcSample)
                .where(ShcSample.sample_date.is_not(None), ShcSample.sample_date > date.today())
                .order_by(ShcSample.sample_date.desc(), ShcSample.slusi_id.asc())
                .limit(10)
            )
        ).scalars().all()
        outlier_r = (
            await db.execute(
                select(ShcSample)
                .where(
                    ShcSample.ml_base_eligible.is_(False),
                    ShcSample.sample_date.is_not(None),
                    ShcSample.sample_date <= date.today(),
                )
                .order_by(ShcSample.outlier_count.desc(), ShcSample.slusi_id.asc())
                .limit(20)
            )
        ).scalars().all()
        for row in list(missing_d) + list(future_d) + list(outlier_r):
            if len(audit_shc) >= shc_audit_quota:
                break
            if row.slusi_id not in seen_ids:
                seen_ids.add(row.slusi_id)
                audit_shc.append(row)

    for s in valid_shc + audit_shc:
        warns: list[str] = []
        _, date_precision = parse_shc_sampling_date(
            s.sample_date.isoformat() if s.sample_date else None,
            s.cycle,
        )
        if s.pk_ml_advisory:
            warns.append(f"pk:{s.pk_ml_advisory}")
        if not s.ml_base_eligible:
            warns.append("shc_ml_base_ineligible")
        if s.outlier_count > 0:
            warns.append(f"outlier_fields_count:{s.outlier_count}")
        if s.sample_date is None:
            warns.append("missing_sampling_date")
        elif s.sample_date > date.today():
            warns.append(f"future_date_typo:{s.sample_date.isoformat()}")
        if date_precision in ("cycle_mismatch", "cycle_unknown"):
            warns.append(f"sampling_date_{date_precision}")

        selected.append({
            "sample_type": "shc_slusi_gps",
            "sample_id": s.slusi_id,
            "state_name": s.state_name,
            "district_name": s.district_name or s.district_code,
            "cycle_or_dataset": s.cycle,
            "agroclimatic_region": infer_shc_region_info(s.state_name, s.latitude),
            "region_info": f"state={s.state_name or s.state_code}, district={s.district_name or s.district_code}, cycle={s.cycle}",
            "latitude": float(s.latitude),
            "longitude": float(s.longitude),
            "raw_date": s.sample_date.isoformat() if s.sample_date else None,
            "sampling_year": s.sample_date.year if s.sample_date else None,
            "spatial_uncertainty": "plot_gps_reported_unverified",
            "ml_eligible_flag": bool(s.ml_base_eligible) and (s.sample_date is not None and s.sample_date <= date.today()),
            "outlier_count": int(s.outlier_count),
            "depth_top_cm": 0.0,
            "depth_bottom_cm": 15.0,
            "depth_basis": "standard_shc_surface_0_15cm_assumed",
            "suitability_warnings": warns,
            "source_provenance": f"{s.source} ({s.licence})",
            "soil_targets": {
                "n_kg_ha": s.n_kg_ha,
                "p_kg_ha": s.p_kg_ha,
                "k_kg_ha": s.k_kg_ha,
                "oc_pct": s.oc_pct,
                "ph": s.ph,
                "ec_ds_m": s.ec_ds_m,
                "s_ppm": s.s_ppm,
                "zn_ppm": s.zn_ppm,
                "fe_ppm": s.fe_ppm,
                "cu_ppm": s.cu_ppm,
                "mn_ppm": s.mn_ppm,
                "b_ppm": s.b_ppm,
                "pk_ml_advisory": s.pk_ml_advisory,
            },
        })

    # 2. WoSIS India soil horizons: mix spatially eligible (~100 m) across depths + coarse/legacy
    w_elig_quota = min(180, max(0, int(wosis_target * 0.6)))
    w_coarse_quota = max(0, wosis_target - w_elig_quota)

    w_elig = (
        await db.execute(
            select(WosisMlHorizon)
            .where(WosisMlHorizon.ml_spatial_eligible.is_(True))
            .order_by(WosisMlHorizon.wosis_profile_id.asc(), WosisMlHorizon.upper_depth_cm.asc())
            .limit(w_elig_quota)
        )
    ).scalars().all()

    # Sample coarse/legacy evenly across the remaining ~976 horizons for regional/date diversity
    w_coarse_pool = (
        await db.execute(
            select(WosisMlHorizon)
            .where(WosisMlHorizon.ml_spatial_eligible.is_(False))
            .order_by(WosisMlHorizon.sampling_year.asc().nulls_last(), WosisMlHorizon.wosis_profile_id.asc(), WosisMlHorizon.upper_depth_cm.asc())
            .limit(1000)
        )
    ).scalars().all()
    if len(w_coarse_pool) > w_coarse_quota and w_coarse_quota > 0:
        c_step = max(1, len(w_coarse_pool) // w_coarse_quota)
        w_coarse = [w_coarse_pool[i] for i in range(0, len(w_coarse_pool), c_step)][:w_coarse_quota]
    else:
        w_coarse = list(w_coarse_pool[:w_coarse_quota])

    for w in list(w_elig) + list(w_coarse):
        sid = f"layer_{w.wosis_layer_id}"
        warns = []
        if not w.ml_spatial_eligible:
            warns.append(f"coarse_positional_uncertainty:{w.positional_uncertainty_label}")
        if w.sampling_year is None:
            warns.append("missing_sampling_year")
        elif w.sampling_year < 2013:
            warns.append("predates_modern_satellite_era")
        _, p_prec = parse_exact_sampling_date(w.sampling_date_str)
        if p_prec != "exact_day":
            warns.append(f"imprecise_date:{p_prec}")

        selected.append({
            "sample_type": "wosis_india_horizon",
            "sample_id": sid,
            "state_name": None,
            "district_name": None,
            "cycle_or_dataset": w.dataset_code,
            "agroclimatic_region": infer_shc_region_info(None, w.latitude),
            "region_info": f"profile={w.wosis_profile_id}, site={w.wosis_site_id}, dataset={w.dataset_code}",
            "latitude": float(w.latitude),
            "longitude": float(w.longitude),
            "raw_date": w.sampling_date_str,
            "sampling_year": w.sampling_year,
            "spatial_uncertainty": w.positional_uncertainty_label or "unknown",
            "ml_eligible_flag": bool(w.ml_spatial_eligible),
            "outlier_count": 0,
            "depth_top_cm": w.upper_depth_cm,
            "depth_bottom_cm": w.lower_depth_cm,
            "depth_basis": "measured_soil_horizon_depth",
            "suitability_warnings": warns,
            "source_provenance": f"ISRIC WoSIS ({w.dataset_code}, {w.primary_licence})",
            "soil_targets": {
                "upper_depth_cm": w.upper_depth_cm,
                "lower_depth_cm": w.lower_depth_cm,
                "soc_g_kg": w.soc_g_kg,
                "soc_method": w.soc_method,
                "ph_h2o": w.ph_h2o,
                "ph_h2o_method": w.ph_h2o_method,
                "ph_cacl2": w.ph_cacl2,
                "ph_kcl": w.ph_kcl,
                "nitrogen_g_kg": w.nitrogen_g_kg,
                "nitrogen_method": w.nitrogen_method,
                "cec_cmol_kg": w.cec_cmol_kg,
                "ec_sat_paste_ds_m": w.ec_sat_paste_ds_m,
                "ec_1_2_5_ds_m": w.ec_1_2_5_ds_m,
                "clay_pct": w.clay_pct,
                "silt_pct": w.silt_pct,
                "sand_pct": w.sand_pct,
                "bd_fine_oven_dry_kg_dm3": w.bd_fine_oven_dry_kg_dm3,
                "wc_33kpa_vol_pct": w.wc_33kpa_vol_pct,
                "wc_1500kpa_vol_pct": w.wc_1500kpa_vol_pct,
            },
        })

    return selected


def flatten_pilot_record(
    raw: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten nested multimodal point record into standardized tabular ML schema.

    Invariants:
    - Preserves null for every missing target measurement or unavailable modality.
    - Separates SHC available nutrients from WoSIS laboratory measurements/methods.
    - Attaches spatial 10 km / 50 km block IDs and profile/coordinate group IDs.
    """
    meta = meta or {}
    lat = float(raw["latitude"])
    lon = float(raw["longitude"])
    st = raw["sample_type"]
    sid = raw["sample_id"]
    avail = raw.get("modality_availability") or {}
    targets = raw.get("soil_targets") or {}
    s1 = raw.get("sentinel1_sar") or {}
    s2 = raw.get("sentinel2_optical") or {}
    ls = raw.get("landsat_c2_l2") or {}
    w_all = raw.get("weather_windows") or {}
    w_map = w_all.get("windows") or {}
    w7 = w_map.get("7d") or {}
    w30 = w_map.get("30d") or {}
    w90 = w_map.get("90d") or {}
    ter = raw.get("terrain") or {}

    is_shc = st == "shc_slusi_gps"
    is_wosis = st == "wosis_india_horizon"

    warnings = [
        sanitize_pilot_status(reason)
        for reason in (raw.get("suitability_warnings") or [])
    ]
    excl_reasons = [
        sanitize_pilot_status(r) for r in (
            None if s1.get("available") else s1.get("excluded_reason") or s1.get("reason"),
            None if s2.get("available") else s2.get("excluded_reason") or s2.get("reason"),
            None if ls.get("available") else ls.get("excluded_reason") or ls.get("reason"),
            None if w_all.get("available") else w_all.get("excluded_reason"),
        )
        if r
    ]

    sampling_date_str = raw.get("sampling_date")
    if sampling_date_str in ("None", "", "null"):
        sampling_date_str = None

    return {
        # Identification & Provenance
        "sample_uid": f"{st}:{sid}",
        "data_source": st,
        "source_record_id": sid,
        "source_provenance": raw.get("source_provenance"),
        "state_name": meta.get("state_name"),
        "district_name": meta.get("district_name"),
        "cycle_or_dataset": meta.get("cycle_or_dataset"),
        "agroclimatic_region": meta.get("agroclimatic_region") or infer_shc_region_info(meta.get("state_name"), lat),
        "region_info": raw.get("region_info"),

        # Coordinates & Leakage-Safe Grouping Identifiers
        "latitude": lat,
        "longitude": lon,
        "coordinate_valid": bool(raw.get("coordinate_valid", False)),
        "spatial_uncertainty": raw.get("spatial_uncertainty"),
        "spatial_block_10km_id": compute_spatial_block_10km_id(lat, lon),
        "spatial_block_50km_id": compute_spatial_block_50km_id(lat, lon),
        "profile_or_survey_group_id": compute_profile_or_survey_group_id(
            st, sid, raw.get("region_info"), lat, lon
        ),

        # Temporal & Soil Depth Metadata
        "sampling_date": sampling_date_str,
        "sampling_date_precision": raw.get("sampling_date_precision"),
        "depth_top_cm": meta.get("depth_top_cm", targets.get("upper_depth_cm")),
        "depth_bottom_cm": meta.get("depth_bottom_cm", targets.get("lower_depth_cm")),
        "depth_basis": meta.get("depth_basis", "unknown"),

        # Quality & Modality Availability Masks
        "ml_eligible_flag": bool(raw.get("ml_eligible_flag", False)),
        "completeness_tier": raw.get("completeness_tier"),
        "mod_sentinel1_sar": bool(avail.get("sentinel1_sar", False)),
        "mod_sentinel2_optical": bool(avail.get("sentinel2_optical", False)),
        "mod_landsat_c2_l2": bool(avail.get("landsat_c2_l2", False)),
        "mod_weather_windows": bool(avail.get("weather_windows", False)),
        "mod_terrain_dem": bool(avail.get("terrain_dem", False)),
        "mod_soil_lab": bool(avail.get("soil_lab", True)),
        "suitability_warnings_json": json.dumps(warnings),
        "exclusion_reasons_json": json.dumps(excl_reasons),
        "s1_status_or_reason": "available" if s1.get("available") else sanitize_pilot_status(s1.get("excluded_reason") or s1.get("reason")),
        "s2_status_or_reason": "available" if s2.get("available") else sanitize_pilot_status(s2.get("excluded_reason") or s2.get("reason")),
        "landsat_status_or_reason": "available" if ls.get("available") else sanitize_pilot_status(ls.get("excluded_reason") or ls.get("reason")),
        "weather_status_or_reason": "available" if w_all.get("available") else sanitize_pilot_status(w_all.get("excluded_reason")),

        # Sentinel-1 SAR Features (Planetary Computer RTC, linear/dB)
        "s1_scene_id": s1.get("scene_id") if s1.get("available") else None,
        "s1_acquisition_date": s1.get("acquisition_date") if s1.get("available") else None,
        "s1_days_before_ref": s1.get("days_before_reference") if s1.get("available") else None,
        "s1_orbit_state": s1.get("orbit_state") if s1.get("available") else None,
        "s1_relative_orbit": s1.get("relative_orbit") if s1.get("available") else None,
        "s1_vv_db_mean": s1.get("vv_db_mean") if s1.get("available") else None,
        "s1_vh_db_mean": s1.get("vh_db_mean") if s1.get("available") else None,
        "s1_vv_vh_ratio_linear": s1.get("vv_vh_ratio_linear") if s1.get("available") else None,
        "s1_vh_vv_ratio_linear": s1.get("vh_vv_ratio_linear") if s1.get("available") else None,
        "s1_rvi_mean": s1.get("rvi_mean") if s1.get("available") else None,

        # Sentinel-2 L2A Features (10 m optical, strictly <= sampling_date)
        "s2_scene_id": s2.get("scene_id") if s2.get("available") else None,
        "s2_acquisition_date": s2.get("acquisition_date") if s2.get("available") else None,
        "s2_days_before_ref": s2.get("days_before_reference") if s2.get("available") else None,
        "s2_ndvi_mean": s2.get("ndvi_mean") if s2.get("available") else None,

        # Landsat 8/9 C2 L2 Features (30 m optical, ~100 m native thermal)
        "ls_scene_id": ls.get("scene_id") if ls.get("available") else None,
        "ls_platform": ls.get("platform") if ls.get("available") else None,
        "ls_acquisition_date": ls.get("acquisition_date") if ls.get("available") else None,
        "ls_days_before_ref": ls.get("days_before_reference") if ls.get("available") else None,
        "ls_valid_pixel_pct": ls.get("valid_pixel_pct") if ls.get("available") else None,
        "ls_ndvi_mean": ls.get("ndvi_mean") if ls.get("available") else None,
        "ls_evi_mean": ls.get("evi_mean") if ls.get("available") else None,
        "ls_savi_mean": ls.get("savi_mean") if ls.get("available") else None,
        "ls_ndwi_mean": ls.get("ndwi_mean") if ls.get("available") else None,
        "ls_ndmi_mean": ls.get("ndmi_mean") if ls.get("available") else None,
        "ls_bsi_mean": ls.get("bsi_mean") if ls.get("available") else None,
        "ls_lst_c_mean": ls.get("lst_c_mean") if ls.get("available") else None,
        "ls_st_qa_k_mean": ls.get("st_qa_kelvin_mean") if ls.get("available") else None,

        # Historical ERA5-Land / Open-Meteo Reanalysis (~11.1 km regional) & Temporal Provenance
        "wx_reference_date": w_all.get("reference_date") if w_all.get("available") else None,
        "wx_source": w_all.get("source") if w_all.get("available") else None,
        "wx_earliest_obs_date": w_all.get("earliest_obs_date") if w_all.get("available") else None,
        "wx_latest_obs_date": w_all.get("latest_obs_date") if w_all.get("available") else None,
        "wx_30d_window_start_date": w30.get("window_start_date") or w30.get("period_start") if w30.get("available") else None,
        "wx_30d_window_end_date": w30.get("window_end_date") or w30.get("period_end") if w30.get("available") else None,
        "wx_30d_earliest_obs_date": w30.get("earliest_obs_date") if w30.get("available") else None,
        "wx_30d_latest_obs_date": w30.get("latest_obs_date") if w30.get("available") else None,
        "wx_30d_valid_obs_count": w30.get("valid_obs_count", w30.get("coverage_days")) if w30.get("available") else None,
        "wx_30d_expected_obs_count": w30.get("expected_obs_count", w30.get("expected_days")) if w30.get("available") else None,
        "wx_30d_coverage_pct": w30.get("coverage_pct") if w30.get("available") else None,
        "wx_90d_window_start_date": w90.get("window_start_date") or w90.get("period_start") if w90.get("available") else None,
        "wx_90d_window_end_date": w90.get("window_end_date") or w90.get("period_end") if w90.get("available") else None,
        "wx_90d_earliest_obs_date": w90.get("earliest_obs_date") if w90.get("available") else None,
        "wx_90d_latest_obs_date": w90.get("latest_obs_date") if w90.get("available") else None,
        "wx_90d_valid_obs_count": w90.get("valid_obs_count", w90.get("coverage_days")) if w90.get("available") else None,
        "wx_90d_expected_obs_count": w90.get("expected_obs_count", w90.get("expected_days")) if w90.get("available") else None,
        "wx_90d_coverage_pct": w90.get("coverage_pct") if w90.get("available") else None,
        "wx_future_obs_excluded_count": w_all.get("future_obs_excluded_count", 0) if w_all.get("available") else 0,
        "wx_temporal_validation_status": (
            w_all.get("temporal_validation_status")
            if w_all.get("available")
            else sanitize_pilot_status(w_all.get("excluded_reason")) or "unavailable_or_excluded"
        ),
        "wx_7d_temp_mean_c": w7.get("temp_mean_c") if w7.get("available") else None,
        "wx_7d_precip_sum_mm": w7.get("precip_sum_mm") if w7.get("available") else None,
        "wx_30d_temp_mean_c": w30.get("temp_mean_c") if w30.get("available") else None,
        "wx_30d_precip_sum_mm": w30.get("precip_sum_mm") if w30.get("available") else None,
        "wx_30d_et0_sum_mm": w30.get("et0_sum_mm") if w30.get("available") else None,
        "wx_30d_water_balance_mm": w30.get("water_balance_mm") if w30.get("available") else None,
        "wx_30d_vpd_mean_kpa": w30.get("vpd_mean_kpa") if w30.get("available") else None,
        "wx_30d_soil_moisture_0_7cm": w30.get("soil_moisture_0_7cm_mean") if w30.get("available") else None,
        "wx_30d_soil_temp_0_7cm_c": w30.get("soil_temp_0_7cm_mean_c") if w30.get("available") else None,
        "wx_90d_temp_mean_c": w90.get("temp_mean_c") if w90.get("available") else None,
        "wx_90d_precip_sum_mm": w90.get("precip_sum_mm") if w90.get("available") else None,
        "wx_90d_et0_sum_mm": w90.get("et0_sum_mm") if w90.get("available") else None,
        "wx_90d_water_balance_mm": w90.get("water_balance_mm") if w90.get("available") else None,
        "wx_90d_gdd_sum_c_days": w90.get("gdd_sum_c_days") if w90.get("available") else None,
        "wx_90d_heat_days_gt35c": w90.get("heat_stress_days_gt35c") if w90.get("available") else None,

        # Copernicus DEM GLO-30 Projected-UTM Terrain (30 m static)
        "ter_elevation_m": ter.get("elevation_m") if ter.get("available") else None,
        "ter_slope_deg": ter.get("slope_deg") if ter.get("available") else None,
        "ter_aspect_deg": ter.get("aspect_deg") if ter.get("available") else None,
        "ter_northness": ter.get("northness") if ter.get("available") else None,
        "ter_eastness": ter.get("eastness") if ter.get("available") else None,
        "ter_tri_m": ter.get("tri_m") if ter.get("available") else None,
        "ter_tpi_150m": ter.get("tpi_150m") if ter.get("available") else None,
        "ter_twi_mean": ter.get("twi_mean") if ter.get("available") else None,
        "ter_profile_curvature": ter.get("profile_curvature") if ter.get("available") else None,
        "ter_landform_class": ter.get("landform_class") if ter.get("available") else None,

        # Soil Targets — Source-Separated & Original Units Preserved
        "soil_shc_ph": targets.get("ph") if is_shc else None,
        "soil_shc_oc_pct": targets.get("oc_pct") if is_shc else None,
        "soil_shc_avail_n_kg_ha": targets.get("n_kg_ha") if is_shc else None,
        "soil_shc_avail_p_kg_ha": targets.get("p_kg_ha") if is_shc else None,
        "soil_shc_avail_k_kg_ha": targets.get("k_kg_ha") if is_shc else None,
        "soil_shc_ec_ds_m": targets.get("ec_ds_m") if is_shc else None,
        "soil_shc_s_ppm": targets.get("s_ppm") if is_shc else None,
        "soil_shc_zn_ppm": targets.get("zn_ppm") if is_shc else None,
        "soil_shc_fe_ppm": targets.get("fe_ppm") if is_shc else None,
        "soil_shc_cu_ppm": targets.get("cu_ppm") if is_shc else None,
        "soil_shc_mn_ppm": targets.get("mn_ppm") if is_shc else None,
        "soil_shc_b_ppm": targets.get("b_ppm") if is_shc else None,

        "soil_wosis_ph_h2o": targets.get("ph_h2o") if is_wosis else None,
        "soil_wosis_ph_h2o_method": targets.get("ph_h2o_method") if is_wosis else None,
        "soil_wosis_ph_cacl2": targets.get("ph_cacl2") if is_wosis else None,
        "soil_wosis_ph_kcl": targets.get("ph_kcl") if is_wosis else None,
        "soil_wosis_soc_g_kg": targets.get("soc_g_kg") if is_wosis else None,
        "soil_wosis_soc_method": targets.get("soc_method") if is_wosis else None,
        "soil_wosis_total_n_g_kg": targets.get("nitrogen_g_kg") if is_wosis else None,
        "soil_wosis_nitrogen_method": targets.get("nitrogen_method") if is_wosis else None,
        "soil_wosis_clay_pct": targets.get("clay_pct") if is_wosis else None,
        "soil_wosis_silt_pct": targets.get("silt_pct") if is_wosis else None,
        "soil_wosis_sand_pct": targets.get("sand_pct") if is_wosis else None,
        "soil_wosis_cec_cmol_kg": targets.get("cec_cmol_kg") if is_wosis else None,
        "soil_wosis_ec_sat_ds_m": targets.get("ec_sat_paste_ds_m") if is_wosis else None,
        "soil_wosis_ec_1_2_5_ds_m": targets.get("ec_1_2_5_ds_m") if is_wosis else None,
        "soil_wosis_bd_fine_kg_dm3": targets.get("bd_fine_oven_dry_kg_dm3") if is_wosis else None,
        "soil_wosis_wc33_vol_pct": targets.get("wc_33kpa_vol_pct") if is_wosis else None,
        "soil_wosis_wc1500_vol_pct": targets.get("wc_1500kpa_vol_pct") if is_wosis else None,
    }


def summarize_pilot_rows(flat_rows: list[dict[str, Any]], elapsed_sec: float) -> dict[str, Any]:
    """Compute exact aggregate completeness, exclusion, and target-availability counts."""
    n = len(flat_rows)
    tier_counts = Counter(r.get("completeness_tier") for r in flat_rows)
    source_counts = Counter(r.get("data_source") for r in flat_rows)
    mod_keys = (
        ("sentinel1_sar", "mod_sentinel1_sar"),
        ("sentinel2_optical", "mod_sentinel2_optical"),
        ("landsat_c2_l2", "mod_landsat_c2_l2"),
        ("weather_windows", "mod_weather_windows"),
        ("terrain_dem", "mod_terrain_dem"),
    )
    mod_stats = {}
    for label, col in mod_keys:
        avail = sum(1 for r in flat_rows if r.get(col))
        mod_stats[label] = {
            "available_count": avail,
            "missing_count": n - avail,
            "missing_pct": round(((n - avail) / n * 100.0), 2) if n else 0.0,
        }

    excl_counter: Counter[str] = Counter()
    for r in flat_rows:
        for reason in json.loads(r.get("exclusion_reasons_json") or "[]"):
            # Bucket detailed dynamic messages into canonical categories while keeping prefix
            if "predates_sentinel1" in reason:
                excl_counter["predates_sentinel1_launch"] += 1
            elif "predates_sentinel2" in reason:
                excl_counter["predates_sentinel2_launch"] += 1
            elif "predates_landsat8" in reason:
                excl_counter["predates_landsat8_launch"] += 1
            elif "future_sampling_date_rejected" in reason:
                excl_counter["future_sampling_date_rejected"] += 1
            elif "sampling_date_cycle_mismatch" in reason:
                excl_counter["sampling_date_cycle_mismatch"] += 1
            elif "sampling_cycle_unknown" in reason:
                excl_counter["sampling_cycle_unknown"] += 1
            elif "missing_sampling_date" in reason:
                excl_counter["missing_sampling_date"] += 1
            elif "imprecise_sampling_date_year_only" in reason:
                excl_counter["imprecise_sampling_date_year_only"] += 1
            elif "imprecise_or_missing_sampling_date" in reason:
                excl_counter["imprecise_or_missing_sampling_date"] += 1
            elif "cloud-masked" in reason or "masked/unreadable" in reason:
                excl_counter["cloud_or_qa_masked_in_lookback"] += 1
            elif "No clear S2" in reason or "No Landsat" in reason or "No S1" in reason:
                excl_counter["no_scenes_in_lookback_window"] += 1
            else:
                excl_counter[reason[:80]] += 1

    def _usable_cnt(col: str, require_eligible: bool = True, require_sat_or_wx: bool = False) -> int:
        cnt = 0
        for r in flat_rows:
            if r.get(col) is None:
                continue
            if require_eligible and not r.get("ml_eligible_flag"):
                continue
            if require_sat_or_wx and not (
                r.get("mod_sentinel2_optical") or r.get("mod_sentinel1_sar") or r.get("mod_landsat_c2_l2")
            ):
                continue
            cnt += 1
        return cnt

    target_cols = [
        ("shc_ph", "soil_shc_ph"),
        ("shc_oc_pct", "soil_shc_oc_pct"),
        ("shc_avail_n_kg_ha", "soil_shc_avail_n_kg_ha"),
        ("shc_avail_p_kg_ha", "soil_shc_avail_p_kg_ha"),
        ("shc_avail_k_kg_ha", "soil_shc_avail_k_kg_ha"),
        ("shc_ec_ds_m", "soil_shc_ec_ds_m"),
        ("shc_s_ppm", "soil_shc_s_ppm"),
        ("shc_zn_ppm", "soil_shc_zn_ppm"),
        ("shc_fe_ppm", "soil_shc_fe_ppm"),
        ("shc_cu_ppm", "soil_shc_cu_ppm"),
        ("shc_mn_ppm", "soil_shc_mn_ppm"),
        ("shc_b_ppm", "soil_shc_b_ppm"),
        ("wosis_ph_h2o", "soil_wosis_ph_h2o"),
        ("wosis_soc_g_kg", "soil_wosis_soc_g_kg"),
        ("wosis_total_n_g_kg", "soil_wosis_total_n_g_kg"),
        ("wosis_clay_pct", "soil_wosis_clay_pct"),
        ("wosis_cec_cmol_kg", "soil_wosis_cec_cmol_kg"),
    ]
    target_usable = {
        k: {
            "total_present": sum(1 for r in flat_rows if r.get(c) is not None),
            "eligible_present": _usable_cnt(c, require_eligible=True, require_sat_or_wx=False),
            "eligible_with_satellite": _usable_cnt(c, require_eligible=True, require_sat_or_wx=True),
        }
        for k, c in target_cols
    }

    future_weather_violations = 0
    future_sat_violations = 0
    for r in flat_rows:
        sd = r.get("sampling_date")
        if r.get("mod_weather_windows"):
            wx_latest = r.get("wx_latest_obs_date") or r.get("wx_90d_latest_obs_date") or r.get("wx_30d_latest_obs_date")
            if (sd and wx_latest and wx_latest > sd) or r.get("wx_temporal_validation_status") == "rejected_future_observation_detected":
                future_weather_violations += 1
        if sd:
            for acq_col in ("s1_acquisition_date", "s2_acquisition_date", "ls_acquisition_date"):
                acq = r.get(acq_col)
                if acq and acq > sd:
                    future_sat_violations += 1

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_locations": n,
        "elapsed_seconds": round(elapsed_sec, 2),
        "source_counts": dict(source_counts),
        "completeness_tiers": {
            "complete_all_modalities": tier_counts.get("complete_all_modalities", 0),
            "partial_modality_availability": tier_counts.get("partial_modality_availability", 0),
            "excluded_or_terrain_only_imprecise_or_pre_satellite": tier_counts.get(
                "excluded_or_terrain_only_imprecise_or_pre_satellite", 0
            ),
            "failed_all_external_modalities": tier_counts.get("failed_all_external_modalities", 0),
        },
        "unique_states_shc": len({r["state_name"] for r in flat_rows if r.get("state_name")}),
        "unique_spatial_blocks_10km": len({r["spatial_block_10km_id"] for r in flat_rows}),
        "unique_groups": len({r["profile_or_survey_group_id"] for r in flat_rows}),
        "future_sensor_acquisition_violations": future_sat_violations,
        "future_weather_observation_violations": future_weather_violations,
        "modality_availability": mod_stats,
        "exclusion_reasons": dict(excl_counter),
        "nutrient_specific_usable_counts": target_usable,
        "sensor_harmonization_note": SENSOR_HARMONIZATION_NOTE,
    }


async def run_resumable_pilot_batch(
    db: AsyncSession,
    *,
    checkpoint_jsonl: str | Path,
    flat_jsonl: str | Path,
    shc_target: int = 700,
    wosis_target: int = 300,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Run or resume the stratified up-to-1,000-location pilot with JSONL checkpointing."""
    t0 = time.monotonic()
    cp_path = Path(checkpoint_jsonl)
    flat_path = Path(flat_jsonl)
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    flat_path.parent.mkdir(parents=True, exist_ok=True)

    selection = await select_stratified_pilot_points(db, shc_target=shc_target, wosis_target=wosis_target)
    meta_by_uid = {f"{it['sample_type']}:{it['sample_id']}": it for it in selection}

    completed_flat: dict[str, dict[str, Any]] = {}
    if cp_path.exists():
        with cp_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    uid = row.get("sample_uid")
                    selected_item = meta_by_uid.get(uid)
                    if uid and selected_item is not None:
                        row = sanitize_flat_pilot_row(row)
                        if selected_item["sample_type"] == "shc_slusi_gps":
                            _, expected_precision = parse_shc_sampling_date(
                                selected_item.get("raw_date"),
                                selected_item.get("cycle_or_dataset"),
                            )
                        else:
                            _, expected_precision = parse_exact_sampling_date(
                                selected_item.get("raw_date")
                            )
                        if row.get("sampling_date_precision") != expected_precision:
                            continue
                        completed_flat[uid] = row
                except json.JSONDecodeError:
                    continue

    pending = [it for it in selection if f"{it['sample_type']}:{it['sample_id']}" not in completed_flat]
    if pending:
        s1_tok = _get_pc_sas_token()
        ls_tok = _get_landsat_sas_token()
        lock = threading.Lock()
        done_now = 0

        def _worker(it: dict[str, Any]) -> dict[str, Any]:
            uid = f"{it['sample_type']}:{it['sample_id']}"
            raw = _process_single_pilot_point(it, s1_tok, ls_tok)
            return flatten_pilot_record(raw, meta=meta_by_uid.get(uid))

        with cp_path.open("a", encoding="utf-8") as cp_fh:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {pool.submit(_worker, it): it for it in pending}
                for fut in as_completed(futs):
                    it = futs[fut]
                    uid = f"{it['sample_type']}:{it['sample_id']}"
                    try:
                        flat_row = fut.result()
                    except Exception as exc:
                        flat_row = flatten_pilot_record(
                            {
                                "sample_type": it["sample_type"],
                                "sample_id": it["sample_id"],
                                "region_info": it.get("region_info"),
                                "latitude": it["latitude"],
                                "longitude": it["longitude"],
                                "coordinate_valid": True,
                                "sampling_date": it.get("raw_date"),
                                "sampling_date_precision": "missing",
                                "spatial_uncertainty": it.get("spatial_uncertainty"),
                                "ml_eligible_flag": False,
                                "suitability_warnings": list(it.get("suitability_warnings") or []) + [f"worker_error:{exc}"],
                                "modality_availability": {"soil_lab": True},
                                "completeness_tier": "failed_all_external_modalities",
                                "source_provenance": it.get("source_provenance"),
                                "soil_targets": it.get("soil_targets") or {},
                                "sentinel1_sar": {"available": False, "excluded_reason": str(exc)},
                                "sentinel2_optical": {"available": False, "excluded_reason": str(exc)},
                                "landsat_c2_l2": {"available": False, "excluded_reason": str(exc)},
                                "weather_windows": {"available": False, "excluded_reason": str(exc), "windows": {}},
                                "terrain": {"available": False, "reason": str(exc)},
                            },
                            meta=it,
                        )
                    with lock:
                        completed_flat[uid] = flat_row
                        cp_fh.write(json.dumps(flat_row, default=str) + "\n")
                        done_now += 1
                        if done_now % 25 == 0:
                            cp_fh.flush()
            cp_fh.flush()

    ordered_rows = [
        completed_flat[f"{it['sample_type']}:{it['sample_id']}"]
        for it in selection
        if f"{it['sample_type']}:{it['sample_id']}" in completed_flat
    ]
    with flat_path.open("w", encoding="utf-8") as fh:
        for row in ordered_rows:
            fh.write(json.dumps(row, default=str) + "\n")
    with cp_path.open("w", encoding="utf-8") as cp_fh:
        for row in ordered_rows:
            cp_fh.write(json.dumps(row, default=str) + "\n")

    elapsed = time.monotonic() - t0
    summary = summarize_pilot_rows(ordered_rows, elapsed)
    summary["checkpoint_reused_records"] = len(ordered_rows) - len(pending)
    summary["extracted_this_run"] = len(pending)
    return summary
