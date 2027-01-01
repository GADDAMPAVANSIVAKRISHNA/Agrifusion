"""Training-compatible ERA5-Land weather adapter (34 approved predictors, Stage 2B).

Reproduces the authoritative Phase 5/7 GEE `ECMWF/ERA5_LAND/DAILY_AGGR` daily
conversion, FAO-56 Penman-Monteith ET0, multi-window (7/14/30/60/90d) aggregation,
and deterministic window-difference features without importing production web/API code.

Explicitly distinguishes:
- `legacy_research` mode: `[ref - (W - 1), ref]` inclusive (matches frozen Phase 5-7 training).
- `operational_strict` mode: requires `ref <= latest_verified_archive_date` (~5-7d lag) and
  never substitutes weather forecast rows. Unapproved for live serving until evaluated.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

from .validators import ReferenceDateMode

ERA5_ASSET_ID = "ECMWF/ERA5_LAND/DAILY_AGGR"
ERA5_BANDS: tuple[str, ...] = (
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "dewpoint_temperature_2m",
    "total_precipitation_sum",
    "surface_solar_radiation_downwards_sum",
    "surface_net_solar_radiation_sum",
    "surface_net_thermal_radiation_sum",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "u_component_of_wind_10m_max",
    "v_component_of_wind_10m_max",
    "surface_pressure",
    "soil_temperature_level_1",
    "soil_temperature_level_2",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
)

WEATHER_34_PREDICTORS: tuple[str, ...] = (
    "wx_14d_et0_sum_mm",
    "wx_14d_precip_sum_mm",
    "wx_14d_temp_mean_c",
    "wx_30d_et0_sum_mm",
    "wx_30d_gdd_sum_c_days",
    "wx_30d_precip_sum_mm",
    "wx_30d_rh_mean_pct",
    "wx_30d_soil_moisture_0_7cm",
    "wx_30d_soil_temp_0_7cm_c",
    "wx_30d_solar_rad_mean_mj_m2",
    "wx_30d_temp_mean_c",
    "wx_30d_vpd_mean_kpa",
    "wx_30d_water_balance_mm",
    "wx_30d_wind_max_mean_kmh",
    "wx_60d_et0_sum_mm",
    "wx_60d_precip_sum_mm",
    "wx_60d_temp_mean_c",
    "wx_60d_water_balance_mm",
    "wx_7d_precip_sum_mm",
    "wx_7d_temp_mean_c",
    "wx_90d_et0_sum_mm",
    "wx_90d_gdd_sum_c_days",
    "wx_90d_heat_days_gt35c",
    "wx_90d_precip_sum_mm",
    "wx_90d_soil_moisture_28_100cm",
    "wx_90d_soil_moisture_7_28cm",
    "wx_90d_temp_mean_c",
    "wx_90d_water_balance_mm",
    "wx_et0_30d_minus_90d_mm",
    "wx_precip_30d_minus_90d_mm",
    "wx_precip_7d_minus_30d_mm",
    "wx_temp_30d_minus_90d_c",
    "wx_temp_7d_minus_30d_c",
    "wx_water_balance_30d_minus_90d_mm",
)

DEFAULT_GDD_BASE_C = 10.0
HEAT_STRESS_THRESHOLD_C = 35.0
WEATHER_WINDOWS: tuple[int, ...] = (7, 14, 30, 60, 90)


def saturation_vapor_pressure_kpa(temp_c: float) -> float:
    """Tetens formula for saturation vapor pressure e_s(T) in kPa."""
    return 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))


def compute_daily_gdd(t_max_c: float | None, t_min_c: float | None, base_c: float = DEFAULT_GDD_BASE_C) -> float | None:
    if t_max_c is None or t_min_c is None:
        return None
    return max(0.0, (float(t_max_c) + float(t_min_c)) / 2.0 - base_c)


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_mean(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(sum(clean) / len(clean), 3) if clean else None


def _safe_sum(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(sum(clean), 2) if clean else None


def _diff(a: Any, b: Any) -> float | None:
    fa, fb = _finite(a), _finite(b)
    if fa is None or fb is None:
        return None
    return round(fa - fb, 6)


def era5_gee_day_to_record(props: dict[str, Any]) -> dict[str, Any] | None:
    """Convert raw GEE ECMWF/ERA5_LAND/DAILY_AGGR daily band dict to canonical daily record.

    Exact physical formulas match Phase 5/7 authoritative `_era5_day_to_record`:
    - `rn_mj = (surface_net_solar_radiation_sum + surface_net_thermal_radiation_sum) / 1e6`
      (fallback `0.55 * rs_mj` if net bands unavailable)
    - `u2 = hypot(u10, v10) * 0.748`
    - `gamma = 0.000665 * (surface_pressure / 1000.0)`
    - `et0 = max(0, (0.408 * delta * rn_mj + gamma * (900 / (t_mean + 273)) * u2 * vpd) / (delta + gamma * (1 + 0.34 * u2)))`
    """
    d_str = props.get("d")
    t_k = _finite(props.get("temperature_2m"))
    if not d_str or t_k is None:
        return None

    t_mean = t_k - 273.15
    t_max = (_finite(props.get("temperature_2m_max")) if props.get("temperature_2m_max") is not None else t_k) - 273.15
    t_min = (_finite(props.get("temperature_2m_min")) if props.get("temperature_2m_min") is not None else t_k) - 273.15
    td_k = _finite(props.get("dewpoint_temperature_2m"))
    td_c = (td_k - 273.15) if td_k is not None else (t_min - 2.0)

    es_mean = 0.5 * (saturation_vapor_pressure_kpa(t_max) + saturation_vapor_pressure_kpa(t_min))
    ea = saturation_vapor_pressure_kpa(td_c)
    rh = max(1.0, min(100.0, 100.0 * (ea / max(es_mean, 1e-6))))
    vpd = max(0.0, es_mean - ea)

    rs_j = _finite(props.get("surface_solar_radiation_downwards_sum")) or 0.0
    rs_mj = max(0.0, rs_j / 1e6)
    rns_j = _finite(props.get("surface_net_solar_radiation_sum"))
    rnl_j = _finite(props.get("surface_net_thermal_radiation_sum"))
    rn_mj = ((rns_j + rnl_j) / 1e6) if (rns_j is not None and rnl_j is not None) else (0.55 * rs_mj)

    u = _finite(props.get("u_component_of_wind_10m")) or 0.0
    v = _finite(props.get("v_component_of_wind_10m")) or 0.0
    u10 = math.hypot(u, v)
    u2 = u10 * 0.748
    umax = _finite(props.get("u_component_of_wind_10m_max"))
    vmax = _finite(props.get("v_component_of_wind_10m_max"))
    umax = u if umax is None else umax
    vmax = v if vmax is None else vmax
    wind_max_kmh = round(max(math.hypot(umax, vmax), u10) * 3.6, 3)

    p_kpa = (_finite(props.get("surface_pressure")) or 101325.0) / 1000.0
    gamma = 0.000665 * p_kpa
    es_t = saturation_vapor_pressure_kpa(t_mean)
    delta = (4098.0 * es_t) / ((t_mean + 237.3) ** 2)
    denom = delta + gamma * (1.0 + 0.34 * u2)
    et0 = (0.408 * delta * rn_mj + gamma * (900.0 / (t_mean + 273.0)) * u2 * vpd) / max(denom, 1e-6)
    et0 = round(max(0.0, et0), 4)

    precip_m = _finite(props.get("total_precipitation_sum")) or 0.0
    precip_mm = round(max(0.0, precip_m * 1000.0), 4)

    st1 = _finite(props.get("soil_temperature_level_1"))
    st2 = _finite(props.get("soil_temperature_level_2"))
    sm1 = _finite(props.get("volumetric_soil_water_layer_1"))
    sm2 = _finite(props.get("volumetric_soil_water_layer_2"))
    sm3 = _finite(props.get("volumetric_soil_water_layer_3"))

    return {
        "date": str(d_str)[:10],
        "temperature_2m_mean": round(t_mean, 4),
        "temperature_2m_max": round(t_max, 4),
        "temperature_2m_min": round(t_min, 4),
        "precipitation_sum": precip_mm,
        "et0_fao_mm": et0,
        "shortwave_radiation_sum": round(rs_mj, 4),
        "wind_speed_10m_max": wind_max_kmh,
        "relative_humidity_mean": round(rh, 3),
        "vapor_pressure_deficit": round(vpd, 4),
        "soil_temperature_0_7cm": round(st1 - 273.15, 4) if st1 is not None else None,
        "soil_temperature_7_28cm": round(st2 - 273.15, 4) if st2 is not None else None,
        "soil_moisture_0_7cm": round(sm1, 5) if sm1 is not None else None,
        "soil_moisture_7_28cm": round(sm2, 5) if sm2 is not None else None,
        "soil_moisture_28_100cm": round(sm3, 5) if sm3 is not None else None,
        "is_forecast": False,
    }


def aggregate_window(
    daily_records: list[dict[str, Any]],
    reference_date: date,
    window_days: int,
    *,
    mode: ReferenceDateMode = ReferenceDateMode.LEGACY_RESEARCH,
    gdd_base_c: float = DEFAULT_GDD_BASE_C,
    today: date | None = None,
) -> dict[str, Any]:
    """Aggregate daily ERA5-Land records over window strictly excluding future/forecast rows.

    - `legacy_research`: `[ref - (W - 1), ref]` inclusive (matches frozen Phase 5-7 training).
    - `operational_strict`: `[ref - W, ref - 1]` strictly completed days prior to `ref` (unapproved).
    """
    today_d = today or date.today()
    if mode == ReferenceDateMode.OPERATIONAL_STRICT:
        end_d = reference_date - timedelta(days=1)
        start_d = reference_date - timedelta(days=window_days)
    else:
        end_d = reference_date
        start_d = reference_date - timedelta(days=window_days - 1)

    sliced: list[dict[str, Any]] = []
    sliced_dates: list[date] = []
    future_excluded = 0

    for r in daily_records:
        raw_d = r.get("date")
        if not raw_d:
            continue
        d = raw_d if isinstance(raw_d, date) else date.fromisoformat(str(raw_d)[:10])
        if r.get("is_forecast") is True or d > today_d or d > reference_date or d > end_d:
            if d > end_d or d > today_d or r.get("is_forecast") is True:
                future_excluded += 1
            continue
        if start_d <= d <= end_d:
            sliced.append(r)
            sliced_dates.append(d)

    if not sliced:
        return {
            "window_days": window_days,
            "mode": mode.value,
            "window_start_date": start_d.isoformat(),
            "window_end_date": end_d.isoformat(),
            "earliest_obs_date": None,
            "latest_obs_date": None,
            "available": False,
            "valid_obs_count": 0,
            "expected_obs_count": window_days,
            "coverage_pct": 0.0,
            "missing_days": window_days,
            "future_obs_excluded_count": future_excluded,
        }

    t_means = [r.get("temperature_2m_mean") for r in sliced]
    t_mins = [r.get("temperature_2m_min") for r in sliced]
    t_maxs = [r.get("temperature_2m_max") for r in sliced]
    precips = [r.get("precipitation_sum") for r in sliced]
    et0s = [r.get("et0_fao_mm") for r in sliced]
    rhs = [r.get("relative_humidity_mean") for r in sliced]
    winds = [r.get("wind_speed_10m_max") for r in sliced]
    rads = [r.get("shortwave_radiation_sum") for r in sliced]
    vpds = [r.get("vapor_pressure_deficit") for r in sliced]
    sm_top = [r.get("soil_moisture_0_7cm") for r in sliced]
    sm_mid = [r.get("soil_moisture_7_28cm") for r in sliced]
    sm_deep = [r.get("soil_moisture_28_100cm") for r in sliced]
    st_top = [r.get("soil_temperature_0_7cm") for r in sliced]
    gdds = [compute_daily_gdd(r.get("temperature_2m_max"), r.get("temperature_2m_min"), base_c=gdd_base_c) for r in sliced]

    p_sum = _safe_sum(precips)
    e_sum = _safe_sum(et0s)
    wb = round(p_sum - e_sum, 2) if p_sum is not None and e_sum is not None else None
    heat_35 = sum(1 for tx in t_maxs if tx is not None and float(tx) > HEAT_STRESS_THRESHOLD_C)

    vpd_mean = _safe_mean(vpds)
    if vpd_mean is None:
        tm = _safe_mean(t_means)
        rm = _safe_mean(rhs)
        if tm is not None and rm is not None:
            es = saturation_vapor_pressure_kpa(tm)
            vpd_mean = round(max(0.0, es - es * max(0.0, min(100.0, rm)) / 100.0), 3)

    valid_cnt = len(sliced)
    return {
        "window_days": window_days,
        "mode": mode.value,
        "window_start_date": start_d.isoformat(),
        "window_end_date": end_d.isoformat(),
        "earliest_obs_date": min(sliced_dates).isoformat(),
        "latest_obs_date": max(sliced_dates).isoformat(),
        "available": True,
        "valid_obs_count": valid_cnt,
        "expected_obs_count": window_days,
        "coverage_pct": round((valid_cnt / window_days) * 100.0, 2) if window_days > 0 else 0.0,
        "missing_days": max(0, window_days - valid_cnt),
        "future_obs_excluded_count": future_excluded,
        "temp_mean_c": _safe_mean(t_means),
        "precip_sum_mm": p_sum,
        "et0_sum_mm": e_sum,
        "water_balance_mm": wb,
        "vpd_mean_kpa": vpd_mean,
        "soil_moisture_0_7cm_mean": _safe_mean(sm_top),
        "soil_moisture_7_28cm_mean": _safe_mean(sm_mid),
        "soil_moisture_28_100cm_mean": _safe_mean(sm_deep),
        "soil_temp_0_7cm_mean_c": _safe_mean(st_top),
        "gdd_sum_c_days": _safe_sum(gdds),
        "rh_mean_pct": _safe_mean(rhs),
        "solar_radiation_mean_mj_m2": _safe_mean(rads),
        "wind_speed_max_mean_kmh": _safe_mean(winds),
        "heat_stress_days_gt35c": heat_35,
    }


def build_weather_34_features(
    daily_records: list[dict[str, Any]],
    reference_date: date | str,
    *,
    mode: ReferenceDateMode = ReferenceDateMode.LEGACY_RESEARCH,
    source_name: str = "gee_ecmwf_era5_land_daily_aggr",
    rpc_ok: bool = True,
    ocean_masked: bool = False,
    today: date | None = None,
) -> dict[str, Any]:
    """Assemble all 34 approved weather predictors + separate provenance metadata."""
    ref_d = date.fromisoformat(str(reference_date)[:10]) if not isinstance(reference_date, date) else reference_date
    wins = {
        k: aggregate_window(daily_records, ref_d, k, mode=mode, today=today)
        for k in WEATHER_WINDOWS
    }
    w7, w14, w30, w60, w90 = (wins[k] for k in WEATHER_WINDOWS)
    avail = any(w["available"] for w in wins.values())

    if avail:
        reason = "available"
    elif ocean_masked:
        reason = "era5_land_ocean_masked_gt25km_offshore"
    elif not rpc_ok:
        reason = "era5_land_rpc_error"
    else:
        reason = "era5_land_empty"

    base: dict[str, Any] = {
        "wx_7d_temp_mean_c": w7.get("temp_mean_c") if w7["available"] else None,
        "wx_7d_precip_sum_mm": w7.get("precip_sum_mm") if w7["available"] else None,
        "wx_14d_temp_mean_c": w14.get("temp_mean_c") if w14["available"] else None,
        "wx_14d_precip_sum_mm": w14.get("precip_sum_mm") if w14["available"] else None,
        "wx_14d_et0_sum_mm": w14.get("et0_sum_mm") if w14["available"] else None,
        "wx_30d_temp_mean_c": w30.get("temp_mean_c") if w30["available"] else None,
        "wx_30d_precip_sum_mm": w30.get("precip_sum_mm") if w30["available"] else None,
        "wx_30d_et0_sum_mm": w30.get("et0_sum_mm") if w30["available"] else None,
        "wx_30d_water_balance_mm": w30.get("water_balance_mm") if w30["available"] else None,
        "wx_30d_vpd_mean_kpa": w30.get("vpd_mean_kpa") if w30["available"] else None,
        "wx_30d_soil_moisture_0_7cm": w30.get("soil_moisture_0_7cm_mean") if w30["available"] else None,
        "wx_30d_soil_temp_0_7cm_c": w30.get("soil_temp_0_7cm_mean_c") if w30["available"] else None,
        "wx_30d_gdd_sum_c_days": w30.get("gdd_sum_c_days") if w30["available"] else None,
        "wx_30d_rh_mean_pct": w30.get("rh_mean_pct") if w30["available"] else None,
        "wx_30d_solar_rad_mean_mj_m2": w30.get("solar_radiation_mean_mj_m2") if w30["available"] else None,
        "wx_30d_wind_max_mean_kmh": w30.get("wind_speed_max_mean_kmh") if w30["available"] else None,
        "wx_60d_temp_mean_c": w60.get("temp_mean_c") if w60["available"] else None,
        "wx_60d_precip_sum_mm": w60.get("precip_sum_mm") if w60["available"] else None,
        "wx_60d_et0_sum_mm": w60.get("et0_sum_mm") if w60["available"] else None,
        "wx_60d_water_balance_mm": w60.get("water_balance_mm") if w60["available"] else None,
        "wx_90d_temp_mean_c": w90.get("temp_mean_c") if w90["available"] else None,
        "wx_90d_precip_sum_mm": w90.get("precip_sum_mm") if w90["available"] else None,
        "wx_90d_et0_sum_mm": w90.get("et0_sum_mm") if w90["available"] else None,
        "wx_90d_water_balance_mm": w90.get("water_balance_mm") if w90["available"] else None,
        "wx_90d_gdd_sum_c_days": w90.get("gdd_sum_c_days") if w90["available"] else None,
        "wx_90d_heat_days_gt35c": w90.get("heat_stress_days_gt35c") if w90["available"] else 0,
        "wx_90d_soil_moisture_7_28cm": w90.get("soil_moisture_7_28cm_mean") if w90["available"] else None,
        "wx_90d_soil_moisture_28_100cm": w90.get("soil_moisture_28_100cm_mean") if w90["available"] else None,
    }
    diffs = {
        "wx_temp_7d_minus_30d_c": _diff(base["wx_7d_temp_mean_c"], base["wx_30d_temp_mean_c"]),
        "wx_temp_30d_minus_90d_c": _diff(base["wx_30d_temp_mean_c"], base["wx_90d_temp_mean_c"]),
        "wx_precip_7d_minus_30d_mm": _diff(base["wx_7d_precip_sum_mm"], base["wx_30d_precip_sum_mm"]),
        "wx_precip_30d_minus_90d_mm": _diff(base["wx_30d_precip_sum_mm"], base["wx_90d_precip_sum_mm"]),
        "wx_et0_30d_minus_90d_mm": _diff(base["wx_30d_et0_sum_mm"], base["wx_90d_et0_sum_mm"]),
        "wx_water_balance_30d_minus_90d_mm": _diff(base["wx_30d_water_balance_mm"], base["wx_90d_water_balance_mm"]),
    }

    earliest_all = [w["earliest_obs_date"] for w in wins.values() if w["earliest_obs_date"]]
    latest_all = [w["latest_obs_date"] for w in wins.values() if w["latest_obs_date"]]
    metadata = {
        "mod_weather_windows": avail,
        "wx_source": source_name,
        "wx_reference_date": ref_d.isoformat(),
        "wx_mode": mode.value,
        "wx_earliest_obs_date": min(earliest_all) if earliest_all else None,
        "wx_latest_obs_date": max(latest_all) if latest_all else None,
        "wx_30d_valid_obs_count": w30["valid_obs_count"],
        "wx_30d_expected_obs_count": w30["expected_obs_count"],
        "wx_30d_coverage_pct": w30["coverage_pct"],
        "wx_90d_valid_obs_count": w90["valid_obs_count"],
        "wx_90d_expected_obs_count": w90["expected_obs_count"],
        "wx_90d_coverage_pct": w90["coverage_pct"],
        "wx_future_obs_excluded_count": max(w["future_obs_excluded_count"] for w in wins.values()),
        "wx_status_or_reason": reason,
        "operational_serving_approved": False,
    }
    return {"predictors": {**base, **diffs}, "metadata": metadata}


def compute_fao56_et0_bias_diagnostic(
    gee_rows: list[dict[str, Any]],
    om_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare paired GEE ERA5-Land daily records vs Open-Meteo archive records without offsets."""
    om_by_date = {str(r["date"])[:10]: r for r in om_rows if r.get("date")}
    diffs_et0: list[float] = []
    diffs_t: list[float] = []
    diffs_p: list[float] = []
    diffs_rad: list[float] = []
    diffs_vpd: list[float] = []
    diffs_rh: list[float] = []
    diffs_wind: list[float] = []
    diffs_sm1: list[float] = []

    for g in gee_rows:
        d = str(g.get("date") or "")[:10]
        if d not in om_by_date:
            continue
        o = om_by_date[d]
        pairs = [
            (diffs_et0, g.get("et0_fao_mm"), o.get("et0_fao_mm")),
            (diffs_t, g.get("temperature_2m_mean"), o.get("temperature_2m_mean")),
            (diffs_p, g.get("precipitation_sum"), o.get("precipitation_sum")),
            (diffs_rad, g.get("shortwave_radiation_sum"), o.get("shortwave_radiation_sum")),
            (diffs_vpd, g.get("vapor_pressure_deficit"), o.get("vapor_pressure_deficit")),
            (diffs_rh, g.get("relative_humidity_mean"), o.get("relative_humidity_mean")),
            (diffs_wind, g.get("wind_speed_10m_max"), o.get("wind_speed_10m_max")),
            (diffs_sm1, g.get("soil_moisture_0_7cm"), o.get("soil_moisture_0_7cm")),
        ]
        for bucket, gv, ov in pairs:
            fg, fo = _finite(gv), _finite(ov)
            if fg is not None and fo is not None:
                bucket.append(fo - fg)  # Open-Meteo minus GEE

    def _stat(vals: list[float]) -> dict[str, float | int | None]:
        if not vals:
            return {"n": 0, "bias_om_minus_gee": None, "mae": None, "rmse": None}
        n = len(vals)
        bias = sum(vals) / n
        mae = sum(abs(x) for x in vals) / n
        rmse = math.sqrt(sum(x * x for x in vals) / n)
        return {"n": n, "bias_om_minus_gee": round(bias, 4), "mae": round(mae, 4), "rmse": round(rmse, 4)}

    return {
        "et0_fao_mm_per_day": _stat(diffs_et0),
        "temperature_2m_mean_c": _stat(diffs_t),
        "precipitation_sum_mm": _stat(diffs_p),
        "shortwave_radiation_mj_m2": _stat(diffs_rad),
        "vpd_kpa": _stat(diffs_vpd),
        "relative_humidity_pct": _stat(diffs_rh),
        "wind_speed_max_kmh": _stat(diffs_wind),
        "soil_moisture_0_7cm": _stat(diffs_sm1),
    }
