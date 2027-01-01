"""Historical Weather Feature Extraction (ERA5-Land / Open-Meteo Archive, CHIRPS spec).

Strictly separates historical reanalysis observations (`obs_date <= reference_date`,
never mixing future weather forecasts) and aggregates multi-day windows
(`7, 14, 30, 60, 90` days) prior to a field prediction or soil sampling date.

All variables carry explicit units, missing-day counts, and regional spatial resolution
metadata (~11 km ERA5-Land) so models and UIs never mistake coarse reanalysis for
in-field weather station measurements.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.request
from datetime import date, timedelta
from typing import Any

import httpx

DEFAULT_WEATHER_WINDOWS = (7, 14, 30, 60, 90)
DEFAULT_GDD_BASE_C = 10.0
HEAT_STRESS_THRESHOLD_C = 35.0
SEVERE_HEAT_THRESHOLD_C = 40.0
COLD_EXPOSURE_THRESHOLD_C = 10.0
FROST_THRESHOLD_C = 0.0

WEATHER_SOURCE_SPECS: dict[str, dict[str, Any]] = {
    "open_meteo_era5_land_archive": {
        "name": "Open-Meteo Historical Weather API (ERA5-Land / ERA5)",
        "provider": "Open-Meteo / Copernicus Climate Change Service (C3S)",
        "licence": "CC-BY-4.0 (Non-commercial / Academic free access)",
        "temporal_coverage": "1940-01-01 to present (~5-day reanalysis lag)",
        "spatial_resolution": "0.1 deg (~11.1 km) ERA5-Land / 0.25 deg ERA5",
        "is_station_measured": False,
        "soil_depths_cm": ["0-7", "7-28", "28-100"],
    },
    "gee_era5_land_daily_aggr": {
        "name": "Google Earth Engine ECMWF/ERA5_LAND/DAILY_AGGR",
        "provider": "Copernicus C3S / ECMWF via Google Earth Engine (agrifusion-513805)",
        "licence": "Copernicus C3S Open License",
        "temporal_coverage": "1950-01-02 to present (~5-7 day lag)",
        "spatial_resolution": "11,132 m (~0.1 deg)",
        "is_station_measured": False,
        "soil_depths_cm": ["0-7", "7-28", "28-100", "100-289"],
    },
    "gee_chirps_daily": {
        "name": "Google Earth Engine UCSB-CHG/CHIRPS/DAILY",
        "provider": "UCSB Climate Hazards Group via GEE",
        "licence": "Public Domain",
        "temporal_coverage": "1981-01-01 to present (~4-6 week final product lag)",
        "spatial_resolution": "5,566 m (0.05 deg)",
        "variables": ["precipitation_mm"],
        "is_station_measured": False,
    },
}

# In-process spatial-temporal cache keyed by ~11 km grid cell (0.1 deg) & date span
_ARCHIVE_CACHE: dict[tuple[float, float, str, str, str], dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()


def compute_daily_gdd(
    t_max_c: float | None,
    t_min_c: float | None,
    base_c: float = DEFAULT_GDD_BASE_C,
) -> float | None:
    """Standard Growing Degree Days: max(0, (Tmax + Tmin) / 2 - Tbase)."""
    if t_max_c is None or t_min_c is None:
        return None
    return max(0.0, (float(t_max_c) + float(t_min_c)) / 2.0 - base_c)


def compute_saturation_vapor_pressure_kpa(temp_c: float) -> float:
    """Tetens formula for saturation vapor pressure e_s(T) in kPa."""
    return 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))


def compute_vpd_kpa(temp_mean_c: float | None, rh_pct: float | None) -> float | None:
    """Compute Vapor Pressure Deficit (kPa) from air temperature (C) and RH (%)."""
    if temp_mean_c is None or rh_pct is None:
        return None
    es = compute_saturation_vapor_pressure_kpa(float(temp_mean_c))
    ea = es * max(0.0, min(100.0, float(rh_pct))) / 100.0
    return round(max(0.0, es - ea), 3)


def _safe_mean(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 3)


def _safe_sum(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return round(sum(clean), 2)


def _safe_min(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(min(clean), 2) if clean else None


def _safe_max(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(max(clean), 2) if clean else None


def aggregate_weather_window(
    records: list[dict[str, Any]],
    reference_date: date,
    window_days: int,
    *,
    gdd_base_c: float = DEFAULT_GDD_BASE_C,
    source_name: str = "open_meteo_era5_land_archive",
) -> dict[str, Any]:
    """Aggregate historical weather strictly for [ref_date - window_days + 1, ref_date].

    Excludes any future observations (`obs_date > reference_date`) and any forecast rows
    (`is_forecast=True` or `obs_date > date.today()`).
    Retains explicit start/end bounds, observed earliest/latest dates, counts, coverage %,
    and temporal validation status for leakage audits.
    """
    start_d = reference_date - timedelta(days=window_days - 1)
    today_d = date.today()
    sliced = []
    sliced_dates: list[date] = []
    future_excluded_count = 0
    for r in records:
        d = r["date"] if isinstance(r["date"], date) else date.fromisoformat(str(r["date"]))
        if r.get("is_forecast") is True or d > today_d or d > reference_date:
            future_excluded_count += 1
            continue
        if start_d <= d <= reference_date:
            sliced.append(r)
            sliced_dates.append(d)

    if not sliced:
        return {
            "window_days": window_days,
            "period_start": start_d.isoformat(),
            "period_end": reference_date.isoformat(),
            "window_start_date": start_d.isoformat(),
            "window_end_date": reference_date.isoformat(),
            "earliest_obs_date": None,
            "latest_obs_date": None,
            "available": False,
            "coverage_days": 0,
            "valid_obs_count": 0,
            "expected_days": window_days,
            "expected_obs_count": window_days,
            "coverage_pct": 0.0,
            "missing_days": window_days,
            "weather_source": source_name,
            "reference_date": reference_date.isoformat(),
            "future_obs_excluded_count": future_excluded_count,
            "temporal_validation_status": "unavailable_no_historical_observations",
            "reason": f"No historical observations in [{start_d}, {reference_date}]",
        }

    earliest_d = min(sliced_dates)
    latest_d = max(sliced_dates)
    valid_cnt = len(sliced)
    cov_pct = round((valid_cnt / window_days) * 100.0, 2) if window_days > 0 else 0.0
    temp_status = (
        "rejected_future_observation_detected"
        if latest_d > reference_date or latest_d > today_d
        else "valid_strict_cutoff_le_ref"
    )

    t_means = [r.get("temperature_2m_mean") for r in sliced]
    t_mins = [r.get("temperature_2m_min") for r in sliced]
    t_maxs = [r.get("temperature_2m_max") for r in sliced]
    precips = [r.get("precipitation_sum") for r in sliced]
    et0s = [r.get("et0_fao_mm") for r in sliced]
    rhs = [r.get("relative_humidity_mean") for r in sliced]
    winds = [r.get("wind_speed_10m_max") for r in sliced]
    rads = [r.get("shortwave_radiation_sum") for r in sliced]
    vpds = [r.get("vapor_pressure_deficit") for r in sliced]

    sm_top = [r.get("soil_moisture_0_7cm") if r.get("soil_moisture_0_7cm") is not None else r.get("soil_moisture_0_1cm") for r in sliced]
    sm_mid = [r.get("soil_moisture_7_28cm") if r.get("soil_moisture_7_28cm") is not None else r.get("soil_moisture_3_9cm") for r in sliced]
    sm_deep = [r.get("soil_moisture_28_100cm") if r.get("soil_moisture_28_100cm") is not None else r.get("soil_moisture_27_81cm") for r in sliced]
    st_top = [r.get("soil_temperature_0_7cm") if r.get("soil_temperature_0_7cm") is not None else r.get("soil_temperature_0cm") for r in sliced]
    st_mid = [r.get("soil_temperature_7_28cm") if r.get("soil_temperature_7_28cm") is not None else r.get("soil_temperature_6cm") for r in sliced]

    gdds = [
        compute_daily_gdd(r.get("temperature_2m_max"), r.get("temperature_2m_min"), base_c=gdd_base_c)
        for r in sliced
    ]

    p_sum = _safe_sum(precips)
    e_sum = _safe_sum(et0s)
    water_bal = round(p_sum - e_sum, 2) if p_sum is not None and e_sum is not None else None

    rain_days = sum(1 for p in precips if p is not None and float(p) >= 1.0)
    dry_days = sum(1 for p in precips if p is not None and float(p) < 1.0)
    heat_35 = sum(1 for tx in t_maxs if tx is not None and float(tx) > HEAT_STRESS_THRESHOLD_C)
    heat_40 = sum(1 for tx in t_maxs if tx is not None and float(tx) > SEVERE_HEAT_THRESHOLD_C)
    cold_10 = sum(1 for tn in t_mins if tn is not None and float(tn) < COLD_EXPOSURE_THRESHOLD_C)
    frost_0 = sum(1 for tn in t_mins if tn is not None and float(tn) < FROST_THRESHOLD_C)

    # Fallback VPD estimate if hourly/daily VPD missing but mean temp + RH present
    vpd_mean = _safe_mean(vpds)
    if vpd_mean is None:
        vpd_mean = compute_vpd_kpa(_safe_mean(t_means), _safe_mean(rhs))

    return {
        "window_days": window_days,
        "period_start": start_d.isoformat(),
        "period_end": reference_date.isoformat(),
        "window_start_date": start_d.isoformat(),
        "window_end_date": reference_date.isoformat(),
        "earliest_obs_date": earliest_d.isoformat(),
        "latest_obs_date": latest_d.isoformat(),
        "available": True,
        "coverage_days": valid_cnt,
        "valid_obs_count": valid_cnt,
        "expected_days": window_days,
        "expected_obs_count": window_days,
        "coverage_pct": cov_pct,
        "missing_days": max(0, window_days - valid_cnt),
        "weather_source": source_name,
        "reference_date": reference_date.isoformat(),
        "future_obs_excluded_count": future_excluded_count,
        "temporal_validation_status": temp_status,
        "temp_mean_c": _safe_mean(t_means),
        "temp_min_c": _safe_min(t_mins),
        "temp_max_c": _safe_max(t_maxs),
        "precip_sum_mm": p_sum,
        "rain_days": rain_days,
        "dry_days": dry_days,
        "rh_mean_pct": _safe_mean(rhs),
        "wind_speed_max_mean_kmh": _safe_mean(winds),
        "solar_radiation_sum_mj_m2": _safe_sum(rads),
        "solar_radiation_mean_mj_m2": _safe_mean(rads),
        "et0_sum_mm": e_sum,
        "water_balance_mm": water_bal,
        "vpd_mean_kpa": vpd_mean,
        "vpd_max_kpa": _safe_max(vpds),
        "gdd_sum_c_days": _safe_sum(gdds),
        "gdd_base_temp_c": gdd_base_c,
        "soil_temp_0_7cm_mean_c": _safe_mean(st_top),
        "soil_temp_7_28cm_mean_c": _safe_mean(st_mid),
        "soil_moisture_0_7cm_mean": _safe_mean(sm_top),
        "soil_moisture_7_28cm_mean": _safe_mean(sm_mid),
        "soil_moisture_28_100cm_mean": _safe_mean(sm_deep),
        "heat_stress_days_gt35c": heat_35,
        "severe_heat_days_gt40c": heat_40,
        "cold_exposure_days_lt10c": cold_10,
        "frost_days_lt0c": frost_0,
    }


def compute_multi_window_features(
    records: list[dict[str, Any]],
    reference_date: date,
    windows: tuple[int, ...] = DEFAULT_WEATHER_WINDOWS,
    *,
    source_name: str = "open_meteo_era5_land_archive",
) -> dict[str, Any]:
    """Compute 7, 14, 30, 60, and 90 day historical weather windows before reference_date."""
    out_windows = {
        f"{w}d": aggregate_weather_window(records, reference_date, w, source_name=source_name)
        for w in windows
    }
    avail_wins = [w for w in out_windows.values() if w.get("available")]
    earliest_dates = [w["earliest_obs_date"] for w in avail_wins if w.get("earliest_obs_date")]
    latest_dates = [w["latest_obs_date"] for w in avail_wins if w.get("latest_obs_date")]
    max_future_excl = max((int(w.get("future_obs_excluded_count") or 0) for w in out_windows.values()), default=0)
    statuses = {w.get("temporal_validation_status") for w in out_windows.values() if w.get("temporal_validation_status")}
    if "rejected_future_observation_detected" in statuses:
        overall_status = "rejected_future_observation_detected"
    elif avail_wins and "valid_strict_cutoff_le_ref" in statuses:
        overall_status = "valid_strict_cutoff_le_ref"
    else:
        overall_status = "unavailable_no_historical_observations"

    return {
        "available": bool(avail_wins),
        "reference_date": reference_date.isoformat(),
        "source": source_name,
        "source_type": "reanalysis_estimate_not_station_measured",
        "spatial_resolution_km": 11.1,
        "earliest_obs_date": min(earliest_dates) if earliest_dates else None,
        "latest_obs_date": max(latest_dates) if latest_dates else None,
        "future_obs_excluded_count": max_future_excl,
        "temporal_validation_status": overall_status,
        "regional_disclaimer": (
            "ERA5-Land / Open-Meteo archive variables (~11 km grid) represent coarse regional "
            "reanalysis estimates, NOT in-situ farm weather station measurements or sub-field variation."
        ),
        "windows": out_windows,
    }


def fetch_historical_archive_daily_sync(
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
    tz_name: str = "Asia/Kolkata",
) -> list[dict[str, Any]]:
    """Fetch pure historical reanalysis daily + soil depth series from Open-Meteo Archive.

    Clamps `end_date` strictly to `yesterday` (`<= date.today() - 1`) so future forecasts
    can never contaminate historical weather training features.
    """
    yesterday = date.today() - timedelta(days=1)
    eff_end = min(end_date, yesterday)
    if eff_end < start_date or start_date < date(1940, 1, 1):
        return []

    cache_key = (
        round(lat, 1),
        round(lon, 1),
        start_date.isoformat(),
        eff_end.isoformat(),
        tz_name,
    )
    with _CACHE_LOCK:
        if cache_key in _ARCHIVE_CACHE:
            return _ARCHIVE_CACHE[cache_key]["rows"]

    daily_vars = ",".join([
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "et0_fao_evapotranspiration",
        "shortwave_radiation_sum",
        "wind_speed_10m_max",
        "relative_humidity_2m_mean",
        "vapour_pressure_deficit_max",
    ])
    hourly_vars = ",".join([
        "soil_temperature_0_to_7cm",
        "soil_temperature_7_to_28cm",
        "soil_moisture_0_to_7cm",
        "soil_moisture_7_to_28cm",
        "soil_moisture_28_to_100cm",
        "vapour_pressure_deficit",
    ])
    params = {
        "latitude": round(lat, 5),
        "longitude": round(lon, 5),
        "start_date": start_date.isoformat(),
        "end_date": eff_end.isoformat(),
        "daily": daily_vars,
        "hourly": hourly_vars,
        "timezone": tz_name,
    }

    data: dict[str, Any] | None = None
    for attempt in range(4):
        transport = httpx.HTTPTransport(local_address="0.0.0.0") if attempt % 2 == 1 else None
        try:
            with httpx.Client(timeout=25.0, transport=transport) as client:
                r = client.get("https://archive-api.open-meteo.com/v1/archive", params=params)
                if r.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
            break
        except httpx.ConnectError:
            time.sleep(0.5 * (attempt + 1))
            continue
        except Exception:
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
            return []

    if not data or "daily" not in data or not data["daily"].get("time"):
        return []

    hourly = data.get("hourly") or {}
    h_times = hourly.get("time") or []
    from collections import defaultdict

    h_acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    h_keys = (
        "soil_temperature_0_to_7cm",
        "soil_temperature_7_to_28cm",
        "soil_moisture_0_to_7cm",
        "soil_moisture_7_to_28cm",
        "soil_moisture_28_to_100cm",
        "vapour_pressure_deficit",
    )
    for idx_h, ts in enumerate(h_times):
        d_str = ts[:10]
        for hk in h_keys:
            arr = hourly.get(hk)
            if arr and idx_h < len(arr) and arr[idx_h] is not None:
                h_acc[d_str][hk].append(float(arr[idx_h]))

    daily = data["daily"]
    times = daily["time"]
    rows: list[dict[str, Any]] = []
    for i, d_str in enumerate(times):
        def _g(k: str) -> float | None:
            v = daily.get(k)
            return float(v[i]) if v and i < len(v) and v[i] is not None else None

        def _hm(k: str) -> float | None:
            vals = h_acc[d_str].get(k)
            return round(sum(vals) / len(vals), 4) if vals else None

        vpd_d = _hm("vapour_pressure_deficit")
        if vpd_d is None:
            vpd_d = _g("vapour_pressure_deficit_max")

        rows.append({
            "date": date.fromisoformat(d_str),
            "temperature_2m_mean": _g("temperature_2m_mean"),
            "temperature_2m_max": _g("temperature_2m_max"),
            "temperature_2m_min": _g("temperature_2m_min"),
            "precipitation_sum": _g("precipitation_sum"),
            "et0_fao_mm": _g("et0_fao_evapotranspiration"),
            "shortwave_radiation_sum": _g("shortwave_radiation_sum"),
            "wind_speed_10m_max": _g("wind_speed_10m_max"),
            "relative_humidity_mean": _g("relative_humidity_2m_mean"),
            "vapor_pressure_deficit": vpd_d,
            "soil_temperature_0_7cm": _hm("soil_temperature_0_to_7cm"),
            "soil_temperature_7_28cm": _hm("soil_temperature_7_to_28cm"),
            "soil_moisture_0_7cm": _hm("soil_moisture_0_to_7cm"),
            "soil_moisture_7_28cm": _hm("soil_moisture_7_to_28cm"),
            "soil_moisture_28_100cm": _hm("soil_moisture_28_to_100cm"),
            "is_forecast": False,
        })

    with _CACHE_LOCK:
        _ARCHIVE_CACHE[cache_key] = {"rows": rows, "cached_at": time.time()}
    return rows
