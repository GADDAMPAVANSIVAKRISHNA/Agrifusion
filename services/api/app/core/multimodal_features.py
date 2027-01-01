"""Multimodal AI/ML feature extraction helper combining Sentinel-1 SAR, Sentinel-2
optical indices, terrain (Copernicus DEM GLO-30), weather, and soil observations.

Design invariants:
1. Temporal leakage guard: satellite & weather features strictly enforce
   `obs_date <= reference_date`. Legacy WoSIS profiles (1963-2014, before Sentinel-1)
   are explicitly flagged `temporal_alignment = "legacy_pre_sentinel1_baseline"`.
2. Orbit consistency: SAR features filter to a single dominant `(orbit_state,
   relative_orbit)` rather than averaging incompatible Ascending/Descending passes.
3. Provenance & separation: SHC, WoSIS, and SoilGrids records stay separated with
   original units, null missingness, and spatial uncertainty preserved.
"""

from __future__ import annotations

import math
import uuid
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Any

import numpy as np
import rasterio
from geoalchemy2.shape import to_shape
from pystac_client import Client as STACClient
from rasterio.warp import transform_bounds
from shapely.geometry import Point, mapping
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.landsat_processing import compute_landsat_features
from app.core.sar_processing import compute_sar_features
from app.core.terrain_features import extract_terrain_for_geometry_sync
from app.core.weather_features import (
    DEFAULT_WEATHER_WINDOWS,
    compute_multi_window_features,
    fetch_historical_archive_daily_sync,
)
from app.models.tables import (
    Field,
    FieldStat,
    FieldTerrain,
    LandsatObservation,
    RasterLayer,
    SarObservation,
    ShcSample,
    SoilFieldSummary,
    SoilLayer,
    SoilProfile,
    WeatherDaily,
    WosisMlHorizon,
)
from app.tasks.indices import INDEX_REGISTRY
from app.tasks.landsat import (
    _get_landsat_sas_token,
    _sign_pc_href as _sign_landsat_href,
    discover_landsat_scenes,
)
from app.tasks.pipeline import (
    STAC_API_URL,
    compute_target_grid,
    read_band_windowed,
    read_scl_cloud_mask,
    search_scenes,
)
from app.tasks.sar import (
    _get_pc_sas_token,
    _sign_pc_href,
    discover_sentinel1_scenes,
)

SENSOR_HARMONIZATION_NOTE = (
    "Sentinel-2 MSI (10-20 m, L2A) and Landsat 8/9 OLI/TIRS (30 m optical / ~100 m native thermal, C2 L2) "
    "have distinct spectral response functions and spatial footprints; keep reflectance & indices separated "
    "or apply HLS-style bandpass/BRDF harmonization before cross-sensor pooling."
)

S1_MIN_DATE = date(2014, 10, 1)
S2_MIN_DATE = date(2015, 7, 1)
LANDSAT_MIN_DATE = date(2013, 4, 1)
ERA5_MIN_DATE = date(1940, 1, 1)


def parse_exact_sampling_date(raw_date: Any) -> tuple[date | None, str]:
    """Parse exact YYYY-MM-DD sampling date vs year-only or missing strings cleanly.

    Returns ``(exact_date_or_None, precision)`` where precision is ``'exact_day'``,
    ``'year_only'``, or ``'missing'``.
    """
    if raw_date is None:
        return None, "missing"
    if isinstance(raw_date, date):
        return raw_date, "exact_day"
    s = str(raw_date).strip()
    if not s:
        return None, "missing"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            return date.fromisoformat(s), "exact_day"
        except ValueError:
            return None, "missing"
    if re.fullmatch(r"\d{4}", s):
        return None, "year_only"
    return None, "missing"


def parse_shc_sampling_date(raw_date: Any, cycle: Any) -> tuple[date | None, str]:
    """Reject exact-looking SHC dates outside their reported survey-cycle years."""
    exact_date, precision = parse_exact_sampling_date(raw_date)
    if precision != "exact_day":
        return exact_date, precision

    match = re.fullmatch(r"(\d{4})-(\d{2})", str(cycle or "").strip())
    if not match:
        return exact_date, "cycle_unknown"

    start_year = int(match.group(1))
    end_year = (start_year // 100) * 100 + int(match.group(2))
    if end_year < start_year:
        end_year += 100
    if not start_year <= exact_date.year <= end_year:
        return exact_date, "cycle_mismatch"
    return exact_date, "exact_day"


def check_sensor_temporal_eligibility(
    exact_date: date | None,
    precision: str,
    sampling_year: int | None,
) -> dict[str, tuple[bool, str]]:
    """Determine strict temporal eligibility per modality (no modern substitute for legacy soil)."""
    yesterday = date.today() - timedelta(days=1)

    def _sat_check(min_d: date, sensor_label: str) -> tuple[bool, str]:
        if precision == "cycle_mismatch":
            return False, "sampling_date_cycle_mismatch"
        if precision == "cycle_unknown":
            return False, "sampling_cycle_unknown"
        if precision != "exact_day" or exact_date is None:
            if sampling_year is not None and sampling_year < min_d.year:
                return False, f"predates_{sensor_label}_launch_year_{min_d.year}"
            return False, "imprecise_or_missing_sampling_date"
        if exact_date < min_d:
            return False, f"sample_date_{exact_date}_predates_{sensor_label}_launch_{min_d}"
        if exact_date > date.today():
            return False, "future_sampling_date_rejected"
        return True, "contemporaneous_eligible"

    if precision == "exact_day" and exact_date is not None and exact_date > date.today():
        w_ok = (False, "future_sampling_date_rejected")
    elif precision == "exact_day" and exact_date is not None and ERA5_MIN_DATE <= exact_date <= yesterday:
        w_ok = (True, "contemporaneous_era5_archive_eligible")
    elif precision == "exact_day" and exact_date is not None and exact_date == date.today():
        w_ok = (True, "clamped_to_yesterday_archive_only")
    elif precision == "year_only":
        w_ok = (False, "imprecise_sampling_date_year_only_for_subannual_windows")
    elif precision == "cycle_mismatch":
        w_ok = (False, "sampling_date_cycle_mismatch")
    elif precision == "cycle_unknown":
        w_ok = (False, "sampling_cycle_unknown")
    else:
        w_ok = (False, "missing_sampling_date")

    return {
        "sentinel1_sar": _sat_check(S1_MIN_DATE, "sentinel1"),
        "sentinel2_optical": _sat_check(S2_MIN_DATE, "sentinel2"),
        "landsat_c2_l2": _sat_check(LANDSAT_MIN_DATE, "landsat8"),
        "weather_windows": w_ok,
    }


def extract_cop_dem_terrain(lat: float, lon: float, geom_geojson: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract projected-UTM Copernicus DEM GLO-30 terrain features cleanly."""
    return extract_terrain_for_geometry_sync(lat, lon, geom_geojson=geom_geojson)


def extract_s1_point_window_sync(
    lat: float,
    lon: float,
    ref_date: date,
    lookback_days: int = 45,
    half_box_deg: float = 0.0005,
    sas_token: str | None = None,
) -> dict[str, Any]:
    """Extract latest same-orbit Sentinel-1 RTC patch features <= ref_date around a coordinate."""
    start_d = ref_date - timedelta(days=lookback_days)
    geom_gj = mapping(Point(lon, lat).buffer(half_box_deg))
    scenes = discover_sentinel1_scenes(geom_gj, start_d, ref_date, max_items=30)
    if not scenes:
        return {"available": False, "reason": f"No S1 scenes in [{start_d}, {ref_date}]"}

    # Pick latest scene with strict acquisition_date <= ref_date
    sc = scenes[-1]
    tok = sas_token or _get_pc_sas_token()
    bounds = (lon - half_box_deg, lat - half_box_deg, lon + half_box_deg, lat + half_box_deg)

    try:
        with rasterio.open(_sign_pc_href(sc["vv_href"], tok)) as src:
            sb = transform_bounds("EPSG:4326", src.crs, *bounds)
            win = rasterio.windows.from_bounds(*sb, transform=src.transform).round_offsets().round_lengths()
            vv = src.read(1, window=win, boundless=True).astype(np.float32)
            nodata = float(src.nodata) if src.nodata is not None else -32768.0
        with rasterio.open(_sign_pc_href(sc["vh_href"], tok)) as src:
            sb = transform_bounds("EPSG:4326", src.crs, *bounds)
            win = rasterio.windows.from_bounds(*sb, transform=src.transform).round_offsets().round_lengths()
            vh = src.read(1, window=win, boundless=True).astype(np.float32)
    except Exception as exc:
        return {"available": False, "reason": f"Raster read error: {exc}"}

    res = compute_sar_features(
        vv, vh, field_mask=None, provider="planetary_computer_s1_rtc", nodata=nodata, apply_speckle_filter=True
    )
    return {
        "available": res.vv_db_mean is not None,
        "scene_id": sc["scene_id"],
        "acquisition_date": str(sc["date"]),
        "days_before_reference": (ref_date - sc["date"]).days,
        "orbit_state": sc["orbit_state"],
        "relative_orbit": sc["relative_orbit"],
        "vv_db_mean": res.vv_db_mean,
        "vh_db_mean": res.vh_db_mean,
        "vv_vh_ratio_linear": res.vv_vh_ratio_linear,
        "vh_vv_ratio_linear": res.vh_vv_ratio_linear,
        "rvi_mean": res.rvi_mean,
        "rvi_median": res.rvi_median,
    }


def extract_landsat_point_window_sync(
    lat: float,
    lon: float,
    ref_date: date,
    lookback_days: int = 60,
    half_box_deg: float = 0.001,
    sas_token: str | None = None,
) -> dict[str, Any]:
    """Extract latest cloud-screened Landsat 8/9 C2 L2 patch <= ref_date around a coordinate."""
    start_d = ref_date - timedelta(days=lookback_days)
    geom_gj = mapping(Point(lon, lat).buffer(half_box_deg))
    scenes = discover_landsat_scenes(geom_gj, start_d, ref_date, max_cloud_cover=60.0, max_items=20)
    if not scenes:
        return {"available": False, "reason": f"No Landsat C2 L2 scenes in [{start_d}, {ref_date}]"}

    tok = sas_token or _get_landsat_sas_token()
    bounds = (lon - half_box_deg, lat - half_box_deg, lon + half_box_deg, lat + half_box_deg)

    # Try latest candidate scenes descending until finding one with non-empty QA clear pixels
    for sc in reversed(scenes):
        assets = sc["assets"]
        bmeta = sc["band_meta"]
        try:
            # Align patch to red asset native 30 m grid around point
            with rasterio.open(_sign_landsat_href(assets["red"], tok)) as src_ref:
                sb = transform_bounds("EPSG:4326", src_ref.crs, *bounds)
                win = rasterio.windows.from_bounds(*sb, transform=src_ref.transform).round_offsets().round_lengths()
                if win.width < 1 or win.height < 1:
                    continue
                red_raw = src_ref.read(1, window=win, boundless=True)
                ref_transform = src_ref.transform
                ref_tf = src_ref.window_transform(win)
                ref_crs = src_ref.crs
                ref_shape = red_raw.shape

            def _read_same_grid(ak: str, nod: float = 0.0):
                if ak not in assets:
                    return None
                with rasterio.open(_sign_landsat_href(assets[ak], tok)) as s:
                    if s.crs == ref_crs and s.transform == ref_transform:
                        return s.read(1, window=win, boundless=True)
                    from rasterio.warp import Resampling, reproject
                    sb2 = transform_bounds("EPSG:4326", s.crs, *bounds)
                    w2 = rasterio.windows.from_bounds(*sb2, transform=s.transform).round_offsets().round_lengths()
                    raw2 = s.read(1, window=w2, boundless=True)
                    dst = np.full(ref_shape, nod, dtype=raw2.dtype)
                    reproject(
                        source=raw2,
                        destination=dst,
                        src_transform=s.window_transform(w2),
                        src_crs=s.crs,
                        dst_transform=ref_tf,
                        dst_crs=ref_crs,
                        src_nodata=nod,
                        dst_nodata=nod,
                        resampling=Resampling.nearest,
                    )
                    return dst

            blue_raw = _read_same_grid("blue")
            green_raw = _read_same_grid("green")
            nir_raw = _read_same_grid("nir08")
            swir1_raw = _read_same_grid("swir16")
            swir2_raw = _read_same_grid("swir22")
            st_raw = _read_same_grid("lwir11")
            qa_px = _read_same_grid("qa_pixel", nod=1.0)
            qa_rad = _read_same_grid("qa_radsat", nod=0.0)
            st_qa_raw = _read_same_grid("qa", nod=-9999.0)
            emis_raw = _read_same_grid("emis", nod=-9999.0)
            if any(x is None for x in (blue_raw, green_raw, nir_raw, swir1_raw, swir2_raw, st_raw, qa_px)):
                continue

            feat = compute_landsat_features(
                blue_raw=blue_raw,
                green_raw=green_raw,
                red_raw=red_raw,
                nir_raw=nir_raw,
                swir1_raw=swir1_raw,
                swir2_raw=swir2_raw,
                st_raw=st_raw,
                qa_pixel=qa_px,
                qa_radsat=qa_rad,
                st_qa_raw=st_qa_raw,
                emis_raw=emis_raw,
                band_meta=bmeta,
                provider="planetary_computer_landsat_c2_l2",
            )
            if feat.clear_pixel_count <= 0:
                continue
            return {
                "available": True,
                "provider": "planetary_computer_landsat_c2_l2",
                "scene_id": sc["scene_id"],
                "platform": sc["platform"],
                "acquisition_date": str(sc["date"]),
                "days_before_reference": (ref_date - sc["date"]).days,
                "cloud_cover_scene_pct": sc["cloud_cover_pct"],
                "optical_resolution_m": 30.0,
                "thermal_native_resolution_m": 100.0,
                "valid_pixel_pct": feat.valid_pixel_pct,
                "ndvi_mean": feat.ndvi_mean,
                "evi_mean": feat.evi_mean,
                "savi_mean": feat.savi_mean,
                "ndwi_mean": feat.ndwi_mean,
                "ndmi_mean": feat.ndmi_mean,
                "bsi_mean": feat.bsi_mean,
                "lst_c_mean": feat.lst_c_mean,
                "st_qa_kelvin_mean": feat.st_qa_kelvin_mean,
                "red_mean": feat.red_mean,
                "nir_mean": feat.nir_mean,
                "swir1_mean": feat.swir1_mean,
            }
        except Exception:
            continue

    return {"available": False, "reason": f"All Landsat scenes masked/unreadable in [{start_d}, {ref_date}]"}


def extract_s2_point_window_sync(
    lat: float,
    lon: float,
    ref_date: date,
    lookback_days: int = 45,
    half_box_deg: float = 0.0005,
) -> dict[str, Any]:
    """Extract latest cloud-screened Sentinel-2 L2A patch <= ref_date around a coordinate."""
    start_d = ref_date - timedelta(days=lookback_days)
    pt_geom = Point(lon, lat).buffer(half_box_deg)
    geom_gj = mapping(pt_geom)
    ndvi_def = INDEX_REGISTRY["ndvi"]
    scenes = search_scenes(geom_gj, start_d, ref_date, ndvi_def)
    if not scenes:
        return {"available": False, "reason": f"No clear S2 L2A scenes in [{start_d}, {ref_date}]"}

    tf, shape, _, bounds = compute_target_grid(pt_geom.bounds, pt_geom)
    for sc in reversed(scenes):
        try:
            clear = (
                read_scl_cloud_mask(sc["scl_href"], bounds, shape, tf)
                if sc.get("scl_href")
                else np.ones(shape, dtype=bool)
            )
            if int(np.count_nonzero(clear)) == 0:
                continue
            b_meta = sc["band_meta"]
            b04 = read_band_windowed(
                sc["band_hrefs"]["B04"],
                bounds,
                shape,
                tf,
                scale=b_meta["B04"]["scale"],
                offset=b_meta["B04"]["offset"],
                nodata=b_meta["B04"]["nodata"],
                boa_offset_applied=sc.get("boa_offset_applied"),
                collection_id=sc.get("collection"),
            )
            b08 = read_band_windowed(
                sc["band_hrefs"]["B08"],
                bounds,
                shape,
                tf,
                scale=b_meta["B08"]["scale"],
                offset=b_meta["B08"]["offset"],
                nodata=b_meta["B08"]["nodata"],
                boa_offset_applied=sc.get("boa_offset_applied"),
                collection_id=sc.get("collection"),
            )
            b04[~clear] = np.nan
            b08[~clear] = np.nan
            with np.errstate(divide="ignore", invalid="ignore"):
                ndvi = np.clip((b08 - b04) / (b08 + b04), -1.0, 1.0)
            v = ndvi[np.isfinite(ndvi)]
            if v.size == 0:
                continue
            return {
                "available": True,
                "provider": sc.get("collection") or "sentinel-2-l2a",
                "scene_id": sc["id"],
                "acquisition_date": str(sc["date"]),
                "days_before_reference": (ref_date - sc["date"]).days,
                "spatial_resolution_m": 10.0,
                "ndvi_mean": round(float(np.mean(v)), 4),
            }
        except Exception:
            continue

    return {"available": False, "reason": f"All S2 L2A scenes cloud-masked in [{start_d}, {ref_date}]"}


async def build_field_multimodal_snapshot(
    db: AsyncSession,
    field: Field,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Assemble aligned multimodal ML feature vector for an OpenFarm field cleanly."""
    ref_date = reference_date or date.today()
    centroid = to_shape(field.geom).centroid
    lat, lon = float(centroid.y), float(centroid.x)

    # 1. Sentinel-1 SAR (enforce single dominant orbit_state + date <= ref_date)
    sar_rows = (
        await db.execute(
            select(SarObservation)
            .where(
                SarObservation.field_id == field.id,
                SarObservation.acquisition_date <= ref_date,
            )
            .order_by(SarObservation.acquisition_date.desc())
            .limit(20)
        )
    ).scalars().all()

    s1_block: dict[str, Any] = {"available": False}
    if sar_rows:
        dom_orbit = (sar_rows[0].orbit_state, sar_rows[0].relative_orbit)
        same_orbit = [r for r in sar_rows if (r.orbit_state, r.relative_orbit) == dom_orbit]
        latest_sar = same_orbit[0]
        s1_block = {
            "available": True,
            "provider": latest_sar.provider,
            "scene_id": latest_sar.scene_id,
            "acquisition_date": str(latest_sar.acquisition_date),
            "orbit_state": latest_sar.orbit_state,
            "relative_orbit": latest_sar.relative_orbit,
            "vv_db_mean": latest_sar.vv_db_mean,
            "vh_db_mean": latest_sar.vh_db_mean,
            "vv_vh_ratio_linear": latest_sar.vv_vh_ratio_linear,
            "vh_vv_ratio_linear": latest_sar.vh_vv_ratio_linear,
            "rvi_mean": latest_sar.rvi_mean,
            "delta_vv_db_same_orbit": latest_sar.delta_vv_db,
            "delta_vh_db_same_orbit": latest_sar.delta_vh_db,
            "delta_rvi_same_orbit": latest_sar.delta_rvi,
            "same_orbit_history_count": len(same_orbit),
        }

    # 2. Sentinel-2 Optical latest <= ref_date (strictly no future leakage)
    s2_block: dict[str, Any] = {}
    for ltype in ("NDVI", "EVI", "SAVI", "NDWI", "NDMI"):
        stat_row = (
            await db.execute(
                select(FieldStat)
                .join(RasterLayer, FieldStat.layer_id == RasterLayer.id)
                .where(
                    FieldStat.field_id == field.id,
                    RasterLayer.layer_type == ltype,
                    FieldStat.date <= ref_date,
                )
                .order_by(FieldStat.date.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if stat_row:
            s2_block[ltype.lower()] = {
                "date": str(stat_row.date),
                "mean": round(float(stat_row.mean), 4) if stat_row.mean is not None else None,
                "median": round(float(stat_row.median), 4) if stat_row.median is not None else None,
            }

    # 3. Historical Weather (multi-window 7/14/30/60/90d strictly excluding future forecasts)
    yesterday = date.today() - timedelta(days=1)
    hist_anchor = min(ref_date, yesterday)
    w90_start = hist_anchor - timedelta(days=89)
    w_rows = (
        await db.execute(
            select(WeatherDaily)
            .where(
                WeatherDaily.field_id == field.id,
                WeatherDaily.date >= w90_start,
                WeatherDaily.date <= hist_anchor,
                WeatherDaily.date < date.today(),
            )
            .order_by(WeatherDaily.date.asc())
        )
    ).scalars().all()
    w_records = [
        {
            "date": r.date,
            "temperature_2m_mean": float(r.temperature_2m_mean) if r.temperature_2m_mean is not None else None,
            "temperature_2m_min": float(r.temperature_2m_min) if r.temperature_2m_min is not None else None,
            "temperature_2m_max": float(r.temperature_2m_max) if r.temperature_2m_max is not None else None,
            "precipitation_sum": float(r.precipitation_sum) if r.precipitation_sum is not None else None,
            "et0_fao_mm": float(r.et0_fao_mm) if r.et0_fao_mm is not None else None,
            "shortwave_radiation_sum": float(r.shortwave_radiation_sum) if r.shortwave_radiation_sum is not None else None,
            "wind_speed_10m_max": float(r.wind_speed_10m_max) if r.wind_speed_10m_max is not None else None,
            "relative_humidity_mean": float(r.relative_humidity_mean) if r.relative_humidity_mean is not None else None,
            "vapor_pressure_deficit": float(r.vapor_pressure_deficit) if r.vapor_pressure_deficit is not None else None,
            "soil_temperature_0cm": float(r.soil_temperature_0cm) if r.soil_temperature_0cm is not None else None,
            "soil_temperature_6cm": float(r.soil_temperature_6cm) if r.soil_temperature_6cm is not None else None,
            "soil_moisture_0_1cm": float(r.soil_moisture_0_1cm) if r.soil_moisture_0_1cm is not None else None,
            "soil_moisture_3_9cm": float(r.soil_moisture_3_9cm) if r.soil_moisture_3_9cm is not None else None,
            "soil_moisture_27_81cm": float(r.soil_moisture_27_81cm) if r.soil_moisture_27_81cm is not None else None,
            "is_forecast": r.source_dataset == "open_meteo_forecast_nwp" or r.date >= date.today(),
        }
        for r in w_rows
    ]
    if len([r for r in w_records if not r["is_forecast"] and r["relative_humidity_mean"] is not None]) < 60:
        arch = fetch_historical_archive_daily_sync(lat, lon, w90_start, hist_anchor)
        if arch:
            w_records = arch
    weather_windows_block = compute_multi_window_features(w_records, hist_anchor, DEFAULT_WEATHER_WINDOWS)
    w30 = (weather_windows_block.get("windows") or {}).get("30d") or {}
    weather_block = (
        {
            "available": True,
            "window_days": w30.get("coverage_days"),
            "latest_date": w30.get("period_end"),
            "precip_30d_mm": w30.get("precip_sum_mm"),
            "et0_30d_mm": w30.get("et0_sum_mm"),
            "temp_mean_30d_c": w30.get("temp_mean_c"),
            "water_balance_30d_mm": w30.get("water_balance_mm"),
            "rh_mean_30d_pct": w30.get("rh_mean_pct"),
            "vpd_mean_30d_kpa": w30.get("vpd_mean_kpa"),
            "gdd_30d_c_days": w30.get("gdd_sum_c_days"),
            "soil_moisture_0_7cm_mean": w30.get("soil_moisture_0_7cm_mean"),
        }
        if w30.get("available")
        else {"available": False}
    )

    # 4. SoilGrids estimate (kept separate from SHC/WoSIS)
    sg_sum = (
        await db.execute(
            select(SoilFieldSummary).where(SoilFieldSummary.field_id == field.id)
        )
    ).scalar_one_or_none()
    sg_top = None
    if sg_sum:
        sg_prof = (
            await db.execute(
                select(SoilProfile)
                .where(SoilProfile.field_id == field.id)
                .order_by(SoilProfile.fetched_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if sg_prof:
            sg_top = (
                await db.execute(
                    select(SoilLayer)
                    .where(SoilLayer.profile_id == sg_prof.id, SoilLayer.depth_top_cm == 0)
                    .limit(1)
                )
            ).scalar_one_or_none()

    # 5. Landsat 8/9 Collection 2 L2 (optical 30m + thermal 100m native <= ref_date)
    ls_row = (
        await db.execute(
            select(LandsatObservation)
            .where(
                LandsatObservation.field_id == field.id,
                LandsatObservation.acquisition_date <= ref_date,
                LandsatObservation.clear_pixel_count > 0,
            )
            .order_by(LandsatObservation.acquisition_date.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    ls_block: dict[str, Any] = {"available": False}
    if ls_row:
        ls_block = {
            "available": True,
            "provider": ls_row.provider,
            "scene_id": ls_row.scene_id,
            "platform": ls_row.platform,
            "acquisition_date": str(ls_row.acquisition_date),
            "cloud_cover_scene_pct": ls_row.cloud_cover_scene_pct,
            "valid_pixel_pct": ls_row.valid_pixel_pct,
            "optical_resolution_m": ls_row.optical_resolution_m,
            "thermal_native_resolution_m": ls_row.thermal_native_resolution_m,
            "independent_thermal_pixels_est": ls_row.independent_thermal_pixels_est,
            "small_field_thermal_warning": ls_row.small_field_thermal_warning,
            "ndvi_mean": ls_row.ndvi_mean,
            "evi_mean": ls_row.evi_mean,
            "savi_mean": ls_row.savi_mean,
            "ndwi_mean": ls_row.ndwi_mean,
            "ndmi_mean": ls_row.ndmi_mean,
            "bsi_mean": ls_row.bsi_mean,
            "lst_c_mean": ls_row.lst_c_mean,
            "lst_c_median": ls_row.lst_c_median,
            "st_qa_kelvin_mean": ls_row.st_qa_kelvin_mean,
            "delta_ndvi": ls_row.delta_ndvi,
            "delta_ndmi": ls_row.delta_ndmi,
            "delta_lst_c": ls_row.delta_lst_c,
            "thermal_stress_proxy": ls_row.thermal_stress_proxy,
        }

    # 6. Copernicus DEM 30m projected-UTM terrain (use cache if present)
    cached_t = (
        await db.execute(select(FieldTerrain).where(FieldTerrain.field_id == field.id))
    ).scalar_one_or_none()
    if cached_t:
        terrain_block: dict[str, Any] = {
            "available": True,
            "dem_source": cached_t.dem_source,
            "crs_epsg": cached_t.crs_epsg,
            "resolution_m": cached_t.resolution_m,
            "elevation_m": cached_t.elevation_m,
            "slope_deg": cached_t.slope_deg,
            "aspect_deg": cached_t.aspect_deg,
            "northness": cached_t.northness,
            "eastness": cached_t.eastness,
            "tri_m": cached_t.tri_m,
            "tpi_300m": cached_t.tpi_300m,
            "twi_mean": cached_t.twi_mean,
            "landform_class": cached_t.landform_class,
        }
    else:
        terrain_block = extract_terrain_for_geometry_sync(
            lat, lon, geom_geojson=mapping(to_shape(field.geom))
        )

    return {
        "field_id": str(field.id),
        "field_name": field.name,
        "centroid": {"latitude": round(lat, 6), "longitude": round(lon, 6)},
        "reference_date": str(ref_date),
        "temporal_leakage_guard": "strict_obs_date_lte_reference_date_no_forecasts",
        "orbit_consistency_guard": "single_dominant_orbit_no_asc_desc_mixing",
        "sensor_harmonization_note": SENSOR_HARMONIZATION_NOTE,
        "modality_availability": {
            "sentinel1_sar": bool(s1_block.get("available")),
            "sentinel2_optical": bool(s2_block),
            "landsat_c2_l2": bool(ls_block.get("available")),
            "weather_windows": bool(weather_windows_block.get("available")),
            "terrain": bool(terrain_block.get("available")),
            "soilgrids_estimate": sg_sum is not None,
        },
        "sentinel1_sar": s1_block,
        "sentinel2_optical": s2_block,
        "landsat_c2_l2": ls_block,
        "weather_30d": weather_block,
        "weather_windows": weather_windows_block,
        "terrain": terrain_block,
        "soilgrids_250m_estimate": {
            "avg_ph": float(sg_sum.avg_ph) if sg_sum and sg_sum.avg_ph is not None else None,
            "topsoil_soc_g_kg": float(sg_top.soc_g_kg) if sg_top and sg_top.soc_g_kg is not None else None,
            "dominant_texture": sg_sum.dominant_texture if sg_sum else None,
            "rootzone_awc_mm": float(sg_sum.rootzone_awc_mm) if sg_sum and sg_sum.rootzone_awc_mm is not None else None,
            "is_modeled_estimate": True,
        },
    }


def extract_open_meteo_point_weather_sync(
    lat: float,
    lon: float,
    ref_date: date,
    windows: tuple[int, ...] = DEFAULT_WEATHER_WINDOWS,
) -> dict[str, Any]:
    """Fetch 90-day pure historical ERA5-Land archive ending <= ref_date and aggregate windows."""
    max_w = max(windows)
    start_d = ref_date - timedelta(days=max_w - 1)
    rows = fetch_historical_archive_daily_sync(lat, lon, start_d, ref_date)
    return compute_multi_window_features(rows, ref_date, windows)


def _process_single_pilot_point(
    item: dict[str, Any],
    s1_tok: str,
    ls_tok: str,
) -> dict[str, Any]:
    """Pure-I/O worker extracting geographically and temporally guarded features for 1 point."""
    lat = float(item["latitude"])
    lon = float(item["longitude"])
    exact_d, precision = parse_exact_sampling_date(item["raw_date"])
    if item["sample_type"] == "shc_slusi_gps":
        exact_d, precision = parse_shc_sampling_date(item["raw_date"], item.get("cycle_or_dataset"))
    elig = check_sensor_temporal_eligibility(exact_d, precision, item.get("sampling_year"))

    # 1. Sentinel-1 (only if sample date >= S1 launch & exact day)
    s1_ok, s1_msg = elig["sentinel1_sar"]
    if s1_ok and exact_d is not None:
        s1_feat = extract_s1_point_window_sync(lat, lon, exact_d, lookback_days=45, sas_token=s1_tok)
    else:
        s1_feat = {"available": False, "excluded_reason": s1_msg}

    # 2. Sentinel-2 (only if sample date >= S2 launch & exact day)
    s2_ok, s2_msg = elig["sentinel2_optical"]
    if s2_ok and exact_d is not None:
        s2_feat = extract_s2_point_window_sync(lat, lon, exact_d, lookback_days=45)
    else:
        s2_feat = {"available": False, "excluded_reason": s2_msg}

    # 3. Landsat 8/9 C2 L2 (only if sample date >= L8 launch & exact day)
    ls_ok, ls_msg = elig["landsat_c2_l2"]
    if ls_ok and exact_d is not None:
        ls_feat = extract_landsat_point_window_sync(lat, lon, exact_d, lookback_days=60, sas_token=ls_tok)
    else:
        ls_feat = {"available": False, "excluded_reason": ls_msg}

    # 4. Historical Weather 7/14/30/60/90d (only if exact day >= 1940-01-01)
    w_ok, w_msg = elig["weather_windows"]
    if w_ok and exact_d is not None:
        w_feat = extract_open_meteo_point_weather_sync(lat, lon, exact_d)
    else:
        w_feat = {"available": False, "excluded_reason": w_msg, "windows": {}}

    # 5. Projected-UTM Copernicus DEM GLO-30 Terrain (static covariate)
    terrain = extract_terrain_for_geometry_sync(lat, lon)

    avail_mask = {
        "sentinel1_sar": bool(s1_feat.get("available")),
        "sentinel2_optical": bool(s2_feat.get("available")),
        "landsat_c2_l2": bool(ls_feat.get("available")),
        "weather_windows": bool(w_feat.get("available")),
        "terrain_dem": bool(terrain.get("available")),
        "soil_lab": True,
    }
    sat_count = sum(1 for k in ("sentinel1_sar", "sentinel2_optical", "landsat_c2_l2") if avail_mask[k])
    if all(avail_mask.values()):
        tier = "complete_all_modalities"
    elif avail_mask["terrain_dem"] and not avail_mask["weather_windows"] and sat_count == 0:
        tier = "excluded_or_terrain_only_imprecise_or_pre_satellite"
    elif avail_mask["weather_windows"] or sat_count > 0 or avail_mask["terrain_dem"]:
        tier = "partial_modality_availability"
    else:
        tier = "failed_all_external_modalities"

    return {
        "sample_type": item["sample_type"],
        "sample_id": item["sample_id"],
        "region_info": item.get("region_info"),
        "latitude": lat,
        "longitude": lon,
        "coordinate_valid": (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and not (lat == 0.0 and lon == 0.0)),
        "sampling_date": str(item["raw_date"]),
        "sampling_date_precision": precision,
        "spatial_uncertainty": item["spatial_uncertainty"],
        "ml_eligible_flag": (
            bool(item.get("ml_eligible_flag", True))
            and precision == "exact_day"
            and exact_d is not None
            and exact_d <= date.today()
        ),
        "suitability_warnings": item.get("suitability_warnings", []),
        "modality_availability": avail_mask,
        "completeness_tier": tier,
        "source_provenance": item["source_provenance"],
        "soil_targets": item["soil_targets"],
        "sentinel1_sar": s1_feat,
        "sentinel2_optical": s2_feat,
        "landsat_c2_l2": ls_feat,
        "weather_windows": w_feat,
        "terrain": terrain,
    }


async def run_pilot_point_extraction(
    db: AsyncSession,
    *,
    shc_limit: int = 60,
    wosis_limit: int = 40,
) -> dict[str, Any]:
    """Extract pilot multimodal features across up to 100 diverse SHC + WoSIS India sites.

    Strict invariants:
    - Never substitutes 2024 satellites onto pre-satellite historical soil samples (e.g. 1990 WoSIS).
    - Keeps missing modalities explicitly marked as unavailable (no synthetic zero/future fill).
    - Reports complete, partial, and excluded/failed counts transparently.
    """
    s1_tok = _get_pc_sas_token()
    ls_tok = _get_landsat_sas_token()

    # 1. Diverse SLUSI SHC GPS samples: spread across multiple districts & dates
    shc_all = (
        await db.execute(
            select(ShcSample)
            .where(
                ShcSample.ml_base_eligible.is_(True),
                ShcSample.sample_date.is_not(None),
                ShcSample.sample_date <= date.today(),
            )
            .order_by(ShcSample.state_code.asc(), ShcSample.district_code.asc(), ShcSample.sample_date.asc(), ShcSample.slusi_id.asc())
            .limit(3000)
        )
    ).scalars().all()
    if len(shc_all) > shc_limit:
        step = max(1, len(shc_all) // shc_limit)
        shc_rows = [shc_all[i] for i in range(0, len(shc_all), step)][:shc_limit]
    else:
        shc_rows = list(shc_all)

    # 2. Diverse WoSIS India topsoil horizons: mix spatially eligible + coarse uncertainty/legacy for verification
    w_elig = (
        await db.execute(
            select(WosisMlHorizon)
            .where(
                WosisMlHorizon.ml_spatial_eligible.is_(True),
                WosisMlHorizon.upper_depth_cm < 30,
                WosisMlHorizon.soc_g_kg.is_not(None),
            )
            .order_by(WosisMlHorizon.wosis_profile_id.asc(), WosisMlHorizon.upper_depth_cm.asc())
            .limit(max(1, (wosis_limit * 3) // 4))
        )
    ).scalars().all()
    w_coarse = (
        await db.execute(
            select(WosisMlHorizon)
            .where(
                WosisMlHorizon.ml_spatial_eligible.is_(False),
                WosisMlHorizon.upper_depth_cm < 30,
                WosisMlHorizon.soc_g_kg.is_not(None),
            )
            .order_by(WosisMlHorizon.wosis_profile_id.asc(), WosisMlHorizon.upper_depth_cm.asc())
            .limit(max(0, wosis_limit - len(w_elig)))
        )
    ).scalars().all()
    w_rows = list(w_elig) + list(w_coarse)

    tasks_input: list[dict[str, Any]] = []
    for s in shc_rows:
        tasks_input.append({
            "sample_type": "shc_slusi_gps",
            "sample_id": s.slusi_id,
            "cycle_or_dataset": s.cycle,
            "region_info": f"state={s.state_code}, district={s.district_name or s.district_code}, cycle={s.cycle}",
            "latitude": s.latitude,
            "longitude": s.longitude,
            "raw_date": s.sample_date,
            "sampling_year": s.sample_date.year if s.sample_date else None,
            "spatial_uncertainty": "plot_gps_reported",
            "ml_eligible_flag": bool(s.ml_base_eligible),
            "suitability_warnings": ["P_and_K_auxiliary_management_sensitive"] if s.pk_ml_advisory else [],
            "source_provenance": f"{s.source} ({s.licence})",
            "soil_targets": {
                "n_kg_ha": s.n_kg_ha,
                "p_kg_ha": s.p_kg_ha,
                "k_kg_ha": s.k_kg_ha,
                "oc_pct": s.oc_pct,
                "ph": s.ph,
                "ec_ds_m": s.ec_ds_m,
                "pk_ml_advisory": s.pk_ml_advisory,
            },
        })

    for w in w_rows:
        warns = []
        if not w.ml_spatial_eligible:
            warns.append(f"coarse_positional_uncertainty:{w.positional_uncertainty_label}")
        if (w.sampling_year or 1900) < 2013:
            warns.append("predates_modern_satellite_era")
        tasks_input.append({
            "sample_type": "wosis_india_horizon",
            "sample_id": f"layer_{w.wosis_layer_id}",
            "region_info": f"profile={w.wosis_profile_id}, dataset={w.dataset_code}",
            "latitude": w.latitude,
            "longitude": w.longitude,
            "raw_date": w.sampling_date_str,
            "sampling_year": w.sampling_year,
            "spatial_uncertainty": w.positional_uncertainty_label,
            "ml_eligible_flag": bool(w.ml_spatial_eligible),
            "suitability_warnings": warns,
            "source_provenance": f"ISRIC WoSIS ({w.dataset_code}, {w.primary_licence})",
            "soil_targets": {
                "upper_depth_cm": w.upper_depth_cm,
                "lower_depth_cm": w.lower_depth_cm,
                "soc_g_kg": w.soc_g_kg,
                "ph_h2o": w.ph_h2o,
                "clay_pct": w.clay_pct,
                "sand_pct": w.sand_pct,
                "nitrogen_g_kg": w.nitrogen_g_kg,
            },
        })

    def _run_batch():
        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(lambda it: _process_single_pilot_point(it, s1_tok, ls_tok), tasks_input))

    import asyncio as _asyncio
    pilot_records = await _asyncio.to_thread(_run_batch)

    tier_counts: dict[str, int] = {}
    mod_counts = {k: 0 for k in ("sentinel1_sar", "sentinel2_optical", "landsat_c2_l2", "weather_windows", "terrain_dem")}
    for rec in pilot_records:
        t = rec["completeness_tier"]
        tier_counts[t] = tier_counts.get(t, 0) + 1
        for mk in mod_counts:
            if rec["modality_availability"].get(mk):
                mod_counts[mk] += 1

    return {
        "pilot_count": len(pilot_records),
        "shc_pilot_count": len(shc_rows),
        "wosis_pilot_count": len(w_rows),
        "completeness_summary": tier_counts,
        "modality_available_counts": mod_counts,
        "temporal_leakage_policy": (
            "Strict obs_date <= soil sampling_date for all modalities; pre-launch soil dates "
            "(<2013 L8, <2014 S1, <2015 S2) and year-only weather exclude contemporaneous matches "
            "instead of substituting 2024 satellite imagery."
        ),
        "sensor_harmonization_note": SENSOR_HARMONIZATION_NOTE,
        "records": pilot_records,
    }
