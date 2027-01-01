"""Reusable Phase 5 Step 3 batch multimodal feature extraction & audit core.

Combines:
- Google Earth Engine (`agrifusion-513805`) server-side batch reductions for
  Sentinel-1 GRD_FLOAT (`sigma0` linear power, same-orbit filtered), Sentinel-2 SR
  Harmonized (10 spectral bands + 9 indices + 45-day temporal stats/sequences), and
  Landsat 8/9 C2 L2 (6 optical bands + LST_C + ST_QA_K + QA_PIXEL/QA_RADSAT masking).
- Open-Meteo Archive (`open_meteo_era5_land_archive`) via `weather_features.py` with
  persistent SQLite grid caching (`0.1 deg`) and strict temporal provenance.
- Copernicus DEM GLO-30 UTM projected terrain (`terrain_features.py`) with persistent
  SQLite caching (`0.0001 deg`).
- Target-leakage & temporal-cutoff audit validators reusing `feature_allowlist.py`.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from app.core.feature_allowlist import (
    LANDSAT_OPTICAL_PREDICTORS,
    LANDSAT_THERMAL_PREDICTORS,
    S1_PREDICTORS,
    S2_PREDICTORS,
    TERRAIN_PREDICTORS,
    WEATHER_PREDICTORS,
    build_target_allowlist_spec,
)

# Extended Step 3 Sentinel-2 multispectral & summary predictors allowed cleanly in tabular models
STEP3_S2_EXTENDED_PREDICTORS: tuple[str, ...] = (
    "s2_b2_blue",
    "s2_b3_green",
    "s2_b4_red",
    "s2_b5_re1",
    "s2_b6_re2",
    "s2_b7_re3",
    "s2_b8_nir",
    "s2_b8a_nir_narrow",
    "s2_b11_swir1",
    "s2_b12_swir2",
    "s2_ndvi",
    "s2_evi",
    "s2_savi",
    "s2_ndwi",
    "s2_ndmi",
    "s2_bsi",
    "s2_ndre1",
    "s2_ndre2",
    "s2_ci_rededge",
    "s2_valid_pixel_pct",
    "s2_clear_scene_count_45d",
    "s2_ndvi_mean_45d",
    "s2_ndvi_std_45d",
    "s2_ndmi_mean_45d",
    "s2_bsi_mean_45d",
    "s2_days_before_ref",
)

STEP3_S1_EXTENDED_PREDICTORS: tuple[str, ...] = S1_PREDICTORS + (
    "s1_scene_count_45d",
    "s1_vv_db_std_45d",
    "s1_vh_db_std_45d",
    "s1_rvi_mean_45d",
    "s1_delta_vv_db",
    "s1_delta_vh_db",
)

STEP3_LANDSAT_EXTENDED_PREDICTORS: tuple[str, ...] = (
    LANDSAT_OPTICAL_PREDICTORS
    + LANDSAT_THERMAL_PREDICTORS
    + (
        "ls_blue_mean",
        "ls_green_mean",
        "ls_red_mean",
        "ls_nir_mean",
        "ls_swir1_mean",
        "ls_swir2_mean",
        "ls_clear_scene_count_60d",
    )
)

STEP3_WEATHER_EXTENDED_PREDICTORS: tuple[str, ...] = WEATHER_PREDICTORS + (
    "wx_14d_temp_mean_c",
    "wx_14d_precip_sum_mm",
    "wx_14d_et0_sum_mm",
    "wx_60d_temp_mean_c",
    "wx_60d_precip_sum_mm",
    "wx_60d_et0_sum_mm",
    "wx_60d_water_balance_mm",
    "wx_30d_gdd_sum_c_days",
    "wx_30d_rh_mean_pct",
    "wx_30d_solar_rad_mean_mj_m2",
    "wx_30d_wind_max_mean_kmh",
    "wx_90d_soil_moisture_7_28cm",
    "wx_90d_soil_moisture_28_100cm",
)


@dataclass(frozen=True)
class ExtractionConfig:
    """Reproducible Phase 5 Step 3 batch extraction configuration."""

    version: str = "1.0.0"
    gee_project: str = "agrifusion-513805"
    s1_collection: str = "COPERNICUS/S1_GRD_FLOAT"
    s1_backscatter_convention: str = "sigma0_linear_power_to_db"
    s1_lookback_days: int = 45
    s1_buffer_m: int = 20
    s1_min_valid_coverage_pct: float = 25.0
    s2_collection: str = "COPERNICUS/S2_SR_HARMONIZED"
    s2_scale_factor: float = 0.0001
    s2_lookback_days: int = 45
    s2_buffer_m: int = 20
    s2_scl_rejected_classes: tuple[int, ...] = (0, 1, 3, 8, 9, 10)
    s2_min_valid_coverage_pct: float = 25.0
    landsat_collections: tuple[str, ...] = ("LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2")
    landsat_lookback_days: int = 60
    landsat_buffer_m: int = 30
    landsat_min_valid_coverage_pct: float = 25.0
    landsat_thermal_native_res_m: float = 100.0
    weather_source: str = "open_meteo_era5_land_archive"
    weather_windows_days: tuple[int, ...] = (7, 14, 30, 60, 90)
    weather_grid_deg: float = 0.1
    terrain_source: str = "cop-dem-glo-30"
    terrain_context_radius_m: float = 1500.0
    terrain_resolution_m: float = 30.0
    spatial_crs_blocking: str = "EPSG:7755 (WGS 84 / India NSF LCC conformal 2SP; NOT equal-area)"
    gee_batch_size: int = 25
    gee_workers: int = 3
    max_retries: int = 4
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_sr(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        if not math.isfinite(f) or f < -0.05 or f > 1.5:
            return None
        return round(max(0.0, f), 5)
    except (TypeError, ValueError):
        return None


def _clip_index(val: float | None, lo: float = -1.0, hi: float = 1.0) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(max(lo, min(hi, val)), 4)


def compute_s2_multispectral_indices(bands: dict[str, Any]) -> dict[str, float | None]:
    """Compute validated Sentinel-2 SR Harmonized spectral bands and 9 optical/red-edge indices."""
    b2 = _clean_sr(bands.get("B2"))
    b3 = _clean_sr(bands.get("B3"))
    b4 = _clean_sr(bands.get("B4"))
    b5 = _clean_sr(bands.get("B5"))
    b6 = _clean_sr(bands.get("B6"))
    b7 = _clean_sr(bands.get("B7"))
    b8 = _clean_sr(bands.get("B8"))
    b8a = _clean_sr(bands.get("B8A"))
    b11 = _clean_sr(bands.get("B11"))
    b12 = _clean_sr(bands.get("B12"))

    def _nd(a: float | None, b: float | None) -> float | None:
        if a is None or b is None or abs(a + b) <= 1e-6:
            return None
        return _clip_index((a - b) / (a + b), -1.0, 1.0)

    ndvi = _nd(b8, b4)
    evi = None
    if b8 is not None and b4 is not None and b2 is not None:
        denom = b8 + 6.0 * b4 - 7.5 * b2 + 1.0
        if abs(denom) > 1e-4:
            evi = _clip_index(2.5 * (b8 - b4) / denom, -1.0, 1.0)
    savi = None
    if b8 is not None and b4 is not None and abs(b8 + b4 + 0.5) > 1e-6:
        savi = _clip_index(((b8 - b4) / (b8 + b4 + 0.5)) * 1.5, -1.5, 1.5)
    ndwi = _nd(b3, b8)
    ndmi = _nd(b8, b11)
    bsi = None
    if None not in (b11, b4, b8, b2):
        num = (b11 + b4) - (b8 + b2)
        den = (b11 + b4) + (b8 + b2)
        if abs(den) > 1e-6:
            bsi = _clip_index(num / den, -1.0, 1.0)
    ndre1 = _nd(b8a, b5)
    ndre2 = _nd(b8a, b6)
    ci_re = None
    if b8a is not None and b5 is not None and b5 > 0.005:
        ci_re = round(max(-1.0, min(20.0, (b8a / b5) - 1.0)), 4)

    return {
        "s2_b2_blue": b2,
        "s2_b3_green": b3,
        "s2_b4_red": b4,
        "s2_b5_re1": b5,
        "s2_b6_re2": b6,
        "s2_b7_re3": b7,
        "s2_b8_nir": b8,
        "s2_b8a_nir_narrow": b8a,
        "s2_b11_swir1": b11,
        "s2_b12_swir2": b12,
        "s2_ndvi": ndvi,
        "s2_evi": evi,
        "s2_savi": savi,
        "s2_ndwi": ndwi,
        "s2_ndmi": ndmi,
        "s2_bsi": bsi,
        "s2_ndre1": ndre1,
        "s2_ndre2": ndre2,
        "s2_ci_rededge": ci_re,
    }


def compute_s1_from_linear_power(
    vv_lin: Any,
    vh_lin: Any,
    *,
    prev_vv_lin: Any = None,
    prev_vh_lin: Any = None,
) -> dict[str, float | None]:
    """Convert Sentinel-1 linear-power backscatter to dB, ratios, and dual-pol RVI cleanly."""
    try:
        vv = float(vv_lin) if vv_lin is not None else None
        vh = float(vh_lin) if vh_lin is not None else None
    except (TypeError, ValueError):
        return {
            "s1_vv_db_mean": None, "s1_vh_db_mean": None,
            "s1_vv_vh_ratio_linear": None, "s1_vh_vv_ratio_linear": None,
            "s1_rvi_mean": None, "s1_delta_vv_db": None, "s1_delta_vh_db": None,
        }

    if vv is None or vh is None or not (math.isfinite(vv) and math.isfinite(vh)) or vv <= 0.0 or vh <= 0.0:
        return {
            "s1_vv_db_mean": None, "s1_vh_db_mean": None,
            "s1_vv_vh_ratio_linear": None, "s1_vh_vv_ratio_linear": None,
            "s1_rvi_mean": None, "s1_delta_vv_db": None, "s1_delta_vh_db": None,
        }

    vv_db = round(10.0 * math.log10(vv), 4)
    vh_db = round(10.0 * math.log10(vh), 4)
    vv_vh = round(vv / vh, 4) if vh > 1e-9 else None
    vh_vv = round(vh / vv, 4) if vv > 1e-9 else None
    rvi = round(max(0.0, min(2.0, (4.0 * vh) / (vv + vh))), 4) if (vv + vh) > 1e-9 else None

    d_vv = None
    d_vh = None
    try:
        if prev_vv_lin is not None and float(prev_vv_lin) > 0.0:
            d_vv = round(vv_db - 10.0 * math.log10(float(prev_vv_lin)), 4)
        if prev_vh_lin is not None and float(prev_vh_lin) > 0.0:
            d_vh = round(vh_db - 10.0 * math.log10(float(prev_vh_lin)), 4)
    except (TypeError, ValueError):
        pass

    return {
        "s1_vv_db_mean": vv_db,
        "s1_vh_db_mean": vh_db,
        "s1_vv_vh_ratio_linear": vv_vh,
        "s1_vh_vv_ratio_linear": vh_vv,
        "s1_rvi_mean": rvi,
        "s1_delta_vv_db": d_vv,
        "s1_delta_vh_db": d_vh,
    }


def compute_landsat_spectral_indices(bands: dict[str, Any]) -> dict[str, float | None]:
    """Compute Landsat 8/9 Collection 2 Level-2 indices from scaled reflectance."""
    blue = _clean_sr(bands.get("blue"))
    green = _clean_sr(bands.get("green"))
    red = _clean_sr(bands.get("red"))
    nir = _clean_sr(bands.get("nir"))
    swir1 = _clean_sr(bands.get("swir1"))
    swir2 = _clean_sr(bands.get("swir2"))

    def _nd(a: float | None, b: float | None) -> float | None:
        if a is None or b is None or abs(a + b) <= 1e-6:
            return None
        return _clip_index((a - b) / (a + b), -1.0, 1.0)

    evi = None
    if nir is not None and red is not None and blue is not None:
        denom = nir + 6.0 * red - 7.5 * blue + 1.0
        if abs(denom) > 1e-4:
            evi = _clip_index(2.5 * (nir - red) / denom, -1.0, 1.0)
    savi = None
    if nir is not None and red is not None and abs(nir + red + 0.5) > 1e-6:
        savi = _clip_index(((nir - red) / (nir + red + 0.5)) * 1.5, -1.5, 1.5)
    bsi = None
    if None not in (swir1, red, nir, blue):
        num = (swir1 + red) - (nir + blue)
        den = (swir1 + red) + (nir + blue)
        if abs(den) > 1e-6:
            bsi = _clip_index(num / den, -1.0, 1.0)

    lst_c = bands.get("lst_c")
    st_qa_k = bands.get("st_qa_k")
    try:
        lst_val = round(float(lst_c), 3) if lst_c is not None and -60.0 <= float(lst_c) <= 90.0 else None
    except (TypeError, ValueError):
        lst_val = None
    try:
        qa_val = round(float(st_qa_k), 3) if st_qa_k is not None and 0.0 <= float(st_qa_k) <= 50.0 else None
    except (TypeError, ValueError):
        qa_val = None

    return {
        "ls_blue_mean": blue,
        "ls_green_mean": green,
        "ls_red_mean": red,
        "ls_nir_mean": nir,
        "ls_swir1_mean": swir1,
        "ls_swir2_mean": swir2,
        "ls_ndvi_mean": _nd(nir, red),
        "ls_evi_mean": evi,
        "ls_savi_mean": savi,
        "ls_ndwi_mean": _nd(green, nir),
        "ls_ndmi_mean": _nd(nir, swir1),
        "ls_bsi_mean": bsi,
        "ls_lst_c_mean": lst_val,
        "ls_st_qa_k_mean": qa_val,
    }


class SqliteFeatureCache:
    """Thread-safe persistent SQLite cache for GEE satellite, Open-Meteo grid, and DEM terrain."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv_cache (namespace TEXT NOT NULL, cache_key TEXT NOT NULL, "
            "payload_json TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (namespace, cache_key))"
        )
        self._conn.commit()

    def get(self, namespace: str, key: str) -> dict[str, Any] | list[Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                (namespace, key),
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def set(self, namespace: str, key: str, payload: Any) -> None:
        now = datetime.now(timezone.utc).isoformat()
        txt = json.dumps(payload, default=str)
        with self._lock:
            self._conn.execute(
                "INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(namespace, cache_key) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                (namespace, key, txt, now),
            )
            self._conn.commit()

    def count(self, namespace: str) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM kv_cache WHERE namespace = ?", (namespace,)).fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def audit_extracted_feature_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Independently verify temporal cutoffs, duplicate UIDs, predictor leakage, and missingness."""
    n = len(rows)
    uids = [r.get("sample_uid") for r in rows]
    unique_uids = len(set(uids))
    dup_uids = n - unique_uids

    future_s1 = 0
    future_s2 = 0
    future_ls = 0
    future_wx = 0
    seq_violations = 0

    for r in rows:
        sd = str(r.get("sample_date") or "")[:10]
        if not sd:
            continue
        for col, counter_name in (
            ("s1_acquisition_date", "s1"),
            ("s2_acquisition_date", "s2"),
            ("ls_acquisition_date", "ls"),
            ("wx_latest_obs_date", "wx"),
        ):
            d = r.get(col)
            if d and str(d)[:10] > sd:
                if counter_name == "s1":
                    future_s1 += 1
                elif counter_name == "s2":
                    future_s2 += 1
                elif counter_name == "ls":
                    future_ls += 1
                elif counter_name == "wx":
                    future_wx += 1
        for seq_col in ("s1_temporal_seq_json", "s2_temporal_seq_json", "ls_temporal_seq_json"):
            raw_seq = r.get(seq_col)
            if raw_seq:
                try:
                    arr = json.loads(raw_seq) if isinstance(raw_seq, str) else raw_seq
                    for item in arr:
                        dt = item.get("date")
                        if dt and str(dt)[:10] > sd:
                            seq_violations += 1
                except Exception:
                    pass

    # Predictor leakage guard check against base deny rules
    allowed_step3 = set(
        STEP3_S1_EXTENDED_PREDICTORS
        + STEP3_S2_EXTENDED_PREDICTORS
        + STEP3_LANDSAT_EXTENDED_PREDICTORS
        + STEP3_WEATHER_EXTENDED_PREDICTORS
        + TERRAIN_PREDICTORS
    )
    spec_ph = build_target_allowlist_spec("soil_shc_ph", mode="dynamic_multimodal")
    denied_set = set(spec_ph["denied_columns"])
    overlap_leaks = sorted(allowed_step3 & denied_set)

    # Tier counts
    comp = sum(
        1 for r in rows
        if r.get("mod_sentinel1_sar") and r.get("mod_sentinel2_optical") and r.get("mod_landsat_c2_l2")
        and r.get("mod_weather_windows") and r.get("mod_terrain_dem")
    )
    failed = sum(
        1 for r in rows
        if not (
            r.get("mod_sentinel1_sar") or r.get("mod_sentinel2_optical") or r.get("mod_landsat_c2_l2")
            or r.get("mod_weather_windows") or r.get("mod_terrain_dem")
        )
    )
    partial = n - comp - failed

    mod_missing = {}
    for label, col in (
        ("sentinel1_sar", "mod_sentinel1_sar"),
        ("sentinel2_optical", "mod_sentinel2_optical"),
        ("landsat_c2_l2", "mod_landsat_c2_l2"),
        ("weather_windows", "mod_weather_windows"),
        ("terrain_dem", "mod_terrain_dem"),
    ):
        avail = sum(1 for r in rows if r.get(col))
        mod_missing[label] = {
            "available_count": avail,
            "missing_count": n - avail,
            "missing_pct": round((n - avail) / n * 100.0, 2) if n else 0.0,
        }

    return {
        "total_records": n,
        "unique_sample_uids": unique_uids,
        "duplicate_sample_uid_count": dup_uids,
        "complete_all_modalities": comp,
        "partial_modality_availability": partial,
        "failed_all_modalities": failed,
        "temporal_leakage_audit": {
            "future_sentinel1_acquisitions": future_s1,
            "future_sentinel2_acquisitions": future_s2,
            "future_landsat_acquisitions": future_ls,
            "future_weather_observations": future_wx,
            "future_sequence_items": seq_violations,
            "total_temporal_violations": future_s1 + future_s2 + future_ls + future_wx + seq_violations,
        },
        "predictor_allowlist_leak_count": len(overlap_leaks),
        "predictor_allowlist_leaks": overlap_leaks,
        "modality_availability": mod_missing,
    }
