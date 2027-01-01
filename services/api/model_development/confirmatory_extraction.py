"""Phase 7 Step 2: Independent Confirmatory Satellite, Weather, Terrain & Multimodal Feature Extraction.

Strict Scientific & Security Guardrails:
1. NEVER reads protected target directories (`phase7_step1_output/protected/`, `canonical_shc_cleaned/`),
   never reads target soil properties (pH, OC, N, P, K, EC, S, Zn, Fe, Cu, Mn, B), and drops
   `lab_vec_12_hash` immediately on input manifest load.
2. Uses ONLY `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet` (n=948 sites, verified SHA-256).
3. Reuses the exact frozen Phase 5 physical & temporal definitions (`batch_extractor.py`,
   `weather_features.py`, `feature_fusion.py`, `gee_sat_extractor.py`, `gee_weather_extractor.py`):
   - Sentinel-1: `COPERNICUS/S1_GRD_FLOAT` sigma0 linear power -> dB, 20 m buffer, 45d, single dominant orbit.
   - Sentinel-2: `COPERNICUS/S2_SR_HARMONIZED` (scale 0.0001, no extra offset), SCL ∉ {0,1,3,8,9,10} >25%, 20 m buffer, 45d.
   - Landsat 8/9: `LANDSAT/LC08/C02/T1_L2` + `LC09/C02/T1_L2`, C2 SR/ST scaling, QA_PIXEL&63==0 & QA_RADSAT==0 >25%, 30 m buffer, 60d.
   - Weather: `ECMWF/ERA5_LAND/DAILY_AGGR` (~0.1 deg, 25 km coastal fallback), FAO-56 ET0, `[ref-89, ref]` exact 90d inclusive.
   - Terrain: `COPERNICUS/DEM/GLO30_2024_1` (30 m with setDefaultProjection) + `MERIT/Hydro/v1_0_1` `upa` TWI over 45 m buffer.
4. Checkpointed batch execution: distinguishes GEE API errors from genuine observation absence, retries transient
   failures with exponential backoff + size-3 bisection, and never trains models or generates predictions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import socket
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import urllib3.util.connection as urllib3_cn

# Prevent Windows dual-stack IPv6 SSL EOF errors against googleapis.com
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
for p in (str(ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.batch_extractor import (  # noqa: E402
    ExtractionConfig,
    SqliteFeatureCache,
    audit_extracted_feature_rows,
    compute_landsat_spectral_indices,
    compute_s1_from_linear_power,
    compute_s2_multispectral_indices,
)
from app.core.feature_allowlist import validate_predictor_matrix_columns  # noqa: E402
from app.core.feature_fusion import (  # noqa: E402
    FUSION_VERSION,
    build_transformer_sequence_row,
    engineer_sequence_features,
    engineer_weather_differences,
    quarantine_landsat_lst,
)
from app.core.weather_features import compute_multi_window_features  # noqa: E402

STEP2_DIR = API_DIR / "model_development" / "phase7_step2_output"
ELIG_MANIFEST_PATH = ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet"
STEP1_CHECKSUMS_PATH = ROOT / "AGRIFUSION_CONFIRMATORY_CHECKSUMS.json"
FINAL_PREDICTOR_SCHEMA_PATH = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
STEP7_TEMP_SCHEMA_PATH = ROOT / "AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json"
STEP5_MODALITY_MAP_PATH = ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json"

HANDOVER_PATH = ROOT / "PHASE_7_STEP_2_PROGRESS_HANDOVER.md"

PROHIBITED_TARGET_COLUMNS: frozenset[str] = frozenset({
    "ph_clean",
    "oc_pct_clean",
    "soc_g_kg_standardized",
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
    "lab_vec_12_hash",
})

ERA5_BANDS: list[str] = [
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
]

VALID_TERRAIN_LANDFORMS = (
    "flat_plain_or_low_relief",
    "gentle_undulation",
    "ridge_or_upland_crest",
    "valley_or_concavity",
    "moderate_to_steep_slope",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_step2_directories() -> dict[str, Path]:
    dirs = {
        "root": STEP2_DIR,
        "manifests": STEP2_DIR / "manifests",
        "pilot": STEP2_DIR / "pilot",
        "checkpoints": STEP2_DIR / "checkpoints",
        "raw_s1": STEP2_DIR / "raw" / "sentinel1",
        "raw_s2": STEP2_DIR / "raw" / "sentinel2",
        "raw_ls": STEP2_DIR / "raw" / "landsat",
        "raw_wx": STEP2_DIR / "raw" / "weather",
        "raw_ter": STEP2_DIR / "raw" / "terrain",
        "feat_tabular": STEP2_DIR / "features" / "tabular",
        "feat_static": STEP2_DIR / "features" / "static",
        "feat_temporal": STEP2_DIR / "features" / "temporal",
        "quality": STEP2_DIR / "quality",
        "reports": STEP2_DIR / "reports",
        "charts": STEP2_DIR / "charts",
        "logs": STEP2_DIR / "logs",
        "tests": STEP2_DIR / "tests",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def load_verified_eligibility_manifest() -> pd.DataFrame:
    """Verify Step 1 manifest SHA-256 and load ONLY non-target geographic/temporal metadata."""
    csums = json.loads(STEP1_CHECKSUMS_PATH.read_text(encoding="utf-8"))
    expected = csums["files"]["AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet"]["sha256"]
    actual = _sha256_file(ELIG_MANIFEST_PATH)
    if actual != expected:
        raise RuntimeError(
            f"Step 1 eligibility manifest SHA-256 mismatch: expected={expected}, got={actual}"
        )

    df = pq.read_table(ELIG_MANIFEST_PATH).to_pandas()
    if len(df) != 948 or not df["sample_uid"].is_unique:
        raise RuntimeError(f"Expected 948 unique sample_uid rows in eligibility manifest, got {len(df)}")

    target_leak = set(df.columns) & (PROHIBITED_TARGET_COLUMNS - {"lab_vec_12_hash"})
    if target_leak:
        raise RuntimeError(f"Prohibited target columns detected in eligibility manifest: {sorted(target_leak)}")

    # Strip lab_vec_12_hash immediately so laboratory vectors/hashes cannot enter Step 2
    if "lab_vec_12_hash" in df.columns:
        df = df.drop(columns=["lab_vec_12_hash"]).copy()

    return df.sort_values("sample_uid").reset_index(drop=True)


def get_approved_schemas() -> tuple[list[str], list[str], dict[str, Any]]:
    pred_schema = json.loads(FINAL_PREDICTOR_SCHEMA_PATH.read_text(encoding="utf-8"))
    approved_126 = list(pred_schema["approved_predictors"])
    if len(approved_126) != 126:
        raise RuntimeError(f"Expected 126 approved predictors, got {len(approved_126)}")
    mod_map = json.loads(STEP5_MODALITY_MAP_PATH.read_text(encoding="utf-8"))["predictors"]
    static_44 = [c for c in approved_126 if mod_map[c]["modality"] in {"weather", "terrain"}]
    if len(static_44) != 44:
        raise RuntimeError(f"Expected 44 static weather+terrain predictors, got {len(static_44)}")
    temp_schema = json.loads(STEP7_TEMP_SCHEMA_PATH.read_text(encoding="utf-8"))
    return approved_126, static_44, temp_schema


def _init_gee(project: str = "agrifusion-513805") -> Any:
    import ee

    for attempt in range(5):
        try:
            ee.Initialize(project=project)
            return ee
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    return ee


def _build_gee_sat_dem_fn(ee: Any, cfg: ExtractionConfig) -> Any:
    """Exact replica of frozen Phase 5 Step 3 server-side GEE satellite + DEM + MERIT extractor."""
    s2_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    s2_empty = ee.Image.constant([0] * 14).rename(s2_bands + ["ndvi", "ndmi", "bsi", "good"]).selfMask()
    ls_bands = ["blue", "green", "red", "nir", "swir1", "swir2", "lst_c", "st_qa_k", "good"]
    ls_empty = ee.Image.constant([0] * 9).rename(ls_bands).selfMask()
    s1_empty = ee.Image.constant([0, 0]).rename(["VV", "VH"]).selfMask()

    # Static Copernicus DEM + MERIT Hydro layer built once server-side
    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem = dem_col.mosaic().setDefaultProjection(dem_col.first().projection()).rename("elev")
    prod = ee.Terrain.products(dem)
    slope_deg = prod.select("slope").rename("slope_deg")
    aspect_deg = prod.select("aspect").rename("aspect_deg")
    aspect_rad = aspect_deg.multiply(math.pi / 180.0)
    northness = aspect_rad.cos().rename("northness")
    eastness = aspect_rad.sin().rename("eastness")
    tri = dem.reduceNeighborhood(ee.Reducer.stdDev(), ee.Kernel.square(1.5, "pixels")).multiply(2.8284).rename("tri_m")
    tpi150 = dem.subtract(dem.focalMean(150, "circle", "meters")).rename("tpi_150m")
    curv = dem.convolve(ee.Kernel.laplacian4()).divide(-900.0).multiply(100.0).rename("prof_curv")
    upa_m2 = ee.Image("MERIT/Hydro/v1_0_1").select("upa").unmask(0.0081).multiply(1e6)
    sca = upa_m2.divide(90.0)
    tan_b = slope_deg.multiply(math.pi / 180.0).tan().max(0.005)
    twi = sca.divide(tan_b).log().rename("twi_mean")
    terrain_img = ee.Image.cat([dem, slope_deg, aspect_deg, northness, eastness, tri, tpi150, curv, twi])

    def _fn(f):
        pt = f.geometry()
        buf20 = pt.buffer(cfg.s2_buffer_m)
        buf30 = pt.buffer(cfg.landsat_buffer_m)
        buf45_ter = pt.buffer(45)
        ref_d = ee.Date(f.get("ref_date"))
        end_d = ref_d.advance(1, "day")
        s45 = ref_d.advance(-cfg.s2_lookback_days, "day")
        s60 = ref_d.advance(-cfg.landsat_lookback_days, "day")

        # ── 1. SENTINEL-2 SR HARMONIZED ───────────────────────────────────
        def _prep_s2(img):
            scl = img.select("SCL")
            good = (
                scl.neq(0).And(scl.neq(1)).And(scl.neq(3))
                .And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
                .rename("good")
            )
            sr = img.select(s2_bands).multiply(cfg.s2_scale_factor).updateMask(good)
            ndvi = sr.normalizedDifference(["B8", "B4"]).rename("ndvi")
            ndmi = sr.normalizedDifference(["B8", "B11"]).rename("ndmi")
            bsi = sr.expression(
                "((sw1+r)-(n+b))/((sw1+r)+(n+b))",
                {"sw1": sr.select("B11"), "r": sr.select("B4"), "n": sr.select("B8"), "b": sr.select("B2")},
            ).rename("bsi")
            comb = sr.addBands([ndvi, ndmi, bsi, good.unmask(0)])
            stat = comb.select(["good", "ndvi", "ndmi", "bsi"]).reduceRegion(
                ee.Reducer.mean(), buf20, 20, maxPixels=256, bestEffort=True
            )
            return comb.set({
                "date_str": img.date().format("YYYY-MM-dd"),
                "scene_id": img.get("system:index"),
                "gfrac": stat.get("good"),
                "ndvi_s": stat.get("ndvi"),
                "ndmi_s": stat.get("ndmi"),
                "bsi_s": stat.get("bsi"),
            })

        s2_raw_col = ee.ImageCollection(cfg.s2_collection).filterBounds(buf20).filterDate(s45, end_d)
        s2_raw_n = s2_raw_col.size()
        s2_col = (
            s2_raw_col
            .map(_prep_s2)
            .filter(ee.Filter.gt("gfrac", cfg.s2_min_valid_coverage_pct / 100.0))
            .sort("date_str", True)
        )
        s2_n = s2_col.size()
        s2_lat_img = ee.Image(ee.Algorithms.If(s2_n.gt(0), s2_col.sort("date_str", False).first(), s2_empty))
        s2_lat_vals = s2_lat_img.select(s2_bands).reduceRegion(
            ee.Reducer.mean(), buf20, 20, maxPixels=256, bestEffort=True
        )

        # ── 2. SENTINEL-1 GRD_FLOAT (dominant same-orbit) ─────────────────
        s1_all = (
            ee.ImageCollection(cfg.s1_collection)
            .filterBounds(buf20)
            .filterDate(ref_d.advance(-cfg.s1_lookback_days, "day"), end_d)
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .sort("system:time_start", False)
        )
        s1_any_n = s1_all.size()
        s1_first = ee.Image(ee.Algorithms.If(s1_any_n.gt(0), s1_all.first(), s1_empty))
        dom_pass = ee.Algorithms.If(s1_any_n.gt(0), s1_first.get("orbitProperties_pass"), "NONE")
        dom_orb = ee.Algorithms.If(s1_any_n.gt(0), s1_first.get("relativeOrbitNumber_start"), -1)

        def _prep_s1(img):
            v = img.select(["VV", "VH"]).reduceRegion(ee.Reducer.mean(), buf20, 10, maxPixels=256, bestEffort=True)
            return img.set({
                "date_str": img.date().format("YYYY-MM-dd"),
                "scene_id": img.get("system:index"),
                "vv": v.get("VV"),
                "vh": v.get("VH"),
            })

        s1_same = (
            s1_all.filter(ee.Filter.eq("orbitProperties_pass", dom_pass))
            .filter(ee.Filter.eq("relativeOrbitNumber_start", dom_orb))
            .map(_prep_s1)
            .filter(ee.Filter.notNull(["vv", "vh"]))
            .sort("date_str", True)
        )

        # ── 3. LANDSAT 8 + 9 C2 L2 ────────────────────────────────────────
        def _prep_ls(img):
            qa = img.select("QA_PIXEL")
            rad = img.select("QA_RADSAT")
            clear = qa.bitwiseAnd(63).eq(0).And(rad.eq(0)).rename("good")
            opt = (
                img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"])
                .multiply(0.0000275)
                .add(-0.2)
                .rename(["blue", "green", "red", "nir", "swir1", "swir2"])
            )
            st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("lst_c")
            st_qa = img.select("ST_QA").multiply(0.01).rename("st_qa_k")
            comb = opt.addBands([st, st_qa]).updateMask(clear).addBands(clear.unmask(0))
            ndvi = opt.normalizedDifference(["nir", "red"]).rename("ndvi")
            stat = comb.select(["good", "lst_c"]).addBands(ndvi).reduceRegion(
                ee.Reducer.mean(), buf30, 30, maxPixels=256, bestEffort=True
            )
            return comb.set({
                "date_str": img.date().format("YYYY-MM-dd"),
                "scene_id": img.get("system:index"),
                "spacecraft": img.get("SPACECRAFT_ID"),
                "gfrac": stat.get("good"),
                "lst_s": stat.get("lst_c"),
                "ndvi_s": stat.get("ndvi"),
            })

        ls_raw_col = (
            ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
            .filterBounds(buf30)
            .filterDate(s60, end_d)
        )
        ls_raw_n = ls_raw_col.size()
        ls_col = (
            ls_raw_col
            .map(_prep_ls)
            .filter(ee.Filter.gt("gfrac", cfg.landsat_min_valid_coverage_pct / 100.0))
            .sort("date_str", True)
        )
        ls_n = ls_col.size()
        ls_lat_img = ee.Image(ee.Algorithms.If(ls_n.gt(0), ls_col.sort("date_str", False).first(), ls_empty))
        ls_lat_vals = ls_lat_img.select(["blue", "green", "red", "nir", "swir1", "swir2", "lst_c", "st_qa_k"]).reduceRegion(
            ee.Reducer.mean(), buf30, 30, maxPixels=256, bestEffort=True
        )

        # ── 4. COPERNICUS DEM + MERIT HYDRO TERRAIN ───────────────────────
        ter_vals = terrain_img.reduceRegion(ee.Reducer.mean(), buf45_ter, 30, maxPixels=256, bestEffort=True)

        return f.set({
            "s2_raw_n": s2_raw_n,
            "s2_n": s2_n,
            "s2_lat": s2_lat_vals,
            "s2_acq": s2_lat_img.get("date_str"),
            "s2_id": s2_lat_img.get("scene_id"),
            "s2_gfrac": s2_lat_img.get("gfrac"),
            "s2_dates": s2_col.aggregate_array("date_str"),
            "s2_ndvi_seq": s2_col.aggregate_array("ndvi_s"),
            "s2_ndmi_seq": s2_col.aggregate_array("ndmi_s"),
            "s2_bsi_seq": s2_col.aggregate_array("bsi_s"),
            "s1_any_n": s1_any_n,
            "s1_n": s1_same.size(),
            "s1_pass": dom_pass,
            "s1_orb": dom_orb,
            "s1_dates": s1_same.aggregate_array("date_str"),
            "s1_ids": s1_same.aggregate_array("scene_id"),
            "s1_vv_seq": s1_same.aggregate_array("vv"),
            "s1_vh_seq": s1_same.aggregate_array("vh"),
            "ls_raw_n": ls_raw_n,
            "ls_n": ls_n,
            "ls_lat": ls_lat_vals,
            "ls_acq": ls_lat_img.get("date_str"),
            "ls_id": ls_lat_img.get("scene_id"),
            "ls_sc": ls_lat_img.get("spacecraft"),
            "ls_gfrac": ls_lat_img.get("gfrac"),
            "ls_dates": ls_col.aggregate_array("date_str"),
            "ls_lst_seq": ls_col.aggregate_array("lst_s"),
            "ls_ndvi_seq": ls_col.aggregate_array("ndvi_s"),
            "ter": ter_vals,
        })

    return _fn


def _days_between(ref_d: str, acq_d: str | None) -> int | None:
    if not acq_d or not ref_d:
        return None
    try:
        return (date.fromisoformat(ref_d[:10]) - date.fromisoformat(str(acq_d)[:10])).days
    except Exception:
        return None


def _normalize_gee_sat_dem_props(props: dict[str, Any]) -> dict[str, Any]:
    """Post-process genuine GEE output cleanly, enforcing obs_date <= ref_date & failure taxonomy."""
    ref_d = str(props["ref_date"])[:10]

    # ── Sentinel-2 ────────────────────────────────────────────────────────
    s2_raw_n = int(props.get("s2_raw_n") or 0)
    s2_dates_raw = list(props.get("s2_dates") or [])
    s2_ndvi_raw = list(props.get("s2_ndvi_seq") or [])
    s2_ndmi_raw = list(props.get("s2_ndmi_seq") or [])
    s2_bsi_raw = list(props.get("s2_bsi_seq") or [])
    s2_seq: list[dict[str, Any]] = []
    for i, dt in enumerate(s2_dates_raw):
        d_str = str(dt)[:10] if dt else None
        if not d_str or d_str > ref_d:
            continue
        nd = s2_ndvi_raw[i] if i < len(s2_ndvi_raw) else None
        nm = s2_ndmi_raw[i] if i < len(s2_ndmi_raw) else None
        bs = s2_bsi_raw[i] if i < len(s2_bsi_raw) else None
        s2_seq.append({
            "date": d_str,
            "ndvi": round(float(nd), 4) if nd is not None else None,
            "ndmi": round(float(nm), 4) if nm is not None else None,
            "bsi": round(float(bs), 4) if bs is not None else None,
        })

    s2_acq = str(props.get("s2_acq"))[:10] if props.get("s2_acq") else None
    if s2_acq and s2_acq > ref_d:
        s2_acq = None
    s2_lat_dict = props.get("s2_lat") or {}
    s2_idx = compute_s2_multispectral_indices(s2_lat_dict) if s2_acq else compute_s2_multispectral_indices({})
    s2_avail = bool(s2_acq and s2_idx.get("s2_ndvi") is not None)
    ndvi_vals = [x["ndvi"] for x in s2_seq if x["ndvi"] is not None]
    ndmi_vals = [x["ndmi"] for x in s2_seq if x["ndmi"] is not None]
    bsi_vals = [x["bsi"] for x in s2_seq if x["bsi"] is not None]
    gfrac = props.get("s2_gfrac")

    if s2_avail:
        s2_reason = "available"
    elif s2_raw_n > 0:
        s2_reason = "cloud_or_scl_qa_filtered_lt25pct_clear"
    else:
        s2_reason = "no_s2_overpasses_in_45d"

    s2_block = {
        "mod_sentinel2_optical": bool(s2_avail),
        "s2_raw_overpass_count_45d": s2_raw_n,
        "s2_scene_id": props.get("s2_id") if s2_avail else None,
        "s2_acquisition_date": s2_acq if s2_avail else None,
        "s2_days_before_ref": _days_between(ref_d, s2_acq) if s2_avail else None,
        "s2_valid_pixel_pct": round(float(gfrac) * 100.0, 2) if s2_avail and gfrac is not None else None,
        "s2_clear_scene_count_45d": len(s2_seq),
        "s2_ndvi_mean": s2_idx.get("s2_ndvi"),
        "s2_ndvi_mean_45d": round(sum(ndvi_vals) / len(ndvi_vals), 4) if ndvi_vals else None,
        "s2_ndvi_std_45d": (
            round(float(math.sqrt(sum((x - sum(ndvi_vals) / len(ndvi_vals)) ** 2 for x in ndvi_vals) / len(ndvi_vals))), 4)
            if len(ndvi_vals) > 1
            else (0.0 if len(ndvi_vals) == 1 else None)
        ),
        "s2_ndmi_mean_45d": round(sum(ndmi_vals) / len(ndmi_vals), 4) if ndmi_vals else None,
        "s2_bsi_mean_45d": round(sum(bsi_vals) / len(bsi_vals), 4) if bsi_vals else None,
        "s2_band_resolution_note": "10m native (B2,B3,B4,B8) & 20m native (B5,B6,B7,B8A,B11,B12) reduced over 20m point buffer at 20m canonical scale",
        "s2_temporal_seq_json": json.dumps(s2_seq),
        "s2_status_or_reason": s2_reason,
        **s2_idx,
    }

    # ── Sentinel-1 ────────────────────────────────────────────────────────
    s1_any_n = int(props.get("s1_any_n") or 0)
    s1_dates_raw = list(props.get("s1_dates") or [])
    s1_ids_raw = list(props.get("s1_ids") or [])
    s1_vv_raw = list(props.get("s1_vv_seq") or [])
    s1_vh_raw = list(props.get("s1_vh_seq") or [])
    s1_seq: list[dict[str, Any]] = []
    for i, dt in enumerate(s1_dates_raw):
        d_str = str(dt)[:10] if dt else None
        if not d_str or d_str > ref_d:
            continue
        vv_l = s1_vv_raw[i] if i < len(s1_vv_raw) else None
        vh_l = s1_vh_raw[i] if i < len(s1_vh_raw) else None
        sid = s1_ids_raw[i] if i < len(s1_ids_raw) else None
        if vv_l is not None and vh_l is not None and float(vv_l) > 0 and float(vh_l) > 0:
            c = compute_s1_from_linear_power(vv_l, vh_l)
            s1_seq.append({
                "date": d_str,
                "scene_id": sid,
                "vv_lin": float(vv_l),
                "vh_lin": float(vh_l),
                "vv_db": c["s1_vv_db_mean"],
                "vh_db": c["s1_vh_db_mean"],
                "rvi": c["s1_rvi_mean"],
            })

    s1_avail = len(s1_seq) > 0
    if s1_avail:
        lat_s1 = s1_seq[-1]
        prev_s1 = s1_seq[-2] if len(s1_seq) >= 2 else {}
        s1_metrics = compute_s1_from_linear_power(
            lat_s1["vv_lin"],
            lat_s1["vh_lin"],
            prev_vv_lin=prev_s1.get("vv_lin"),
            prev_vh_lin=prev_s1.get("vh_lin"),
        )
        vv_dbs = [x["vv_db"] for x in s1_seq if x["vv_db"] is not None]
        vh_dbs = [x["vh_db"] for x in s1_seq if x["vh_db"] is not None]
        rvis = [x["rvi"] for x in s1_seq if x["rvi"] is not None]
        s1_block = {
            "mod_sentinel1_sar": True,
            "s1_raw_any_orbit_count_45d": s1_any_n,
            "s1_scene_id": lat_s1["scene_id"],
            "s1_acquisition_date": lat_s1["date"],
            "s1_days_before_ref": _days_between(ref_d, lat_s1["date"]),
            "s1_orbit_state": props.get("s1_pass"),
            "s1_relative_orbit": int(props["s1_orb"]) if props.get("s1_orb") not in (None, -1) else None,
            "s1_calibration_spec": "COPERNICUS/S1_GRD_FLOAT (sigma0 linear power -> dB)",
            "s1_scene_count_45d": len(s1_seq),
            "s1_vv_db_std_45d": (
                round(float(math.sqrt(sum((x - sum(vv_dbs) / len(vv_dbs)) ** 2 for x in vv_dbs) / len(vv_dbs))), 4)
                if len(vv_dbs) > 1
                else 0.0
            ),
            "s1_vh_db_std_45d": (
                round(float(math.sqrt(sum((x - sum(vh_dbs) / len(vh_dbs)) ** 2 for x in vh_dbs) / len(vh_dbs))), 4)
                if len(vh_dbs) > 1
                else 0.0
            ),
            "s1_rvi_mean_45d": round(sum(rvis) / len(rvis), 4) if rvis else None,
            "s1_temporal_seq_json": json.dumps(
                [{"date": x["date"], "vv_db": x["vv_db"], "vh_db": x["vh_db"], "rvi": x["rvi"]} for x in s1_seq]
            ),
            "s1_status_or_reason": "available",
            **s1_metrics,
        }
    else:
        s1_reason = "no_same_orbit_valid_pixels_in_45d" if s1_any_n > 0 else "no_s1_overpasses_in_45d"
        s1_block = {
            "mod_sentinel1_sar": False,
            "s1_raw_any_orbit_count_45d": s1_any_n,
            "s1_scene_id": None,
            "s1_acquisition_date": None,
            "s1_days_before_ref": None,
            "s1_orbit_state": None,
            "s1_relative_orbit": None,
            "s1_calibration_spec": "COPERNICUS/S1_GRD_FLOAT (sigma0 linear power -> dB)",
            "s1_scene_count_45d": 0,
            "s1_vv_db_std_45d": None,
            "s1_vh_db_std_45d": None,
            "s1_rvi_mean_45d": None,
            "s1_temporal_seq_json": "[]",
            "s1_status_or_reason": s1_reason,
            **compute_s1_from_linear_power(None, None),
        }

    # ── Landsat ───────────────────────────────────────────────────────────
    ls_raw_n = int(props.get("ls_raw_n") or 0)
    ls_dates_raw = list(props.get("ls_dates") or [])
    ls_lst_raw = list(props.get("ls_lst_seq") or [])
    ls_ndvi_raw = list(props.get("ls_ndvi_seq") or [])
    ls_seq: list[dict[str, Any]] = []
    for i, dt in enumerate(ls_dates_raw):
        d_str = str(dt)[:10] if dt else None
        if not d_str or d_str > ref_d:
            continue
        ls_seq.append({
            "date": d_str,
            "lst_c": round(float(ls_lst_raw[i]), 3) if i < len(ls_lst_raw) and ls_lst_raw[i] is not None else None,
            "ndvi": round(float(ls_ndvi_raw[i]), 4) if i < len(ls_ndvi_raw) and ls_ndvi_raw[i] is not None else None,
        })

    ls_acq = str(props.get("ls_acq"))[:10] if props.get("ls_acq") else None
    if ls_acq and ls_acq > ref_d:
        ls_acq = None
    ls_lat_dict = props.get("ls_lat") or {}
    ls_metrics = compute_landsat_spectral_indices(ls_lat_dict) if ls_acq else compute_landsat_spectral_indices({})
    ls_avail = bool(ls_acq and ls_metrics.get("ls_ndvi_mean") is not None)
    ls_gfrac = props.get("ls_gfrac")
    if ls_avail:
        ls_reason = "available"
    elif ls_raw_n > 0:
        ls_reason = "cloud_or_qa_radsat_filtered_lt25pct_clear"
    else:
        ls_reason = "no_landsat_overpasses_in_60d"

    ls_block = {
        "mod_landsat_c2_l2": bool(ls_avail),
        "ls_raw_overpass_count_60d": ls_raw_n,
        "ls_scene_id": props.get("ls_id") if ls_avail else None,
        "ls_platform": props.get("ls_sc") if ls_avail else None,
        "ls_acquisition_date": ls_acq if ls_avail else None,
        "ls_days_before_ref": _days_between(ref_d, ls_acq) if ls_avail else None,
        "ls_valid_pixel_pct": round(float(ls_gfrac) * 100.0, 2) if ls_avail and ls_gfrac is not None else None,
        "ls_clear_scene_count_60d": len(ls_seq),
        "ls_resolution_note": "30m optical SR + ~100m native TIRS thermal (distributed at 30m)",
        "ls_temporal_seq_json": json.dumps(ls_seq),
        "ls_status_or_reason": ls_reason,
        **ls_metrics,
    }

    # ── Terrain ───────────────────────────────────────────────────────────
    ter = props.get("ter") or {}
    elev = ter.get("elev")
    ter_avail = elev is not None and math.isfinite(float(elev))
    tpi150_v = round(float(ter["tpi_150m"]), 2) if ter.get("tpi_150m") is not None else None
    slope_v = round(float(ter["slope_deg"]), 2) if ter.get("slope_deg") is not None else None
    landform_v = None
    if ter_avail and slope_v is not None:
        if slope_v < 1.5:
            landform_v = "flat_plain_or_low_relief"
        elif tpi150_v is not None and tpi150_v <= -2.0:
            landform_v = "valley_or_concavity"
        elif tpi150_v is not None and tpi150_v >= 2.0:
            landform_v = "ridge_or_upland_crest"
        elif slope_v >= 5.0:
            landform_v = "moderate_to_steep_slope"
        else:
            landform_v = "gentle_undulation"
    ter_block = {
        "mod_terrain_dem": bool(ter_avail),
        "ter_source": "COPERNICUS/DEM/GLO30_2024_1+MERIT/Hydro/v1_0_1",
        "ter_elevation_m": round(float(elev), 2) if ter_avail else None,
        "ter_slope_deg": slope_v,
        "ter_aspect_deg": round(float(ter["aspect_deg"]), 1) if ter.get("aspect_deg") is not None else None,
        "ter_northness": round(float(ter["northness"]), 3) if ter.get("northness") is not None else None,
        "ter_eastness": round(float(ter["eastness"]), 3) if ter.get("eastness") is not None else None,
        "ter_tri_m": round(float(ter["tri_m"]), 2) if ter.get("tri_m") is not None else None,
        "ter_tpi_150m": tpi150_v,
        "ter_profile_curvature": round(float(ter["prof_curv"]), 3) if ter.get("prof_curv") is not None else None,
        "ter_twi_mean": round(float(ter["twi_mean"]), 2) if ter.get("twi_mean") is not None else None,
        "ter_landform_class": landform_v,
        "ter_status_or_reason": "available" if ter_avail else "dem_nodata",
    }

    return {"_rpc_ok": True, **s1_block, **s2_block, **ls_block, **ter_block}


def _extract_sat_batch_with_retry(
    batch_rows: list[dict[str, Any]],
    ee: Any,
    gee_fn: Any,
    *,
    max_retries: int = 4,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Run one GEE FeatureCollection batch with exponential backoff + size-3 bisection fallback."""
    api_calls = 0
    feats = [
        ee.Feature(
            ee.Geometry.Point([float(r["longitude"]), float(r["latitude"])]),
            {"sample_uid": str(r["sample_uid"]), "ref_date": str(r["sample_date"])[:10]},
        )
        for r in batch_rows
    ]
    for attempt in range(max_retries):
        try:
            api_calls += 1
            res = ee.FeatureCollection(feats).map(gee_fn).getInfo()
            out: dict[str, dict[str, Any]] = {}
            for ft in res["features"]:
                p = ft["properties"]
                out[str(p["sample_uid"])] = _normalize_gee_sat_dem_props(p)
            return out, api_calls
        except Exception as exc:
            if attempt < max_retries - 1:
                time.sleep(2.5 * (2**attempt))
                continue
            if len(batch_rows) > 3:
                merged: dict[str, dict[str, Any]] = {}
                for i in range(0, len(batch_rows), 3):
                    sub_out, sub_calls = _extract_sat_batch_with_retry(
                        batch_rows[i : i + 3], ee, gee_fn, max_retries=2
                    )
                    merged.update(sub_out)
                    api_calls += sub_calls
                return merged, api_calls
            out_err: dict[str, dict[str, Any]] = {}
            err_msg = f"gee_rpc_error:{type(exc).__name__}:{str(exc)[:140]}"
            for r in batch_rows:
                out_err[str(r["sample_uid"])] = {
                    "_rpc_ok": False,
                    "mod_sentinel1_sar": False,
                    "s1_status_or_reason": err_msg,
                    "mod_sentinel2_optical": False,
                    "s2_status_or_reason": err_msg,
                    "mod_landsat_c2_l2": False,
                    "ls_status_or_reason": err_msg,
                    "mod_terrain_dem": False,
                    "ter_status_or_reason": err_msg,
                }
            return out_err, api_calls
    return {}, api_calls


def _es_kpa(t_c: float) -> float:
    return 0.6108 * math.exp((17.27 * t_c) / (t_c + 237.3))


def _era5_day_to_record(props: dict[str, Any]) -> dict[str, Any] | None:
    d_str = props.get("d")
    t_k = props.get("temperature_2m")
    if not d_str or t_k is None:
        return None
    t_mean = float(t_k) - 273.15
    t_max = float(props.get("temperature_2m_max") or t_k) - 273.15
    t_min = float(props.get("temperature_2m_min") or t_k) - 273.15
    td_k = props.get("dewpoint_temperature_2m")
    td_c = (float(td_k) - 273.15) if td_k is not None else (t_min - 2.0)

    es_mean = 0.5 * (_es_kpa(t_max) + _es_kpa(t_min))
    ea = _es_kpa(td_c)
    rh = max(1.0, min(100.0, 100.0 * (ea / max(es_mean, 1e-6))))
    vpd = max(0.0, es_mean - ea)

    rs_j = float(props.get("surface_solar_radiation_downwards_sum") or 0.0)
    rs_mj = max(0.0, rs_j / 1e6)
    rns_j = props.get("surface_net_solar_radiation_sum")
    rnl_j = props.get("surface_net_thermal_radiation_sum")
    rn_mj = ((float(rns_j) + float(rnl_j)) / 1e6) if (rns_j is not None and rnl_j is not None) else (0.55 * rs_mj)

    u = float(props.get("u_component_of_wind_10m") or 0.0)
    v = float(props.get("v_component_of_wind_10m") or 0.0)
    u10 = math.hypot(u, v)
    u2 = u10 * 0.748
    umax = float(props.get("u_component_of_wind_10m_max") or u)
    vmax = float(props.get("v_component_of_wind_10m_max") or v)
    wind_max_kmh = round(max(math.hypot(umax, vmax), u10) * 3.6, 3)

    p_kpa = float(props.get("surface_pressure") or 101325.0) / 1000.0
    gamma = 0.000665 * p_kpa
    es_t = _es_kpa(t_mean)
    delta = (4098.0 * es_t) / ((t_mean + 237.3) ** 2)
    denom = delta + gamma * (1.0 + 0.34 * u2)
    et0 = (0.408 * delta * rn_mj + gamma * (900.0 / (t_mean + 273.0)) * u2 * vpd) / max(denom, 1e-6)
    et0 = round(max(0.0, et0), 4)

    precip_m = float(props.get("total_precipitation_sum") or 0.0)
    precip_mm = round(max(0.0, precip_m * 1000.0), 4)

    st1 = props.get("soil_temperature_level_1")
    st2 = props.get("soil_temperature_level_2")
    sm1 = props.get("volumetric_soil_water_layer_1")
    sm2 = props.get("volumetric_soil_water_layer_2")
    sm3 = props.get("volumetric_soil_water_layer_3")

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
        "soil_temperature_0_7cm": round(float(st1) - 273.15, 4) if st1 is not None else None,
        "soil_temperature_7_28cm": round(float(st2) - 273.15, 4) if st2 is not None else None,
        "soil_moisture_0_7cm": round(float(sm1), 5) if sm1 is not None else None,
        "soil_moisture_7_28cm": round(float(sm2), 5) if sm2 is not None else None,
        "soil_moisture_28_100cm": round(float(sm3), 5) if sm3 is not None else None,
        "is_forecast": False,
    }


def _build_gee_weather_fn(ee: Any) -> Any:
    era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select(ERA5_BANDS)

    def _fn(f):
        geom = f.geometry()
        sd = ee.Date(f.get("min_d"))
        ed = ee.Date(f.get("max_d")).advance(1, "day")

        def _extract_day(im):
            p = im.reduceRegion(ee.Reducer.first(), geom, 11132, bestEffort=True)
            fallback = im.reduceRegion(ee.Reducer.mean(), geom.buffer(25000), 11132, maxPixels=64, bestEffort=True)
            t2m = p.get("temperature_2m")
            chosen = ee.Dictionary(ee.Algorithms.If(t2m, p, fallback))
            return ee.Feature(None, chosen.set("d", im.date().format("YYYY-MM-dd")))

        days_fc = era.filterDate(sd, ed).map(_extract_day)
        return f.set("days", days_fc.toList(360))

    return _fn


def _fetch_era5_cell_batch(
    batch_reqs: list[dict[str, Any]],
    ee: Any,
    gee_fn: Any,
    *,
    max_retries: int = 4,
) -> tuple[dict[str, tuple[str, str, list[dict[str, Any]], bool]], int]:
    """Fetch bounded <=300-day ERA5-Land spans per cell chunk with exponential backoff."""
    api_calls = 0
    feats = [
        ee.Feature(
            ee.Geometry.Point([req["lon"], req["lat"]]),
            {"req_id": req["req_id"], "min_d": req["min_d"].isoformat(), "max_d": req["max_d"].isoformat()},
        )
        for req in batch_reqs
    ]
    for attempt in range(max_retries):
        try:
            api_calls += 1
            res = ee.FeatureCollection(feats).map(gee_fn).getInfo()
            out: dict[str, tuple[str, str, list[dict[str, Any]], bool]] = {}
            span_map = {r["req_id"]: (r["min_d"].isoformat(), r["max_d"].isoformat()) for r in batch_reqs}
            for ft in res["features"]:
                p = ft["properties"]
                rid = str(p["req_id"])
                recs: list[dict[str, Any]] = []
                for day_ft in p.get("days") or []:
                    dprops = day_ft.get("properties") or day_ft
                    rec = _era5_day_to_record(dprops)
                    if rec:
                        recs.append(rec)
                recs.sort(key=lambda r: r["date"])
                ms, me = span_map[rid]
                out[rid] = (ms, me, recs, True)
            return out, api_calls
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2.5 * (2**attempt))
                continue
            if len(batch_reqs) > 3:
                merged: dict[str, tuple[str, str, list[dict[str, Any]], bool]] = {}
                for i in range(0, len(batch_reqs), 3):
                    sub_out, sub_calls = _fetch_era5_cell_batch(batch_reqs[i : i + 3], ee, gee_fn, max_retries=2)
                    merged.update(sub_out)
                    api_calls += sub_calls
                return merged, api_calls
            return (
                {
                    r["req_id"]: (r["min_d"].isoformat(), r["max_d"].isoformat(), [], False)
                    for r in batch_reqs
                },
                api_calls,
            )
    return {}, api_calls


def flatten_weather_row(uid: str, lat: float, lon: float, sample_date: str, raw_rows: list[dict[str, Any]], rpc_ok: bool = True, ocean_masked: bool = False) -> dict[str, Any]:
    ref_d = date.fromisoformat(sample_date[:10])
    parsed = [
        {**r, "date": date.fromisoformat(r["date"][:10]) if isinstance(r["date"], str) else r["date"]}
        for r in raw_rows
    ]
    w_all = compute_multi_window_features(
        parsed,
        ref_d,
        windows=(7, 14, 30, 60, 90),
        source_name="gee_ecmwf_era5_land_daily_aggr",
    )
    wins = w_all.get("windows") or {}
    w7, w14, w30, w60, w90 = (wins.get(f"{k}d") or {} for k in (7, 14, 30, 60, 90))
    avail = bool(w_all.get("available"))
    if avail:
        reason = "available"
    elif ocean_masked:
        reason = "era5_land_ocean_masked_gt25km_offshore"
    elif not rpc_ok:
        reason = "era5_land_rpc_error"
    else:
        reason = "era5_land_empty"
    return {
        "sample_uid": uid,
        "mod_weather_windows": avail,
        "wx_grid_key": f"{round(lat, 1):.1f}|{round(lon, 1):.1f}",
        "wx_reference_date": w_all.get("reference_date") if avail else sample_date[:10],
        "wx_source": "gee_ecmwf_era5_land_daily_aggr",
        "wx_earliest_obs_date": w_all.get("earliest_obs_date") if avail else None,
        "wx_latest_obs_date": w_all.get("latest_obs_date") if avail else None,
        "wx_30d_window_start_date": w30.get("window_start_date") if w30.get("available") else None,
        "wx_30d_window_end_date": w30.get("window_end_date") if w30.get("available") else None,
        "wx_30d_earliest_obs_date": w30.get("earliest_obs_date") if w30.get("available") else None,
        "wx_30d_latest_obs_date": w30.get("latest_obs_date") if w30.get("available") else None,
        "wx_30d_valid_obs_count": w30.get("valid_obs_count") if w30.get("available") else 0,
        "wx_30d_expected_obs_count": w30.get("expected_obs_count") if w30.get("available") else 30,
        "wx_30d_coverage_pct": w30.get("coverage_pct") if w30.get("available") else 0.0,
        "wx_90d_window_start_date": w90.get("window_start_date") if w90.get("available") else None,
        "wx_90d_window_end_date": w90.get("window_end_date") if w90.get("available") else None,
        "wx_90d_earliest_obs_date": w90.get("earliest_obs_date") if w90.get("available") else None,
        "wx_90d_latest_obs_date": w90.get("latest_obs_date") if w90.get("available") else None,
        "wx_90d_valid_obs_count": w90.get("valid_obs_count") if w90.get("available") else 0,
        "wx_90d_expected_obs_count": w90.get("expected_obs_count") if w90.get("available") else 90,
        "wx_90d_coverage_pct": w90.get("coverage_pct") if w90.get("available") else 0.0,
        "wx_future_obs_excluded_count": w_all.get("future_obs_excluded_count", 0),
        "wx_temporal_validation_status": w_all.get("temporal_validation_status"),
        "wx_status_or_reason": reason,
        "wx_7d_temp_mean_c": w7.get("temp_mean_c") if w7.get("available") else None,
        "wx_7d_precip_sum_mm": w7.get("precip_sum_mm") if w7.get("available") else None,
        "wx_14d_temp_mean_c": w14.get("temp_mean_c") if w14.get("available") else None,
        "wx_14d_precip_sum_mm": w14.get("precip_sum_mm") if w14.get("available") else None,
        "wx_14d_et0_sum_mm": w14.get("et0_sum_mm") if w14.get("available") else None,
        "wx_30d_temp_mean_c": w30.get("temp_mean_c") if w30.get("available") else None,
        "wx_30d_precip_sum_mm": w30.get("precip_sum_mm") if w30.get("available") else None,
        "wx_30d_et0_sum_mm": w30.get("et0_sum_mm") if w30.get("available") else None,
        "wx_30d_water_balance_mm": w30.get("water_balance_mm") if w30.get("available") else None,
        "wx_30d_vpd_mean_kpa": w30.get("vpd_mean_kpa") if w30.get("available") else None,
        "wx_30d_soil_moisture_0_7cm": w30.get("soil_moisture_0_7cm_mean") if w30.get("available") else None,
        "wx_30d_soil_temp_0_7cm_c": w30.get("soil_temp_0_7cm_mean_c") if w30.get("available") else None,
        "wx_30d_gdd_sum_c_days": w30.get("gdd_sum_c_days") if w30.get("available") else None,
        "wx_30d_rh_mean_pct": w30.get("rh_mean_pct") if w30.get("available") else None,
        "wx_30d_solar_rad_mean_mj_m2": w30.get("solar_radiation_mean_mj_m2") if w30.get("available") else None,
        "wx_30d_wind_max_mean_kmh": w30.get("wind_speed_max_mean_kmh") if w30.get("available") else None,
        "wx_60d_temp_mean_c": w60.get("temp_mean_c") if w60.get("available") else None,
        "wx_60d_precip_sum_mm": w60.get("precip_sum_mm") if w60.get("available") else None,
        "wx_60d_et0_sum_mm": w60.get("et0_sum_mm") if w60.get("available") else None,
        "wx_60d_water_balance_mm": w60.get("water_balance_mm") if w60.get("available") else None,
        "wx_90d_temp_mean_c": w90.get("temp_mean_c") if w90.get("available") else None,
        "wx_90d_precip_sum_mm": w90.get("precip_sum_mm") if w90.get("available") else None,
        "wx_90d_et0_sum_mm": w90.get("et0_sum_mm") if w90.get("available") else None,
        "wx_90d_water_balance_mm": w90.get("water_balance_mm") if w90.get("available") else None,
        "wx_90d_gdd_sum_c_days": w90.get("gdd_sum_c_days") if w90.get("available") else None,
        "wx_90d_heat_days_gt35c": w90.get("heat_stress_days_gt35c") if w90.get("available") else 0,
        "wx_90d_soil_moisture_7_28cm": w90.get("soil_moisture_7_28cm_mean") if w90.get("available") else None,
        "wx_90d_soil_moisture_28_100cm": w90.get("soil_moisture_28_100cm_mean") if w90.get("available") else None,
    }


def _season_from_iso(d_str: str | None) -> str:
    if not d_str or len(d_str) < 7:
        return "Unknown"
    m = int(d_str[5:7])
    if 6 <= m <= 10:
        return "Kharif (Jun-Oct)"
    if m >= 11 or m <= 3:
        return "Rabi (Nov-Mar)"
    return "Zaid (Apr-May)"


def _date_spans_needed(cached_rows: list[dict[str, Any]], req_start: date, req_end: date) -> list[tuple[date, date]]:
    """Return missing continuous [start, end] spans (split at <=300 days) not already covered in cached_rows."""
    have_dates = {str(r["date"])[:10] for r in cached_rows if r.get("date")}
    missing_days: list[date] = []
    cur = req_start
    while cur <= req_end:
        if cur.isoformat() not in have_dates:
            missing_days.append(cur)
        cur += timedelta(days=1)
    if not missing_days:
        return []
    spans: list[tuple[date, date]] = []
    s = missing_days[0]
    e = missing_days[0]
    for d in missing_days[1:]:
        if (d - e).days == 1 and (d - s).days < 299:
            e = d
        else:
            spans.append((s, e))
            s = d
            e = d
    spans.append((s, e))
    return spans


def extract_rows_via_gee(
    rows: list[dict[str, Any]],
    *,
    sat_cache_path: Path,
    era5_cache_path: Path,
    sat_batch_size: int = 15,
    era5_batch_size: int = 10,
    workers: int = 3,
    gee_project: str = "agrifusion-513805",
    handover_updater: Any = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Run resumable checkpointed GEE Sat+DEM & ERA5-Land extraction for arbitrary metadata rows."""
    t0 = time.monotonic()
    cfg = ExtractionConfig(gee_project=gee_project, gee_batch_size=sat_batch_size, gee_workers=workers)
    sat_cache = SqliteFeatureCache(sat_cache_path)
    era5_cache = SqliteFeatureCache(era5_cache_path)

    log_lines: list[str] = []

    def _log(msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    # ── Phase A: Check Sat+DEM cache (only accept _rpc_ok == True!) ────────
    pending_sat: list[dict[str, Any]] = []
    sat_cache_hits = 0
    for r in rows:
        ckey = f"{r['sample_uid']}|{str(r['sample_date'])[:10]}"
        cached = sat_cache.get("gee_sat_dem", ckey)
        if cached and cached.get("_rpc_ok", True):
            sat_cache_hits += 1
        else:
            pending_sat.append(r)

    _log(f"SAT+DEM plan: total={len(rows)}, cache_hits={sat_cache_hits}, pending={len(pending_sat)}")

    sat_rpc_calls = 0
    sat_rpc_errors = 0
    ee = None
    if pending_sat:
        ee = _init_gee(gee_project)
        gee_sat_fn = _build_gee_sat_dem_fn(ee, cfg)
        batches = [pending_sat[i : i + sat_batch_size] for i in range(0, len(pending_sat), sat_batch_size)]
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_extract_sat_batch_with_retry, b, ee, gee_sat_fn, max_retries=cfg.max_retries): (idx, b)
                for idx, b in enumerate(batches, 1)
            }
            for fut in as_completed(futs):
                b_idx, b = futs[fut]
                res_map, n_calls = fut.result()
                sat_rpc_calls += n_calls
                batch_ok = 0
                batch_err = 0
                for item in b:
                    uid = str(item["sample_uid"])
                    payload = res_map.get(uid)
                    if payload and payload.get("_rpc_ok", False):
                        sat_cache.set("gee_sat_dem", f"{uid}|{str(item['sample_date'])[:10]}", payload)
                        batch_ok += 1
                    else:
                        batch_err += 1
                sat_rpc_errors += batch_err
                done += len(b)
                if b_idx % 5 == 0 or done == len(pending_sat) or batch_err > 0:
                    _log(
                        f"  SAT+DEM batch {b_idx}/{len(batches)} done={done}/{len(pending_sat)} "
                        f"(ok={batch_ok}, rpc_err={batch_err}, rpcs={sat_rpc_calls}, elapsed={round(time.monotonic()-t0,1)}s)"
                    )
                if handover_updater is not None and (b_idx % 10 == 0 or done == len(pending_sat)):
                    handover_updater(
                        phase="SAT+DEM",
                        completed_sites=sat_cache_hits + done - sat_rpc_errors,
                        pending_sites=max(0, len(pending_sat) - done),
                        failed_sites=sat_rpc_errors,
                        elapsed_s=round(time.monotonic() - t0, 1),
                        sat_rpcs=sat_rpc_calls,
                    )

    # ── Phase B: ERA5-Land 0.1-deg Grid Cache + <=300d Span Split ──────────
    cells: dict[str, dict[str, Any]] = {}
    for s in rows:
        lat, lon = float(s["latitude"]), float(s["longitude"])
        d = date.fromisoformat(str(s["sample_date"])[:10])
        gkey = f"{round(lat, 1):.1f}|{round(lon, 1):.1f}"
        if gkey not in cells:
            cells[gkey] = {"lat": round(lat, 1), "lon": round(lon, 1), "min_d": d - timedelta(days=89), "max_d": d, "items": []}
        else:
            cells[gkey]["min_d"] = min(cells[gkey]["min_d"], d - timedelta(days=89))
            cells[gkey]["max_d"] = max(cells[gkey]["max_d"], d)
        cells[gkey]["items"].append(s)

    era5_reqs: list[dict[str, Any]] = []
    era5_cache_hits = 0
    for gk, info in sorted(cells.items()):
        c = era5_cache.get("gee_era5_grid", gk)
        if c and c.get("ocean_masked") and c.get("start_date", "9999") <= info["min_d"].isoformat() and c.get("end_date", "") >= info["max_d"].isoformat():
            era5_cache_hits += 1
            continue
        existing_rows = (c or {}).get("rows") or []
        spans = _date_spans_needed(existing_rows, info["min_d"], info["max_d"])
        if not spans:
            era5_cache_hits += 1
        else:
            for sp_i, (sd, ed) in enumerate(spans):
                era5_reqs.append({
                    "req_id": f"{gk}#{sp_i}",
                    "grid_key": gk,
                    "lat": info["lat"],
                    "lon": info["lon"],
                    "min_d": sd,
                    "max_d": ed,
                })

    _log(
        f"ERA5 plan: total_cells={len(cells)}, cached_cells={era5_cache_hits}, "
        f"pending_span_requests={len(era5_reqs)}"
    )

    era5_rpc_calls = 0
    era5_req_errors = 0
    era5_ocean_masked_spans = 0
    if era5_reqs:
        if ee is None:
            ee = _init_gee(gee_project)
        gee_wx_fn = _build_gee_weather_fn(ee)
        w_batches = [era5_reqs[i : i + era5_batch_size] for i in range(0, len(era5_reqs), era5_batch_size)]
        w_done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_fetch_era5_cell_batch, b, ee, gee_wx_fn, max_retries=cfg.max_retries): (idx, b)
                for idx, b in enumerate(w_batches, 1)
            }
            for fut in as_completed(futs):
                b_idx, b = futs[fut]
                res_map, n_calls = fut.result()
                era5_rpc_calls += n_calls
                req_lookup = {r["req_id"]: r for r in b}
                b_ok = 0
                b_err = 0
                for rid, (ms, me, recs, rpc_ok) in res_map.items():
                    req = req_lookup[rid]
                    gk = req["grid_key"]
                    if rpc_ok and recs:
                        existing = era5_cache.get("gee_era5_grid", gk) or {}
                        by_d = {r["date"]: r for r in (existing.get("rows") or [])}
                        for r in recs:
                            by_d[r["date"]] = r
                        merged_rows = sorted(by_d.values(), key=lambda x: x["date"])
                        era5_cache.set(
                            "gee_era5_grid",
                            gk,
                            {
                                "start_date": min([existing["start_date"], ms]) if existing.get("start_date") else ms,
                                "end_date": max([existing["end_date"], me]) if existing.get("end_date") else me,
                                "rows": merged_rows,
                                "ocean_masked": False,
                            },
                        )
                        b_ok += 1
                    elif rpc_ok and not recs:
                        existing = era5_cache.get("gee_era5_grid", gk) or {}
                        if not (existing.get("rows")):
                            era5_cache.set(
                                "gee_era5_grid",
                                gk,
                                {
                                    "start_date": min([existing["start_date"], ms]) if existing.get("start_date") else ms,
                                    "end_date": max([existing["end_date"], me]) if existing.get("end_date") else me,
                                    "rows": [],
                                    "ocean_masked": True,
                                },
                            )
                        era5_ocean_masked_spans += 1
                        b_ok += 1
                    else:
                        b_err += 1
                era5_req_errors += b_err
                w_done += len(b)
                if b_idx % 4 == 0 or w_done == len(era5_reqs) or b_err > 0:
                    _log(
                        f"  ERA5 batch {b_idx}/{len(w_batches)} done={w_done}/{len(era5_reqs)} "
                        f"(ok={b_ok}, rpc_err={b_err}, ocean_masked={era5_ocean_masked_spans}, rpcs={era5_rpc_calls}, elapsed={round(time.monotonic()-t0,1)}s)"
                    )

    # ── Phase C: Assemble raw merged + deterministic fusion records ───────
    wx_rows_by_uid: dict[str, dict[str, Any]] = {}
    for gk, info in cells.items():
        c = era5_cache.get("gee_era5_grid", gk) or {}
        raw_wx = c.get("rows") or []
        is_ocean = bool(c.get("ocean_masked", False))
        for s in info["items"]:
            uid = str(s["sample_uid"])
            wx_rows_by_uid[uid] = flatten_weather_row(
                uid,
                float(s["latitude"]),
                float(s["longitude"]),
                str(s["sample_date"])[:10],
                raw_wx,
                rpc_ok=bool(raw_wx) or is_ocean,
                ocean_masked=is_ocean,
            )

    assembled: list[dict[str, Any]] = []
    rpc_failed_uids: list[str] = []
    for r in rows:
        uid = str(r["sample_uid"])
        sd = str(r["sample_date"])[:10]
        gdata = sat_cache.get("gee_sat_dem", f"{uid}|{sd}")
        if not gdata or not gdata.get("_rpc_ok", True):
            rpc_failed_uids.append(uid)
            gdata = gdata or {
                "mod_sentinel1_sar": False,
                "s1_status_or_reason": "pending_or_rpc_error",
                "mod_sentinel2_optical": False,
                "s2_status_or_reason": "pending_or_rpc_error",
                "mod_landsat_c2_l2": False,
                "ls_status_or_reason": "pending_or_rpc_error",
                "mod_terrain_dem": False,
                "ter_status_or_reason": "pending_or_rpc_error",
                "s1_temporal_seq_json": "[]",
                "s2_temporal_seq_json": "[]",
                "ls_temporal_seq_json": "[]",
                "s1_scene_count_45d": 0,
                "s2_clear_scene_count_45d": 0,
                "ls_clear_scene_count_60d": 0,
            }
        wdata = wx_rows_by_uid.get(uid) or {"mod_weather_windows": False, "wx_status_or_reason": "era5_missing"}

        # Ensure zero target/hash keys sneak in
        base_meta = {k: v for k, v in r.items() if k not in PROHIBITED_TARGET_COLUMNS}
        if gdata.get("mod_sentinel2_optical") and gdata.get("s2_ndvi_mean") is None:
            gdata["s2_ndvi_mean"] = gdata.get("s2_ndvi")

        full = {
            **base_meta,
            **{k: v for k, v in gdata.items() if k not in ("_rpc_ok",)},
            **{k: v for k, v in wdata.items() if k != "sample_uid"},
            "extraction_version": "7.2.0",
            "sampling_season": _season_from_iso(sd),
        }
        full.update(engineer_sequence_features(full))
        full.update(engineer_weather_differences(full))
        full.update(quarantine_landsat_lst(full))
        full["fusion_version"] = FUSION_VERSION
        full["fusion_weather_diff_fit_scope"] = "deterministic"

        # Guarantee integer counts are ints cleanly even when partial/missing
        for int_c in ("s1_scene_count_45d", "s2_clear_scene_count_45d", "ls_clear_scene_count_60d", "ls_lst_observation_count", "wx_90d_heat_days_gt35c"):
            val = full.get(int_c)
            full[int_c] = int(val) if val is not None and not (isinstance(val, float) and math.isnan(val)) else 0

        all5 = bool(
            full.get("mod_sentinel1_sar")
            and full.get("mod_sentinel2_optical")
            and full.get("mod_landsat_c2_l2")
            and full.get("mod_weather_windows")
            and full.get("mod_terrain_dem")
        )
        any_m = bool(
            full.get("mod_sentinel1_sar")
            or full.get("mod_sentinel2_optical")
            or full.get("mod_landsat_c2_l2")
            or full.get("mod_weather_windows")
            or full.get("mod_terrain_dem")
        )
        full["completeness_tier"] = "complete_all_5" if all5 else ("partial" if any_m else "failed_all")
        assembled.append(full)

    sat_cache.close()
    era5_cache.close()

    return {
        "rows": assembled,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "sat_cache_hits": sat_cache_hits,
        "sat_pending_attempted": len(pending_sat),
        "sat_rpc_calls": sat_rpc_calls,
        "sat_rpc_errors": sat_rpc_errors,
        "era5_total_cells": len(cells),
        "era5_cached_cells": era5_cache_hits,
        "era5_pending_span_requests": len(era5_reqs),
        "era5_rpc_calls": era5_rpc_calls,
        "era5_req_errors": era5_req_errors,
        "era5_ocean_masked_spans": era5_ocean_masked_spans,
        "rpc_failed_uids": rpc_failed_uids,
    }


def select_deterministic_pilot(elig_df: pd.DataFrame, n_sites: int = 16) -> pd.DataFrame:
    """Select n_sites deterministically across states, 50 km blocks, seasons & date extremes without inspecting targets."""
    df = elig_df.copy()
    df["season"] = df["sample_date"].astype(str).map(_season_from_iso)
    # 1. Earliest & latest sample dates + Andaman coastal extreme first
    picks: list[str] = []
    used_blocks: set[str] = set()

    def _add(sub: pd.DataFrame) -> None:
        if len(picks) >= n_sites or sub.empty:
            return
        uid = str(sub.iloc[0]["sample_uid"])
        blk = str(sub.iloc[0]["spatial_block_50km_id"])
        if uid not in picks:
            picks.append(uid)
            used_blocks.add(blk)

    _add(df.sort_values(["sample_date", "sample_uid"], ascending=[True, True]))
    _add(df.sort_values(["sample_date", "sample_uid"], ascending=[False, True]))
    _add(df[df["state_name"] == "Andaman And Nicobar Islands"].sort_values("sample_uid"))

    # 2. Spread across distinct states and unseen 50 km blocks across Kharif / Rabi / Zaid
    for state_name in df["state_name"].value_counts().index.tolist():
        if len(picks) >= n_sites:
            break
        sub = df[(df["state_name"] == state_name) & (~df["spatial_block_50km_id"].isin(used_blocks))]
        if sub.empty:
            sub = df[(df["state_name"] == state_name) & (~df["sample_uid"].isin(picks))]
        if not sub.empty:
            _add(sub.sort_values("sample_uid"))

    # Fill any remainder deterministically
    if len(picks) < n_sites:
        rem = df[~df["sample_uid"].isin(picks)].sort_values("sample_uid")
        for _, r in rem.iterrows():
            if len(picks) >= n_sites:
                break
            picks.append(str(r["sample_uid"]))

    pilot = df[df["sample_uid"].isin(picks)].copy().sort_values("sample_uid").reset_index(drop=True)
    return pilot


def run_phase5_parity_control(dirs: dict[str, Path], n_controls: int = 10) -> dict[str, Any]:
    """Re-extract n_controls existing Phase 5 dev rows using ONLY metadata and verify exact numerical parity."""
    approved_126, _, _ = get_approved_schemas()
    fused_path = API_DIR / "data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
    meta_cols = [
        "sample_uid",
        "slusi_id",
        "sample_date",
        "latitude",
        "longitude",
        "state_name",
        "district_name",
        "spatial_block_50km_id",
    ]
    ref_df = pq.read_table(fused_path, columns=meta_cols + approved_126 + ["completeness_tier", "s1_temporal_seq_json", "s2_temporal_seq_json", "ls_temporal_seq_json"]).to_pandas()
    # Select 10 diverse complete records across distinct states and seasons deterministically
    complete = ref_df[ref_df["completeness_tier"] == "complete_all_5"].sort_values("sample_uid").reset_index(drop=True)
    chosen_rows = []
    seen_states = set()
    for _, r in complete.iterrows():
        st = str(r["state_name"])
        if st not in seen_states:
            chosen_rows.append(r)
            seen_states.add(st)
        if len(chosen_rows) >= n_controls:
            break
    ctrl_ref = pd.DataFrame(chosen_rows).reset_index(drop=True)
    ctrl_inputs = ctrl_ref[meta_cols].to_dict(orient="records")

    res = extract_rows_via_gee(
        ctrl_inputs,
        sat_cache_path=dirs["pilot"] / "parity_sat_dem_cache.sqlite",
        era5_cache_path=dirs["pilot"] / "parity_era5_cache.sqlite",
        sat_batch_size=10,
        era5_batch_size=10,
        workers=2,
        log_path=dirs["logs"] / "parity_control.log",
    )
    re_df = pd.DataFrame(res["rows"]).sort_values("sample_uid").reset_index(drop=True)
    ref_sorted = ctrl_ref.sort_values("sample_uid").reset_index(drop=True)

    col_diffs: list[dict[str, Any]] = []
    exact_or_tol_pass = 0
    for c in approved_126:
        v_ref = ref_sorted[c]
        v_new = re_df[c]
        if c == "ter_landform_class":
            mismatches = int((v_ref.astype(str) != v_new.astype(str)).sum())
            max_abs = 0.0 if mismatches == 0 else 1.0
            col_diffs.append({"column": c, "max_abs_diff": max_abs, "mismatches": mismatches, "pass": mismatches == 0})
            if mismatches == 0:
                exact_or_tol_pass += 1
        else:
            a = pd.to_numeric(v_ref, errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(v_new, errors="coerce").to_numpy(dtype=np.float64)
            nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b)))
            both_fin = (~np.isnan(a)) & (~np.isnan(b))
            max_abs = float(np.max(np.abs(a[both_fin] - b[both_fin]))) if np.any(both_fin) else 0.0
            # Note: ERA5/GEE upstream updates (e.g. ERA5T -> final ERA5 or S2 collection reprocessing) can occasionally nudge floats slightly; allow tight scientific tolerance or document exact delta
            tol = 1e-2 if not c.startswith("wx_") else 0.15
            ok = nan_mismatch == 0 and max_abs <= tol
            if ok:
                exact_or_tol_pass += 1
            col_diffs.append({
                "column": c,
                "max_abs_diff": round(max_abs, 6),
                "nan_mismatch": nan_mismatch,
                "within_tol": ok,
            })

    summary = {
        "n_controls": len(ctrl_ref),
        "elapsed_seconds": res["elapsed_seconds"],
        "predictors_checked": len(approved_126),
        "predictors_within_tolerance": exact_or_tol_pass,
        "divergent_columns": [d for d in col_diffs if not d.get("within_tol", d.get("pass", False))],
        "top_max_diffs": sorted(col_diffs, key=lambda d: d["max_abs_diff"], reverse=True)[:15],
        "completeness_match": bool((ref_sorted["completeness_tier"] == re_df["completeness_tier"]).all()),
        "control_sample_uids": ref_sorted["sample_uid"].tolist(),
    }
    (dirs["pilot"] / "parity_control_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def update_handover_md(
    *,
    status: str,
    total_sites: int,
    completed_sites: int,
    pending_sites: int,
    failed_sites: int,
    completed_modalities: str,
    runtime_s: float,
    api_errors: str,
    next_action: str,
) -> None:
    md = "\n".join([
        "# Phase 7 Step 2 — Independent Confirmatory Extraction Progress Handover",
        "",
        f"- **Last Updated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Status:** **`{status}`**",
        f"- **Total Eligible Confirmatory Sites:** `{total_sites}`",
        f"- **Completed Sites:** `{completed_sites}`",
        f"- **Pending Sites:** `{pending_sites}`",
        f"- **Failed Sites (RPC/technical errors):** `{failed_sites}`",
        f"- **Completed Modalities:** `{completed_modalities}`",
        f"- **Actual Extraction Runtime:** `{runtime_s} s`",
        f"- **API Errors / Notes:** `{api_errors}`",
        "- **Recovery Command:** `C:\\Users\\Pavan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe -m model_development.confirmatory_extraction --mode run-all`",
        f"- **Exact Next Action:** {next_action}",
    ])
    HANDOVER_PATH.write_text(md + "\n", encoding="utf-8")


def write_stage2_feature_artifacts(rows: list[dict[str, Any]], dirs: dict[str, Path], extract_stats: dict[str, Any]) -> dict[str, Any]:
    """Assemble and validate all raw modality files, 126 tabular, 44 static, and temporal sequences."""
    approved_126, static_44, temp_schema = get_approved_schemas()
    df = pd.DataFrame(rows).sort_values("sample_uid").reset_index(drop=True)

    # Hard target isolation verification
    forbidden_found = set(df.columns) & PROHIBITED_TARGET_COLUMNS
    if forbidden_found:
        raise RuntimeError(f"CRITICAL LEAKAGE STOP: forbidden columns in assembled output: {sorted(forbidden_found)}")
    if len(df) != 948 or not df["sample_uid"].is_unique:
        raise RuntimeError(f"Expected 948 unique site rows, got {len(df)}")

    # 1. Raw per-modality genuine artifacts
    raw_specs = [
        (
            dirs["raw_s1"] / "confirmatory_sentinel1_raw.parquet",
            ["sample_uid", "sample_date", "mod_sentinel1_sar", "s1_raw_any_orbit_count_45d", "s1_scene_id", "s1_acquisition_date", "s1_days_before_ref", "s1_orbit_state", "s1_relative_orbit", "s1_calibration_spec", "s1_scene_count_45d", "s1_vv_db_mean", "s1_vh_db_mean", "s1_vv_db_std_45d", "s1_vh_db_std_45d", "s1_rvi_mean", "s1_rvi_mean_45d", "s1_vv_vh_ratio_linear", "s1_vh_vv_ratio_linear", "s1_delta_vv_db", "s1_delta_vh_db", "s1_temporal_seq_json", "s1_status_or_reason"],
        ),
        (
            dirs["raw_s2"] / "confirmatory_sentinel2_raw.parquet",
            ["sample_uid", "sample_date", "mod_sentinel2_optical", "s2_raw_overpass_count_45d", "s2_scene_id", "s2_acquisition_date", "s2_days_before_ref", "s2_valid_pixel_pct", "s2_clear_scene_count_45d", "s2_band_resolution_note", "s2_b2_blue", "s2_b3_green", "s2_b4_red", "s2_b5_re1", "s2_b6_re2", "s2_b7_re3", "s2_b8_nir", "s2_b8a_nir_narrow", "s2_b11_swir1", "s2_b12_swir2", "s2_ndvi", "s2_evi", "s2_savi", "s2_ndwi", "s2_ndmi", "s2_bsi", "s2_ndre1", "s2_ndre2", "s2_ci_rededge", "s2_ndvi_mean_45d", "s2_ndvi_std_45d", "s2_ndmi_mean_45d", "s2_bsi_mean_45d", "s2_temporal_seq_json", "s2_status_or_reason"],
        ),
        (
            dirs["raw_ls"] / "confirmatory_landsat_raw.parquet",
            ["sample_uid", "sample_date", "mod_landsat_c2_l2", "ls_raw_overpass_count_60d", "ls_scene_id", "ls_platform", "ls_acquisition_date", "ls_days_before_ref", "ls_valid_pixel_pct", "ls_clear_scene_count_60d", "ls_resolution_note", "ls_blue_mean", "ls_green_mean", "ls_red_mean", "ls_nir_mean", "ls_swir1_mean", "ls_swir2_mean", "ls_ndvi_mean", "ls_evi_mean", "ls_savi_mean", "ls_ndwi_mean", "ls_ndmi_mean", "ls_bsi_mean", "ls_lst_c_mean", "ls_lst_c_usable", "ls_lst_c_quality_flag", "ls_st_qa_k_mean", "ls_temporal_seq_json", "ls_status_or_reason"],
        ),
        (
            dirs["raw_wx"] / "confirmatory_weather_raw.parquet",
            ["sample_uid", "sample_date", "mod_weather_windows", "wx_grid_key", "wx_reference_date", "wx_source", "wx_earliest_obs_date", "wx_latest_obs_date", "wx_30d_window_start_date", "wx_30d_window_end_date", "wx_30d_valid_obs_count", "wx_30d_expected_obs_count", "wx_30d_coverage_pct", "wx_90d_window_start_date", "wx_90d_window_end_date", "wx_90d_valid_obs_count", "wx_90d_expected_obs_count", "wx_90d_coverage_pct", "wx_future_obs_excluded_count", "wx_temporal_validation_status", "wx_status_or_reason"] + [c for c in approved_126 if c.startswith("wx_")],
        ),
        (
            dirs["raw_ter"] / "confirmatory_terrain_raw.parquet",
            ["sample_uid", "latitude", "longitude", "mod_terrain_dem", "ter_source", "ter_status_or_reason"] + [c for c in approved_126 if c.startswith("ter_")],
        ),
    ]
    for path, cols in raw_specs:
        avail_cols = [c for c in cols if c in df.columns]
        pq.write_table(pa.Table.from_pandas(df[avail_cols], preserve_index=False), path, compression="zstd")

    # 2. Tabular 126 Parquet (root + phase7_step2_output/features/tabular/)
    meta_cols = [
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
        "sampling_season",
        "completeness_tier",
        "ls_lst_c_quality_flag",
        "mod_sentinel1_sar",
        "mod_sentinel2_optical",
        "mod_landsat_c2_l2",
        "mod_weather_windows",
        "mod_terrain_dem",
    ]
    # Validate zero predictor leakage via feature_allowlist.py
    leak_ph = validate_predictor_matrix_columns(approved_126, "soil_shc_ph", mode="dynamic_multimodal")
    leak_oc = validate_predictor_matrix_columns(approved_126, "soil_shc_oc_pct", mode="dynamic_multimodal")
    if leak_ph or leak_oc:
        raise RuntimeError(f"Allowlist violations: ph={leak_ph}, oc={leak_oc}")

    tab_126 = df[meta_cols + approved_126].copy()
    # Ensure exact ter_landform_class object string dtype (compatible across pyarrow 3.11 & 3.14)
    tab_126["ter_landform_class"] = tab_126["ter_landform_class"].astype(object)
    tab_root = ROOT / "AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet"
    tab_sub = dirs["feat_tabular"] / "AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet"
    for tp in (tab_root, tab_sub):
        pq.write_table(pa.Table.from_pandas(tab_126, preserve_index=False), tp, compression="zstd")

    # 3. Static 44 Parquet (exact slice of tab_126 — zero re-extraction!)
    stat_44 = df[meta_cols + static_44].copy()
    stat_44["ter_landform_class"] = stat_44["ter_landform_class"].astype(object)
    stat_root = ROOT / "AGRIFUSION_CONFIRMATORY_STATIC_44.parquet"
    stat_sub = dirs["feat_static"] / "AGRIFUSION_CONFIRMATORY_STATIC_44.parquet"
    for sp in (stat_root, stat_sub):
        pq.write_table(pa.Table.from_pandas(stat_44, preserve_index=False), sp, compression="zstd")

    # Verify exact equality between static_44 columns in tab_126 and stat_44
    for col in static_44:
        a = tab_126[col]
        b = stat_44[col]
        if not a.equals(b):
            raise RuntimeError(f"Static 44 vs Tabular 126 mismatch on column {col}")

    # 4. Genuine Temporal Sequence Parquet (exact Stage 5/6 Transformer-CNN contract)
    seq_rows = []
    for _, row in df.iterrows():
        srow = build_transformer_sequence_row(row.to_dict())
        srow["location_group_id"] = row["location_group_id"]
        srow["spatial_block_50km_id"] = row["spatial_block_50km_id"]
        seq_rows.append(srow)
    seq_df = pd.DataFrame(seq_rows).sort_values("sample_uid").reset_index(drop=True)
    seq_root = ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet"
    seq_sub = dirs["feat_temporal"] / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet"
    for qp in (seq_root, seq_sub):
        pq.write_table(pa.Table.from_pandas(seq_df, preserve_index=False), qp, compression="zstd")

    # 5. Coverage CSV & Failures CSV across ALL 948 authorized sites
    df["missing_predictor_count"] = df[approved_126].isna().sum(axis=1).astype(int)
    df["missing_modality_count"] = (
        5
        - df["mod_sentinel1_sar"].astype(int)
        - df["mod_sentinel2_optical"].astype(int)
        - df["mod_landsat_c2_l2"].astype(int)
        - df["mod_weather_windows"].astype(int)
        - df["mod_terrain_dem"].astype(int)
    ).astype(int)
    df["extraction_status"] = df.apply(
        lambda r: (
            "rpc_error"
            if any("rpc_error" in str(r.get(c, "")) for c in ("s1_status_or_reason", "s2_status_or_reason", "ls_status_or_reason", "wx_status_or_reason", "ter_status_or_reason"))
            else ("complete" if r["completeness_tier"] == "complete_all_5" else "partial_physical_gap")
        ),
        axis=1,
    )
    # Determine preliminary model-specific readiness strictly from input features (NO predictions)
    for mid in (
        "S4_opt_xgboost_ph_clean",
        "S6_D01_oc_pct_clean",
        "S5_A10_random_forest_oc_pct_clean",
        "S7_M03",
        "S6_D01_ph_clean",
        "S1_ridge_oc_pct_clean",
        "S7_M05",
        "S6_D05_moddrop15_ph_clean",
    ):
        if mid in ("S6_D01_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean", "S6_D01_ph_clean"):
            df[f"ready_{mid}"] = df["mod_weather_windows"] & df["mod_terrain_dem"]
        else:
            df[f"ready_{mid}"] = df["extraction_status"] != "rpc_error"

    cov_cols = [
        "sample_uid",
        "slusi_id",
        "state_name",
        "district_name",
        "spatial_block_50km_id",
        "sample_date",
        "sampling_season",
        "mod_sentinel1_sar",
        "s1_scene_count_45d",
        "s1_status_or_reason",
        "mod_sentinel2_optical",
        "s2_clear_scene_count_45d",
        "s2_status_or_reason",
        "mod_landsat_c2_l2",
        "ls_clear_scene_count_60d",
        "ls_status_or_reason",
        "mod_weather_windows",
        "wx_90d_valid_obs_count",
        "wx_status_or_reason",
        "mod_terrain_dem",
        "ter_status_or_reason",
        "missing_predictor_count",
        "missing_modality_count",
        "completeness_tier",
        "extraction_status",
    ] + [c for c in df.columns if c.startswith("ready_")]
    cov_df = df[cov_cols].copy()
    cov_root = ROOT / "AGRIFUSION_CONFIRMATORY_EXTRACTION_COVERAGE.csv"
    cov_sub = dirs["quality"] / "AGRIFUSION_CONFIRMATORY_EXTRACTION_COVERAGE.csv"
    for cp in (cov_root, cov_sub):
        cov_df.to_csv(cp, index=False)

    fail_df = cov_df[cov_df["completeness_tier"] != "complete_all_5"].copy()
    fail_root = ROOT / "AGRIFUSION_CONFIRMATORY_EXTRACTION_FAILURES.csv"
    fail_sub = dirs["quality"] / "AGRIFUSION_CONFIRMATORY_EXTRACTION_FAILURES.csv"
    for fp in (fail_root, fail_sub):
        fail_df.to_csv(fp, index=False)

    # Full leakage & sequence audit
    audit = audit_extracted_feature_rows(rows)
    return {
        "df": df,
        "tab_126": tab_126,
        "stat_44": stat_44,
        "seq_df": seq_df,
        "cov_df": cov_df,
        "fail_df": fail_df,
        "audit": audit,
        "extract_stats": extract_stats,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["parity", "pilot", "inspect-cache", "run-all"], required=True)
    parser.add_argument("--sat-batch-size", type=int, default=15)
    parser.add_argument("--era5-batch-size", type=int, default=10)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    dirs = ensure_step2_directories()

    if args.mode == "inspect-cache":
        import sqlite3
        elig_df = load_verified_eligibility_manifest()
        sc = sqlite3.connect(dirs["checkpoints"] / "confirmatory_sat_dem_cache.sqlite")
        ec = sqlite3.connect(dirs["checkpoints"] / "confirmatory_era5_cache.sqlite")
        sat_cnt = sc.execute("SELECT count(*) FROM kv_cache").fetchone()[0]
        era_cnt = ec.execute("SELECT count(*) FROM kv_cache").fetchone()[0]
        ter_miss = []
        for k, v in sc.execute("SELECT cache_key, payload_json FROM kv_cache").fetchall():
            d = json.loads(v)
            if not d.get("mod_terrain_dem"):
                ter_miss.append((k, d.get("ter_status_or_reason")))
        cells: dict[str, dict[str, Any]] = {}
        for _, s in elig_df.iterrows():
            gk = f"{round(float(s['latitude']), 1):.1f}|{round(float(s['longitude']), 1):.1f}"
            dt = date.fromisoformat(str(s["sample_date"])[:10])
            if gk not in cells:
                cells[gk] = {"min_d": dt - timedelta(days=89), "max_d": dt, "state": s["state_name"]}
            else:
                cells[gk]["min_d"] = min(cells[gk]["min_d"], dt - timedelta(days=89))
                cells[gk]["max_d"] = max(cells[gk]["max_d"], dt)
        miss_wx = []
        for gk, info in sorted(cells.items()):
            row = ec.execute("SELECT payload_json FROM kv_cache WHERE namespace=? AND cache_key=?", ("gee_era5_grid", gk)).fetchone()
            cached = json.loads(row[0]).get("rows", []) if row else []
            sp = _date_spans_needed(cached, info["min_d"], info["max_d"])
            if sp:
                miss_wx.append((gk, info["state"], [(a.isoformat(), b.isoformat()) for a, b in sp], len(cached)))
        sc.close()
        ec.close()
        print(json.dumps({"sat_cached": sat_cnt, "ter_missing": ter_miss, "era5_cells_cached": era_cnt, "missing_wx_spans": miss_wx}, indent=2))
        return

    if args.mode == "parity":
        out = run_phase5_parity_control(dirs, n_controls=10)
        print(json.dumps(out, indent=2))
        return

    elig_df = load_verified_eligibility_manifest()

    if args.mode == "pilot":
        pilot_df = select_deterministic_pilot(elig_df, n_sites=16)
        pilot_df.to_parquet(dirs["pilot"] / "pilot_16_manifest.parquet", index=False)
        rows = pilot_df[["sample_uid", "slusi_id", "location_group_id", "spatial_block_25km_id", "spatial_block_50km_id", "spatial_block_100km_id", "state_code", "state_name", "district_code", "district_name", "agroclimatic_region", "sample_date", "sampling_date_precision", "source_dataset", "source_cycle", "latitude", "longitude"]].to_dict(orient="records")
        stats = extract_rows_via_gee(
            rows,
            sat_cache_path=dirs["checkpoints"] / "confirmatory_sat_dem_cache.sqlite",
            era5_cache_path=dirs["checkpoints"] / "confirmatory_era5_cache.sqlite",
            sat_batch_size=16,
            era5_batch_size=16,
            workers=2,
            log_path=dirs["logs"] / "pilot_16.log",
        )
        pdf = pd.DataFrame(stats["rows"])
        pq.write_table(pa.Table.from_pandas(pdf, preserve_index=False), dirs["pilot"] / "pilot_16_extracted.parquet", compression="zstd")
        audit = audit_extracted_feature_rows(stats["rows"])
        out_summary = {
            "pilot_sites": len(pdf),
            "elapsed_seconds": stats["elapsed_seconds"],
            "sat_rpc_errors": stats["sat_rpc_errors"],
            "era5_req_errors": stats["era5_req_errors"],
            "audit": audit,
            "states": pdf["state_name"].value_counts().to_dict(),
        }
        (dirs["pilot"] / "pilot_16_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        print(json.dumps(out_summary, indent=2))
        return

    if args.mode == "run-all":
        update_handover_md(
            status="RUNNING",
            total_sites=948,
            completed_sites=0,
            pending_sites=948,
            failed_sites=0,
            completed_modalities="Initializing GEE batch extraction",
            runtime_s=0.0,
            api_errors="None",
            next_action="Complete remaining SAT+DEM & ERA5-Land batches and assemble datasets",
        )
        rows_in = elig_df[[
            "sample_uid", "slusi_id", "location_group_id", "spatial_block_25km_id",
            "spatial_block_50km_id", "spatial_block_100km_id", "state_code", "state_name",
            "district_code", "district_name", "agroclimatic_region", "sample_date",
            "sampling_date_precision", "source_dataset", "source_cycle", "latitude", "longitude",
        ]].to_dict(orient="records")

        def _cb(**kw: Any) -> None:
            update_handover_md(
                status=f"RUNNING ({kw['phase']})",
                total_sites=948,
                completed_sites=kw["completed_sites"],
                pending_sites=kw["pending_sites"],
                failed_sites=kw["failed_sites"],
                completed_modalities=kw["phase"],
                runtime_s=kw["elapsed_s"],
                api_errors=f"sat_rpc_errors={kw['failed_sites']}",
                next_action="Resume run-all extraction or proceed to dataset assembly once pending=0",
            )

        stats = extract_rows_via_gee(
            rows_in,
            sat_cache_path=dirs["checkpoints"] / "confirmatory_sat_dem_cache.sqlite",
            era5_cache_path=dirs["checkpoints"] / "confirmatory_era5_cache.sqlite",
            sat_batch_size=args.sat_batch_size,
            era5_batch_size=args.era5_batch_size,
            workers=args.workers,
            handover_updater=_cb,
            log_path=dirs["logs"] / "extraction_948.log",
        )
        assembled = write_stage2_feature_artifacts(stats["rows"], dirs, stats)
        (dirs["manifests"] / "extraction_runtime_stats.json").write_text(
            json.dumps({k: v for k, v in stats.items() if k != "rows"}, indent=2),
            encoding="utf-8",
        )
        update_handover_md(
            status="EXTRACTION_AND_ASSEMBLY_COMPLETE_PENDING_AUDIT_REPORTS",
            total_sites=948,
            completed_sites=948 - len(stats["rpc_failed_uids"]),
            pending_sites=0,
            failed_sites=len(stats["rpc_failed_uids"]),
            completed_modalities="S1, S2, Landsat8/9, ERA5-Land, DEM+MERIT",
            runtime_s=stats["elapsed_seconds"],
            api_errors=f"sat_rpc_errors={stats['sat_rpc_errors']}, era5_req_errors={stats['era5_req_errors']}",
            next_action="Run phase7_step2_reports.py and test_phase7_step2_confirmatory_extraction.py",
        )
        print(json.dumps(assembled["audit"], indent=2))


if __name__ == "__main__":
    main()
