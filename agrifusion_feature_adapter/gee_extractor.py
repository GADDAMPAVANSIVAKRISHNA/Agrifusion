"""Controlled, budget-capped Google Earth Engine research extractor (Stage 2B/2C).

Strict guardrails:
- Hard cap `MAX_FRESH_LOCATIONS = 20` per invocation to prevent bulk nationwide extraction.
- Never prints tokens, credentials, or raw coordinates in error messages/logs.
- Reuses exact authoritative Phase 5/7 server-side assets and reducers.
- Explicit error taxonomy (API failure vs genuine observation absence).
"""

from __future__ import annotations

import math
import socket
import time
from datetime import date, timedelta
from typing import Any

from .satellite_adapters import (
    LS_ASSET_IDS,
    LS_MIN_CLEAR_PCT,
    LS_SR_OFFSET,
    LS_SR_SCALE,
    LS_ST_OFFSET_K,
    LS_ST_QA_SCALE_K,
    LS_ST_SCALE,
    S1_ASSET_ID,
    S2_ASSET_ID,
    S2_MIN_CLEAR_PCT,
    S2_SCALE_FACTOR,
    normalize_gee_sat_dem_props,
)
from .terrain_adapter import TERRAIN_BUFFER_M, TERRAIN_DEM_ASSET_ID, TERRAIN_HYDRO_ASSET_ID
from .weather_adapter import ERA5_ASSET_ID, ERA5_BANDS, era5_gee_day_to_record

MAX_FRESH_LOCATIONS_CAP = 20
DEFAULT_GEE_PROJECT = "agrifusion-513805"


class ExtractionBudgetError(RuntimeError):
    """Raised when a fresh extraction request exceeds the authorized location cap."""


def init_gee(project: str = DEFAULT_GEE_PROJECT) -> Any:
    """Initialize authenticated GEE client with Windows IPv4 dual-stack SSL protection."""
    import ee
    import urllib3.util.connection as urllib3_cn

    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
    for attempt in range(4):
        try:
            ee.Initialize(project=project)
            return ee
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    return ee


def _build_sat_dem_fn(ee: Any) -> Any:
    s2_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    s2_empty = ee.Image.constant([0] * 14).rename(s2_bands + ["ndvi", "ndmi", "bsi", "good"]).selfMask()
    ls_bands = ["blue", "green", "red", "nir", "swir1", "swir2", "lst_c", "st_qa_k", "good"]
    ls_empty = ee.Image.constant([0] * 9).rename(ls_bands).selfMask()
    s1_empty = ee.Image.constant([0, 0]).rename(["VV", "VH"]).selfMask()

    dem_col = ee.ImageCollection(TERRAIN_DEM_ASSET_ID).select("DEM")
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
    upa_m2 = ee.Image(TERRAIN_HYDRO_ASSET_ID).select("upa").unmask(0.0081).multiply(1e6)
    sca = upa_m2.divide(90.0)
    tan_b = slope_deg.multiply(math.pi / 180.0).tan().max(0.005)
    twi = sca.divide(tan_b).log().rename("twi_mean")
    terrain_img = ee.Image.cat([dem, slope_deg, aspect_deg, northness, eastness, tri, tpi150, curv, twi])

    def _fn(f):
        pt = f.geometry()
        buf20 = pt.buffer(20)
        buf30 = pt.buffer(30)
        buf45_ter = pt.buffer(TERRAIN_BUFFER_M)
        ref_d = ee.Date(f.get("ref_date"))
        end_d = ref_d.advance(1, "day")
        s45 = ref_d.advance(-45, "day")
        s60 = ref_d.advance(-60, "day")

        def _prep_s2(img):
            scl = img.select("SCL")
            good = (
                scl.neq(0).And(scl.neq(1)).And(scl.neq(3))
                .And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
                .rename("good")
            )
            sr = img.select(s2_bands).multiply(S2_SCALE_FACTOR).updateMask(good)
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

        s2_raw = ee.ImageCollection(S2_ASSET_ID).filterBounds(buf20).filterDate(s45, end_d)
        s2_col = s2_raw.map(_prep_s2).filter(ee.Filter.gt("gfrac", S2_MIN_CLEAR_PCT / 100.0)).sort("date_str", True)
        s2_n = s2_col.size()
        s2_lat_img = ee.Image(ee.Algorithms.If(s2_n.gt(0), s2_col.sort("date_str", False).first(), s2_empty))
        s2_lat_vals = s2_lat_img.select(s2_bands).reduceRegion(ee.Reducer.mean(), buf20, 20, maxPixels=256, bestEffort=True)

        s1_all = (
            ee.ImageCollection(S1_ASSET_ID)
            .filterBounds(buf20)
            .filterDate(s45, end_d)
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
            return img.set({"date_str": img.date().format("YYYY-MM-dd"), "scene_id": img.get("system:index"), "vv": v.get("VV"), "vh": v.get("VH")})

        s1_same = (
            s1_all.filter(ee.Filter.eq("orbitProperties_pass", dom_pass))
            .filter(ee.Filter.eq("relativeOrbitNumber_start", dom_orb))
            .map(_prep_s1)
            .filter(ee.Filter.notNull(["vv", "vh"]))
            .sort("date_str", True)
        )

        def _prep_ls(img):
            qa = img.select("QA_PIXEL")
            rad = img.select("QA_RADSAT")
            clear = qa.bitwiseAnd(63).eq(0).And(rad.eq(0)).rename("good")
            opt = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(LS_SR_SCALE).add(LS_SR_OFFSET).rename(["blue", "green", "red", "nir", "swir1", "swir2"])
            st = img.select("ST_B10").multiply(LS_ST_SCALE).add(LS_ST_OFFSET_K).subtract(273.15).rename("lst_c")
            st_qa = img.select("ST_QA").multiply(LS_ST_QA_SCALE_K).rename("st_qa_k")
            comb = opt.addBands([st, st_qa]).updateMask(clear).addBands(clear.unmask(0))
            ndvi = opt.normalizedDifference(["nir", "red"]).rename("ndvi")
            stat = comb.select(["good", "lst_c"]).addBands(ndvi).reduceRegion(ee.Reducer.mean(), buf30, 30, maxPixels=256, bestEffort=True)
            return comb.set({
                "date_str": img.date().format("YYYY-MM-dd"),
                "scene_id": img.get("system:index"),
                "spacecraft": img.get("SPACECRAFT_ID"),
                "gfrac": stat.get("good"),
                "lst_s": stat.get("lst_c"),
                "ndvi_s": stat.get("ndvi"),
            })

        ls_raw = ee.ImageCollection(LS_ASSET_IDS[0]).merge(ee.ImageCollection(LS_ASSET_IDS[1])).filterBounds(buf30).filterDate(s60, end_d)
        ls_col = ls_raw.map(_prep_ls).filter(ee.Filter.gt("gfrac", LS_MIN_CLEAR_PCT / 100.0)).sort("date_str", True)
        ls_n = ls_col.size()
        ls_lat_img = ee.Image(ee.Algorithms.If(ls_n.gt(0), ls_col.sort("date_str", False).first(), ls_empty))
        ls_lat_vals = ls_lat_img.select(["blue", "green", "red", "nir", "swir1", "swir2", "lst_c", "st_qa_k"]).reduceRegion(ee.Reducer.mean(), buf30, 30, maxPixels=256, bestEffort=True)

        ter_vals = terrain_img.reduceRegion(ee.Reducer.mean(), buf45_ter, 30, maxPixels=256, bestEffort=True)
        return f.set({
            "s2_raw_n": s2_raw.size(),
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
            "ls_raw_n": ls_raw.size(),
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


def _build_era5_fn(ee: Any) -> Any:
    era = ee.ImageCollection(ERA5_ASSET_ID).select(list(ERA5_BANDS))

    def _fn(f):
        geom = f.geometry()
        sd = ee.Date(f.get("min_d"))
        ed = ee.Date(f.get("max_d")).advance(1, "day")

        def _extract_day(im):
            p = im.reduceRegion(ee.Reducer.first(), geom, 11132, bestEffort=True)
            fallback = im.reduceRegion(ee.Reducer.mean(), geom.buffer(25000), 11132, maxPixels=64, bestEffort=True)
            chosen = ee.Dictionary(ee.Algorithms.If(p.get("temperature_2m"), p, fallback))
            return ee.Feature(None, chosen.set("d", im.date().format("YYYY-MM-dd")))

        return f.set("days", era.filterDate(sd, ed).map(_extract_day).toList(120))

    return _fn


def extract_fresh_batch(
    requests: list[dict[str, Any]],
    *,
    project: str = DEFAULT_GEE_PROJECT,
    max_locations_cap: int = MAX_FRESH_LOCATIONS_CAP,
) -> dict[str, Any]:
    """Extract fresh SAT+DEM+MERIT & 90d ERA5-Land for <= 20 authorized dev locations.

    Each item in `requests` requires: `request_id`, `latitude`, `longitude`, `reference_date`.
    Returns privacy-safe keyed dict + exact RPC counts and wall-clock latency.
    """
    if len(requests) > max_locations_cap:
        raise ExtractionBudgetError(
            f"Requested {len(requests)} fresh locations > authorized cap {max_locations_cap}"
        )
    if not requests:
        return {"sat_dem": {}, "era5_daily": {}, "rpc_counts": {"sat_dem": 0, "era5": 0}, "latency_s": 0.0}

    t0 = time.perf_counter()
    ee = init_gee(project=project)
    sat_fn = _build_sat_dem_fn(ee)
    wx_fn = _build_era5_fn(ee)

    sat_feats = [
        ee.Feature(
            ee.Geometry.Point([float(r["longitude"]), float(r["latitude"])]),
            {"request_id": str(r["request_id"]), "ref_date": str(r["reference_date"])[:10]},
        )
        for r in requests
    ]
    sat_out: dict[str, dict[str, Any]] = {}
    sat_rpcs = 0
    t_sat0 = time.perf_counter()
    sat_rpcs += 1
    sat_res = ee.FeatureCollection(sat_feats).map(sat_fn).getInfo()
    t_sat = time.perf_counter() - t_sat0
    for ft in sat_res["features"]:
        p = ft["properties"]
        sat_out[str(p["request_id"])] = normalize_gee_sat_dem_props(p)

    wx_feats = []
    for r in requests:
        ref_d = date.fromisoformat(str(r["reference_date"])[:10])
        min_d = ref_d - timedelta(days=89)
        wx_feats.append(
            ee.Feature(
                ee.Geometry.Point([float(r["longitude"]), float(r["latitude"])]),
                {"request_id": str(r["request_id"]), "min_d": min_d.isoformat(), "max_d": ref_d.isoformat()},
            )
        )
    wx_out: dict[str, list[dict[str, Any]]] = {}
    wx_rpcs = 0
    t_wx0 = time.perf_counter()
    wx_rpcs += 1
    wx_res = ee.FeatureCollection(wx_feats).map(wx_fn).getInfo()
    t_wx = time.perf_counter() - t_wx0
    for ft in wx_res["features"]:
        p = ft["properties"]
        recs = []
        for day_ft in p.get("days") or []:
            rec = era5_gee_day_to_record(day_ft.get("properties") or day_ft)
            if rec:
                recs.append(rec)
        recs.sort(key=lambda x: x["date"])
        wx_out[str(p["request_id"])] = recs

    return {
        "sat_dem": sat_out,
        "era5_daily": wx_out,
        "rpc_counts": {"sat_dem": sat_rpcs, "era5": wx_rpcs, "total": sat_rpcs + wx_rpcs},
        "latency_s": {
            "sat_dem_rpc_s": round(t_sat, 3),
            "era5_rpc_s": round(t_wx, 3),
            "total_s": round(time.perf_counter() - t0, 3),
        },
        "project": project,
    }
