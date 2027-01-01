"""Training-compatible Sentinel-1 (24), Sentinel-2 (33), and Landsat 8/9 (25) adapters (Stage 2C).

Standalone pure-Python implementation reproducing exact authoritative Phase 5/7 formulas:
- Sentinel-1: `COPERNICUS/S1_GRD_FLOAT`, sigma0 linear power -> dB (single log), no Lee filter,
  single dominant orbit/pass, 45d lookback, 20 m point buffer.
- Sentinel-2: `COPERNICUS/S2_SR_HARMONIZED`, scale 0.0001 (NO extra offset), SCL not in
  {0,1,3,8,9,10} & clear > 25%, 45d lookback, 20 m buffer, 10 bands + 9 indices.
- Landsat 8/9: `LANDSAT/LC08/C02/T1_L2` + `LC09/C02/T1_L2`, C2 SR/ST scaling,
  QA_PIXEL & 63 == 0 & QA_RADSAT == 0 & clear > 25%, 60d lookback, 30 m buffer,
  ST_B10/ST_QA_K + physical/weather `ls_lst_c_usable` quarantine.
"""

from __future__ import annotations

import json
import math
from datetime import date
from typing import Any, Iterable

S1_ASSET_ID = "COPERNICUS/S1_GRD_FLOAT"
S2_ASSET_ID = "COPERNICUS/S2_SR_HARMONIZED"
LS_ASSET_IDS: tuple[str, str] = ("LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2")
S2_SCALE_FACTOR = 0.0001
S2_SCL_REJECTED: tuple[int, ...] = (0, 1, 3, 8, 9, 10)
S2_MIN_CLEAR_PCT = 25.0
LS_SR_SCALE = 0.0000275
LS_SR_OFFSET = -0.2
LS_ST_SCALE = 0.00341802
LS_ST_OFFSET_K = 149.0
LS_ST_QA_SCALE_K = 0.01
LS_MIN_CLEAR_PCT = 25.0
LST_AIR_DIFFERENCE_QUARANTINE_C = -25.0


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clean_sr(v: Any) -> float | None:
    f = _finite(v)
    if f is None or f < -0.05 or f > 1.5:
        return None
    return round(max(0.0, f), 5)


def _clip_index(val: float | None, lo: float = -1.0, hi: float = 1.0) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(max(lo, min(hi, val)), 4)


def _nd(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or abs(a + b) <= 1e-6:
        return None
    return _clip_index((a - b) / (a + b), -1.0, 1.0)


def _days_between(ref_d: str, acq_d: str | None) -> int | None:
    if not acq_d or not ref_d:
        return None
    try:
        return (date.fromisoformat(ref_d[:10]) - date.fromisoformat(str(acq_d)[:10])).days
    except ValueError:
        return None


def _numeric_stats(values: Iterable[Any]) -> dict[str, float | int | None]:
    clean = [v for v in (_finite(x) for x in values) if v is not None]
    if not clean:
        return {"mean": None, "median": None, "min": None, "max": None, "std": None, "count": 0}
    mean = sum(clean) / len(clean)
    s_vals = sorted(clean)
    mid = len(s_vals) // 2
    median = s_vals[mid] if len(s_vals) % 2 else (s_vals[mid - 1] + s_vals[mid]) / 2.0
    pop_std = math.sqrt(sum((v - mean) ** 2 for v in clean) / len(clean))
    return {
        "mean": round(mean, 6),
        "median": round(median, 6),
        "min": round(min(clean), 6),
        "max": round(max(clean), 6),
        "std": round(pop_std, 6),
        "count": len(clean),
    }


def _parse_seq(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        return []
    return [x for x in parsed if isinstance(x, dict)] if isinstance(parsed, list) else []


def compute_s1_from_linear_power(
    vv_lin: Any,
    vh_lin: Any,
    *,
    prev_vv_lin: Any = None,
    prev_vh_lin: Any = None,
) -> dict[str, float | None]:
    """Exact sigma0 linear-power -> dB, ratios, dual-pol RVI, and delta (NO double-log)."""
    vv, vh = _finite(vv_lin), _finite(vh_lin)
    if vv is None or vh is None or vv <= 0.0 or vh <= 0.0:
        return {
            "s1_vv_db_mean": None,
            "s1_vh_db_mean": None,
            "s1_vv_vh_ratio_linear": None,
            "s1_vh_vv_ratio_linear": None,
            "s1_rvi_mean": None,
            "s1_delta_vv_db": None,
            "s1_delta_vh_db": None,
        }
    vv_db = round(10.0 * math.log10(vv), 4)
    vh_db = round(10.0 * math.log10(vh), 4)
    vv_vh = round(vv / vh, 4) if vh > 1e-9 else None
    vh_vv = round(vh / vv, 4) if vv > 1e-9 else None
    rvi = round(max(0.0, min(2.0, (4.0 * vh) / (vv + vh))), 4) if (vv + vh) > 1e-9 else None

    d_vv = d_vh = None
    pvv, pvh = _finite(prev_vv_lin), _finite(prev_vh_lin)
    if pvv is not None and pvv > 0.0:
        d_vv = round(vv_db - 10.0 * math.log10(pvv), 4)
    if pvh is not None and pvh > 0.0:
        d_vh = round(vh_db - 10.0 * math.log10(pvh), 4)

    return {
        "s1_vv_db_mean": vv_db,
        "s1_vh_db_mean": vh_db,
        "s1_vv_vh_ratio_linear": vv_vh,
        "s1_vh_vv_ratio_linear": vh_vv,
        "s1_rvi_mean": rvi,
        "s1_delta_vv_db": d_vv,
        "s1_delta_vh_db": d_vh,
    }


def compute_s2_multispectral_indices(bands: dict[str, Any]) -> dict[str, float | None]:
    """Exact Sentinel-2 SR Harmonized 10 bands + 9 optical/red-edge indices (NO extra offset)."""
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

    evi = None
    if b8 is not None and b4 is not None and b2 is not None:
        den = b8 + 6.0 * b4 - 7.5 * b2 + 1.0
        if abs(den) > 1e-4:
            evi = _clip_index(2.5 * (b8 - b4) / den, -1.0, 1.0)
    savi = None
    if b8 is not None and b4 is not None and abs(b8 + b4 + 0.5) > 1e-6:
        savi = _clip_index(((b8 - b4) / (b8 + b4 + 0.5)) * 1.5, -1.5, 1.5)
    bsi = None
    if None not in (b11, b4, b8, b2):
        num = (b11 + b4) - (b8 + b2)
        den = (b11 + b4) + (b8 + b2)
        if abs(den) > 1e-6:
            bsi = _clip_index(num / den, -1.0, 1.0)
    ci_re = round(max(-1.0, min(20.0, (b8a / b5) - 1.0)), 4) if (b8a is not None and b5 is not None and b5 > 0.005) else None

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
        "s2_ndvi": _nd(b8, b4),
        "s2_evi": evi,
        "s2_savi": savi,
        "s2_ndwi": _nd(b3, b8),
        "s2_ndmi": _nd(b8, b11),
        "s2_bsi": bsi,
        "s2_ndre1": _nd(b8a, b5),
        "s2_ndre2": _nd(b8a, b6),
        "s2_ci_rededge": ci_re,
    }


def scale_landsat_sr_dn(dn: float | None) -> float | None:
    """Landsat C2 L2 Surface Reflectance scaling: DN * 0.0000275 - 0.2."""
    f = _finite(dn)
    return None if f is None else f * LS_SR_SCALE + LS_SR_OFFSET


def scale_landsat_st_dn_to_c(dn: float | None) -> float | None:
    """Landsat C2 L2 ST_B10 scaling: DN * 0.00341802 + 149.0 - 273.15 (deg C)."""
    f = _finite(dn)
    return None if f is None else (f * LS_ST_SCALE + LS_ST_OFFSET_K - 273.15)


def scale_landsat_st_qa_dn_to_k(dn: float | None) -> float | None:
    """Landsat C2 L2 ST_QA scaling: DN * 0.01 (Kelvin)."""
    f = _finite(dn)
    return None if f is None else f * LS_ST_QA_SCALE_K


def compute_landsat_spectral_indices(bands: dict[str, Any]) -> dict[str, float | None]:
    """Exact Landsat 8/9 C2 L2 reflectance indices + thermal ST_B10/ST_QA screening."""
    blue = _clean_sr(bands.get("blue"))
    green = _clean_sr(bands.get("green"))
    red = _clean_sr(bands.get("red"))
    nir = _clean_sr(bands.get("nir"))
    swir1 = _clean_sr(bands.get("swir1"))
    swir2 = _clean_sr(bands.get("swir2"))

    evi = None
    if nir is not None and red is not None and blue is not None:
        den = nir + 6.0 * red - 7.5 * blue + 1.0
        if abs(den) > 1e-4:
            evi = _clip_index(2.5 * (nir - red) / den, -1.0, 1.0)
    savi = None
    if nir is not None and red is not None and abs(nir + red + 0.5) > 1e-6:
        savi = _clip_index(((nir - red) / (nir + red + 0.5)) * 1.5, -1.5, 1.5)
    bsi = None
    if None not in (swir1, red, nir, blue):
        num = (swir1 + red) - (nir + blue)
        den = (swir1 + red) + (nir + blue)
        if abs(den) > 1e-6:
            bsi = _clip_index(num / den, -1.0, 1.0)

    raw_lst = _finite(bands.get("lst_c"))
    lst_val = round(raw_lst, 3) if (raw_lst is not None and -60.0 <= raw_lst <= 90.0) else None
    raw_qa = _finite(bands.get("st_qa_k"))
    qa_val = round(raw_qa, 3) if (raw_qa is not None and 0.0 <= raw_qa <= 50.0) else None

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


def quarantine_landsat_lst(ls_lst_c_mean: Any, wx_30d_temp_mean_c: Any) -> dict[str, Any]:
    """Preserve raw LST and quarantine warm-season negative-LST cloud leaks (`lst<0 & |lst-air|>25`)."""
    lst = _finite(ls_lst_c_mean)
    air = _finite(wx_30d_temp_mean_c)
    if lst is not None and lst < 0.0 and air is not None and abs(lst - air) > abs(LST_AIR_DIFFERENCE_QUARANTINE_C):
        return {
            "ls_lst_c_quality_flag": "quarantined_negative_lst_air_difference_gt25c",
            "ls_lst_c_usable": None,
        }
    return {
        "ls_lst_c_quality_flag": "preserved" if lst is not None else "missing",
        "ls_lst_c_usable": lst,
    }


def engineer_sequence_summary_features(
    s1_seq_raw: Any,
    s2_seq_raw: Any,
    ls_seq_raw: Any,
) -> dict[str, Any]:
    """Deterministic sequence summary features matching `app.core.feature_fusion.engineer_sequence_features`."""
    s1 = _parse_seq(s1_seq_raw)
    s2 = _parse_seq(s2_seq_raw)
    ls = _parse_seq(ls_seq_raw)
    out: dict[str, Any] = {}

    for prefix, seq, field in (("s1_vv", s1, "vv_db"), ("s1_vh", s1, "vh_db"), ("s1_rvi", s1, "rvi")):
        st = _numeric_stats(item.get(field) for item in seq)
        suffix = "_db" if prefix in ("s1_vv", "s1_vh") else ""
        out[f"{prefix}_temporal_mean{suffix}"] = st["mean"]
        out[f"{prefix}_temporal_median{suffix}"] = st["median"]
        if prefix != "s1_rvi":
            out[f"{prefix}_temporal_min{suffix}"] = st["min"]
            out[f"{prefix}_temporal_max{suffix}"] = st["max"]
            out[f"{prefix}_temporal_std{suffix}"] = st["std"]
            out[f"{prefix}_observation_count"] = st["count"]
        else:
            out["s1_rvi_temporal_std"] = st["std"]
            out["s1_rvi_observation_count"] = st["count"]

    s2_ndvi = _numeric_stats(item.get("ndvi") for item in s2)
    s2_ndmi = _numeric_stats(item.get("ndmi") for item in s2)
    s2_bsi = _numeric_stats(item.get("bsi") for item in s2)
    out.update({
        "s2_ndvi_temporal_mean": s2_ndvi["mean"],
        "s2_ndvi_temporal_median": s2_ndvi["median"],
        "s2_ndvi_temporal_min": s2_ndvi["min"],
        "s2_ndvi_temporal_max": s2_ndvi["max"],
        "s2_ndvi_temporal_std": s2_ndvi["std"],
        "s2_ndvi_observation_count": s2_ndvi["count"],
        "s2_ndmi_temporal_mean": s2_ndmi["mean"],
        "s2_bsi_temporal_mean": s2_bsi["mean"],
    })

    ls_lst = _numeric_stats(item.get("lst_c") for item in ls)
    ls_ndvi = _numeric_stats(item.get("ndvi") for item in ls)
    out.update({
        "ls_lst_temporal_mean_c": ls_lst["mean"],
        "ls_lst_temporal_median_c": ls_lst["median"],
        "ls_lst_temporal_min_c": ls_lst["min"],
        "ls_lst_temporal_max_c": ls_lst["max"],
        "ls_lst_temporal_std_c": ls_lst["std"],
        "ls_lst_observation_count": ls_lst["count"],
        "ls_ndvi_temporal_mean": ls_ndvi["mean"],
        "ls_ndvi_temporal_std": ls_ndvi["std"],
    })
    return out


def normalize_gee_sat_dem_props(props: dict[str, Any], *, strict_exclude_day0: bool = False) -> dict[str, Any]:
    """Post-process genuine GEE satellite + DEM/MERIT output dict with strict temporal cutoff."""
    ref_d = str(props["ref_date"])[:10]

    def _keep_date(d_str: str | None) -> bool:
        if not d_str:
            return False
        return (d_str < ref_d) if strict_exclude_day0 else (d_str <= ref_d)

    # ── Sentinel-2 ──
    s2_raw_n = int(props.get("s2_raw_n") or 0)
    s2_dates = list(props.get("s2_dates") or [])
    s2_ndvis = list(props.get("s2_ndvi_seq") or [])
    s2_ndmis = list(props.get("s2_ndmi_seq") or [])
    s2_bsis = list(props.get("s2_bsi_seq") or [])
    s2_seq: list[dict[str, Any]] = []
    for i, dt in enumerate(s2_dates):
        ds = str(dt)[:10] if dt else None
        if not _keep_date(ds):
            continue
        nd = s2_ndvis[i] if i < len(s2_ndvis) else None
        nm = s2_ndmis[i] if i < len(s2_ndmis) else None
        bs = s2_bsis[i] if i < len(s2_bsis) else None
        s2_seq.append({
            "date": ds,
            "ndvi": round(float(nd), 4) if nd is not None else None,
            "ndmi": round(float(nm), 4) if nm is not None else None,
            "bsi": round(float(bs), 4) if bs is not None else None,
        })
    s2_acq = str(props.get("s2_acq"))[:10] if props.get("s2_acq") else None
    if not _keep_date(s2_acq):
        s2_acq = None
    s2_idx = compute_s2_multispectral_indices(props.get("s2_lat") or {}) if s2_acq else compute_s2_multispectral_indices({})
    s2_avail = bool(s2_acq and s2_idx.get("s2_ndvi") is not None)
    ndvi_vals = [x["ndvi"] for x in s2_seq if x["ndvi"] is not None]
    ndmi_vals = [x["ndmi"] for x in s2_seq if x["ndmi"] is not None]
    bsi_vals = [x["bsi"] for x in s2_seq if x["bsi"] is not None]
    gfrac = props.get("s2_gfrac")

    s2_block = {
        "mod_sentinel2_optical": s2_avail,
        "s2_raw_overpass_count_45d": s2_raw_n,
        "s2_scene_id": props.get("s2_id") if s2_avail else None,
        "s2_acquisition_date": s2_acq if s2_avail else None,
        "s2_days_before_ref": _days_between(ref_d, s2_acq) if s2_avail else None,
        "s2_valid_pixel_pct": round(float(gfrac) * 100.0, 2) if s2_avail and gfrac is not None else None,
        "s2_clear_scene_count_45d": len(s2_seq),
        "s2_ndvi_mean_45d": round(sum(ndvi_vals) / len(ndvi_vals), 4) if ndvi_vals else None,
        "s2_ndvi_std_45d": (
            round(math.sqrt(sum((x - sum(ndvi_vals) / len(ndvi_vals)) ** 2 for x in ndvi_vals) / len(ndvi_vals)), 4)
            if len(ndvi_vals) > 1
            else (0.0 if len(ndvi_vals) == 1 else None)
        ),
        "s2_ndmi_mean_45d": round(sum(ndmi_vals) / len(ndmi_vals), 4) if ndmi_vals else None,
        "s2_bsi_mean_45d": round(sum(bsi_vals) / len(bsi_vals), 4) if bsi_vals else None,
        "s2_temporal_seq_json": json.dumps(s2_seq),
        "s2_status_or_reason": "available" if s2_avail else ("cloud_or_scl_qa_filtered_lt25pct_clear" if s2_raw_n > 0 else "no_s2_overpasses_in_45d"),
        **s2_idx,
    }

    # ── Sentinel-1 ──
    s1_any_n = int(props.get("s1_any_n") or 0)
    s1_dates = list(props.get("s1_dates") or [])
    s1_ids = list(props.get("s1_ids") or [])
    s1_vvs = list(props.get("s1_vv_seq") or [])
    s1_vhs = list(props.get("s1_vh_seq") or [])
    s1_seq: list[dict[str, Any]] = []
    for i, dt in enumerate(s1_dates):
        ds = str(dt)[:10] if dt else None
        if not _keep_date(ds):
            continue
        vvl = s1_vvs[i] if i < len(s1_vvs) else None
        vhl = s1_vhs[i] if i < len(s1_vhs) else None
        if vvl is not None and vhl is not None and float(vvl) > 0 and float(vhl) > 0:
            c = compute_s1_from_linear_power(vvl, vhl)
            s1_seq.append({
                "date": ds,
                "scene_id": s1_ids[i] if i < len(s1_ids) else None,
                "vv_lin": float(vvl),
                "vh_lin": float(vhl),
                "vv_db": c["s1_vv_db_mean"],
                "vh_db": c["s1_vh_db_mean"],
                "rvi": c["s1_rvi_mean"],
            })
    s1_avail = len(s1_seq) > 0
    if s1_avail:
        lat = s1_seq[-1]
        prv = s1_seq[-2] if len(s1_seq) >= 2 else {}
        s1_m = compute_s1_from_linear_power(lat["vv_lin"], lat["vh_lin"], prev_vv_lin=prv.get("vv_lin"), prev_vh_lin=prv.get("vh_lin"))
        vv_dbs = [x["vv_db"] for x in s1_seq if x["vv_db"] is not None]
        vh_dbs = [x["vh_db"] for x in s1_seq if x["vh_db"] is not None]
        rvis = [x["rvi"] for x in s1_seq if x["rvi"] is not None]
        s1_block = {
            "mod_sentinel1_sar": True,
            "s1_raw_any_orbit_count_45d": s1_any_n,
            "s1_scene_id": lat["scene_id"],
            "s1_acquisition_date": lat["date"],
            "s1_days_before_ref": _days_between(ref_d, lat["date"]),
            "s1_orbit_state": props.get("s1_pass"),
            "s1_relative_orbit": int(props["s1_orb"]) if props.get("s1_orb") not in (None, -1) else None,
            "s1_scene_count_45d": len(s1_seq),
            "s1_vv_db_std_45d": round(math.sqrt(sum((x - sum(vv_dbs) / len(vv_dbs)) ** 2 for x in vv_dbs) / len(vv_dbs)), 4) if len(vv_dbs) > 1 else 0.0,
            "s1_vh_db_std_45d": round(math.sqrt(sum((x - sum(vh_dbs) / len(vh_dbs)) ** 2 for x in vh_dbs) / len(vh_dbs)), 4) if len(vh_dbs) > 1 else 0.0,
            "s1_rvi_mean_45d": round(sum(rvis) / len(rvis), 4) if rvis else None,
            "s1_temporal_seq_json": json.dumps([{"date": x["date"], "vv_db": x["vv_db"], "vh_db": x["vh_db"], "rvi": x["rvi"]} for x in s1_seq]),
            "s1_status_or_reason": "available",
            **s1_m,
        }
    else:
        s1_block = {
            "mod_sentinel1_sar": False,
            "s1_raw_any_orbit_count_45d": s1_any_n,
            "s1_scene_id": None,
            "s1_acquisition_date": None,
            "s1_days_before_ref": None,
            "s1_orbit_state": None,
            "s1_relative_orbit": None,
            "s1_scene_count_45d": 0,
            "s1_vv_db_std_45d": None,
            "s1_vh_db_std_45d": None,
            "s1_rvi_mean_45d": None,
            "s1_temporal_seq_json": "[]",
            "s1_status_or_reason": "no_same_orbit_valid_pixels_in_45d" if s1_any_n > 0 else "no_s1_overpasses_in_45d",
            **compute_s1_from_linear_power(None, None),
        }

    # ── Landsat ──
    ls_raw_n = int(props.get("ls_raw_n") or 0)
    ls_dates = list(props.get("ls_dates") or [])
    ls_lsts = list(props.get("ls_lst_seq") or [])
    ls_ndvis = list(props.get("ls_ndvi_seq") or [])
    ls_seq: list[dict[str, Any]] = []
    for i, dt in enumerate(ls_dates):
        ds = str(dt)[:10] if dt else None
        if not _keep_date(ds):
            continue
        ls_seq.append({
            "date": ds,
            "lst_c": round(float(ls_lsts[i]), 3) if i < len(ls_lsts) and ls_lsts[i] is not None else None,
            "ndvi": round(float(ls_ndvis[i]), 4) if i < len(ls_ndvis) and ls_ndvis[i] is not None else None,
        })
    ls_acq = str(props.get("ls_acq"))[:10] if props.get("ls_acq") else None
    if not _keep_date(ls_acq):
        ls_acq = None
    ls_m = compute_landsat_spectral_indices(props.get("ls_lat") or {}) if ls_acq else compute_landsat_spectral_indices({})
    ls_avail = bool(ls_acq and ls_m.get("ls_ndvi_mean") is not None)
    ls_gfrac = props.get("ls_gfrac")
    ls_block = {
        "mod_landsat_c2_l2": ls_avail,
        "ls_raw_overpass_count_60d": ls_raw_n,
        "ls_scene_id": props.get("ls_id") if ls_avail else None,
        "ls_platform": props.get("ls_sc") if ls_avail else None,
        "ls_acquisition_date": ls_acq if ls_avail else None,
        "ls_days_before_ref": _days_between(ref_d, ls_acq) if ls_avail else None,
        "ls_valid_pixel_pct": round(float(ls_gfrac) * 100.0, 2) if ls_avail and ls_gfrac is not None else None,
        "ls_clear_scene_count_60d": len(ls_seq),
        "ls_temporal_seq_json": json.dumps(ls_seq),
        "ls_status_or_reason": "available" if ls_avail else ("cloud_or_qa_radsat_filtered_lt25pct_clear" if ls_raw_n > 0 else "no_landsat_overpasses_in_60d"),
        **ls_m,
    }

    return {"_rpc_ok": True, **s1_block, **s2_block, **ls_block, "ter": props.get("ter") or {}}
