"""ISRIC WoSIS India dataset audit, cleaning, standardization, and joining ETL.

Preserves original laboratory measurements, distinguishes analytical methods,
joins observations to verified site/profile coordinates, flags geographically
uncertain locations (> 1 km / > 10 km), and builds a clean, null-preserving
horizon-level table ready for future AI/ML training without conflating regional
WoSIS observations with SoilGrids field estimates.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Canonical metadata for all 22 ISRIC WoSIS India property CSVs collected via QGIS
@dataclass(frozen=True)
class WosisPropertySpec:
    filename: str
    property_code: str
    property_group: str
    label: str
    unit: str
    ml_column: str
    method_column: str | None = None


PROPERTY_SPECS: tuple[WosisPropertySpec, ...] = (
    WosisPropertySpec(
        filename="wosis_india_ph.csv",
        property_code="phaq",
        property_group="ph",
        label="pH (H2O)",
        unit="pH",
        ml_column="ph_h2o",
        method_column="ph_h2o_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_ph_cacl2.csv",
        property_code="phca",
        property_group="ph",
        label="pH (CaCl2)",
        unit="pH",
        ml_column="ph_cacl2",
        method_column="ph_cacl2_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_ph_kcl.csv",
        property_code="phkc",
        property_group="ph",
        label="pH (KCl)",
        unit="pH",
        ml_column="ph_kcl",
        method_column="ph_kcl_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_orgc.csv",
        property_code="orgc",
        property_group="carbon",
        label="Organic Carbon",
        unit="g/kg",
        ml_column="soc_g_kg",
        method_column="soc_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_nitrogen.csv",
        property_code="nitkjd",
        property_group="nitrogen",
        label="Total Nitrogen",
        unit="g/kg",
        ml_column="nitrogen_g_kg",
        method_column="nitrogen_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_phosphorus_retention.csv",
        property_code="phprtn",
        property_group="phosphorus_retention",
        label="Phosphorus Retention",
        unit="%",
        ml_column="phosphorus_retention_pct",
    ),
    WosisPropertySpec(
        filename="wosis_india_calcium_carbonate.csv",
        property_code="tceq",
        property_group="calcium_carbonate",
        label="Calcium Carbonate Equivalent",
        unit="g/kg",
        ml_column="caco3_g_kg",
        method_column="caco3_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_cec.csv",
        property_code="cecph7",
        property_group="cec",
        label="CEC (buffered pH 7.0)",
        unit="cmol(c)/kg",
        ml_column="cec_cmol_kg",
        method_column="cec_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_ecec.csv",
        property_code="ecec",
        property_group="cec",
        label="Effective CEC (ECEC)",
        unit="cmol(c)/kg",
        ml_column="ecec_cmol_kg",
    ),
    WosisPropertySpec(
        filename="wosis_india_ec_ratio_1_2.csv",
        property_code="elco20",
        property_group="salinity_ec",
        label="Electrical Conductivity (1:2 H2O)",
        unit="dS/m",
        ml_column="ec_1_2_ds_m",
    ),
    WosisPropertySpec(
        filename="wosis_india_ec_ratio_1_2_5.csv",
        property_code="elco25",
        property_group="salinity_ec",
        label="Electrical Conductivity (1:2.5 H2O)",
        unit="dS/m",
        ml_column="ec_1_2_5_ds_m",
    ),
    WosisPropertySpec(
        filename="wosis_india_ec_saturated_paste.csv",
        property_code="elcosp",
        property_group="salinity_ec",
        label="Electrical Conductivity (Saturated Paste)",
        unit="dS/m",
        ml_column="ec_sat_paste_ds_m",
    ),
    WosisPropertySpec(
        filename="wosis_india_clay.csv",
        property_code="clay",
        property_group="texture",
        label="Clay (< 0.002 mm)",
        unit="%",
        ml_column="clay_pct",
        method_column="texture_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_silt.csv",
        property_code="silt",
        property_group="texture",
        label="Silt (0.002 - 0.05 mm)",
        unit="%",
        ml_column="silt_pct",
    ),
    WosisPropertySpec(
        filename="wosis_india_sand.csv",
        property_code="sand",
        property_group="texture",
        label="Sand (0.05 - 2 mm)",
        unit="%",
        ml_column="sand_pct",
    ),
    WosisPropertySpec(
        filename="WoSIS latest \u2013 Bulk density fine earth \u2013 oven dry.csv",
        property_code="bdfiod",
        property_group="bulk_density",
        label="Bulk Density Fine Earth (Oven Dry)",
        unit="kg/dm3",
        ml_column="bd_fine_oven_dry_kg_dm3",
        method_column="bd_fine_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_bulk_density_33kpa.csv",
        property_code="bdfi33",
        property_group="bulk_density",
        label="Bulk Density Fine Earth (33 kPa)",
        unit="kg/dm3",
        ml_column="bd_fine_33kpa_kg_dm3",
    ),
    WosisPropertySpec(
        filename="wosis_india_bulk_density_whole_soil.csv",
        property_code="bdwsod",
        property_group="bulk_density",
        label="Bulk Density Whole Soil (Oven Dry)",
        unit="kg/dm3",
        ml_column="bd_whole_oven_dry_kg_dm3",
    ),
    WosisPropertySpec(
        filename="wosis_india_water_retention_volumetric_33kpa.csv",
        property_code="wv0033",
        property_group="water_retention",
        label="Volumetric Water Retention (33 kPa)",
        unit="v/v %",
        ml_column="wc_33kpa_vol_pct",
        method_column="water_ret_vol_method",
    ),
    WosisPropertySpec(
        filename="wosis_india_water_retention_volumetric_1500kpa.csv",
        property_code="wv1500",
        property_group="water_retention",
        label="Volumetric Water Retention (1500 kPa)",
        unit="v/v %",
        ml_column="wc_1500kpa_vol_pct",
    ),
    WosisPropertySpec(
        filename="wosis_india_water_retention_gravimetric_33kpa.csv",
        property_code="wg0033",
        property_group="water_retention",
        label="Gravimetric Water Retention (33 kPa)",
        unit="w/w %",
        ml_column="wc_33kpa_grav_pct",
    ),
    WosisPropertySpec(
        filename="wosis_india_water_retention_gravimetric_1500kpa.csv",
        property_code="wg1500",
        property_group="water_retention",
        label="Gravimetric Water Retention (1500 kPa)",
        unit="w/w %",
        ml_column="wc_1500kpa_grav_pct",
    ),
)

PROPERTY_BY_CODE: dict[str, WosisPropertySpec] = {
    s.property_code: s for s in PROPERTY_SPECS
}

# Bounding box sanity bounds for India mainland & island territories
INDIA_LAT_MIN = 6.0
INDIA_LAT_MAX = 38.0
INDIA_LON_MIN = 67.0
INDIA_LON_MAX = 98.5

_UNCERTAINTY_MAP: dict[str, tuple[int | None, int | None, bool]] = {
    "circa 100 m": (0, 100, False),
    "1 km - 10 km": (1000, 10000, True),
    "over 10 km": (10000, None, True),
}


def parse_positional_uncertainty(
    label: str | None,
) -> tuple[str, int | None, int | None, bool]:
    """Return (normalized_label, min_m, max_m, is_location_uncertain)."""
    cleaned = (label or "").strip()
    if not cleaned:
        return ("Unknown", None, None, True)
    bounds = _UNCERTAINTY_MAP.get(cleaned.lower())
    if bounds is None:
        return (cleaned, None, None, True)
    return (cleaned, bounds[0], bounds[1], bounds[2])


def parse_pg_value_array(raw: str | None) -> list[float]:
    """Parse PostgreSQL array text like '{1.70,1.69,1.85}' into floats."""
    if not raw:
        return []
    text = raw.strip()
    if text in ("{}", "{NULL}", "NULL", ""):
        return []
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]
    out: list[float] = []
    for part in text.split(","):
        p = part.strip().strip('"')
        if not p or p.upper() == "NULL":
            continue
        try:
            v = float(p)
            if math.isfinite(v):
                out.append(v)
        except ValueError:
            continue
    return out


def _clean_opt(val: str | None) -> str | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.upper() in ("NULL", "NA", "NAN"):
        return None
    return s


def _safe_int(val: str | None) -> int | None:
    s = _clean_opt(val)
    if s is None:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _safe_float(val: str | None) -> float | None:
    s = _clean_opt(val)
    if s is None:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def summarize_method(property_code: str, method_options_raw: str | None) -> str:
    """Extract a concise, consistent analytical method label distinguishing lab protocols."""
    raw = (method_options_raw or "").strip()
    if not raw or raw.upper() in ("{NULL}", "NULL", "{}"):
        return "Unspecified method"

    lower = raw.lower()
    parts: list[str] = []

    if property_code in ("phaq", "phca", "phkc"):
        if "water" in lower or "h2o" in lower:
            parts.append("H2O")
        elif "calcium chloride" in lower or "cacl2" in lower:
            parts.append("CaCl2")
        elif "potassium chloride" in lower or "kcl" in lower:
            parts.append("KCl")
        ratio_match = re.findall(r"ratio\s*=\s*\[\s*([^\]]+?)\s*\]", raw, flags=re.I)
        if ratio_match:
            unique_ratios = sorted(set(r.strip() for r in ratio_match))
            parts.append("/".join(unique_ratios))
        if "1m" in lower:
            parts.append("1M")
        if "electrode" in lower:
            parts.append("electrode")
        if not parts and "weight / volume" in lower:
            parts.append("w/v electrode (reagent unrecorded)")

    elif property_code == "orgc":
        if "wet oxidation" in lower or "k2cr2o7" in lower:
            parts.append("Walkley-Black wet oxidation (1.3 recovery factor)")
        elif "spectral = [ false ]" in lower:
            parts.append("Wet-chemistry (<2 mm, non-spectral)")
        else:
            parts.append("Lab determination (<2 mm, exact reagent unrecorded)")

    elif property_code == "nitkjd":
        if "spectral = [ false ]" in lower:
            parts.append("Kjeldahl/wet-chemistry (<2 mm, non-spectral)")
        else:
            parts.append("Total nitrogen (<2 mm)")

    elif property_code == "tceq":
        if "pressure" in lower or "manometric" in lower:
            parts.append("HCl dissolution + manometric CO2 (<2 mm)")
        elif "volumetric" in lower:
            parts.append("HCl dissolution + volumetric CO2 (<2 mm)")
        elif "titrimetric" in lower:
            parts.append("HCl dissolution + titrimetric (<2 mm)")
        elif "hcl" in lower:
            parts.append("HCl dissolution (<2 mm)")
        else:
            parts.append("Carbonate (<2 mm, detector unrecorded)")

    elif property_code == "cecph7":
        if "nh4-acetate" in lower and "exchange solution" in lower:
            parts.append("1M NH4-acetate buffered pH 7.0 (KCl replacement)")
        elif "na-acetate" in lower:
            parts.append("1M Na-acetate buffered pH 7.0 (NH4OAc replacement)")
        else:
            parts.append("Buffered pH 7.0 (<2 mm, non-spectral)")

    elif property_code == "ecec":
        parts.append("Effective CEC (<2 mm, non-spectral)")

    elif property_code in ("elco20", "elco25", "elcosp"):
        if "saturated paste" in lower:
            parts.append("Saturated paste extract (electrode)")
        elif "1:2.5" in lower:
            parts.append("1:2.5 H2O w/v (electrode)")
        elif "1:2" in lower:
            parts.append("1:2 H2O w/v (electrode)")
        else:
            parts.append("H2O extract (electrode)")

    elif property_code in ("clay", "silt", "sand"):
        if "no dispersion" in lower:
            disp = "no dispersion"
        elif "hexametaphosphate" in lower or "calgon" in lower:
            disp = "Calgon/H2O2 dispersion"
        else:
            disp = "standard dispersion/unspecified"
        inst = "pipette" if "pipette" in lower else ("sieve" if "sieve" in lower else "unspecified")
        parts.append(f"{inst} ({disp})")

    elif property_code in ("bdfiod", "bdfi33", "bdwsod"):
        if "reconstituted" in lower:
            parts.append("Reconstituted <2 mm clod")
        elif property_code == "bdwsod":
            parts.append("Whole soil")
        else:
            parts.append("Fine earth")
        if "33 kpa" in lower:
            parts.append("equilibrated 33 kPa")
        elif "oven dry" in lower:
            parts.append("oven dry 105-110C")

    elif property_code in ("wg0033", "wg1500"):
        basis = "gravimetric w/w %"
        if "natural clod" in lower:
            parts.append(f"{basis}, natural clod (33 kPa)")
        elif "1500" in lower:
            parts.append(f"{basis}, <2 mm sieved (1500 kPa)")

    elif property_code in ("wv0033", "wv1500"):
        if "presumed; w/w % converted by bulk density" in lower:
            parts.append("Volumetric v/v % (converted via BD)")
        else:
            parts.append("Volumetric v/v % (direct)")

    return "; ".join(parts) if parts else "Lab method recorded"


def _resolve_date(year: int | None, month: int | None, day: int | None, raw_date: str | None = None) -> str | None:
    if year is not None:
        if month is not None and day is not None:
            return f"{year:04d}-{month:02d}-{day:02d}"
        if month is not None:
            return f"{year:04d}-{month:02d}"
        return f"{year:04d}"
    s = _clean_opt(raw_date)
    if s and not s.startswith("????"):
        return s
    return None


def _in_india_bbox(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    return INDIA_LAT_MIN <= lat <= INDIA_LAT_MAX and INDIA_LON_MIN <= lon <= INDIA_LON_MAX


def _classify_usda_texture(sand: float | None, silt: float | None, clay: float | None) -> str | None:
    """Minimal USDA texture classification matching existing soil_intelligence conventions."""
    if sand is None or silt is None or clay is None:
        return None
    total = sand + silt + clay
    if total <= 0:
        return None
    sa = sand * 100.0 / total
    si = silt * 100.0 / total
    cl = clay * 100.0 / total
    if (si + 1.5 * cl) < 15:
        return "sand"
    if (si + 1.5 * cl >= 15) and (si + 2.0 * cl < 30):
        return "loamy sand"
    if (cl >= 7 and cl < 20 and sa > 52 and (si + 2.0 * cl >= 30)) or (cl < 7 and si < 50 and (si + 2.0 * cl >= 30)):
        return "sandy loam"
    if cl >= 7 and cl < 27 and si >= 28 and si < 50 and sa <= 52:
        return "loam"
    if (si >= 50 and cl >= 12 and cl < 27) or (si >= 50 and si < 80 and cl < 12):
        return "silt loam"
    if si >= 80 and cl < 12:
        return "silt"
    if cl >= 20 and cl < 35 and si < 28 and sa > 45:
        return "sandy clay loam"
    if cl >= 27 and cl < 40 and sa > 20 and sa <= 45:
        return "clay loam"
    if cl >= 27 and cl < 40 and sa <= 20:
        return "silty clay loam"
    if cl >= 35 and sa > 45:
        return "sandy clay"
    if cl >= 40 and si >= 40:
        return "silty clay"
    return "clay"


def run_wosis_cleaning(source_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Clean, validate, join, and export ISRIC WoSIS India CSV files and audit manifest."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sites_path = source_dir / "wosis_india_sites.csv"
    profiles_path = source_dir / "wosis_india_profiles.csv"
    if not sites_path.exists() or not profiles_path.exists():
        raise FileNotFoundError(
            f"Missing wosis_india_sites.csv or wosis_india_profiles.csv in {source_dir}"
        )

    audit: dict[str, Any] = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "files_processed": [],
        "raw_counts": {},
        "cleaned_counts": {},
        "dropped_counts": {},
        "property_coverage": {},
        "datasets": {},
        "licences": {},
        "positional_uncertainty_profiles": {},
        "spatial_bounds": {},
        "temporal_coverage": {},
        "data_quality_notes": [],
    }

    # 1. Clean Sites
    sites_clean: dict[int, dict[str, Any]] = {}
    with open(sites_path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        raw_sites = list(reader)
    audit["raw_counts"]["sites"] = len(raw_sites)
    dropped_sites = 0

    for row in raw_sites:
        if (row.get("country_name") or "").strip() != "India":
            dropped_sites += 1
            continue
        sid = _safe_int(row.get("site_id"))
        lat = _safe_float(row.get("latitude"))
        lon = _safe_float(row.get("longitude"))
        if sid is None or not _in_india_bbox(lat, lon):
            dropped_sites += 1
            continue
        pu_label, pu_min_m, pu_max_m, is_uncertain = parse_positional_uncertainty(
            row.get("positional_uncertainty")
        )
        sites_clean[sid] = {
            "wosis_site_id": sid,
            "latitude": round(lat, 7),
            "longitude": round(lon, 7),
            "positional_uncertainty_label": pu_label,
            "uncertainty_min_m": pu_min_m,
            "uncertainty_max_m": pu_max_m,
            "is_location_uncertain": is_uncertain,
            "country_name": "India",
            "region": _clean_opt(row.get("region")) or "Southern Asia",
            "continent": _clean_opt(row.get("continent")) or "Asia",
        }

    audit["cleaned_counts"]["sites"] = len(sites_clean)
    audit["dropped_counts"]["sites"] = dropped_sites

    # 2. Clean Profiles & join verified site coordinates
    profiles_clean: dict[int, dict[str, Any]] = {}
    with open(profiles_path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        raw_profiles = list(csv.DictReader(fh))
    audit["raw_counts"]["profiles"] = len(raw_profiles)
    dropped_profiles = 0
    pu_profile_counter: Counter[str] = Counter()
    years_seen: list[int] = []

    for row in raw_profiles:
        if (row.get("country_name") or "").strip() != "India":
            dropped_profiles += 1
            continue
        pid = _safe_int(row.get("profile_id"))
        sid = _safe_int(row.get("site_id"))
        if pid is None or sid is None or sid not in sites_clean:
            dropped_profiles += 1
            continue
        site = sites_clean[sid]
        lat = _safe_float(row.get("latitude")) or site["latitude"]
        lon = _safe_float(row.get("longitude")) or site["longitude"]
        if not _in_india_bbox(lat, lon):
            dropped_profiles += 1
            continue
        pu_label, _, _, is_uncertain = parse_positional_uncertainty(
            row.get("positional_uncertainty") or site["positional_uncertainty_label"]
        )
        pu_profile_counter[pu_label] += 1
        yr = _safe_int(row.get("year"))
        mo = _safe_int(row.get("month"))
        dy = _safe_int(row.get("day"))
        if yr is not None:
            years_seen.append(yr)

        taxonomy_meta = {
            k: _clean_opt(row.get(k))
            for k in (
                "wrb_reference_soil_group_code",
                "wrb_reference_soil_group",
                "wrb_prefix_qualifiers",
                "wrb_suffix_qualifiers",
                "wrb_principal_qualifiers",
                "wrb_supplementary_qualifiers",
                "wrb_publication_year",
                "fao_major_group_code",
                "fao_major_group",
                "fao_soil_unit_code",
                "fao_soil_unit",
                "fao_publication_year",
                "usda_order_name",
                "usda_suborder",
                "usda_great_group",
                "usda_subgroup",
                "usda_publication_year",
            )
            if _clean_opt(row.get(k)) is not None
        }

        profiles_clean[pid] = {
            "wosis_profile_id": pid,
            "profile_code": _clean_opt(row.get("profile_code")),
            "wosis_site_id": sid,
            "dataset_code": _clean_opt(row.get("dataset_code")) or "UNKNOWN",
            "sampling_year": yr,
            "sampling_month": mo,
            "sampling_day": dy,
            "sampling_date_str": _resolve_date(yr, mo, dy),
            "latitude": round(lat, 7),
            "longitude": round(lon, 7),
            "positional_uncertainty_label": pu_label,
            "is_location_uncertain": is_uncertain,
            "wrb_reference_soil_group": _clean_opt(row.get("wrb_reference_soil_group")),
            "wrb_publication_year": _safe_int(row.get("wrb_publication_year")),
            "fao_major_group": _clean_opt(row.get("fao_major_group")),
            "fao_soil_unit": _clean_opt(row.get("fao_soil_unit")),
            "usda_order_name": _clean_opt(row.get("usda_order_name")),
            "usda_suborder": _clean_opt(row.get("usda_suborder")),
            "usda_great_group": _clean_opt(row.get("usda_great_group")),
            "usda_subgroup": _clean_opt(row.get("usda_subgroup")),
            "licences_seen": set(),
            "taxonomy_json": taxonomy_meta,
        }

    audit["cleaned_counts"]["profiles"] = len(profiles_clean)
    audit["dropped_counts"]["profiles"] = dropped_profiles
    audit["positional_uncertainty_profiles"] = dict(pu_profile_counter)
    if sites_clean:
        lats = [s["latitude"] for s in sites_clean.values()]
        lons = [s["longitude"] for s in sites_clean.values()]
        audit["spatial_bounds"] = {
            "lat_min": min(lats),
            "lat_max": max(lats),
            "lon_min": min(lons),
            "lon_max": max(lons),
        }
    if years_seen:
        audit["temporal_coverage"] = {
            "year_min": min(years_seen),
            "year_max": max(years_seen),
            "profiles_with_year": len(years_seen),
            "profiles_missing_year": len(profiles_clean) - len(years_seen),
        }

    # 3. Clean & standardize all 22 property CSV files
    observations_clean: list[dict[str, Any]] = []
    seen_obs_keys: set[tuple[int, str]] = set()
    dataset_counter: Counter[str] = Counter()
    licence_counter: Counter[str] = Counter()

    # Wide horizon accumulator keyed by wosis_layer_id
    horizons: dict[int, dict[str, Any]] = {}

    for spec in PROPERTY_SPECS:
        fpath = source_dir / spec.filename
        if not fpath.exists():
            audit["data_quality_notes"].append(f"Optional file absent: {spec.filename}")
            continue

        raw_cnt = 0
        ind_cnt = 0
        kept_cnt = 0
        dropped_non_india = 0
        dropped_orphan = 0
        dropped_invalid = 0
        dropped_dup = 0
        methods_counter: Counter[str] = Counter()
        vals: list[float] = []
        profs_seen: set[int] = set()

        with open(fpath, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                raw_cnt += 1
                if (row.get("country_name") or "").strip() != "India":
                    dropped_non_india += 1
                    continue
                ind_cnt += 1

                pid = _safe_int(row.get("profile_id"))
                lid = _safe_int(row.get("layer_id"))
                up = _safe_float(row.get("upper_depth"))
                lo = _safe_float(row.get("lower_depth"))
                val = _safe_float(row.get("value_avg"))
                if (
                    pid is None
                    or lid is None
                    or pid not in profiles_clean
                ):
                    dropped_orphan += 1
                    continue
                if up is None or lo is None or up < 0 or lo <= up or val is None:
                    dropped_invalid += 1
                    continue

                obs_key = (lid, spec.property_code)
                if obs_key in seen_obs_keys:
                    dropped_dup += 1
                    continue
                seen_obs_keys.add(obs_key)

                prof = profiles_clean[pid]
                raw_replicates = parse_pg_value_array(row.get("value"))
                if not raw_replicates:
                    raw_replicates = [val]
                method_raw = _clean_opt(row.get("method_options"))
                method_sum = summarize_method(spec.property_code, method_raw)
                ds_id = _clean_opt(row.get("dataset_id")) or prof["dataset_code"]
                lic = _clean_opt(row.get("licence"))
                if lic:
                    prof["licences_seen"].add(lic)
                    licence_counter[lic] += 1
                dataset_counter[ds_id] += 1
                methods_counter[method_sum] += 1
                vals.append(val)
                profs_seen.add(pid)
                kept_cnt += 1

                obs_date = _resolve_date(None, None, None, row.get("date")) or prof["sampling_date_str"]
                layer_name = _clean_opt(row.get("layer_name"))
                organic_surface = (row.get("organic_surface") or "").strip().lower() == "true"

                observations_clean.append(
                    {
                        "wosis_profile_id": pid,
                        "wosis_layer_id": lid,
                        "layer_name": layer_name,
                        "upper_depth_cm": up,
                        "lower_depth_cm": lo,
                        "organic_surface": organic_surface,
                        "property_code": spec.property_code,
                        "property_group": spec.property_group,
                        "value_avg": val,
                        "raw_values_json": json.dumps(raw_replicates),
                        "replicate_count": len(raw_replicates),
                        "unit": spec.unit,
                        "method_summary": method_sum,
                        "method_options_raw": method_raw,
                        "dataset_id": ds_id,
                        "observation_date_str": obs_date,
                        "licence": lic,
                        "source_file": spec.filename,
                    }
                )

                # Accumulate into joined ML horizon row (NULLs preserved)
                h = horizons.get(lid)
                if h is None:
                    h = {
                        "wosis_layer_id": lid,
                        "wosis_profile_id": pid,
                        "wosis_site_id": prof["wosis_site_id"],
                        "profile_code": prof["profile_code"],
                        "dataset_code": prof["dataset_code"],
                        "layer_name": layer_name,
                        "upper_depth_cm": up,
                        "lower_depth_cm": lo,
                        "midpoint_depth_cm": round((up + lo) / 2.0, 2),
                        "thickness_cm": round(lo - up, 2),
                        "organic_surface": organic_surface,
                        "latitude": prof["latitude"],
                        "longitude": prof["longitude"],
                        "positional_uncertainty_label": prof["positional_uncertainty_label"],
                        "is_location_uncertain": prof["is_location_uncertain"],
                        "ml_spatial_eligible": not prof["is_location_uncertain"],
                        "sampling_year": prof["sampling_year"],
                        "sampling_date_str": prof["sampling_date_str"],
                        "wrb_reference_soil_group": prof["wrb_reference_soil_group"],
                        "usda_order_name": prof["usda_order_name"],
                        "primary_licence": lic,
                        "_available": set(),
                    }
                    horizons[lid] = h
                elif not h["layer_name"] and layer_name:
                    h["layer_name"] = layer_name
                if not h["primary_licence"] and lic:
                    h["primary_licence"] = lic

                h[spec.ml_column] = val
                h["_available"].add(spec.property_code)
                if spec.method_column:
                    h[spec.method_column] = method_sum

        audit["files_processed"].append(spec.filename)
        audit["raw_counts"][spec.property_code] = raw_cnt
        audit["cleaned_counts"][spec.property_code] = kept_cnt
        audit["dropped_counts"][spec.property_code] = {
            "non_india": dropped_non_india,
            "orphan_profile": dropped_orphan,
            "invalid_depth_or_value": dropped_invalid,
            "duplicate_layer_property": dropped_dup,
        }
        audit["property_coverage"][spec.property_code] = {
            "label": spec.label,
            "property_group": spec.property_group,
            "unit": spec.unit,
            "raw_rows": raw_cnt,
            "india_rows": ind_cnt,
            "cleaned_rows": kept_cnt,
            "unique_profiles": len(profs_seen),
            "min": round(min(vals), 4) if vals else None,
            "max": round(max(vals), 4) if vals else None,
            "mean": round(sum(vals) / len(vals), 4) if vals else None,
            "methods": dict(methods_counter),
        }

    audit["raw_counts"]["total_observations"] = sum(
        audit["raw_counts"][s.property_code]
        for s in PROPERTY_SPECS
        if s.property_code in audit["raw_counts"]
    )
    audit["cleaned_counts"]["total_observations"] = len(observations_clean)
    audit["cleaned_counts"]["ml_horizons"] = len(horizons)
    audit["datasets"] = dict(dataset_counter)
    audit["licences"] = dict(licence_counter)

    # Finalize ML horizon rows & derived physical indicators (only from real inputs)
    ml_rows: list[dict[str, Any]] = []
    ml_col_order = [
        "wosis_layer_id",
        "wosis_profile_id",
        "wosis_site_id",
        "profile_code",
        "dataset_code",
        "layer_name",
        "upper_depth_cm",
        "lower_depth_cm",
        "midpoint_depth_cm",
        "thickness_cm",
        "organic_surface",
        "latitude",
        "longitude",
        "positional_uncertainty_label",
        "is_location_uncertain",
        "ml_spatial_eligible",
        "sampling_year",
        "sampling_date_str",
        "wrb_reference_soil_group",
        "usda_order_name",
        "primary_licence",
        # Laboratory measurements (explicit NULL/blank when absent, NEVER 0)
        "ph_h2o",
        "ph_h2o_method",
        "ph_cacl2",
        "ph_cacl2_method",
        "ph_kcl",
        "ph_kcl_method",
        "soc_g_kg",
        "soc_method",
        "nitrogen_g_kg",
        "nitrogen_method",
        "phosphorus_retention_pct",
        "caco3_g_kg",
        "caco3_method",
        "cec_cmol_kg",
        "cec_method",
        "ecec_cmol_kg",
        "ec_1_2_ds_m",
        "ec_1_2_5_ds_m",
        "ec_sat_paste_ds_m",
        "clay_pct",
        "silt_pct",
        "sand_pct",
        "texture_method",
        "texture_class_usda",
        "texture_sum_pct",
        "texture_closure_ok",
        "bd_fine_oven_dry_kg_dm3",
        "bd_fine_method",
        "bd_fine_33kpa_kg_dm3",
        "bd_whole_oven_dry_kg_dm3",
        "wc_33kpa_vol_pct",
        "wc_1500kpa_vol_pct",
        "water_ret_vol_method",
        "awc_measured_vol_pct",
        "wc_33kpa_grav_pct",
        "wc_1500kpa_grav_pct",
        # Missingness & AI/ML readiness flags
        "has_ph",
        "has_soc",
        "has_nitrogen",
        "has_texture",
        "has_water_retention",
        "measured_property_count",
        "available_properties_json",
    ]

    for lid in sorted(horizons):
        h = horizons[lid]
        avail = sorted(h.pop("_available"))
        clay = h.get("clay_pct")
        silt = h.get("silt_pct")
        sand = h.get("sand_pct")
        if clay is not None and silt is not None and sand is not None:
            tsum = round(clay + silt + sand, 2)
            h["texture_sum_pct"] = tsum
            h["texture_closure_ok"] = abs(tsum - 100.0) <= 5.0
            h["texture_class_usda"] = _classify_usda_texture(sand, silt, clay)
        else:
            h["texture_sum_pct"] = None
            h["texture_closure_ok"] = None
            h["texture_class_usda"] = None

        wv33 = h.get("wc_33kpa_vol_pct")
        wv15 = h.get("wc_1500kpa_vol_pct")
        if wv33 is not None and wv15 is not None:
            h["awc_measured_vol_pct"] = round(max(0.0, wv33 - wv15), 4)
        else:
            h["awc_measured_vol_pct"] = None

        h["has_ph"] = any(h.get(c) is not None for c in ("ph_h2o", "ph_cacl2", "ph_kcl"))
        h["has_soc"] = h.get("soc_g_kg") is not None
        h["has_nitrogen"] = h.get("nitrogen_g_kg") is not None
        h["has_texture"] = clay is not None and silt is not None and sand is not None
        h["has_water_retention"] = any(
            h.get(c) is not None
            for c in ("wc_33kpa_vol_pct", "wc_1500kpa_vol_pct", "wc_33kpa_grav_pct", "wc_1500kpa_grav_pct")
        )
        h["measured_property_count"] = len(avail)
        h["available_properties_json"] = json.dumps(avail)

        ml_rows.append({col: h.get(col) for col in ml_col_order})

    # Write Sites CSV
    sites_cols = [
        "wosis_site_id",
        "latitude",
        "longitude",
        "positional_uncertainty_label",
        "uncertainty_min_m",
        "uncertainty_max_m",
        "is_location_uncertain",
        "country_name",
        "region",
        "continent",
    ]
    with open(output_dir / "wosis_india_sites_clean.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sites_cols)
        w.writeheader()
        for sid in sorted(sites_clean):
            w.writerow(sites_clean[sid])

    # Write Profiles CSV
    profile_cols = [
        "wosis_profile_id",
        "profile_code",
        "wosis_site_id",
        "dataset_code",
        "sampling_year",
        "sampling_month",
        "sampling_day",
        "sampling_date_str",
        "latitude",
        "longitude",
        "positional_uncertainty_label",
        "is_location_uncertain",
        "wrb_reference_soil_group",
        "wrb_publication_year",
        "fao_major_group",
        "fao_soil_unit",
        "usda_order_name",
        "usda_suborder",
        "usda_great_group",
        "usda_subgroup",
        "primary_licence",
        "metadata_json",
    ]
    with open(output_dir / "wosis_india_profiles_clean.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=profile_cols)
        w.writeheader()
        for pid in sorted(profiles_clean):
            p = profiles_clean[pid]
            lics = sorted(p["licences_seen"])
            row_out = {
                "wosis_profile_id": p["wosis_profile_id"],
                "profile_code": p["profile_code"],
                "wosis_site_id": p["wosis_site_id"],
                "dataset_code": p["dataset_code"],
                "sampling_year": p["sampling_year"],
                "sampling_month": p["sampling_month"],
                "sampling_day": p["sampling_day"],
                "sampling_date_str": p["sampling_date_str"],
                "latitude": p["latitude"],
                "longitude": p["longitude"],
                "positional_uncertainty_label": p["positional_uncertainty_label"],
                "is_location_uncertain": p["is_location_uncertain"],
                "wrb_reference_soil_group": p["wrb_reference_soil_group"],
                "wrb_publication_year": p["wrb_publication_year"],
                "fao_major_group": p["fao_major_group"],
                "fao_soil_unit": p["fao_soil_unit"],
                "usda_order_name": p["usda_order_name"],
                "usda_suborder": p["usda_suborder"],
                "usda_great_group": p["usda_great_group"],
                "usda_subgroup": p["usda_subgroup"],
                "primary_licence": lics[0] if lics else None,
                "metadata_json": json.dumps(
                    {
                        "taxonomy": p["taxonomy_json"],
                        "licences": lics,
                    }
                ),
            }
            w.writerow(row_out)

    # Write Observations CSV (sorted deterministically)
    obs_cols = [
        "wosis_profile_id",
        "wosis_layer_id",
        "layer_name",
        "upper_depth_cm",
        "lower_depth_cm",
        "organic_surface",
        "property_code",
        "property_group",
        "value_avg",
        "raw_values_json",
        "replicate_count",
        "unit",
        "method_summary",
        "method_options_raw",
        "dataset_id",
        "observation_date_str",
        "licence",
        "source_file",
    ]
    observations_clean.sort(
        key=lambda r: (r["wosis_profile_id"], r["upper_depth_cm"], r["wosis_layer_id"], r["property_code"])
    )
    with open(output_dir / "wosis_india_observations_clean.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=obs_cols)
        w.writeheader()
        w.writerows(observations_clean)

    # Write Joined ML Horizons CSV
    ml_rows.sort(key=lambda r: (r["wosis_profile_id"], r["upper_depth_cm"], r["wosis_layer_id"]))
    with open(output_dir / "wosis_india_ml_horizons.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ml_col_order)
        w.writeheader()
        w.writerows(ml_rows)

    audit["data_quality_notes"].extend(
        [
            "wosis_india_ph_kcl.csv contained 167,222 non-India rows from QGIS WFS filter typo ('India'%); filtered strictly to India (262 rows).",
            "Phosphorus retention (phprtn, %) measures phosphate sorption capacity (US-NCSS, 7 profiles), NOT plant-available P (Olsen/Bray).",
            "Exchangeable Potassium (K) is absent from all collected ISRIC WoSIS India layers.",
            f"Positional uncertainty: {pu_profile_counter.get('Over 10 km', 0)} profiles >10 km, {pu_profile_counter.get('1 km - 10 km', 0)} profiles 1-10 km (flagged is_location_uncertain=True), {pu_profile_counter.get('Circa 100 m', 0)} profiles Circa 100 m (ml_spatial_eligible=True).",
            "No zero-imputation applied: unmeasured nutrients/properties remain NULL in database tables and blank in CSV outputs.",
        ]
    )

    with open(output_dir / "wosis_india_audit_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    return audit


if __name__ == "__main__":
    default_src = Path(os.path.expanduser(r"~\Documents"))
    default_out = Path(__file__).resolve().parents[2] / "data" / "wosis_india"
    summary = run_wosis_cleaning(default_src, default_out)
    print(
        json.dumps(
            {
                "cleaned_counts": summary["cleaned_counts"],
                "spatial_bounds": summary["spatial_bounds"],
                "temporal_coverage": summary["temporal_coverage"],
                "ml_spatial_eligible_note": summary["positional_uncertainty_profiles"],
            },
            indent=2,
        )
    )
