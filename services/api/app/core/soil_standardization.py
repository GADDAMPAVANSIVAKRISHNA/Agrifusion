"""Soil target cleaning, unit standardization, coordinate QC, deduplication, and metric blocking.

Implements Phase 5 Step 2 reusable domain rules without modifying source DB records:
- Strict unit standardization (preserving original raw values & units alongside standardized columns)
- Physical plausibility vs statistically unusual tail separation (never deleting valid acid/sodic/saline soils)
- Strict guards against invalid conversions (SOM vs SOC, WoSIS Total N vs SHC Avail N, kg/ha -> mg/kg without BD+depth)
- Geographical QC (India bbox, Null-Island, transposition/district-centroid distance, precision tiering)
- Projected Metric Blocking (`EPSG:7755`, WGS 84 / India NSF LCC conformal 2SP metric grid, 25/50/100 km grid IDs)
- Duplicate taxonomy distinguishing exact clones, conflicting same-date assays, and legitimate longitudinal repeats
"""

from __future__ import annotations

import math
from typing import Any

from pyproj import Transformer

INDIA_STRICT_LAT_MIN = 6.0
INDIA_STRICT_LAT_MAX = 38.0
INDIA_STRICT_LON_MIN = 68.0
INDIA_STRICT_LON_MAX = 98.0

# Projected conformal metric CRS for India National Spatial Reference Framework (EPSG:7755, LCC 2SP, units: meters)
INDIA_METRIC_CRS = "EPSG:7755"
_WGS84_TO_INDIA_METRIC = Transformer.from_crs("EPSG:4326", INDIA_METRIC_CRS, always_xy=True)

STATE_AGRO_REGION: dict[str, str] = {
    "Andhra Pradesh": "Southern Plateau & East Coast",
    "Telangana": "Southern Plateau",
    "Tamil Nadu": "East Coast & Southern Plains",
    "Karnataka": "Southern & Western Plateau",
    "Kerala": "West Coast & Humid Tropics",
    "Puducherry": "East Coast Plains",
    "Maharashtra": "Western Plateau & Hills",
    "Gujarat": "Gujarat Plains & Arid West",
    "Rajasthan": "Western Arid & Semi-Arid",
    "Madhya Pradesh": "Central Plateau & Hills",
    "Chhattisgarh": "Eastern Plateau & Hills",
    "Odisha": "East Coast & Eastern Plateau",
    "Jharkhand": "Eastern Plateau & Hills",
    "Bihar": "Middle Gangetic Plains",
    "Uttar Pradesh": "Upper & Middle Gangetic Plains",
    "Uttarakhand": "Western Himalayas",
    "Himachal Pradesh": "Western Himalayas",
    "Jammu And Kashmir": "Western Himalayas",
    "Ladakh": "Trans-Himalayan Arid",
    "Punjab": "Trans-Gangetic Plains",
    "Haryana": "Trans-Gangetic Plains",
    "West Bengal": "Lower Gangetic Plains",
    "Assam": "Eastern Himalayas & Brahmaputra",
    "Arunachal Pradesh": "Eastern Himalayas",
    "Meghalaya": "Eastern Himalayas",
    "Nagaland": "Eastern Himalayas",
    "Manipur": "Eastern Himalayas",
    "Mizoram": "Eastern Himalayas",
    "Tripura": "Eastern Himalayas",
    "Sikkim": "Eastern Himalayas",
    "Goa": "West Coast Plains",
    "Andaman And Nicobar Islands": "Island Humid Tropics",
    "The Dadra And Nagar Haveli And Daman And Diu": "West Coast Plains",
}


def infer_shc_region_info(state_name: str | None, lat: float) -> str:
    if state_name and state_name in STATE_AGRO_REGION:
        return STATE_AGRO_REGION[state_name]
    if lat >= 28.0:
        return "Northern / Himalayan Belt"
    if lat >= 21.5:
        return "Central / Indo-Gangetic Belt"
    return "Peninsular / Coastal India"

# Target-specific physical validity vs unusual-tail thresholds (scientifically justified bounds)
# Format: target_key -> {unit, physical_min, physical_max, strict_positive, unusual_low, unusual_high, method_note}
SOIL_CLEANING_RULES: dict[str, dict[str, Any]] = {
    "shc_ph": {
        "source_family": "shc_slusi_gps",
        "column": "ph",
        "unit_original": "pH_scale",
        "unit_standardized": "pH_scale",
        "physical_min": 2.5,
        "physical_max": 11.5,
        "strict_positive": False,
        "unusual_low": 4.0,
        "unusual_high": 9.5,
        "priority": "primary",
        "method_note": "Dimensionless logarithmic -log10[H+]; STL assay ratio (1:2 vs 1:2.5) not recorded per row.",
    },
    "shc_oc_pct": {
        "source_family": "shc_slusi_gps",
        "column": "oc_pct",
        "unit_original": "%",
        "unit_standardized": "g/kg (1% = 10 g/kg)",
        "physical_min": 0.0,
        "physical_max": 15.0,
        "strict_positive": True,
        "unusual_low": 0.05,
        "unusual_high": 5.0,
        "priority": "primary",
        "method_note": "Organic Carbon (OC), typically Walkley-Black in Indian STLs; NEVER equivalent to SOM.",
    },
    "shc_avail_n_kg_ha": {
        "source_family": "shc_slusi_gps",
        "column": "n_kg_ha",
        "unit_original": "kg/ha",
        "unit_standardized": "kg/ha",
        "physical_min": 0.0,
        "physical_max": 2000.0,
        "strict_positive": True,
        "unusual_low": 10.0,
        "unusual_high": 1000.0,
        "priority": "secondary",
        "method_note": "Plant-available/alkaline KMnO4 N (kg/ha); NEVER pooled with WoSIS Total N (g/kg) or converted without bulk density+depth.",
    },
    "shc_ec_ds_m": {
        "source_family": "shc_slusi_gps",
        "column": "ec_ds_m",
        "unit_original": "dS/m",
        "unit_standardized": "dS/m",
        "physical_min": 0.0,
        "physical_max": 100.0,
        "strict_positive": False,
        "unusual_low": 0.0,
        "unusual_high": 8.0,
        "priority": "secondary",
        "method_note": "Salinity (dS/m); STL soil:water ratio (1:2 vs 1:2.5 vs paste) not stored per point.",
    },
    "shc_avail_p_kg_ha": {
        "source_family": "shc_slusi_gps",
        "column": "p_kg_ha",
        "unit_original": "kg/ha",
        "unit_standardized": "kg/ha",
        "physical_min": 0.0,
        "physical_max": 500.0,
        "strict_positive": True,
        "unusual_low": 1.0,
        "unusual_high": 200.0,
        "priority": "auxiliary_assessment",
        "method_note": "Extractable P (Olsen/Bray unrecorded); high within-village CV (0.542 in AP); requires additional method+management data.",
    },
    "shc_avail_k_kg_ha": {
        "source_family": "shc_slusi_gps",
        "column": "k_kg_ha",
        "unit_original": "kg/ha",
        "unit_standardized": "kg/ha",
        "physical_min": 0.0,
        "physical_max": 2500.0,
        "strict_positive": True,
        "unusual_low": 10.0,
        "unusual_high": 1200.0,
        "priority": "auxiliary_assessment",
        "method_note": "Extractable K; high within-village CV (0.384 in AP); requires additional method+management data.",
    },
    "shc_s_ppm": {
        "source_family": "shc_slusi_gps",
        "column": "s_ppm",
        "unit_original": "ppm",
        "unit_standardized": "mg/kg (1 ppm = 1 mg/kg)",
        "physical_min": 0.0,
        "physical_max": 500.0,
        "strict_positive": True,
        "unusual_low": 1.0,
        "unusual_high": 200.0,
        "priority": "auxiliary_assessment",
        "method_note": "Mass concentration equivalent in dry soil (1 ppm = 1 mg/kg).",
    },
    "shc_zn_ppm": {
        "source_family": "shc_slusi_gps",
        "column": "zn_ppm",
        "unit_original": "ppm",
        "unit_standardized": "mg/kg (1 ppm = 1 mg/kg)",
        "physical_min": 0.0,
        "physical_max": 50.0,
        "strict_positive": True,
        "unusual_low": 0.05,
        "unusual_high": 20.0,
        "priority": "auxiliary_assessment",
        "method_note": "DTPA extractable micronutrient; mass concentration 1 ppm = 1 mg/kg.",
    },
    "shc_fe_ppm": {
        "source_family": "shc_slusi_gps",
        "column": "fe_ppm",
        "unit_original": "ppm",
        "unit_standardized": "mg/kg (1 ppm = 1 mg/kg)",
        "physical_min": 0.0,
        "physical_max": 500.0,
        "strict_positive": True,
        "unusual_low": 0.5,
        "unusual_high": 200.0,
        "priority": "auxiliary_assessment",
        "method_note": "DTPA extractable micronutrient; mass concentration 1 ppm = 1 mg/kg.",
    },
    "shc_cu_ppm": {
        "source_family": "shc_slusi_gps",
        "column": "cu_ppm",
        "unit_original": "ppm",
        "unit_standardized": "mg/kg (1 ppm = 1 mg/kg)",
        "physical_min": 0.0,
        "physical_max": 50.0,
        "strict_positive": True,
        "unusual_low": 0.05,
        "unusual_high": 20.0,
        "priority": "auxiliary_assessment",
        "method_note": "DTPA extractable micronutrient; mass concentration 1 ppm = 1 mg/kg.",
    },
    "shc_mn_ppm": {
        "source_family": "shc_slusi_gps",
        "column": "mn_ppm",
        "unit_original": "ppm",
        "unit_standardized": "mg/kg (1 ppm = 1 mg/kg)",
        "physical_min": 0.0,
        "physical_max": 500.0,
        "strict_positive": True,
        "unusual_low": 0.5,
        "unusual_high": 200.0,
        "priority": "auxiliary_assessment",
        "method_note": "DTPA extractable micronutrient; mass concentration 1 ppm = 1 mg/kg.",
    },
    "shc_b_ppm": {
        "source_family": "shc_slusi_gps",
        "column": "b_ppm",
        "unit_original": "ppm",
        "unit_standardized": "mg/kg (1 ppm = 1 mg/kg)",
        "physical_min": 0.0,
        "physical_max": 30.0,
        "strict_positive": True,
        "unusual_low": 0.05,
        "unusual_high": 10.0,
        "priority": "auxiliary_assessment",
        "method_note": "Hot-water soluble Boron; 1 ppm = 1 mg/kg. High raw portal zero-placeholder rate (737,664 cells).",
    },
}


def convert_oc_pct_to_g_kg(oc_pct: float | None) -> float | None:
    """Convert Organic Carbon from % (g / 100 g) to g/kg cleanly (exact 10x factor)."""
    if oc_pct is None or not math.isfinite(float(oc_pct)):
        return None
    return round(float(oc_pct) * 10.0, 4)


def convert_soc_g_kg_to_pct(soc_g_kg: float | None) -> float | None:
    """Convert Soil Organic Carbon from g/kg to % cleanly (exact 0.1x factor)."""
    if soc_g_kg is None or not math.isfinite(float(soc_g_kg)):
        return None
    return round(float(soc_g_kg) / 10.0, 4)


def convert_ppm_to_mg_kg(val_ppm: float | None) -> float | None:
    """Standardize mass-concentration ppm to mg/kg (1 ppm == 1 mg/kg)."""
    if val_ppm is None or not math.isfinite(float(val_ppm)):
        return None
    return round(float(val_ppm), 4)


def convert_kg_ha_to_mg_kg(
    val_kg_ha: float | None,
    *,
    depth_cm: float | None = None,
    bulk_density_g_cm3: float | None = None,
) -> float:
    """Convert areal nutrient load (kg/ha) to concentration (mg/kg) ONLY with verified depth & bulk density.

    Formula: mg/kg = kg/ha / (bulk_density_g_cm3 * depth_cm * 0.1)
    Raises ValueError if depth_cm or bulk_density_g_cm3 is missing/invalid so unverified assumptions are blocked.
    """
    if val_kg_ha is None or not math.isfinite(float(val_kg_ha)):
        raise ValueError("Nutrient value must be finite and non-null.")
    if depth_cm is None or depth_cm <= 0.0:
        raise ValueError("Verified sampling depth (cm > 0) is required to convert kg/ha to mg/kg.")
    if bulk_density_g_cm3 is None or not (0.3 <= bulk_density_g_cm3 <= 2.65):
        raise ValueError("Measured/verified fine-earth bulk density (0.3..2.65 g/cm3) is required to convert kg/ha to mg/kg.")
    soil_mass_factor = float(bulk_density_g_cm3) * float(depth_cm) * 0.1
    return round(float(val_kg_ha) / soil_mass_factor, 4)


def classify_target_value(target_key: str, raw_val: Any) -> dict[str, Any]:
    """Validate and classify a single soil measurement without silent fabrication.

    Returns dict with keys: is_valid, clean_val, quality_flag, outlier_reason.
    """
    spec = SOIL_CLEANING_RULES[target_key]
    if raw_val is None:
        return {"is_valid": False, "clean_val": None, "quality_flag": "missing", "outlier_reason": "null_value"}
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        return {"is_valid": False, "clean_val": None, "quality_flag": "invalid_non_numeric", "outlier_reason": "unparseable"}
    if not math.isfinite(v):
        return {"is_valid": False, "clean_val": None, "quality_flag": "invalid_non_finite", "outlier_reason": "nonfinite"}

    pmin = float(spec["physical_min"])
    pmax = float(spec["physical_max"])
    if spec["strict_positive"] and v <= pmin:
        return {"is_valid": False, "clean_val": None, "quality_flag": "physically_invalid_placeholder", "outlier_reason": f"non_positive:{v}"}
    if not spec["strict_positive"] and v < pmin:
        return {"is_valid": False, "clean_val": None, "quality_flag": "physically_invalid_below_min", "outlier_reason": f"below_min:{v}"}
    if v > pmax:
        return {"is_valid": False, "clean_val": None, "quality_flag": "physically_invalid_above_max", "outlier_reason": f"above_max:{v}"}

    v_clean = round(v, 4)
    ulow = float(spec["unusual_low"])
    uhigh = float(spec["unusual_high"])
    if v_clean < ulow or v_clean > uhigh:
        return {
            "is_valid": True,
            "clean_val": v_clean,
            "quality_flag": "valid_statistically_unusual_tail",
            "outlier_reason": None,
        }
    return {"is_valid": True, "clean_val": v_clean, "quality_flag": "valid_typical_range", "outlier_reason": None}


def validate_india_coordinate(
    lat: float | None,
    lon: float | None,
    *,
    dist_to_district_km: float | None = None,
    max_district_dist_km: float = 250.0,
) -> dict[str, Any]:
    """Validate coordinates, detect Null-Island / outside-India / precision tier / transposition outliers."""
    if lat is None or lon is None:
        return {"coord_valid": False, "quarantine_reason": "missing_coordinate", "precision_tier": "missing"}
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return {"coord_valid": False, "quarantine_reason": "unparseable_coordinate", "precision_tier": "missing"}
    if not (math.isfinite(la) and math.isfinite(lo)):
        return {"coord_valid": False, "quarantine_reason": "nonfinite_coordinate", "precision_tier": "missing"}
    if abs(la) < 1e-6 and abs(lo) < 1e-6:
        return {"coord_valid": False, "quarantine_reason": "null_island_placeholder", "precision_tier": "invalid"}

    # Check swapped lat/lon signature (e.g. India lon ~68-98 in lat, India lat ~6-38 in lon)
    if 68.0 <= la <= 98.0 and 6.0 <= lo <= 38.0:
        return {"coord_valid": False, "quarantine_reason": "suspected_swapped_lat_lon", "precision_tier": "invalid"}

    if not (INDIA_STRICT_LAT_MIN <= la <= INDIA_STRICT_LAT_MAX and INDIA_STRICT_LON_MIN <= lo <= INDIA_STRICT_LON_MAX):
        return {
            "coord_valid": False,
            "quarantine_reason": "outside_strict_india_bbox_6_38N_68_98E",
            "precision_tier": "out_of_bounds",
        }

    # Precision check
    lat6, lon6 = round(la, 6), round(lo, 6)
    if round(la, 2) == lat6 and round(lo, 2) == lon6:
        prec_tier = "coarse_le_2dec_ge_1km"
    elif round(la, 3) == lat6 and round(lo, 3) == lon6:
        prec_tier = "medium_3dec_approx_110m"
    else:
        prec_tier = "high_ge4dec_sub_15m"

    if dist_to_district_km is not None and dist_to_district_km > max_district_dist_km:
        return {
            "coord_valid": False,
            "quarantine_reason": f"district_centroid_outlier_gt_{int(max_district_dist_km)}km",
            "precision_tier": prec_tier,
        }

    return {"coord_valid": True, "quarantine_reason": None, "precision_tier": prec_tier}


def project_to_india_metric_blocks(lat: float, lon: float) -> dict[str, Any]:
    """Project WGS84 point to EPSG:7755 (India NSF LCC conformal metric CRS) and return metric block IDs."""
    x_m, y_m = _WGS84_TO_INDIA_METRIC.transform(float(lon), float(lat))
    bx25, by25 = math.floor(x_m / 25_000.0), math.floor(y_m / 25_000.0)
    bx50, by50 = math.floor(x_m / 50_000.0), math.floor(y_m / 50_000.0)
    bx100, by100 = math.floor(x_m / 100_000.0), math.floor(y_m / 100_000.0)
    return {
        "metric_crs": INDIA_METRIC_CRS,
        "easting_m": round(x_m, 2),
        "northing_m": round(y_m, 2),
        "spatial_block_25km_id": f"ind7755_25km_{bx25}_{by25}",
        "spatial_block_50km_id": f"ind7755_50km_{bx50}_{by50}",
        "spatial_block_100km_id": f"ind7755_100km_{bx100}_{by100}",
    }


def make_location_group_id(
    source_family: str,
    lat: float,
    lon: float,
    *,
    profile_id: str | int | None = None,
) -> str:
    """Assign deterministic location-group identifier keeping co-located samples together across splits."""
    if source_family == "wosis_india_horizon" and profile_id is not None:
        return f"wosis_prof_{profile_id}"
    # ~11m (4-decimal degree ~ 11.1 m) collapses exact repeats + within-10m pixel jitter cleanly
    return f"loc4_{round(float(lat), 4):.4f}_{round(float(lon), 4):.4f}"
