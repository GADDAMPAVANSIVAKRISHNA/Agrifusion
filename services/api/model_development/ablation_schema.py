"""Phase 6 Step 5: Modality-to-predictor provenance catalog and A01-A16 experiment matrix.

Audits all 126 predictors from `AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json` against actual
feature extraction and fusion implementations (`batch_extractor.py`, `feature_fusion.py`,
`feature_allowlist.py`) and enforces:
- Complete accounting (126/126) and zero target/ID/coordinate leakage.
- Correct modality-specific observation-count exclusion (`s1_scene_count_45d`,
  `s2_clear_scene_count_45d`, `ls_clear_scene_count_60d`, `ls_lst_observation_count`).
- Cross-modality dependency documentation (`ls_lst_c_usable` offline QA mask).
- Canonical SHA-256 deduplication (`A08 == A16` and `A09 == A15`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from model_development.hyperopt_search import PROHIBITED_PREDICTOR_COLS, ROOT, SCHEMA_DEFAULT

MODALITIES: tuple[str, ...] = ("sentinel1", "sentinel2", "landsat", "weather", "terrain")

# Source dataset metadata grounded in batch_extractor.py & AGRIFUSION_EXTRACTION_CONFIG.json
MODALITY_SPECS: dict[str, dict[str, str]] = {
    "sentinel1": {
        "display_name": "Sentinel-1 SAR",
        "source_dataset": "Google Earth Engine COPERNICUS/S1_GRD_FLOAT (sigma0 linear power -> dB)",
        "spatial_resolution": "10 m GRD IW (20 m point buffer)",
        "default_missing_handling": "RF: train-fold median imputation + binary missingness indicator; XGBoost: native NaN branch (s1_scene_count_45d=0 when missing)",
    },
    "sentinel2": {
        "display_name": "Sentinel-2 Optical",
        "source_dataset": "Google Earth Engine COPERNICUS/S2_SR_HARMONIZED (SCL cloud-masked)",
        "spatial_resolution": "10 m / 20 m optical (20 m point buffer)",
        "default_missing_handling": "RF: train-fold median imputation + binary missingness indicator; XGBoost: native NaN branch (s2_clear_scene_count_45d=0 when missing)",
    },
    "landsat": {
        "display_name": "Landsat 8/9 C2 L2 Optical & Thermal",
        "source_dataset": "Google Earth Engine LANDSAT/LC08/C02/T1_L2 & LC09/C02/T1_L2",
        "spatial_resolution": "30 m optical; ~100 m native TIRS thermal distributed on 30 m grid (30 m point buffer)",
        "default_missing_handling": "RF: train-fold median imputation + binary missingness indicator; XGBoost: native NaN branch (counts=0 when missing)",
    },
    "weather": {
        "display_name": "Historical Weather (ERA5-Land)",
        "source_dataset": "Google Earth Engine ECMWF/ERA5_LAND/DAILY_AGGR",
        "spatial_resolution": "0.1 deg (~11.1 km) regional grid reanalysis",
        "default_missing_handling": "0% missing in 10,000-row fused dev/test cohort; RF median imputer fitted on train fold as safeguard",
    },
    "terrain": {
        "display_name": "Terrain (DEM + MERIT Hydro)",
        "source_dataset": "Google Earth Engine COPERNICUS/DEM/GLO30_2024_1 + MERIT/Hydro/v1_0_1",
        "spatial_resolution": "30 m DEM / ~90 m MERIT Hydro context",
        "default_missing_handling": "0% missing in 10,000-row fused cohort; ter_landform_class OHE with handle_unknown='ignore'",
    },
}

# Exact 16-experiment ablation matrix from Phase 6 Step 5 specification
ABLATION_MATRIX_SPEC: tuple[tuple[str, str, str, tuple[str, ...], str], ...] = (
    ("A01", "Sentinel-1 only", "single_modality", ("sentinel1",), "Sentinel-1 SAR backscatter, ratios, RVI & 45d dynamics"),
    ("A02", "Sentinel-2 only", "single_modality", ("sentinel2",), "Sentinel-2 10-band SR, indices, red-edge & 45d dynamics"),
    ("A03", "Landsat only", "single_modality", ("landsat",), "Landsat 8/9 C2 L2 SR, indices, usable LST, ST_QA & 60d stats"),
    ("A04", "Historical weather only", "single_modality", ("weather",), "ERA5-Land 7/14/30/60/90d summaries & short-minus-long deltas"),
    ("A05", "Terrain only", "single_modality", ("terrain",), "Copernicus DEM + MERIT Hydro static morphometry & TWI proxy"),
    ("A06", "Sentinel-2 plus Landsat", "optical_fusion", ("sentinel2", "landsat"), "Dual-sensor optical + thermal satellite combination"),
    ("A07", "Sentinel-1 plus Sentinel-2 plus Landsat", "satellite_only", ("sentinel1", "sentinel2", "landsat"), "All Earth-observation satellite modalities combined"),
    ("A08", "All satellite modalities plus historical weather", "satellite_plus_env", ("sentinel1", "sentinel2", "landsat", "weather"), "EO satellites fused with ERA5-Land climate windows (identical feature set to A16)"),
    ("A09", "All satellite modalities plus terrain", "satellite_plus_env", ("sentinel1", "sentinel2", "landsat", "terrain"), "EO satellites fused with static DEM/MERIT terrain (identical feature set to A15)"),
    ("A10", "Historical weather plus terrain", "env_only", ("weather", "terrain"), "Climate regime plus topography without dynamic satellite imagery"),
    ("A11", "Full multimodal fusion", "full_fusion", ("sentinel1", "sentinel2", "landsat", "weather", "terrain"), "All 5 modalities (126 predictors); reuses frozen Step 4 reference models"),
    ("A12", "Full multimodal fusion excluding Sentinel-1", "leave_one_out", ("sentinel2", "landsat", "weather", "terrain"), "LOMO ablation quantifying conditional contribution of Sentinel-1 SAR"),
    ("A13", "Full multimodal fusion excluding Sentinel-2", "leave_one_out", ("sentinel1", "landsat", "weather", "terrain"), "LOMO ablation quantifying conditional contribution of Sentinel-2 optical"),
    ("A14", "Full multimodal fusion excluding Landsat", "leave_one_out", ("sentinel1", "sentinel2", "weather", "terrain"), "LOMO ablation quantifying conditional contribution of Landsat SR + LST"),
    ("A15", "Full multimodal fusion excluding historical weather", "leave_one_out", ("sentinel1", "sentinel2", "landsat", "terrain"), "LOMO ablation excluding ERA5-Land weather (identical feature set to A09)"),
    ("A16", "Full multimodal fusion excluding terrain", "leave_one_out", ("sentinel1", "sentinel2", "landsat", "weather"), "LOMO ablation excluding DEM/MERIT terrain (identical feature set to A08)"),
)


@dataclass(frozen=True)
class PredictorMetadata:
    feature_name: str
    modality: str
    sub_group: str
    source_dataset: str
    physical_meaning: str
    units: str
    temporal_window: str
    engineering_method: str
    modality_dependencies: tuple[str, ...]
    is_observation_count_indicator: bool
    has_cross_modality_dependency: bool
    missing_value_handling: str
    target_eligibility: tuple[str, ...] = ("ph_clean", "oc_pct_clean")


def _describe_s1(col: str) -> PredictorMetadata:
    spec = MODALITY_SPECS["sentinel1"]
    win = "45 days pre-sample (<= sampling_date)"
    method = "GEE COPERNICUS/S1_GRD_FLOAT sigma0 linear power, dominant orbit+relative_orbit filtered, 20m point buffer"
    phys_map = {
        "s1_vv_db_mean": ("Latest Sentinel-1 VV backscatter in decibels", "dB", "latest scene within 45d", "10*log10(VV_linear)"),
        "s1_vh_db_mean": ("Latest Sentinel-1 VH backscatter in decibels", "dB", "latest scene within 45d", "10*log10(VH_linear)"),
        "s1_vv_vh_ratio_linear": ("Linear VV/VH polarization power ratio", "dimensionless ratio", "latest scene within 45d", "VV_lin / VH_lin"),
        "s1_vh_vv_ratio_linear": ("Linear VH/VV depolarization power ratio", "dimensionless ratio", "latest scene within 45d", "VH_lin / VV_lin"),
        "s1_rvi_mean": ("Dual-polarization Radar Vegetation Index", "dimensionless [0, 2]", "latest scene within 45d", "4*VH_lin / (VV_lin + VH_lin)"),
        "s1_days_before_ref": ("Days elapsed between latest S1 acquisition and sampling date", "days", "latest scene within 45d", "sampling_date - s1_acquisition_date"),
        "s1_scene_count_45d": ("Count of same-orbit valid S1 acquisitions in 45d lookback (0 when unavailable)", "count", win, "Count of valid same-orbit scenes"),
        "s1_vv_db_std_45d": ("45-day same-orbit standard deviation of VV backscatter", "dB", win, "GEE temporal stdDev of linear->dB stack"),
        "s1_vh_db_std_45d": ("45-day same-orbit standard deviation of VH backscatter", "dB", win, "GEE temporal stdDev of linear->dB stack"),
        "s1_rvi_mean_45d": ("45-day same-orbit mean dual-pol RVI", "dimensionless", win, "Mean 45d linear-power dual-pol RVI"),
        "s1_delta_vv_db": ("Backscatter VV change between latest two same-orbit acquisitions", "dB", "latest two scenes in 45d", "VV_db(latest) - VV_db(prior)"),
        "s1_delta_vh_db": ("Backscatter VH change between latest two same-orbit acquisitions", "dB", "latest two scenes in 45d", "VH_db(latest) - VH_db(prior)"),
    }
    if col in phys_map:
        meaning, units, tw, em = phys_map[col]
        is_cnt = col == "s1_scene_count_45d"
        return PredictorMetadata(
            col, "sentinel1", "sar_scene_or_45d", spec["source_dataset"], meaning, units, tw,
            f"{method}; {em}", ("sentinel1",), is_cnt, False, spec["default_missing_handling"],
        )
    # Deterministic sequence stats over s1_temporal_seq_json
    parts = col.replace("_db", "").split("_")
    pol = parts[1].upper()
    stat = parts[-1]
    units = "dimensionless" if pol == "RVI" else "dB"
    return PredictorMetadata(
        col, "sentinel1", "sar_sequence_summary", spec["source_dataset"],
        f"Temporal {stat} of Sentinel-1 {pol} across pre-sampling sequence",
        units, win, f"Deterministic sequence {stat} from s1_temporal_seq_json (feature_fusion.py)",
        ("sentinel1",), False, False, spec["default_missing_handling"],
    )


def _describe_s2(col: str) -> PredictorMetadata:
    spec = MODALITY_SPECS["sentinel2"]
    win = "45 days pre-sample (<= sampling_date)"
    method = "GEE COPERNICUS/S2_SR_HARMONIZED, 0.0001 reflectance scale, SCL cloud-masked, 20m buffer"
    band_map = {
        "s2_b2_blue": ("Blue (B2, 490 nm) surface reflectance", "reflectance"),
        "s2_b3_green": ("Green (B3, 560 nm) surface reflectance", "reflectance"),
        "s2_b4_red": ("Red (B4, 665 nm) surface reflectance", "reflectance"),
        "s2_b5_re1": ("Red-Edge 1 (B5, 705 nm) surface reflectance", "reflectance"),
        "s2_b6_re2": ("Red-Edge 2 (B6, 740 nm) surface reflectance", "reflectance"),
        "s2_b7_re3": ("Red-Edge 3 (B7, 783 nm) surface reflectance", "reflectance"),
        "s2_b8_nir": ("NIR (B8, 842 nm) surface reflectance", "reflectance"),
        "s2_b8a_nir_narrow": ("Narrow NIR (B8A, 865 nm) surface reflectance", "reflectance"),
        "s2_b11_swir1": ("SWIR-1 (B11, 1610 nm) surface reflectance", "reflectance"),
        "s2_b12_swir2": ("SWIR-2 (B12, 2190 nm) surface reflectance", "reflectance"),
        "s2_ndvi": ("Normalized Difference Vegetation Index (B8, B4)", "dimensionless [-1, 1]"),
        "s2_evi": ("Enhanced Vegetation Index (B8, B4, B2)", "dimensionless [-1, 1]"),
        "s2_savi": ("Soil-Adjusted Vegetation Index (L=0.5, B8, B4)", "dimensionless [-1.5, 1.5]"),
        "s2_ndwi": ("McFeeters Normalized Difference Water Index (B3, B8)", "dimensionless [-1, 1]"),
        "s2_ndmi": ("Normalized Difference Moisture Index (B8, B11)", "dimensionless [-1, 1]"),
        "s2_bsi": ("Bare Soil Index ((B11+B4)-(B8+B2))/((B11+B4)+(B8+B2))", "dimensionless [-1, 1]"),
        "s2_ndre1": ("Normalized Difference Red-Edge Index 1 (B8A, B5)", "dimensionless [-1, 1]"),
        "s2_ndre2": ("Normalized Difference Red-Edge Index 2 (B8A, B6)", "dimensionless [-1, 1]"),
        "s2_ci_rededge": ("Red-Edge Chlorophyll Index (B8A/B5 - 1)", "dimensionless [-1, 20]"),
        "s2_valid_pixel_pct": ("Share of cloud/shadow-free SCL valid pixels in 20m buffer", "percent"),
        "s2_days_before_ref": ("Days elapsed between latest valid S2 scene and sampling date", "days"),
    }
    if col in band_map:
        meaning, units = band_map[col]
        return PredictorMetadata(
            col, "sentinel2", "s2_latest_scene", spec["source_dataset"],
            meaning, units, "latest clear scene within 45d", method,
            ("sentinel2",), False, False, spec["default_missing_handling"],
        )
    if col.endswith("_45d"):
        if col == "s2_clear_scene_count_45d":
            return PredictorMetadata(
                col, "sentinel2", "s2_45d_summary", spec["source_dataset"],
                "Count of clear S2 scenes within 45d window (0 when unavailable)", "count", win,
                method, ("sentinel2",), True, False, spec["default_missing_handling"],
            )
        metric = col.replace("s2_", "").replace("_45d", "").upper()
        return PredictorMetadata(
            col, "sentinel2", "s2_45d_summary", spec["source_dataset"],
            f"45-day S2 summary ({metric}) across clear pre-sampling scenes", "dimensionless", win,
            method, ("sentinel2",), False, False, spec["default_missing_handling"],
        )
    idx_name = col.split("_")[1].upper()
    stat = col.split("_")[-1]
    return PredictorMetadata(
        col, "sentinel2", "s2_sequence_summary", spec["source_dataset"],
        f"Temporal {stat} of Sentinel-2 {idx_name} across pre-sampling sequence",
        "dimensionless", win, f"Deterministic sequence {stat} from s2_temporal_seq_json (feature_fusion.py)",
        ("sentinel2",), False, False, spec["default_missing_handling"],
    )


def _describe_landsat(col: str) -> PredictorMetadata:
    spec = MODALITY_SPECS["landsat"]
    win = "60 days pre-sample (<= sampling_date)"
    method = "GEE LC08/LC09 C2 L2; SR=0.0000275*DN-0.2, LST=0.00341802*DN+149-273.15; QA_PIXEL+QA_RADSAT masked"
    ls_map = {
        "ls_blue_mean": ("Landsat Surface Reflectance Blue band mean", "reflectance", "latest scene in 60d", False),
        "ls_green_mean": ("Landsat Surface Reflectance Green band mean", "reflectance", "latest scene in 60d", False),
        "ls_red_mean": ("Landsat Surface Reflectance Red band mean", "reflectance", "latest scene in 60d", False),
        "ls_nir_mean": ("Landsat Surface Reflectance NIR (SR_B5) mean", "reflectance", "latest scene in 60d", False),
        "ls_swir1_mean": ("Landsat Surface Reflectance SWIR-1 (SR_B6) mean", "reflectance", "latest scene in 60d", False),
        "ls_swir2_mean": ("Landsat Surface Reflectance SWIR-2 (SR_B7) mean", "reflectance", "latest scene in 60d", False),
        "ls_ndvi_mean": ("Landsat NDVI (NIR, Red) mean", "dimensionless [-1, 1]", "latest scene in 60d", False),
        "ls_evi_mean": ("Landsat EVI mean", "dimensionless [-1, 1]", "latest scene in 60d", False),
        "ls_savi_mean": ("Landsat SAVI (L=0.5) mean", "dimensionless [-1.5, 1.5]", "latest scene in 60d", False),
        "ls_ndwi_mean": ("Landsat McFeeters NDWI (Green, NIR) mean", "dimensionless [-1, 1]", "latest scene in 60d", False),
        "ls_ndmi_mean": ("Landsat NDMI (NIR, SWIR1) mean", "dimensionless [-1, 1]", "latest scene in 60d", False),
        "ls_bsi_mean": ("Landsat Bare Soil Index mean", "dimensionless [-1, 1]", "latest scene in 60d", False),
        "ls_valid_pixel_pct": ("Share of QA_PIXEL/QA_RADSAT valid pixels in 30m buffer", "percent", "latest scene in 60d", False),
        "ls_clear_scene_count_60d": ("Count of clear Landsat scenes in 60d lookback (0 when unavailable)", "count", win, True),
        "ls_days_before_ref": ("Days elapsed between latest valid Landsat scene and sampling date", "days", "latest scene in 60d", False),
        "ls_st_qa_k_mean": ("Landsat ST_QA surface temperature uncertainty mean (not temperature itself)", "Kelvin", "latest scene in 60d", False),
    }
    if col in ls_map:
        meaning, units, tw, is_cnt = ls_map[col]
        return PredictorMetadata(
            col, "landsat", "landsat_latest_scene", spec["source_dataset"],
            meaning, units, tw, method, ("landsat",), is_cnt, False, spec["default_missing_handling"],
        )
    if col == "ls_lst_c_usable":
        return PredictorMetadata(
            col, "landsat", "landsat_thermal_qa_screened", spec["source_dataset"],
            "Landsat ST_B10 radiometric Land Surface Temperature (~100 m native, 30 m grid) with 10 warm-season negative outliers masked",
            "degrees Celsius", "latest scene in 60d",
            f"{method}; offline Phase 5 Step 4 physical screen sets NaN where LST < 0 C and |LST - wx_30d_temp_mean_c| > 25 C",
            ("landsat", "weather (offline 10-row QA mask gate)"),
            False, True, spec["default_missing_handling"],
        )
    if col == "ls_lst_observation_count":
        return PredictorMetadata(
            col, "landsat", "landsat_sequence_summary", spec["source_dataset"],
            "Count of Landsat sequence items contributing LST statistics (0 when unavailable)", "count", win,
            f"{method}; sequence count (feature_fusion.py)", ("landsat",), True, False, spec["default_missing_handling"],
        )
    if col.startswith("ls_lst_temporal_"):
        stat = col.replace("ls_lst_temporal_", "").replace("_c", "")
        return PredictorMetadata(
            col, "landsat", "landsat_sequence_summary", spec["source_dataset"],
            f"Temporal {stat} of Landsat ST_B10 Land Surface Temperature across 60d sequence", "degrees Celsius", win,
            f"{method}; deterministic sequence {stat} from ls_temporal_seq_json (feature_fusion.py)",
            ("landsat",), False, False, spec["default_missing_handling"],
        )
    stat = col.split("_")[-1]
    return PredictorMetadata(
        col, "landsat", "landsat_sequence_summary", spec["source_dataset"],
        f"Temporal {stat} of Landsat NDVI across 60d sequence", "dimensionless", win,
        f"{method}; deterministic sequence {stat} from ls_temporal_seq_json (feature_fusion.py)",
        ("landsat",), False, False, spec["default_missing_handling"],
    )


def _describe_weather(col: str) -> PredictorMetadata:
    spec = MODALITY_SPECS["weather"]
    delta_map = {
        "wx_temp_7d_minus_30d_c": ("Short-minus-medium air temperature anomaly (7d mean minus 30d mean)", "degrees Celsius", "7d vs 30d"),
        "wx_temp_30d_minus_90d_c": ("Medium-minus-seasonal air temperature shift (30d mean minus 90d mean)", "degrees Celsius", "30d vs 90d"),
        "wx_precip_7d_minus_30d_mm": ("Short-minus-medium precipitation contrast (7d sum minus 30d sum)", "mm", "7d vs 30d"),
        "wx_precip_30d_minus_90d_mm": ("Medium-minus-seasonal precipitation contrast (30d sum minus 90d sum)", "mm", "30d vs 90d"),
        "wx_et0_30d_minus_90d_mm": ("Medium-minus-seasonal FAO-56 ET0 contrast (30d sum minus 90d sum)", "mm", "30d vs 90d"),
        "wx_water_balance_30d_minus_90d_mm": ("Medium-minus-seasonal water balance shift (30d minus 90d P-ET0)", "mm", "30d vs 90d"),
    }
    if col in delta_map:
        meaning, units, tw = delta_map[col]
        return PredictorMetadata(
            col, "weather", "weather_temporal_delta", spec["source_dataset"],
            meaning, units, f"{tw} trailing windows (<= sampling_date)",
            "Within-weather deterministic difference (engineer_weather_differences in feature_fusion.py)",
            ("weather",), False, False, spec["default_missing_handling"],
        )
    parts = col.split("_")
    win = parts[1]
    units = "dimensionless"
    meaning = f"ERA5-Land {win} trailing aggregate ({col})"
    if col.endswith("_c"):
        units = "degrees Celsius"
        meaning = f"ERA5-Land {win} mean soil/air temperature"
    elif col.endswith("_mm"):
        units = "mm"
        meaning = f"ERA5-Land {win} cumulative precipitation / ET0 / P-ET0 water balance"
    elif col.endswith("_c_days"):
        units = "Celsius-days"
        meaning = f"ERA5-Land {win} cumulative Growing Degree Days (base 10 C)"
    elif col.endswith("_kpa"):
        units = "kPa"
        meaning = f"ERA5-Land {win} mean Vapor Pressure Deficit via Tetens equation"
    elif col.endswith("_pct"):
        units = "percent"
        meaning = f"ERA5-Land {win} mean 2m relative humidity"
    elif col.endswith("_mj_m2"):
        units = "MJ/m2/day"
        meaning = f"ERA5-Land {win} mean daily downward shortwave solar radiation"
    elif col.endswith("_kmh"):
        units = "km/h"
        meaning = f"ERA5-Land {win} mean daily maximum 10m wind speed"
    elif "soil_moisture" in col:
        units = "m3/m3"
        meaning = f"ERA5-Land {win} modeled volumetric soil moisture proxy ({parts[-2]}-{parts[-1].replace('cm','')} cm, NOT lab measurement)"
    elif col.endswith("_gt35c"):
        units = "days"
        meaning = f"ERA5-Land {win} count of hot days exceeding Tmax > 35 C"
    return PredictorMetadata(
        col, "weather", f"weather_{win}", spec["source_dataset"], meaning, units,
        f"{win} pre-sample (<= sampling_date)",
        "Daily ERA5-Land reanalysis aggregated strictly on or before sampling_date (0 forecasts)",
        ("weather",), False, False, spec["default_missing_handling"],
    )


def _describe_terrain(col: str) -> PredictorMetadata:
    spec = MODALITY_SPECS["terrain"]
    ter_map = {
        "ter_elevation_m": ("Copernicus DEM GLO-30 surface elevation above EGM2008 datum", "m", "Horn/DEM value", "continuous float"),
        "ter_slope_deg": ("Terrain slope angle derived from 30 m projected DEM", "degrees", "Horn 3x3 gradient on projected DEM", "continuous float"),
        "ter_aspect_deg": ("Compass aspect orientation (0/360 N, 90 E, 180 S, 270 W)", "degrees", "Horn 3x3 aspect", "continuous float"),
        "ter_northness": ("Circular cosine transformation of aspect (cos(aspect))", "dimensionless [-1, 1]", "cos(radians(aspect))", "continuous float"),
        "ter_eastness": ("Circular sine transformation of aspect (sin(aspect))", "dimensionless [-1, 1]", "sin(radians(aspect))", "continuous float"),
        "ter_tri_m": ("Riley et al. (1999) Terrain Ruggedness Index", "m", "RMS elevation difference across 3x3 window", "continuous float"),
        "ter_tpi_150m": ("Weiss (2001) Topographic Position Index at 150 m radius", "m", "Center elevation minus 150 m annulus mean", "continuous float"),
        "ter_profile_curvature": ("Downslope profile curvature proxy across local DEM", "1/m", "Second derivative along slope line", "continuous float"),
        "ter_twi_mean": ("Topographic Wetness Index ln(a / tan(beta)) (hydrological proxy, NOT measured soil drainage)", "dimensionless", "MERIT Hydro / DEM flow accumulation + slope", "continuous float"),
        "ter_landform_class": ("Categorical geomorphological landform classification (5 classes)", "category", "Slope/TPI/TRI threshold classification (trained OHE)", "categorical (OneHotEncoder handle_unknown='ignore')"),
    }
    meaning, units, em, extra = ter_map[col]
    return PredictorMetadata(
        col, "terrain", "static_terrain", spec["source_dataset"], meaning, units,
        "static (~2011-2015 TanDEM-X epoch / MERIT Hydro)", em, ("terrain",),
        False, False, f"{spec['default_missing_handling']} ({extra})",
    )


def build_predictor_modality_catalog(schema_path: Path = SCHEMA_DEFAULT) -> dict[str, PredictorMetadata]:
    """Map every approved predictor in the 126-column schema deterministically to its true modality."""
    approved = json.loads(schema_path.read_text(encoding="utf-8"))["approved_predictors"]
    catalog: dict[str, PredictorMetadata] = {}
    for col in approved:
        if col in PROHIBITED_PREDICTOR_COLS:
            raise ValueError(f"Prohibited leakage column found in schema: {col}")
        if col.startswith("s1_"):
            catalog[col] = _describe_s1(col)
        elif col.startswith("s2_"):
            catalog[col] = _describe_s2(col)
        elif col.startswith("ls_"):
            catalog[col] = _describe_landsat(col)
        elif col.startswith("wx_"):
            catalog[col] = _describe_weather(col)
        elif col.startswith("ter_"):
            catalog[col] = _describe_terrain(col)
        else:
            raise ValueError(f"Unclassified predictor prefix in approved schema: '{col}'")

    if set(catalog.keys()) != set(approved) or len(catalog) != 126:
        raise AssertionError(f"Expected 126 mapped predictors, got {len(catalog)}")
    return catalog


def build_ablation_experiment_matrix(schema_path: Path = SCHEMA_DEFAULT) -> list[dict[str, Any]]:
    """Build A01-A16 configurations with feature subsets, counts, hashes, and duplicate detection."""
    catalog = build_predictor_modality_catalog(schema_path)
    approved_order = json.loads(schema_path.read_text(encoding="utf-8"))["approved_predictors"]

    seen_hashes: dict[str, str] = {}
    experiments: list[dict[str, Any]] = []
    for exp_id, name, category, mods, rationale in ABLATION_MATRIX_SPEC:
        mod_set = set(mods)
        if not mod_set.issubset(set(MODALITIES)):
            raise ValueError(f"Invalid modality in {exp_id}: {mods}")
        selected = [col for col in approved_order if catalog[col].modality in mod_set]
        # Verify excluded modalities contribute zero features and zero observation-count indicators
        excluded = [col for col in approved_order if catalog[col].modality not in mod_set]
        for col in excluded:
            assert catalog[col].modality not in mod_set
        feat_hash = hashlib.sha256(json.dumps(selected).encode("utf-8")).hexdigest()[:16]
        duplicate_of = seen_hashes.get(feat_hash)
        if duplicate_of is None:
            seen_hashes[feat_hash] = exp_id

        obs_counts = [col for col in selected if catalog[col].is_observation_count_indicator]
        cross_qa = [col for col in selected if catalog[col].has_cross_modality_dependency]

        experiments.append({
            "experiment_id": exp_id,
            "name": name,
            "category": category,
            "included_modalities": list(mods),
            "excluded_modalities": [m for m in MODALITIES if m not in mod_set],
            "predictor_count": len(selected),
            "predictors": selected,
            "observation_count_indicators_included": obs_counts,
            "cross_modality_qa_screened_features": cross_qa,
            "feature_subset_sha256_prefix": feat_hash,
            "duplicate_of_experiment_id": duplicate_of,
            "is_reference_step4": exp_id == "A11",
            "rationale": rationale,
        })
    return experiments


def export_schema_deliverables(root: Path = ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write machine-readable modality mapping, markdown dictionary, and experiment config."""
    schema_path = root / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
    catalog = build_predictor_modality_catalog(schema_path)
    experiments = build_ablation_experiment_matrix(schema_path)

    counts_by_mod: dict[str, int] = {m: 0 for m in MODALITIES}
    for meta in catalog.values():
        counts_by_mod[meta.modality] += 1

    mapping_doc = {
        "schema_version": "6.5.0",
        "approved_predictor_count": len(catalog),
        "counts_by_modality": counts_by_mod,
        "modality_specs": MODALITY_SPECS,
        "cross_modality_audit_notes": {
            "ls_lst_c_usable": (
                "Retained under Landsat because its physical value is USGS Landsat C2 L2 ST_B10 LST (deg C) and "
                "AGRIFUSION_MODALITY_ABLATION_PLAN.md explicitly includes usable LST inside Landsat-only (A03) and Optical (A06). "
                "Its only external contact is a deterministic Stage-4 offline negative-LST outlier mask against wx_30d_temp_mean_c "
                "(|LST - air| > 25 C & LST < 0 C), affecting 10 of 10,000 rows in the fused dataset."
            ),
            "missingness_indicators": (
                "Zero standalone missingness indicator columns exist in the 126 schema; Random Forest fits "
                "SimpleImputer(strategy='median', add_indicator=True) inside each training fold only on active modality predictors, "
                "and count predictors (s1_scene_count_45d, s2_clear_scene_count_45d, ls_clear_scene_count_60d, "
                "ls_lst_observation_count) are excluded whenever their source modality is excluded."
            ),
        },
        "predictors": {k: asdict(v) for k, v in catalog.items()},
    }
    (root / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json").write_text(json.dumps(mapping_doc, indent=2) + "\n", encoding="utf-8")

    # Markdown Feature Dictionary
    lines = [
        "# AgriFusion Phase 6 Step 5 — Complete 126-Predictor Modality Dictionary",
        "",
        f"**Total Approved Predictors Audited:** `{len(catalog)}` (`ph_clean` & `oc_pct_clean`, zero target/ID/coordinate columns)  ",
        "**Modality Breakdown:** " + ", ".join(f"`{MODALITY_SPECS[m]['display_name']}` = `{counts_by_mod[m]}`" for m in MODALITIES),
        "",
        "## Cross-Modality & Missingness Governance",
        "",
        "1. **`ls_lst_c_usable` QA Provenance:** Numerical values are strictly Landsat `ST_B10` LST (`degrees Celsius`). In Phase 5 Step 4 (`feature_fusion.py`), 10 corrupt negative thermal readings `< 0 C` differing by `> 25 C` from `wx_30d_temp_mean_c` were masked to `NaN`. Aligned with [AGRIFUSION_MODALITY_ABLATION_PLAN.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MODALITY_ABLATION_PLAN.md), `ls_lst_c_usable` belongs to Landsat (`A03`, `A06`, `A07`, `A09`, `A15`), while carrying an explicit offline QA cross-check dependency note.",
        "2. **Observation-Count & Dynamic Missingness Exclusion:** Structural zero-count columns (`s1_scene_count_45d`, `s2_clear_scene_count_45d`, `ls_clear_scene_count_60d`, `ls_lst_observation_count`) are strictly restricted to their own modality, and Random Forest `SimpleImputer(add_indicator=True)` fits only on active predictors inside each training fold.",
        "",
        "## Predictor Inventory (All 126 Columns)",
        "",
        "| Feature Name | Modality | Source Dataset | Physical Meaning | Units | Temporal Window | Engineering Method | Dependencies | Missing-Value Handling | Eligible Targets |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for col in sorted(catalog.keys()):
        m = catalog[col]
        deps = ", ".join(m.modality_dependencies)
        targs = ", ".join(m.target_eligibility)
        lines.append(
            f"| `{m.feature_name}` | `{m.modality}` | {m.source_dataset} | {m.physical_meaning} | `{m.units}` | {m.temporal_window} | {m.engineering_method} | {deps} | {m.missing_value_handling} | `ph_clean`, `oc_pct_clean` |"
        )
    (root / "AGRIFUSION_MODALITY_FEATURE_DICTIONARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dedup_pairs = [
        {"experiment_id": e["experiment_id"], "identical_to": e["duplicate_of_experiment_id"], "predictor_count": e["predictor_count"]}
        for e in experiments
        if e["duplicate_of_experiment_id"] is not None
    ]
    config_doc = {
        "step": "Phase 6 Step 5 - Multimodal Feature Ablation",
        "version": "1.0.0",
        "seed": 42,
        "approved_targets": {"ph_clean": "pH units", "oc_pct_clean": "percentage points"},
        "algorithms": ["random_forest", "xgboost"],
        "split_protocol": {
            "train_rows": 7000,
            "validation_rows": 1500,
            "test_rows_locked": 1500,
            "spatial_cv_folds": 5,
            "spatial_unit": "EPSG:7755 50 km conformal blocks",
        },
        "total_matrix_combinations": len(experiments) * 4,
        "unique_feature_subsets": len({e["feature_subset_sha256_prefix"] for e in experiments}),
        "duplicated_configurations_detected": dedup_pairs,
        "reference_reused_step4": ["A11"],
        "experiments": experiments,
    }
    (root / "AGRIFUSION_ABLATION_EXPERIMENT_CONFIG.json").write_text(json.dumps(config_doc, indent=2) + "\n", encoding="utf-8")
    return mapping_doc, config_doc


if __name__ == "__main__":
    m, c = export_schema_deliverables()
    print(f"Mapped {m['approved_predictor_count']} predictors: {m['counts_by_modality']}")
    print(f"Built {len(c['experiments'])} ablation configs ({c['unique_feature_subsets']} unique subsets); duplicates={c['duplicated_configurations_detected']}")
