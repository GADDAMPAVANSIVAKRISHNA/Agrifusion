"""Authoritative frozen feature contracts & strict predictor schema validation (Stage 2A)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import ADAPTER_VERSION, FEATURE_CONTRACT_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL_PREDICTOR_SCHEMA_PATH = REPO_ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
MODALITY_MAPPING_PATH = REPO_ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json"
TEMPORAL_SCHEMA_PATH = REPO_ROOT / "AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json"
FINAL_MODEL_REGISTRY_PATH = REPO_ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json"

EXPECTED_MODALITY_COUNTS: dict[str, int] = {
    "sentinel1": 24,
    "sentinel2": 33,
    "landsat": 25,
    "weather": 34,
    "terrain": 10,
}
EXPECTED_TOTAL_PREDICTORS = 126
EXPECTED_STATIC_PREDICTORS = 44
EXPECTED_SATELLITE_PREDICTORS = 82

# Engineering integration priorities approved for Phase 8 Step 2 (NOT replacing formal Step 8 selection)
APPROVED_ENGINEERING_TIERS: dict[str, list[str]] = {
    "tier_1": [
        "S6_D01_ph_clean",
        "S6_D01_oc_pct_clean",
        "S4_opt_xgboost_ph_clean",
    ],
    "tier_2": [
        "S7_M03",
        "S7_M05",
        "S6_D05_moddrop15_ph_clean",
    ],
    "tier_3_research_comparison_only": [
        "S5_A10_random_forest_oc_pct_clean",
        "S1_ridge_oc_pct_clean",
    ],
}

MODEL_INPUT_SCOPE: dict[str, str] = {
    "S6_D01_ph_clean": "static_44",
    "S6_D01_oc_pct_clean": "static_44",
    "S5_A10_random_forest_oc_pct_clean": "static_44",
    "S4_opt_xgboost_ph_clean": "tabular_126",
    "S1_ridge_oc_pct_clean": "tabular_126",
    "S7_M03": "seq_plus_static_44",
    "S7_M05": "seq_plus_static_44",
    "S6_D05_moddrop15_ph_clean": "seq_plus_static_44",
}

PROHIBITED_PREDICTOR_COLUMNS: frozenset[str] = frozenset({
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
    "sample_uid",
    "slusi_id",
    "latitude",
    "longitude",
    "lat",
    "lon",
    "sample_date",
    "reference_date",
    "state_name",
    "district_name",
    "primary_split",
    "spatial_block_id",
    "cv_fold",
    "geom",
    "geometry",
    "field_id",
})

SOURCE_ASSET_IDS: dict[str, dict[str, str]] = {
    "sentinel1": {
        "source_dataset": "Copernicus Sentinel-1 GRD IW (Float)",
        "source_asset_id": "COPERNICUS/S1_GRD_FLOAT",
        "spatial_extraction_method": "20 m circular point buffer, 10 m canonical scale, single dominant orbit/pass",
        "scaling": "Linear power sigma0 -> 10*log10(sigma0) dB (single log transform; no Lee filter)",
        "lookback_window": "45 days",
        "date_boundaries": "legacy_research: [ref-45d, ref] inclusive; operational_strict: [ref-45d, ref-1d] (unapproved)",
    },
    "sentinel2": {
        "source_dataset": "Copernicus Sentinel-2 MSI Level-2A SR Harmonized",
        "source_asset_id": "COPERNICUS/S2_SR_HARMONIZED",
        "spatial_extraction_method": "20 m circular point buffer, 20 m canonical scale",
        "scaling": "DN * 0.0001 (harmonized collection already removes PB>=04.00 +1000 offset; NO extra offset)",
        "lookback_window": "45 days",
        "date_boundaries": "legacy_research: [ref-45d, ref] inclusive; operational_strict: [ref-45d, ref-1d] (unapproved)",
    },
    "landsat": {
        "source_dataset": "USGS Landsat 8 & 9 Collection 2 Level-2 SR/ST",
        "source_asset_id": "LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2",
        "spatial_extraction_method": "30 m circular point buffer, 30 m canonical scale (native TIRS ~100 m resampled to 30 m)",
        "scaling": "SR=DN*0.0000275-0.2; ST_B10=DN*0.00341802+149.0-273.15 (C); ST_QA=DN*0.01 (K)",
        "lookback_window": "60 days",
        "date_boundaries": "legacy_research: [ref-60d, ref] inclusive; operational_strict: [ref-60d, ref-1d] (unapproved)",
    },
    "weather": {
        "source_dataset": "ECMWF ERA5-Land Daily Aggregated (Google Earth Engine)",
        "source_asset_id": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "spatial_extraction_method": "Point reducer at 11,132 m scale with 25 km coastal buffer mean fallback (~0.1 deg grid)",
        "scaling": "T K->C (-273.15); precip m->mm (*1000); rad J->MJ (/1e6); wind m/s->km/h (*3.6); FAO-56 PM ET0",
        "lookback_window": "7, 14, 30, 60, and 90 days (plus deterministic differences)",
        "date_boundaries": "legacy_research: [ref-(W-1), ref] inclusive; operational_strict: ref <= latest_archive_date (~5-7d lag)",
    },
    "terrain": {
        "source_dataset": "Copernicus DEM GLO-30 (2024_1) + MERIT Hydro v1.0.1",
        "source_asset_id": "COPERNICUS/DEM/GLO30_2024_1 + MERIT/Hydro/v1_0_1",
        "spatial_extraction_method": "45 m circular point buffer mean at 30 m scale (MERIT upa native ~90 m)",
        "scaling": "Horn slope/aspect; TRI=std(3x3)*2.8284; TPI=dem-focalMean(150m); TWI=ln((upa*1e6/90)/max(tan(slope),0.005))",
        "lookback_window": "static (2011-2015 TanDEM-X epoch / MERIT Hydro)",
        "date_boundaries": "static_time_invariant",
    },
}


def physical_bounds_for_feature(col: str, modality: str) -> tuple[float | None, float | None]:
    """Authoritative physical plausibility bounds (aligned with Phase 7 Step 3)."""
    if col == "ter_landform_class":
        return None, None
    if (
        col.endswith("_ndvi") or "_ndvi_" in col or col.endswith("_ndmi") or "_ndmi_" in col
        or col.endswith("_ndwi") or col.endswith("_bsi") or "_bsi_" in col
        or col.endswith("_ndre1") or col.endswith("_ndre2") or col.endswith("_evi")
    ):
        return -1.0, 1.0
    if col.endswith("_savi"):
        return -1.5, 1.5
    if col == "s2_ci_rededge":
        return -1.0, 50.0
    if (
        any(tok in col for tok in ("_b2_", "_b3_", "_b4_", "_b5_", "_b6_", "_b7_", "_b8_", "_b8a_", "_b11_", "_b12_"))
        or (modality == "landsat" and col.endswith("_mean") and any(b in col for b in ("blue", "green", "red", "nir", "swir")))
    ):
        return -0.2, 1.6
    if "ratio_linear" in col:
        return 0.0, 200.0
    if "_rvi_" in col or col == "s1_rvi_mean":
        return 0.0, (2.0 if "std" in col else 4.0)
    if "_vv_" in col or "_vh_" in col:
        if "delta" in col:
            return -35.0, 35.0
        if "std" in col:
            return 0.0, 30.0
        return -50.0, 15.0
    if "lst_" in col:
        return -30.0, 80.0
    if "st_qa" in col:
        return 0.0, 30.0
    if "valid_pixel_pct" in col:
        return 0.0, 100.0
    if "count" in col or col == "wx_90d_heat_days_gt35c":
        return 0.0, 120.0
    if "days_before_ref" in col:
        return 0.0, 60.0
    if col == "ter_elevation_m":
        return -10.0, 6500.0
    if col == "ter_slope_deg":
        return 0.0, 90.0
    if col == "ter_aspect_deg":
        return 0.0, 360.0
    if col in {"ter_northness", "ter_eastness"}:
        return -1.0, 1.0
    if col == "ter_twi_mean":
        return 0.0, 30.0
    if "soil_moisture" in col:
        return 0.0, 1.0
    if "rh_mean" in col:
        return 0.0, 100.0
    if "precip" in col:
        return (-2500.0 if "minus" in col else 0.0), 4000.0
    if "et0" in col:
        return (-2000.0 if "minus" in col else 0.0), 2000.0
    if "water_balance" in col:
        return -3000.0, 4000.0
    if "temp" in col:
        return -40.0, 60.0
    if "vpd" in col:
        return 0.0, 15.0
    if "solar_rad" in col:
        return 0.0, 45.0
    if "wind_max" in col:
        return 0.0, 200.0
    if "gdd" in col:
        return 0.0, 5000.0
    return None, None


@dataclass(frozen=True)
class FeatureSpec:
    feature_name: str
    feature_order_0based: int
    feature_order_1based: int
    static_44_order_1based: int | None
    modality: str
    sub_group: str
    data_type: str
    unit: str
    physical_meaning: str
    source_dataset: str
    source_asset_id: str
    mathematical_transformation: str
    scaling: str
    lookback_window: str
    date_boundaries: str
    spatial_extraction_method: str
    aggregation_method: str
    quality_control: str
    missing_value_convention: str
    expected_valid_min: float | None
    expected_valid_max: float | None
    frozen_preprocessing_requirement: str
    model_dependencies: tuple[str, ...]
    engineering_tier_dependencies: dict[str, tuple[str, ...]]


class SchemaValidationError(ValueError):
    """Raised when predictor matrices violate the frozen AgriFusion contract."""


def load_frozen_feature_contract(
    predictor_schema_path: Path = FINAL_PREDICTOR_SCHEMA_PATH,
    modality_mapping_path: Path = MODALITY_MAPPING_PATH,
) -> dict[str, Any]:
    """Build the complete versioned Phase 8 Step 2 feature contract from authoritative JSONs."""
    ps = json.loads(predictor_schema_path.read_text(encoding="utf-8"))
    mm = json.loads(modality_mapping_path.read_text(encoding="utf-8"))
    approved_126: list[str] = list(ps["approved_predictors"])
    preds_meta: dict[str, dict[str, Any]] = mm["predictors"]

    if len(approved_126) != EXPECTED_TOTAL_PREDICTORS:
        raise SchemaValidationError(f"Expected {EXPECTED_TOTAL_PREDICTORS} predictors, got {len(approved_126)}")
    if len(set(approved_126)) != EXPECTED_TOTAL_PREDICTORS:
        raise SchemaValidationError("Duplicate predictor names in authoritative schema")
    if set(approved_126) != set(preds_meta.keys()):
        raise SchemaValidationError("Mismatch between final predictor schema and modality mapping keys")

    static_44 = [c for c in approved_126 if preds_meta[c]["modality"] in {"weather", "terrain"}]
    sat_82 = [c for c in approved_126 if preds_meta[c]["modality"] in {"sentinel1", "sentinel2", "landsat"}]
    if len(static_44) != EXPECTED_STATIC_PREDICTORS:
        raise SchemaValidationError(f"Expected {EXPECTED_STATIC_PREDICTORS} static predictors, got {len(static_44)}")
    if len(sat_82) != EXPECTED_SATELLITE_PREDICTORS:
        raise SchemaValidationError(f"Expected {EXPECTED_SATELLITE_PREDICTORS} satellite predictors, got {len(sat_82)}")

    mod_counts: dict[str, int] = {}
    for col in approved_126:
        m = preds_meta[col]["modality"]
        mod_counts[m] = mod_counts.get(m, 0) + 1
    if mod_counts != EXPECTED_MODALITY_COUNTS:
        raise SchemaValidationError(f"Modality counts mismatch: {mod_counts} != {EXPECTED_MODALITY_COUNTS}")

    specs: list[dict[str, Any]] = []
    for idx0, col in enumerate(approved_126):
        meta = preds_meta[col]
        mod = meta["modality"]
        src_info = SOURCE_ASSET_IDS[mod]
        lo, hi = physical_bounds_for_feature(col, mod)
        is_cat = col == "ter_landform_class"
        is_count = (
            ("count" in col) or (col == "wx_90d_heat_days_gt35c") or ("days_before_ref" in col)
        )
        dtype = "category/str" if is_cat else ("float64 (nullable int count)" if is_count else "float64 (model input float32)")

        qc_note = (
            "Valid landform enum {flat_plain_or_low_relief, gentle_undulation, ridge_or_upland_crest, "
            "valley_or_concavity, moderate_to_steep_slope}; unseen -> OHE all-zeros"
            if is_cat
            else (
                "SCL not in {0,1,3,8,9,10} & clear_fraction > 25%; physical SR [0,1.5]"
                if mod == "sentinel2"
                else (
                    "QA_PIXEL & 63 == 0 & QA_RADSAT == 0 & clear_fraction > 25%; LST physical/weather quarantine for ls_lst_c_usable"
                    if mod == "landsat"
                    else (
                        "Dual-pol VV+VH finite & > 0; single dominant orbit/pass; no Lee smoothing"
                        if mod == "sentinel1"
                        else (
                            "obs_date <= ref_date (strict archive reanalysis, zero forecasts); physical bounds & coverage check"
                            if mod == "weather"
                            else "DEM void/ocean mask check (WBM==1 ocean points warned); MERIT Hydro upa fallback noted"
                        )
                    )
                )
            )
        )
        miss_conv = (
            "NaN (XGBoost native missing branch) | train-fold median + binary missingness indicator (RF/Ridge/PyTorch)"
            if not is_cat
            else "NaN -> '__missing__' (XGB OHE) | most_frequent imputer + handle_unknown='ignore' (RF/Ridge/PyTorch)"
        )
        prep_req = (
            "XGB: float32 pass-through; Ridge/RF/PyTorch: frozen SimpleImputer + StandardScaler (no fit)"
            if not is_cat
            else "Frozen OneHotEncoder (transform-only; exact category order)"
        )

        # Model dependencies
        model_deps: list[str] = []
        tier_deps: dict[str, list[str]] = {}
        for tier_name, mids in APPROVED_ENGINEERING_TIERS.items():
            matched: list[str] = []
            for mid in mids:
                scope = MODEL_INPUT_SCOPE[mid]
                if scope == "tabular_126" or (scope in ("static_44", "seq_plus_static_44") and col in static_44):
                    model_deps.append(mid)
                    matched.append(mid)
            if matched:
                tier_deps[tier_name] = matched

        agg_method = meta.get("sub_group") or ("static_dem_merit" if mod == "terrain" else "temporal_summary")
        if "temporal_mean" in col:
            agg_method = f"{agg_method}: arithmetic_mean"
        elif "temporal_median" in col:
            agg_method = f"{agg_method}: median"
        elif "temporal_std" in col or "_std_" in col:
            agg_method = f"{agg_method}: population_std (ddof=0)"
        elif "temporal_min" in col:
            agg_method = f"{agg_method}: minimum"
        elif "temporal_max" in col:
            agg_method = f"{agg_method}: maximum"
        elif "sum_" in col or "_sum" in col:
            agg_method = f"{agg_method}: sum"
        elif "count" in col:
            agg_method = f"{agg_method}: count"
        elif "_minus_" in col:
            agg_method = f"{agg_method}: deterministic_window_difference"

        spec = FeatureSpec(
            feature_name=col,
            feature_order_0based=idx0,
            feature_order_1based=idx0 + 1,
            static_44_order_1based=(static_44.index(col) + 1) if col in static_44 else None,
            modality=mod,
            sub_group=str(meta.get("sub_group") or ""),
            data_type=dtype,
            unit=str(meta.get("units") or "dimensionless"),
            physical_meaning=str(meta.get("physical_meaning") or ""),
            source_dataset=src_info["source_dataset"],
            source_asset_id=src_info["source_asset_id"],
            mathematical_transformation=str(meta.get("engineering_method") or ""),
            scaling=src_info["scaling"],
            lookback_window=str(meta.get("temporal_window") or src_info["lookback_window"]),
            date_boundaries=src_info["date_boundaries"],
            spatial_extraction_method=src_info["spatial_extraction_method"],
            aggregation_method=agg_method,
            quality_control=qc_note,
            missing_value_convention=miss_conv,
            expected_valid_min=lo,
            expected_valid_max=hi,
            frozen_preprocessing_requirement=prep_req,
            model_dependencies=tuple(model_deps),
            engineering_tier_dependencies={k: tuple(v) for k, v in tier_deps.items()},
        )
        specs.append(asdict(spec))

    return {
        "contract_version": FEATURE_CONTRACT_VERSION,
        "adapter_version": ADAPTER_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_sources": {
            "predictor_schema": predictor_schema_path.name,
            "modality_mapping": modality_mapping_path.name,
            "temporal_schema": TEMPORAL_SCHEMA_PATH.name,
            "model_registry": FINAL_MODEL_REGISTRY_PATH.name,
        },
        "counts": {
            "total_approved_predictors": len(approved_126),
            "static_weather_terrain_predictors": len(static_44),
            "satellite_predictors": len(sat_82),
            "by_modality": mod_counts,
        },
        "approved_predictors_126": approved_126,
        "approved_static_44": static_44,
        "approved_satellite_82": sat_82,
        "prohibited_as_predictors": sorted(PROHIBITED_PREDICTOR_COLUMNS),
        "approved_engineering_tiers_note": (
            "Engineering implementation priorities ONLY; does NOT replace formal Phase 6 Step 8 "
            "model selection and does NOT authorize live production predictions."
        ),
        "approved_engineering_tiers": APPROVED_ENGINEERING_TIERS,
        "features": specs,
    }


def validate_predictor_columns(
    columns: list[str],
    expected_columns: list[str],
    *,
    enforce_exact_order: bool = True,
    allow_metadata_separation: bool = False,
) -> dict[str, Any]:
    """Strictly validate predictor column list against frozen schema.

    Rejects:
    - Any prohibited column (targets, lab hashes, GPS, UIDs, dates, geometry).
    - Duplicate predictor names.
    - Missing or unexpected predictor columns (unless caller explicitly splits metadata first).
    - Wrong column order at model-input boundaries.
    """
    seen: set[str] = set()
    dups: list[str] = []
    for c in columns:
        if c in seen:
            dups.append(c)
        seen.add(c)
    if dups:
        raise SchemaValidationError(f"Duplicate predictor names rejected: {sorted(set(dups))}")

    prohibited_hits = sorted(set(columns) & PROHIBITED_PREDICTOR_COLUMNS)
    if prohibited_hits:
        raise SchemaValidationError(f"Prohibited non-predictor/target/GPS/ID columns rejected: {prohibited_hits}")

    exp_set = set(expected_columns)
    got_set = set(columns)
    missing = sorted(exp_set - got_set)
    unexpected = sorted(got_set - exp_set)

    if missing:
        raise SchemaValidationError(f"Missing required predictor columns ({len(missing)}): {missing[:10]}")
    if unexpected and not allow_metadata_separation:
        raise SchemaValidationError(f"Unexpected predictor columns rejected ({len(unexpected)}): {unexpected[:10]}")

    if enforce_exact_order:
        filtered = [c for c in columns if c in exp_set] if allow_metadata_separation else list(columns)
        if filtered != expected_columns:
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(filtered, expected_columns)) if a != b),
                -1,
            )
            raise SchemaValidationError(
                f"Predictor column order mismatch at index {first_diff}: "
                f"got={filtered[first_diff] if first_diff >= 0 else None}, "
                f"expected={expected_columns[first_diff] if first_diff >= 0 else None}"
            )

    return {
        "valid": True,
        "column_count": len(expected_columns),
        "order_enforced": enforce_exact_order,
        "unexpected_separated": unexpected if allow_metadata_separation else [],
    }


def separate_metadata_and_predictors(
    record: dict[str, Any],
    expected_predictors: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a raw assembled record into strictly ordered predictors vs separate metadata."""
    exp_set = set(expected_predictors)
    predictors: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    for k, v in record.items():
        if k in exp_set:
            if k in PROHIBITED_PREDICTOR_COLUMNS:
                raise SchemaValidationError(f"Prohibited column leaked into predictor list: {k}")
            predictors[k] = v
        else:
            metadata[k] = v

    ordered_predictors: dict[str, Any] = {}
    for col in expected_predictors:
        val = predictors.get(col, None)
        if isinstance(val, float) and not math.isfinite(val):
            val = float("nan")
        ordered_predictors[col] = val

    validate_predictor_columns(list(ordered_predictors.keys()), expected_predictors, enforce_exact_order=True)
    return ordered_predictors, metadata
