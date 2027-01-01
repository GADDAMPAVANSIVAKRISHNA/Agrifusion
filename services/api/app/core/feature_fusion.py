"""Deterministic Phase 5 Step 4 multimodal feature engineering and fusion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable
from datetime import date

from app.core.feature_allowlist import (
    STEP3_DERIVED_PREDICTORS,
    STEP3_LANDSAT_PREDICTORS,
    STEP3_S1_PREDICTORS,
    STEP3_S2_PREDICTORS,
    STEP3_WEATHER_PREDICTORS,
    TERRAIN_PREDICTORS,
    validate_predictor_matrix_columns,
)


FUSION_VERSION = "1.0.0"
LST_AIR_DIFFERENCE_QUARANTINE_C = -25.0


def _finite_or_none(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _numeric_stats(values: Iterable[Any]) -> dict[str, float | int | None]:
    clean = [v for v in (_finite_or_none(x) for x in values) if v is not None]
    if not clean:
        return {"mean": None, "median": None, "min": None, "max": None, "std": None, "count": 0}
    mean = sum(clean) / len(clean)
    sorted_values = sorted(clean)
    middle = len(sorted_values) // 2
    median = (
        sorted_values[middle]
        if len(sorted_values) % 2
        else (sorted_values[middle - 1] + sorted_values[middle]) / 2.0
    )
    population_std = math.sqrt(sum((value - mean) ** 2 for value in clean) / len(clean))
    return {
        "mean": round(mean, 6),
        "median": round(median, 6),
        "min": round(min(clean), 6),
        "max": round(max(clean), 6),
        "std": round(population_std, 6),
        "count": len(clean),
    }


def _parse_sequence(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []


def engineer_sequence_features(row: dict[str, Any]) -> dict[str, Any]:
    """Derive point-level temporal summaries from existing sequence JSON only."""
    s1 = _parse_sequence(row.get("s1_temporal_seq_json"))
    s2 = _parse_sequence(row.get("s2_temporal_seq_json"))
    ls = _parse_sequence(row.get("ls_temporal_seq_json"))
    out: dict[str, Any] = {}

    for prefix, sequence, fields in (
        ("s1_vv", s1, ("vv_db",)),
        ("s1_vh", s1, ("vh_db",)),
        ("s1_rvi", s1, ("rvi",)),
    ):
        field = fields[0]
        stats = _numeric_stats(item.get(field) for item in sequence)
        out[f"{prefix}_temporal_mean{'_db' if prefix in ('s1_vv', 's1_vh') else ''}"] = stats["mean"]
        out[f"{prefix}_temporal_median{'_db' if prefix in ('s1_vv', 's1_vh') else ''}"] = stats["median"]
        if prefix != "s1_rvi":
            out[f"{prefix}_temporal_min{'_db' if prefix in ('s1_vv', 's1_vh') else ''}"] = stats["min"]
            out[f"{prefix}_temporal_max{'_db' if prefix in ('s1_vv', 's1_vh') else ''}"] = stats["max"]
            out[f"{prefix}_temporal_std{'_db' if prefix in ('s1_vv', 's1_vh') else ''}"] = stats["std"]
            out[f"{prefix}_observation_count"] = stats["count"]
        else:
            out["s1_rvi_temporal_std"] = stats["std"]
            out["s1_rvi_observation_count"] = stats["count"]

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


def engineer_weather_differences(row: dict[str, Any]) -> dict[str, Any]:
    """Calculate deterministic short/long-window differences where units agree."""
    out: dict[str, Any] = {}
    out["wx_temp_7d_minus_30d_c"] = _difference(row.get("wx_7d_temp_mean_c"), row.get("wx_30d_temp_mean_c"))
    out["wx_temp_30d_minus_90d_c"] = _difference(row.get("wx_30d_temp_mean_c"), row.get("wx_90d_temp_mean_c"))
    out["wx_precip_7d_minus_30d_mm"] = _difference(row.get("wx_7d_precip_sum_mm"), row.get("wx_30d_precip_sum_mm"))
    out["wx_precip_30d_minus_90d_mm"] = _difference(row.get("wx_30d_precip_sum_mm"), row.get("wx_90d_precip_sum_mm"))
    out["wx_et0_30d_minus_90d_mm"] = _difference(row.get("wx_30d_et0_sum_mm"), row.get("wx_90d_et0_sum_mm"))
    out["wx_water_balance_30d_minus_90d_mm"] = _difference(
        row.get("wx_30d_water_balance_mm"), row.get("wx_90d_water_balance_mm")
    )
    return out


def _difference(a: Any, b: Any) -> float | None:
    a = _finite_or_none(a)
    b = _finite_or_none(b)
    if a is None or b is None:
        return None
    return round(a - b, 6)


def quarantine_landsat_lst(row: dict[str, Any]) -> dict[str, Any]:
    """Preserve raw LST and quarantine the confirmed warm-season physical inconsistency."""
    lst = _finite_or_none(row.get("ls_lst_c_mean"))
    air = _finite_or_none(row.get("wx_30d_temp_mean_c"))
    invalid = (
        lst is not None
        and lst < 0.0
        and air is not None
        and abs(lst - air) > abs(LST_AIR_DIFFERENCE_QUARANTINE_C)
    )
    if invalid:
        return {
            "ls_lst_c_quality_flag": "quarantined_negative_lst_air_difference_gt25c",
            "ls_lst_c_usable": None,
        }
    return {
        "ls_lst_c_quality_flag": "preserved" if lst is not None else "missing",
        "ls_lst_c_usable": lst,
    }


def build_transformer_sequence_row(row: dict[str, Any]) -> dict[str, Any]:
    """Build explicit masks and offsets without inventing image patches or missing observations."""
    sample_date = str(row.get("sample_date") or "")[:10]
    out: dict[str, Any] = {
        "sample_uid": row["sample_uid"],
        "sample_date": sample_date,
    }
    for key, prefix in (
        ("s1_temporal_seq_json", "s1"),
        ("s2_temporal_seq_json", "s2"),
        ("ls_temporal_seq_json", "ls"),
    ):
        sequence = _parse_sequence(row.get(key))
        if sample_date:
            try:
                sample = date.fromisoformat(sample_date)
                offsets = [
                    max(0, (sample - date.fromisoformat(str(item["date"])[:10])).days)
                    if item.get("date")
                    else None
                    for item in sequence
                ]
            except (TypeError, ValueError):
                offsets = [None] * len(sequence)
        else:
            offsets = [None] * len(sequence)
        out[f"{prefix}_temporal_seq_json"] = json.dumps(sequence, separators=(",", ":"))
        out[f"{prefix}_observation_count"] = len(sequence)
        out[f"{prefix}_availability_mask"] = 1 if sequence else 0
        out[f"{prefix}_padding_mask_json"] = json.dumps([1] * len(sequence), separators=(",", ":"))
        out[f"{prefix}_time_offset_days_json"] = json.dumps(offsets, separators=(",", ":"))
    out["weather_sequence_available"] = 1 if row.get("mod_weather_windows") else 0
    out["terrain_static_available"] = 1 if row.get("mod_terrain_dem") else 0
    out["spatial_image_patches_available"] = 0
    return out


def write_fused_outputs(
    features_parquet: Path,
    sequences_parquet: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Read Step 3 artifacts, engineer deterministic features, and write versioned Step 4 artifacts."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    features = pq.read_table(features_parquet).to_pandas()
    sequences = pq.read_table(sequences_parquet).to_pandas()
    if not features["sample_uid"].is_unique:
        raise ValueError("Step 3 tabular dataset contains duplicate sample_uid values")
    if len(features) != len(sequences):
        raise ValueError("Feature and sequence row counts differ")

    seq_lookup = sequences.set_index("sample_uid")
    engineered_rows: list[dict[str, Any]] = []
    transformer_rows: list[dict[str, Any]] = []
    for _, feature_row in features.iterrows():
        row = feature_row.to_dict()
        uid = str(row["sample_uid"])
        if uid in seq_lookup.index:
            seq_row = seq_lookup.loc[uid].to_dict()
            row.update({key: seq_row.get(key) for key in (
                "s1_temporal_seq_json", "s2_temporal_seq_json", "ls_temporal_seq_json"
            )})
        row.update(engineer_sequence_features(row))
        row.update(engineer_weather_differences(row))
        row.update(quarantine_landsat_lst(row))
        row["fusion_version"] = FUSION_VERSION
        row["fusion_weather_diff_fit_scope"] = "deterministic"
        engineered_rows.append(row)
        transformer_rows.append(build_transformer_sequence_row(row))

    fused = pd.DataFrame(engineered_rows)
    transformer = pd.DataFrame(transformer_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    fused_path = output_dir / "agrifusion_fused_10000_v1.0.0.parquet"
    seq_path = output_dir / "agrifusion_transformer_sequences_10000_v1.0.0.parquet"
    pq.write_table(pa.Table.from_pandas(fused, preserve_index=False), fused_path, compression="zstd")
    pq.write_table(pa.Table.from_pandas(transformer, preserve_index=False), seq_path, compression="zstd")

    predictor_columns = sorted(set(
        STEP3_S1_PREDICTORS
        + STEP3_S2_PREDICTORS
        + STEP3_LANDSAT_PREDICTORS
        + STEP3_WEATHER_PREDICTORS
        + TERRAIN_PREDICTORS
        + STEP3_DERIVED_PREDICTORS
    ))

    target_views: dict[str, Any] = {}
    targets = {
        "ph_clean": "ph_clean",
        "oc_pct_clean": "oc_pct_clean",
        "avail_n_kg_ha_clean": "avail_n_kg_ha_clean",
        "ec_ds_m_clean": "ec_ds_m_clean",
    }
    for target_name, target_column in targets.items():
        eligible = fused[fused[target_column].notna()].copy()
        metadata = [
            "sample_uid", "slusi_id", "sample_date", "latitude", "longitude",
            "location_group_id", "spatial_block_25km_id", "spatial_block_50km_id",
            "sampling_season", "completeness_tier",
            "mod_sentinel1_sar", "mod_sentinel2_optical", "mod_landsat_c2_l2",
            "mod_weather_windows", "mod_terrain_dem",
        ]
        view = eligible[metadata + predictor_columns + [target_column]].copy()
        target_path = output_dir / f"agrifusion_{target_name}_baseline_10000_v1.0.0.parquet"
        pq.write_table(pa.Table.from_pandas(view, preserve_index=False), target_path, compression="zstd")
        violations = validate_predictor_matrix_columns(predictor_columns, target_column)
        target_views[target_name] = {
            "target_column": target_column,
            "eligible_observations": len(view),
            "complete_multimodal_records": int(view["completeness_tier"].eq("complete_all_5").sum()),
            "partial_modality_records": int(view["completeness_tier"].eq("partial").sum()),
            "predictor_count": len(predictor_columns),
            "leakage_violations": violations,
            "parquet": str(target_path),
        }

    numeric = fused.select_dtypes(include=["number"])
    constant_features = [column for column in numeric.columns if numeric[column].nunique(dropna=True) <= 1]
    invalid_numeric_features = {
        column: int((~numeric[column].dropna().map(math.isfinite)).sum())
        for column in numeric.columns
        if int((~numeric[column].dropna().map(math.isfinite)).sum()) > 0
    }

    return {
        "fused_rows": len(fused),
        "fused_columns": len(fused.columns),
        "fused_path": str(fused_path),
        "sequence_path": str(seq_path),
        "transformer_sequence_rows": len(transformer),
        "target_views": target_views,
        "predictor_count": len(predictor_columns),
        "constant_features": constant_features,
        "invalid_numeric_features": invalid_numeric_features,
        "lst_quarantined_count": int(fused["ls_lst_c_quality_flag"].eq(
            "quarantined_negative_lst_air_difference_gt25c"
        ).sum()),
    }
