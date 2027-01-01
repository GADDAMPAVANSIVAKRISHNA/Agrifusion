"""Deterministic assembly of frozen 44-static and 126-tabular feature vectors (Stage 2B/2C)."""

from __future__ import annotations

import math
from typing import Any

from .contracts import (
    load_frozen_feature_contract,
    separate_metadata_and_predictors,
    validate_predictor_columns,
)
from .satellite_adapters import (
    engineer_sequence_summary_features,
    quarantine_landsat_lst,
)


def _check_no_infinities(predictors: dict[str, Any]) -> None:
    bad = [k for k, v in predictors.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)) and not math.isnan(float(v))]
    if bad:
        raise ValueError(f"Infinite predictor values rejected: {bad}")


def assemble_static_44(
    weather_result: dict[str, Any],
    terrain_result: dict[str, Any],
    *,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine 34 weather + 10 terrain predictors in exact frozen 44-feature order."""
    ctr = contract or load_frozen_feature_contract()
    expected_44: list[str] = ctr["approved_static_44"]
    combined: dict[str, Any] = {}
    combined.update(weather_result.get("predictors") or {})
    combined.update(terrain_result.get("predictors") or {})

    predictors, _ = separate_metadata_and_predictors(combined, expected_44)
    _check_no_infinities(predictors)
    validate_predictor_columns(list(predictors.keys()), expected_44, enforce_exact_order=True)
    meta = {
        **(weather_result.get("metadata") or {}),
        **(terrain_result.get("metadata") or {}),
    }
    return {"predictors": predictors, "metadata": meta, "feature_order": expected_44}


def assemble_tabular_126(
    sat_dem_normalized: dict[str, Any],
    weather_result: dict[str, Any],
    terrain_result: dict[str, Any],
    *,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine S1(24)+S2(33)+LS(25)+Wx(34)+Ter(10) into exact frozen 126-feature order."""
    ctr = contract or load_frozen_feature_contract()
    expected_126: list[str] = ctr["approved_predictors_126"]

    wx_preds = weather_result.get("predictors") or {}
    ter_preds = terrain_result.get("predictors") or {}
    seq_summaries = engineer_sequence_summary_features(
        sat_dem_normalized.get("s1_temporal_seq_json"),
        sat_dem_normalized.get("s2_temporal_seq_json"),
        sat_dem_normalized.get("ls_temporal_seq_json"),
    )
    lst_q = quarantine_landsat_lst(
        sat_dem_normalized.get("ls_lst_c_mean"),
        wx_preds.get("wx_30d_temp_mean_c"),
    )

    merged: dict[str, Any] = {}
    merged.update(sat_dem_normalized)
    merged.update(seq_summaries)
    merged.update(lst_q)
    merged.update(wx_preds)
    merged.update(ter_preds)

    predictors, metadata = separate_metadata_and_predictors(merged, expected_126)
    _check_no_infinities(predictors)
    validate_predictor_columns(list(predictors.keys()), expected_126, enforce_exact_order=True)
    metadata.update(weather_result.get("metadata") or {})
    metadata.update(terrain_result.get("metadata") or {})
    metadata["ls_lst_c_quality_flag"] = lst_q["ls_lst_c_quality_flag"]
    metadata["raw_ls_lst_c_mean_retained_in_metadata"] = sat_dem_normalized.get("ls_lst_c_mean")
    return {"predictors": predictors, "metadata": metadata, "feature_order": expected_126}
