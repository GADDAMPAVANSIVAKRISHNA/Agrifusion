"""Predeclared tolerances & 5-level numerical parity verification utilities (Stage 2E)."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import numpy as np


class ParityStatus(str, Enum):
    STRUCTURAL_MATCH_ONLY = "STRUCTURAL_MATCH_ONLY"
    CACHED_NUMERICAL_PARITY = "CACHED_NUMERICAL_PARITY"
    FRESH_EXTRACTION_PARITY = "FRESH_EXTRACTION_PARITY"
    PARTIAL_PARITY = "PARTIAL_PARITY"
    FAILED_PARITY = "FAILED_PARITY"
    BLOCKED_BY_SOURCE = "BLOCKED_BY_SOURCE"
    BLOCKED_BY_AUTHENTICATION = "BLOCKED_BY_AUTHENTICATION"
    BLOCKED_BY_QUOTA = "BLOCKED_BY_QUOTA"
    NOT_TESTED = "NOT_TESTED"


# Predeclared tolerances BEFORE observing parity results (float rounding & provider rules)
PREDECLARED_TOLERANCES: dict[str, dict[str, float]] = {
    "weather_cached_raw": {"atol": 1e-2, "rtol": 1e-4, "rationale": "Stored wx rounding: mean 3dp, sum 2dp, diff 6dp"},
    "weather_fresh_gee": {"atol": 1e-2, "rtol": 1e-4, "rationale": "ERA5-Land daily aggregate deterministic server-side"},
    "terrain_cached_or_fresh": {"atol": 1e-2, "rtol": 1e-4, "rationale": "DEM/MERIT rounding: elev/slope/tri/tpi/twi 2dp, aspect 1dp, north/east/curv 3dp"},
    "sentinel1_formula_or_fresh": {"atol": 1e-3, "rtol": 1e-4, "rationale": "S1 dB/ratios/RVI rounded 4dp (temporal summaries 6dp)"},
    "sentinel2_formula_or_fresh": {"atol": 1e-3, "rtol": 1e-4, "rationale": "S2 SR 5dp, indices 4dp (temporal summaries 6dp)"},
    "landsat_formula_or_fresh": {"atol": 1e-3, "rtol": 1e-4, "rationale": "LS SR 5dp, LST 3dp, indices 4dp (temporal summaries 6dp)"},
    "preprocessed_float32": {"atol": 1e-6, "rtol": 1e-6, "rationale": "Exact sklearn/numpy float32 transform parity"},
    "preprocessed_float64": {"atol": 1e-12, "rtol": 1e-10, "rationale": "Exact sklearn/numpy float64 transform parity"},
    "sequence_float32": {"atol": 1e-6, "rtol": 1e-6, "rationale": "Exact sequence packing, masks, offsets, normalization"},
}


def tolerance_for_feature(col: str, modality: str, level: str) -> tuple[float, float]:
    if level == "fresh":
        if modality == "weather":
            return PREDECLARED_TOLERANCES["weather_fresh_gee"]["atol"], PREDECLARED_TOLERANCES["weather_fresh_gee"]["rtol"]
        if modality == "terrain":
            return PREDECLARED_TOLERANCES["terrain_cached_or_fresh"]["atol"], PREDECLARED_TOLERANCES["terrain_cached_or_fresh"]["rtol"]
        return PREDECLARED_TOLERANCES[f"{modality}_formula_or_fresh"]["atol"], PREDECLARED_TOLERANCES[f"{modality}_formula_or_fresh"]["rtol"]
    if modality == "weather":
        return PREDECLARED_TOLERANCES["weather_cached_raw"]["atol"], PREDECLARED_TOLERANCES["weather_cached_raw"]["rtol"]
    if modality == "terrain":
        return PREDECLARED_TOLERANCES["terrain_cached_or_fresh"]["atol"], PREDECLARED_TOLERANCES["terrain_cached_or_fresh"]["rtol"]
    return PREDECLARED_TOLERANCES[f"{modality}_formula_or_fresh"]["atol"], PREDECLARED_TOLERANCES[f"{modality}_formula_or_fresh"]["rtol"]


def compare_series(
    expected_vals: list[Any],
    actual_vals: list[Any],
    *,
    is_categorical: bool = False,
    atol: float = 1e-3,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Compare paired reference vs adapter values with exact missingness & tolerance accounting."""
    assert len(expected_vals) == len(actual_vals), "Length mismatch in parity comparison"
    n_total = len(expected_vals)
    n_comparable = 0
    n_miss_agree = 0
    pass_cnt = 0
    fail_cnt = 0
    abs_diffs: list[float] = []
    rel_diffs: list[float] = []

    for ev, av in zip(expected_vals, actual_vals):
        e_miss = ev is None or (isinstance(ev, float) and math.isnan(ev))
        a_miss = av is None or (isinstance(av, float) and math.isnan(av))
        if e_miss and a_miss:
            n_miss_agree += 1
            pass_cnt += 1
            continue
        if e_miss != a_miss:
            fail_cnt += 1
            continue
        n_miss_agree += 1
        n_comparable += 1
        if is_categorical:
            if str(ev) == str(av):
                pass_cnt += 1
                abs_diffs.append(0.0)
                rel_diffs.append(0.0)
            else:
                fail_cnt += 1
                abs_diffs.append(1.0)
                rel_diffs.append(1.0)
            continue
        fe, fa = float(ev), float(av)
        ad = abs(fa - fe)
        rd = ad / max(abs(fe), 1e-12)
        abs_diffs.append(ad)
        rel_diffs.append(rd)
        if ad <= (atol + rtol * abs(fe)):
            pass_cnt += 1
        else:
            fail_cnt += 1

    return {
        "n_total": n_total,
        "n_comparable": n_comparable,
        "max_abs_diff": round(max(abs_diffs), 8) if abs_diffs else 0.0,
        "mean_abs_diff": round(sum(abs_diffs) / len(abs_diffs), 8) if abs_diffs else 0.0,
        "max_rel_diff": round(max(rel_diffs), 8) if rel_diffs else 0.0,
        "missingness_agreement": round(n_miss_agree / n_total, 6) if n_total else 1.0,
        "pass_count": pass_cnt,
        "fail_count": fail_cnt,
        "atol": atol,
        "rtol": rtol,
    }


def classify_numeric_status(stats: dict[str, Any], pass_label: ParityStatus) -> str:
    if stats["n_total"] == 0:
        return ParityStatus.NOT_TESTED.value
    if stats["fail_count"] == 0 and stats["missingness_agreement"] == 1.0:
        return pass_label.value
    if stats["pass_count"] > 0 and stats["fail_count"] > 0:
        return ParityStatus.PARTIAL_PARITY.value
    return ParityStatus.FAILED_PARITY.value


def compare_arrays_strict(expected: np.ndarray, actual: np.ndarray, *, atol: float, rtol: float) -> dict[str, Any]:
    """Compare two NumPy arrays preserving exact shape, dtype, NaN mask, and tolerance."""
    shape_match = expected.shape == actual.shape
    if not shape_match:
        return {"passed": False, "shape_match": False, "max_abs_diff": None, "nan_mask_exact": False}
    e_nan = np.isnan(expected) if np.issubdtype(expected.dtype, np.floating) else np.zeros(expected.shape, dtype=bool)
    a_nan = np.isnan(actual) if np.issubdtype(actual.dtype, np.floating) else np.zeros(actual.shape, dtype=bool)
    nan_exact = bool(np.array_equal(e_nan, a_nan))
    if not nan_exact:
        return {"passed": False, "shape_match": True, "max_abs_diff": None, "nan_mask_exact": False}
    valid = ~e_nan
    if valid.any():
        diff = np.abs(actual[valid].astype(np.float64) - expected[valid].astype(np.float64))
        max_ad = float(np.max(diff))
        mean_ad = float(np.mean(diff))
        ok = bool(np.allclose(actual[valid], expected[valid], atol=atol, rtol=rtol))
    else:
        max_ad = 0.0
        mean_ad = 0.0
        ok = True
    return {
        "passed": ok and nan_exact,
        "shape_match": True,
        "nan_mask_exact": nan_exact,
        "max_abs_diff": max_ad,
        "mean_abs_diff": mean_ad,
        "atol": atol,
        "rtol": rtol,
    }
