"""Phase 6 Step 6: shared configuration, genuine temporal-sequence audit and feature-set builders.

This module is the single source of truth for:
- Approved targets (pH, organic carbon) and their reporting units.
- Genuine sensor sequence channel definitions (Sentinel-1, Sentinel-2, Landsat).
- Exact static feature dependency manifests built from the frozen 126-predictor
  modality catalog (`ablation_schema.build_predictor_modality_catalog`).
- The D01-D08 advanced experiment matrix.

Scientific guardrails enforced here:
- No fabricated observations, no synthetic spatial image patches, no fake 2D CNN.
- Satellite-only experiments (D03/D04) receive ZERO weather-derived information.
  The weather-dependent Landsat negative-LST quarantine (`ls_lst_c_usable` gate) is
  therefore NOT applied to satellite-only sequence tensors; only a purely physical
  finite/plausible-range screen is applied (documented in the temporal sequence audit).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_development.ablation_schema import build_predictor_modality_catalog
from model_development.hyperopt_search import (
    APPROVED_TARGETS,
    FUSED_DEFAULT,
    MASTER_DEFAULT,
    ROOT,
    SCHEMA_DEFAULT,
    SEED,
    load_train_and_validation_partitions,
)

STEP6_DIR = ROOT / "services/api/model_development/phase6_step6_output"
STEP5_DIR = ROOT / "services/api/model_development/phase6_step5_output"
STEP4_DIR = ROOT / "services/api/model_development/phase6_step4_output"

TARGET_UNITS: dict[str, str] = {
    "ph_clean": "pH units",
    "oc_pct_clean": "percentage points",
}

# ---------------------------------------------------------------------------
# Genuine sensor sequence schema (channel names + physical units)
# ---------------------------------------------------------------------------
SEQUENCE_CHANNELS: dict[str, list[str]] = {
    "sentinel1": ["vv_db", "vh_db", "rvi"],
    "sentinel2": ["ndvi", "ndmi", "bsi"],
    "landsat": ["lst_c", "ndvi"],
}
SEQUENCE_CHANNEL_UNITS: dict[str, dict[str, str]] = {
    "sentinel1": {"vv_db": "dB", "vh_db": "dB", "rvi": "dimensionless [0,2]"},
    "sentinel2": {"ndvi": "dimensionless [-1,1]", "ndmi": "dimensionless [-1,1]", "bsi": "dimensionless [-1,1]"},
    "landsat": {"lst_c": "degrees Celsius", "ndvi": "dimensionless [-1,1]"},
}
SEQUENCE_JSON_COLUMNS: dict[str, str] = {
    "sentinel1": "s1_temporal_seq_json",
    "sentinel2": "s2_temporal_seq_json",
    "landsat": "ls_temporal_seq_json",
}
SEQUENCE_AVAILABILITY_COLUMNS: dict[str, str] = {
    "sentinel1": "s1_availability_mask",
    "sentinel2": "s2_availability_mask",
    "landsat": "ls_availability_mask",
}
MODALITY_ORDER: tuple[str, ...] = ("sentinel1", "sentinel2", "landsat")

# Physical plausibility screen (NOT weather dependent) applied to sequence channel values.
PHYSICAL_RANGES: dict[str, tuple[float, float]] = {
    "vv_db": (-45.0, 10.0),
    "vh_db": (-50.0, 5.0),
    "rvi": (0.0, 2.5),
    "ndvi": (-1.0, 1.0),
    "ndmi": (-1.0, 1.0),
    "bsi": (-1.5, 1.5),
    "lst_c": (-90.0, 70.0),
}

# Approved 5 spatial CV folds / partitions
N_SPATIAL_FOLDS = 5
EXPECTED_TRAIN = 7000
EXPECTED_VALIDATION = 1500
EXPECTED_TEST = 1500


def target_unit(target: str) -> str:
    if target not in TARGET_UNITS:
        raise ValueError(f"Target '{target}' is not approved for Phase 6 Step 6")
    return TARGET_UNITS[target]


# ---------------------------------------------------------------------------
# Exact static feature dependency manifests
# ---------------------------------------------------------------------------
def build_static_feature_groups(schema_path: Path = SCHEMA_DEFAULT) -> dict[str, Any]:
    """Return ordered feature lists for the exact approved modality populations."""
    catalog = build_predictor_modality_catalog(schema_path)
    approved = json.loads(schema_path.read_text(encoding="utf-8"))["approved_predictors"]
    by_mod: dict[str, list[str]] = {}
    for col in approved:
        by_mod.setdefault(catalog[col].modality, []).append(col)

    weather = by_mod["weather"]
    terrain = by_mod["terrain"]
    weather_terrain = [c for c in approved if catalog[c].modality in {"weather", "terrain"}]
    satellite_tabular = [c for c in approved if catalog[c].modality in {"sentinel1", "sentinel2", "landsat"}]
    return {
        "all_126": list(approved),
        "weather": weather,
        "terrain": terrain,
        "weather_terrain": weather_terrain,
        "satellite_tabular": satellite_tabular,
        "counts": {
            "all_126": len(approved),
            "weather": len(weather),
            "terrain": len(terrain),
            "weather_terrain": len(weather_terrain),
            "satellite_tabular": len(satellite_tabular),
        },
        "hash_weather_terrain": hashlib.sha256(json.dumps(weather_terrain).encode()).hexdigest()[:16],
        "hash_all_126": hashlib.sha256(json.dumps(list(approved)).encode()).hexdigest()[:16],
    }


@dataclass(frozen=True)
class AdvancedExperiment:
    experiment_id: str
    name: str
    family: str
    uses_sequences: bool
    sequence_modalities: tuple[str, ...]
    static_features_key: str  # key into build_static_feature_groups, or "" for none
    rationale: str
    weather_dependent_qa_applied: bool


ADVANCED_MATRIX: tuple[AdvancedExperiment, ...] = (
    AdvancedExperiment(
        "D01", "Static weather plus terrain MLP", "static_mlp", False, (),
        "weather_terrain",
        "Neural baseline without temporal sequence learning; isolates whether an MLP beats tree models on the same 44 weather+terrain features.",
        False,
    ),
    AdvancedExperiment(
        "D02", "Full approved tabular feature MLP", "static_mlp", False, (),
        "all_126",
        "Neural baseline on the identical 126 approved predictors used by the strongest tree models.",
        False,
    ),
    AdvancedExperiment(
        "D03", "Satellite sequence-only 1D Temporal CNN", "temporal_cnn", True,
        ("sentinel1", "sentinel2", "landsat"), "",
        "Tests whether genuine temporal satellite representations add value using zero weather-derived information.",
        False,
    ),
    AdvancedExperiment(
        "D04", "Satellite sequence-only Temporal Transformer", "temporal_transformer", True,
        ("sentinel1", "sentinel2", "landsat"), "",
        "Attention over irregular genuine observation sequences without any static or weather input.",
        False,
    ),
    AdvancedExperiment(
        "D05", "Temporal CNN plus weather and terrain", "temporal_cnn", True,
        ("sentinel1", "sentinel2", "landsat"), "weather_terrain",
        "Temporal CNN fused with the strongest approved static environmental features.",
        False,
    ),
    AdvancedExperiment(
        "D06", "Temporal Transformer plus weather and terrain", "temporal_transformer", True,
        ("sentinel1", "sentinel2", "landsat"), "weather_terrain",
        "Temporal Transformer fused with the strongest approved static environmental features.",
        False,
    ),
    AdvancedExperiment(
        "D07", "Hybrid Temporal CNN-Transformer plus weather and terrain", "hybrid", True,
        ("sentinel1", "sentinel2", "landsat"), "weather_terrain",
        "Primary proposed architecture: mask-aware convolution then self-attention, fused with weather+terrain.",
        False,
    ),
    AdvancedExperiment(
        "D08", "Hybrid Temporal CNN-Transformer plus full static covariates", "hybrid", True,
        ("sentinel1", "sentinel2", "landsat"), "all_126",
        "Hybrid temporal architecture with the full 126-predictor static covariate set (incl. latest S2 bands/red-edge/SWIR).",
        False,
    ),
)

PRIORITY_ORDER: tuple[str, ...] = ("D01", "D02", "D03", "D04", "D07", "D05", "D06", "D08")


# ---------------------------------------------------------------------------
# Genuine temporal sequence audit
# ---------------------------------------------------------------------------
def _safe_seq(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, dict)]
    if isinstance(value, np.ndarray):
        return [v for v in value.tolist() if isinstance(v, dict)]
    return []


def parse_sequence(value: Any, channels: list[str], sample_date: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a genuine observation sequence into (values[T,C], time_offset_days[T], valid[T]).

    Offsets are ``(sample_date - obs_date).days`` (>=0 required). Purely physical screen only
    (finite + plausible range). No fabricated observations. Zero-length sequences return empty
    arrays (handled downstream via availability masks).
    """
    items = _safe_seq(value)
    if not items:
        return (
            np.zeros((0, len(channels)), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=bool),
        )
    try:
        ref = pd.Timestamp(sample_date)
    except (ValueError, TypeError):
        ref = pd.NaT

    values: list[list[float]] = []
    offsets: list[float] = []
    valid: list[bool] = []
    for it in items:
        date_val = it.get("date")
        try:
            obs = pd.Timestamp(date_val)
            off = float((ref - obs).days) if ref is not pd.NaT else np.nan
        except (ValueError, TypeError):
            off = np.nan
        ok = True
        row_vals: list[float] = []
        for ch in channels:
            v = it.get(ch)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = np.nan
            if not np.isfinite(fv):
                ok = False
                row_vals.append(0.0)
                continue
            lo, hi = PHYSICAL_RANGES[ch]
            if fv < lo or fv > hi:
                ok = False
                row_vals.append(0.0)
                continue
            row_vals.append(fv)
        if not np.isfinite(off) or off < 0:
            # Missing/unparseable/future acquisition date: invalid observation, never fabricated.
            ok = False
            off = 0.0
        values.append(row_vals)
        offsets.append(off)
        valid.append(ok)
    return (
        np.asarray(values, dtype=np.float32),
        np.asarray(offsets, dtype=np.float32),
        np.asarray(valid, dtype=bool),
    )


def audit_temporal_sequences(
    seq_path: Path | None = None,
    fused_path: Path = FUSED_DEFAULT,
    master_path: Path = MASTER_DEFAULT,
) -> dict[str, Any]:
    """Audit genuine branch observation sequences for length, gaps, duplicates, coverage."""
    import pyarrow.parquet as pq

    fused = pq.read_table(fused_path, columns=["sample_uid", "sample_date"] + list(SEQUENCE_JSON_COLUMNS.values())).to_pandas()
    master = pq.read_table(master_path, columns=["sample_uid", "primary_split", "cv_fold"]).to_pandas()
    frame = fused.merge(master, on="sample_uid", how="inner", validate="one_to_one")

    report: dict[str, Any] = {
        "audit_version": "1.0.0",
        "rows_total": int(len(frame)),
        "spatial_image_patches_available": False,
        "per_modality": {},
    }
    for mod, col in SEQUENCE_JSON_COLUMNS.items():
        lengths: list[int] = []
        uniq_lengths: list[int] = []
        missing_seq = 0
        missing_channel = 0
        dup_obs = 0
        gap_days: list[float] = []
        n_obs_total = 0
        n_invalid_phys = 0
        per_split: dict[str, list[int]] = {}
        future_violations = 0
        channels = SEQUENCE_CHANNELS[mod]
        for _, row in frame.iterrows():
            sdate = row["sample_date"]
            items = _safe_seq(row[col])
            L = len(items)
            lengths.append(L)
            if L == 0:
                missing_seq += 1
                n_obs_total += 1
            else:
                n_obs_total += L
            seen_dates: set[str] = set()
            dates_before: list[Any] = []
            for it in items:
                dv = it.get("date")
                if dv in seen_dates:
                    dup_obs += 1
                seen_dates.add(dv)
                for ch in channels:
                    if it.get(ch) is None:
                        missing_channel += 1
                        continue
                    try:
                        fv = float(it.get(ch))
                    except (TypeError, ValueError):
                        missing_channel += 1
                        continue
                    if not np.isfinite(fv):
                        missing_channel += 1
                        continue
                    lo, hi = PHYSICAL_RANGES[ch]
                    if fv < lo or fv > hi:
                        n_invalid_phys += 1
                if dv is not None:
                    try:
                        d = pd.Timestamp(dv)
                        dates_before.append(d)
                        if pd.Timestamp(sdate) is not pd.NaT and d > pd.Timestamp(sdate):
                            future_violations += 1
                    except (ValueError, TypeError):
                        pass
            dated = sorted({d for d in dates_before})
            uniq_lengths.append(len(dated))
            for a, b in zip(dated, dated[1:]):
                gap_days.append(float((b - a).days))
            sp = str(row["primary_split"])
            per_split.setdefault(sp, []).append(L)

        arr = np.asarray(lengths, dtype=float)
        uarr = np.asarray(uniq_lengths, dtype=float)
        stat = {
            "available_records": int((arr > 0).sum()),
            "availability_pct": float((arr > 0).mean() * 100.0),
            "length_min": int(arr.min()) if len(arr) else 0,
            "length_median": float(np.median(arr)) if len(arr) else 0.0,
            "length_mean": float(arr.mean()) if len(arr) else 0.0,
            "length_max": int(arr.max()) if len(arr) else 0,
            "length_p90": float(np.percentile(arr, 90)) if len(arr) else 0.0,
            "length_p95": float(np.percentile(arr, 95)) if len(arr) else 0.0,
            "length_p99": float(np.percentile(arr, 99)) if len(arr) else 0.0,
            "unique_date_length_median": float(np.median(uarr)) if len(uarr) else 0.0,
            "unique_date_length_mean": float(uarr.mean()) if len(uarr) else 0.0,
            "unique_date_length_max": int(uarr.max()) if len(uarr) else 0,
            "records_with_duplicate_dates": int((arr > uarr).sum()),
            "channels": channels,
            "channel_count": len(channels),
            "channel_units": SEQUENCE_CHANNEL_UNITS[mod],
            "missing_sequence_records": int(missing_seq),
            "total_observations": int(n_obs_total),
            "missing_channel_values": int(missing_channel),
            "physically_invalid_values_screened": int(n_invalid_phys),
            "duplicate_observation_dates": int(dup_obs),
            "future_observation_violations": int(future_violations),
            "median_inter_observation_gap_days": float(np.median(gap_days)) if gap_days else 0.0,
            "mean_inter_observation_gap_days": float(np.mean(gap_days)) if gap_days else 0.0,
            "coverage_by_split_mean_length": {k: float(np.mean(v)) for k, v in per_split.items()},
            "coverage_by_split_available_pct": {k: float(np.mean([1.0 if x > 0 else 0.0 for x in v]) * 100.0) for k, v in per_split.items()},
        }
        report["per_modality"][mod] = stat

    report["weather_dependent_lst_qa_note"] = (
        "ls_lst_c_usable and the negative-LST quarantine (LST<0 C and |LST-wx_30d_temp_mean_c|>25 C) are "
        "weather-dependent quality screens. They are excluded from satellite-only experiments (D03/D04) and are "
        "not injected into any sequence tensor; only a purely physical finite/plausible-range screen is applied."
    )
    report["temporal_cutoff"] = "Every observed sequence date must satisfy obs_date <= sample_date (0 future observations)."
    report["duplicate_date_policy"] = (
        "Where the frozen data contains repeated same-day acquisitions (near-identical values), modelling "
        "tensors collapse each acquisition date to a single genuine observation (first occurrence after "
        "chronological sort). No observation is fabricated; raw totals and unique-date lengths are both reported."
    )
    return report


def load_dev_frames(target: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load train/validation partitions with an explicit guard that test rows never appear."""
    train, validation, predictors = load_train_and_validation_partitions(target)
    if len(train) != EXPECTED_TRAIN or len(validation) != EXPECTED_VALIDATION:
        raise AssertionError(f"Unexpected split counts for {target}: train={len(train)}, val={len(validation)}")
    if set(train["spatial_block_50km_id"]) & set(validation["spatial_block_50km_id"]):
        raise AssertionError("Spatial block leak between train and validation!")
    if "primary_split" in train.columns and (train["primary_split"] != "train").any():
        raise AssertionError("Non-train rows leaked into training partition!")
    return train, validation, predictors


def experiment_matrix_document() -> dict[str, Any]:
    groups = build_static_feature_groups()
    experiments = []
    for exp in ADVANCED_MATRIX:
        static_feats = groups[exp.static_features_key] if exp.static_features_key else []
        experiments.append({
            **asdict(exp),
            "sequence_modalities": list(exp.sequence_modalities),
            "static_feature_count": len(static_feats),
            "static_features_sha256_prefix": hashlib.sha256(json.dumps(static_feats).encode()).hexdigest()[:16] if static_feats else None,
        })
    return {
        "step": "Phase 6 Step 6 - Advanced Temporal Transformer-CNN Model Development",
        "version": "1.0.0",
        "seed": SEED,
        "approved_targets": TARGET_UNITS,
        "static_feature_groups": {"counts": groups["counts"], "hashes": {k: v for k, v in groups.items() if k.startswith("hash_")}},
        "sequence_channels": SEQUENCE_CHANNELS,
        "experiments": experiments,
        "deferred_experiments": [],
        "notes": [
            "D03/D04 receive zero weather-derived information (satellite sequences only).",
            "No spatial 2D CNN is trained; convolution operates over ordered 1D observation sequences.",
        ],
    }


if __name__ == "__main__":
    doc = experiment_matrix_document()
    print(json.dumps(doc["static_feature_groups"], indent=2))
    print(f"{len(doc['experiments'])} experiments defined")
