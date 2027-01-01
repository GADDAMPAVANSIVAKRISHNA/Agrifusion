"""Leakage-safe spatial, temporal and preprocessing split utilities for AgriFusion."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import date
from typing import Iterable, Sequence


PRIMARY_SPLIT_SEED = 42
PRIMARY_SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_km * math.asin(min(1.0, math.sqrt(a)))


def assign_spatial_blocks(
    block_counts: dict[str, int],
    block_states: dict[str, dict[str, int]],
    *,
    seed: int = PRIMARY_SPLIT_SEED,
    ratios: dict[str, float] | None = None,
) -> dict[str, str]:
    """Assign whole metric blocks to train/validation/test with approximate record balance."""
    ratios = ratios or PRIMARY_SPLIT_RATIOS
    total = sum(block_counts.values())
    targets = {name: total * ratio for name, ratio in ratios.items()}
    rng = random.Random(seed)
    block_ids = list(block_counts)
    rng.shuffle(block_ids)
    block_ids.sort(key=lambda block_id: (-block_counts[block_id], block_id))

    counts = {name: 0 for name in ratios}
    state_counts = {
        name: defaultdict(int)
        for name in ratios
    }
    assignment: dict[str, str] = {}

    for block_id in block_ids:
        block_count = block_counts[block_id]
        scored: list[tuple[float, str]] = []
        for name in ratios:
            record_error = objective_split_error(
                {
                    **counts,
                    name: counts[name] + block_count,
                },
                total,
                ratios,
            )
            scored.append((record_error, name))
        _, selected = min(scored)
        assignment[block_id] = selected
        counts[selected] += block_count

    # Seeded local swaps improve record balance without crossing location or block boundaries.
    block_ids_by_split = {
        name: [block_id for block_id, value in assignment.items() if value == name]
        for name in ratios
    }
    for _ in range(250):
        first_name = rng.choice(list(ratios))
        second_name = rng.choice([name for name in ratios if name != first_name])
        if not block_ids_by_split[first_name] or not block_ids_by_split[second_name]:
            continue
        first = rng.choice(block_ids_by_split[first_name])
        second = rng.choice(block_ids_by_split[second_name])
        before = objective_split_error(counts, total, ratios)
        counts[first_name] -= block_counts[first]
        counts[second_name] -= block_counts[second]
        counts[first_name] += block_counts[second]
        counts[second_name] += block_counts[first]
        after = objective_split_error(counts, total, ratios)
        if after + 1e-12 < before:
            assignment[first], assignment[second] = second_name, first_name
            block_ids_by_split[first_name].remove(first)
            block_ids_by_split[first_name].append(second)
            block_ids_by_split[second_name].remove(second)
            block_ids_by_split[second_name].append(first)
        else:
            counts[first_name] -= block_counts[second]
            counts[second_name] -= block_counts[first]
            counts[first_name] += block_counts[first]
            counts[second_name] += block_counts[second]

    return assignment


def objective_split_error(counts: dict[str, int], total: int, ratios: dict[str, float]) -> float:
    return sum(((counts[name] / max(total, 1)) - ratios[name]) ** 2 for name in ratios)


def assign_cv_folds(
    block_ids: Sequence[str],
    block_counts: dict[str, int],
    *,
    seed: int = PRIMARY_SPLIT_SEED,
    n_folds: int = 5,
) -> dict[str, int]:
    """Assign whole spatial blocks to deterministic cross-validation folds."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    rng = random.Random(seed)
    ids = list(block_ids)
    rng.shuffle(ids)
    ids.sort(key=lambda block_id: (-block_counts.get(block_id, 0), block_id))
    fold_counts = [0] * n_folds
    assignment: dict[str, int] = {}
    for block_id in ids:
        fold = min(range(n_folds), key=lambda index: fold_counts[index])
        assignment[block_id] = fold
        fold_counts[fold] += block_counts.get(block_id, 0)
    return assignment


def validate_primary_split(
    sample_uids: Sequence[str],
    location_groups: Sequence[str],
    block_ids: Sequence[str],
    split_assignments: Sequence[str],
) -> list[str]:
    if len(sample_uids) != len(location_groups) or len(sample_uids) != len(block_ids):
        raise ValueError("Split audit inputs must have equal lengths")
    if len(set(sample_uids)) != len(sample_uids):
        return ["duplicate_sample_uid"]

    violations: list[str] = []
    for field_name, values in (
        ("location_group", location_groups),
        ("spatial_block", block_ids),
    ):
        groups: dict[str, set[str]] = defaultdict(set)
        for split, value in zip(split_assignments, values):
            groups[str(value)].add(str(split))
        if any(len(splits) > 1 for splits in groups.values()):
            violations.append(f"shared_{field_name}_across_splits")
    return violations


def temporal_holdout_cutoff(sample_dates: Iterable[str], holdout_fraction: float = 0.15) -> str:
    """Choose the latest-date threshold whose future tail approximates holdout_fraction."""
    dates = sorted({date.fromisoformat(str(value)[:10]) for value in sample_dates if value})
    if not dates:
        raise ValueError("No valid sample dates")
    index = max(0, int((1.0 - holdout_fraction) * len(dates)))
    return dates[min(index, len(dates) - 1)].isoformat()


def master_split_config() -> dict[str, object]:
    return {
        "dataset_version": "1.0.0",
        "primary_seed": PRIMARY_SPLIT_SEED,
        "primary_ratios": PRIMARY_SPLIT_RATIOS,
        "primary_spatial_block": "50km",
        "primary_crs": "EPSG:7755",
        "primary_assignment_policy": "seeded whole-block greedy plus deterministic record-count swaps",
        "cross_validation": {"n_folds": 5, "seed": PRIMARY_SPLIT_SEED, "partition": "train only"},
        "preprocessing": {
            "fit_scope": "training partition only",
            "fold_fit_scope": "training rows in each CV fold only",
            "held_out_data_never_fitted": True,
        },
    }

