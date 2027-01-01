"""Reproducible stratified candidate selection, distribution comparison, and view helpers.

Implemented in pure Python + NumPy so it executes cleanly both inside minimal API
containers (without pandas) and inside host Parquet pipelines.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Iterable

import numpy as np

TARGET_DIAGNOSTIC_COLS: tuple[str, ...] = (
    "ph_clean",
    "oc_pct_clean",
    "avail_n_kg_ha_clean",
    "ec_ds_m_clean",
    "avail_p_kg_ha_clean",
    "avail_k_kg_ha_clean",
)


def _to_records(data: Any) -> list[dict[str, Any]]:
    if hasattr(data, "to_dict"):
        return list(data.to_dict(orient="records"))
    return list(data)


def compute_distribution_stats(values: Iterable[Any]) -> dict[str, float | int | None]:
    """Compute robust summary quantiles (never used to fit/leak preprocessing scalers)."""
    nums: list[float] = []
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
            if math.isfinite(f):
                nums.append(f)
        except (TypeError, ValueError):
            continue
    n = len(nums)
    if n == 0:
        return {"n": 0, "p05": None, "q1": None, "median": None, "q3": None, "iqr": None, "p95": None}
    arr = np.asarray(nums, dtype=np.float64)
    q05, q25, q50, q75, q95 = np.percentile(arr, [5, 25, 50, 75, 95])
    return {
        "n": n,
        "p05": round(float(q05), 4),
        "q1": round(float(q25), 4),
        "median": round(float(q50), 4),
        "q3": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "p95": round(float(q95), 4),
    }


def compare_target_distributions(
    population_rows: Any,
    candidate_rows: Any,
    cols: tuple[str, ...] = TARGET_DIAGNOSTIC_COLS,
) -> dict[str, Any]:
    """Quantify whether stratified spatial balancing alters target medians/IQRs vs population."""
    pop_list = _to_records(population_rows)
    cand_list = _to_records(candidate_rows)
    comparison: dict[str, Any] = {}
    for col in cols:
        if pop_list and col not in pop_list[0]:
            continue
        pop_s = compute_distribution_stats(r.get(col) for r in pop_list)
        cand_s = compute_distribution_stats(r.get(col) for r in cand_list)
        med_shift = None
        if pop_s["median"] not in (None, 0.0) and cand_s["median"] is not None:
            med_shift = round((cand_s["median"] - pop_s["median"]) / abs(pop_s["median"]) * 100.0, 2)
        comparison[col] = {
            "population": pop_s,
            "candidate": cand_s,
            "median_relative_shift_pct": med_shift,
        }
    return comparison


def _stable_score(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def select_representative_candidates(
    eligible_rows: Any,
    target_n: int,
    *,
    seed: int = 42,
    prefer_non_conflicting: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically select spatially representative unique-location candidates.

    Strategy:
    1. Retain one deterministic row per `location_group_id`.
    2. Prioritize non-conflicting site-date rows (`dup_class != 'same_site_date_conflicting_lab'`) when possible.
    3. Allocate state quotas proportional to sqrt(unique_locations) with a floor of min(15, avail)
       so small/NE/coastal states retain coverage alongside large central states.
    4. Within each state, cycle round-robin across distinct 50 km metric blocks (`EPSG:7755`).
    """
    rows = _to_records(eligible_rows)
    if not rows or target_n <= 0:
        return [], {"selected_n": 0}

    if prefer_non_conflicting:
        non_conf = [r for r in rows if r.get("dup_class") != "same_site_date_conflicting_lab"]
        if len(non_conf) >= target_n:
            rows = non_conf

    # Deduplicate deterministically to 1 row per location_group_id
    by_loc: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for r in rows:
        loc_id = str(r.get("location_group_id") or r["slusi_id"])
        sid = str(r["slusi_id"])
        sc = _stable_score(sid, seed)
        prev = by_loc.get(loc_id)
        if prev is None or (sc, sid) < (prev[0], prev[1]):
            by_loc[loc_id] = (sc, sid, r)

    dedup_rows = [v[2] for v in by_loc.values()]
    dedup_rows.sort(key=lambda r: (str(r.get("state_name") or ""), str(r.get("spatial_block_50km_id") or ""), _stable_score(str(r["slusi_id"]), seed), str(r["slusi_id"])))

    if len(dedup_rows) <= target_n:
        selected = dedup_rows
    else:
        by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in dedup_rows:
            by_state[str(r.get("state_name") or "UNKNOWN")].append(r)

        # Allocate quotas proportional to distinct 50 km metric blocks (EPSG:7755 LCC) & sqrt-dampened volume
        # so large plains states keep accurate national target distributions while all states remain sampled
        weights = {}
        for st, grp in by_state.items():
            n_blks = len({str(r.get("spatial_block_50km_id") or "") for r in grp if r.get("spatial_block_50km_id")})
            weights[st] = 0.65 * max(1, n_blks) + 0.35 * math.sqrt(len(grp))
        total_w = sum(weights.values()) or 1.0
        quotas: dict[str, int] = {}
        for st, grp in by_state.items():
            q = max(min(5, len(grp)), int(round(target_n * weights[st] / total_w)))
            quotas[st] = min(len(grp), q)

        diff = target_n - sum(quotas.values())
        ordered_states = sorted(by_state.keys(), key=lambda st: len(by_state[st]), reverse=(diff > 0))
        while diff != 0:
            changed = False
            for st in ordered_states:
                avail = len(by_state[st])
                if diff > 0 and quotas[st] < avail:
                    quotas[st] += 1
                    diff -= 1
                    changed = True
                elif diff < 0 and quotas[st] > min(5, avail):
                    quotas[st] -= 1
                    diff += 1
                    changed = True
                if diff == 0:
                    break
            if not changed:
                break

        selected = []
        for st in sorted(quotas.keys()):
            q = quotas[st]
            if q <= 0:
                continue
            by_blk_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in by_state[st]:
                by_blk_map[str(r.get("spatial_block_50km_id") or "BLK")].append(r)
            blk_lists = [by_blk_map[k] for k in sorted(by_blk_map.keys())]
            pos = 0
            picked_cnt = 0
            while picked_cnt < q:
                added = False
                for bl in blk_lists:
                    if pos < len(bl) and picked_cnt < q:
                        selected.append(bl[pos])
                        picked_cnt += 1
                        added = True
                if not added:
                    break
                pos += 1

        selected.sort(key=lambda r: (str(r.get("state_name") or ""), str(r["slusi_id"])))

    meta = {
        "target_n": target_n,
        "selected_n": len(selected),
        "unique_states": len({r.get("state_name") for r in selected if r.get("state_name")}),
        "unique_districts": len({r.get("district_code") for r in selected if r.get("district_code")}),
        "unique_location_groups": len({r.get("location_group_id") for r in selected}),
        "unique_metric_blocks_25km": len({r.get("spatial_block_25km_id") for r in selected if r.get("spatial_block_25km_id")}),
        "unique_metric_blocks_50km": len({r.get("spatial_block_50km_id") for r in selected if r.get("spatial_block_50km_id")}),
        "state_allocation_method": "block_and_sqrt_hybrid_with_floor_5_and_50km_block_round_robin",
        "seed": seed,
    }
    return selected, meta
