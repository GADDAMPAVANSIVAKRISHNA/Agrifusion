"""Temporal satellite sequence builder matching D05, M03, and M05 (Stage 2D).

Reproduces exact frozen Phase 6 Step 6/7 specifications:
- `SENSOR_CAPS = {"s1": 5, "s2": 32, "ls": 24}` (S2 max observed in dev = 99 -> keeps most recent 32)
- Channels: `s1=['vv_db','vh_db','rvi']`, `s2=['ndvi','ndmi','bsi']`, `ls=['lst_c','ndvi']`
- Chronological ordering: oldest -> newest (descending `time_offset_days`, tie-broken by input order)
- Self-contained Landsat thermal mask: `lst_c < -5.0 C` -> channel masked invalid (no weather used)
- Right-padded with zeros; `pad_mask` True for valid steps, `channel_mask` 1.0 for valid channels
- Hard cutoff check rejects negative offsets or `acq_date > reference_date` (zero future leakage)
- NEVER invents synthetic observations or duplicates the latest observation
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

SENSOR_CAPS: dict[str, int] = {"s1": 5, "s2": 32, "ls": 24}
LS_LST_PHYSICAL_MIN_C = -5.0

SENSOR_SPECS: dict[str, dict[str, Any]] = {
    "s1": {
        "seq_col": "s1_temporal_seq_json",
        "offset_col": "s1_time_offset_days_json",
        "pad_col": "s1_padding_mask_json",
        "avail_col": "s1_availability_mask",
        "count_col": "s1_observation_count",
        "channels": ("vv_db", "vh_db", "rvi"),
        "lookback_days": 45,
    },
    "s2": {
        "seq_col": "s2_temporal_seq_json",
        "offset_col": "s2_time_offset_days_json",
        "pad_col": "s2_padding_mask_json",
        "avail_col": "s2_availability_mask",
        "count_col": "s2_observation_count",
        "channels": ("ndvi", "ndmi", "bsi"),
        "lookback_days": 45,
    },
    "ls": {
        "seq_col": "ls_temporal_seq_json",
        "offset_col": "ls_time_offset_days_json",
        "pad_col": "ls_padding_mask_json",
        "avail_col": "ls_availability_mask",
        "count_col": "ls_observation_count",
        "channels": ("lst_c", "ndvi"),
        "lookback_days": 60,
    },
}


def safe_json_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, float) and np.isnan(val):
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        out = json.loads(s)
        return out if isinstance(out, list) else []
    return []


def build_transformer_sequence_row(
    *,
    reference_date: str,
    s1_seq_raw: Any,
    s2_seq_raw: Any,
    ls_seq_raw: Any,
    weather_available: bool = True,
    terrain_available: bool = True,
) -> dict[str, Any]:
    """Build explicit JSON sequence row with offsets & masks (no fake image patches)."""
    ref_d_str = str(reference_date)[:10]
    ref_d = date.fromisoformat(ref_d_str)
    out: dict[str, Any] = {"reference_date": ref_d_str}
    for prefix, raw in (("s1", s1_seq_raw), ("s2", s2_seq_raw), ("ls", ls_seq_raw)):
        seq = [x for x in safe_json_list(raw) if isinstance(x, dict)]
        offsets: list[int | None] = []
        for item in seq:
            dt = item.get("date")
            if dt:
                obs_d = date.fromisoformat(str(dt)[:10])
                diff = (ref_d - obs_d).days
                if diff < 0:
                    raise AssertionError(f"Future {prefix} observation rejected: {obs_d} > {ref_d}")
                offsets.append(diff)
            else:
                offsets.append(None)
        out[f"{prefix}_temporal_seq_json"] = json.dumps(seq, separators=(",", ":"))
        out[f"{prefix}_observation_count"] = len(seq)
        out[f"{prefix}_availability_mask"] = 1 if seq else 0
        out[f"{prefix}_padding_mask_json"] = json.dumps([1] * len(seq), separators=(",", ":"))
        out[f"{prefix}_time_offset_days_json"] = json.dumps(offsets, separators=(",", ":"))
    out["weather_sequence_available"] = 1 if weather_available else 0
    out["terrain_static_available"] = 1 if terrain_available else 0
    out["spatial_image_patches_available"] = 0
    return out


@dataclass
class PackedSequenceBatch:
    values: dict[str, np.ndarray]        # sensor -> (N, T_max, C) float32
    channel_mask: dict[str, np.ndarray]  # sensor -> (N, T_max, C) float32
    pad_mask: dict[str, np.ndarray]      # sensor -> (N, T_max) bool
    time_offsets: dict[str, np.ndarray]  # sensor -> (N, T_max) float32
    avail_mask: dict[str, np.ndarray]    # sensor -> (N,) float32
    lengths_post_cap: dict[str, np.ndarray]
    lengths_raw: dict[str, np.ndarray]
    truncated_counts: dict[str, int]
    ls_qa_masked_items: int


def pack_sequences(
    records: list[dict[str, Any]],
    *,
    caps: dict[str, int] | None = None,
    enforce_cutoff_check: bool = True,
) -> PackedSequenceBatch:
    """Pack list of sequence-row dicts into padded NumPy tensors matching Phase 6 Step 6/7."""
    eff_caps = dict(caps or SENSOR_CAPS)
    n = len(records)
    values_d: dict[str, np.ndarray] = {}
    cmask_d: dict[str, np.ndarray] = {}
    pmask_d: dict[str, np.ndarray] = {}
    toff_d: dict[str, np.ndarray] = {}
    avail_d: dict[str, np.ndarray] = {}
    len_post_d: dict[str, np.ndarray] = {}
    len_raw_d: dict[str, np.ndarray] = {}
    trunc_counts: dict[str, int] = {}
    ls_qa_masked = 0

    for sensor, spec in SENSOR_SPECS.items():
        cap = int(eff_caps[sensor])
        chs = spec["channels"]
        n_ch = len(chs)
        val_arr = np.zeros((n, cap, n_ch), dtype=np.float32)
        cmask_arr = np.zeros((n, cap, n_ch), dtype=np.float32)
        pmask_arr = np.zeros((n, cap), dtype=bool)
        toff_arr = np.zeros((n, cap), dtype=np.float32)
        avail_arr = np.zeros((n,), dtype=np.float32)
        lpost = np.zeros((n,), dtype=np.int32)
        lraw = np.zeros((n,), dtype=np.int32)
        trunc_n = 0

        for i, rec in enumerate(records):
            items = safe_json_list(rec.get(spec["seq_col"]))
            offs = safe_json_list(rec.get(spec["offset_col"]))
            ref_d = str(rec.get("sample_date") or rec.get("reference_date") or "")[:10]
            lraw[i] = len(items)
            if not items:
                continue

            parsed_steps: list[tuple[int, int, dict[str, Any]]] = []
            for j, item in enumerate(items):
                d_str = str(item.get("date", ""))[:10]
                off = int(offs[j]) if j < len(offs) and offs[j] is not None else 0
                if enforce_cutoff_check:
                    if off < 0:
                        raise AssertionError(f"Temporal leakage ({sensor}): offset={off} < 0 at idx={i}")
                    if ref_d and d_str and d_str > ref_d:
                        raise AssertionError(f"Temporal leakage ({sensor}): {d_str} > {ref_d} at idx={i}")
                parsed_steps.append((off, j, item))

            # Oldest -> newest: descending offset_days, preserving input tie order
            parsed_steps.sort(key=lambda x: (-x[0], x[1]))
            if len(parsed_steps) > cap:
                trunc_n += 1
                parsed_steps = parsed_steps[-cap:]  # Keep most recent `cap` observations

            t_len = len(parsed_steps)
            lpost[i] = t_len
            avail_arr[i] = 1.0 if t_len > 0 else 0.0
            for t_idx, (off, _, item) in enumerate(parsed_steps):
                pmask_arr[i, t_idx] = True
                toff_arr[i, t_idx] = float(off)
                for c_idx, ch in enumerate(chs):
                    raw_v = item.get(ch)
                    if raw_v is None:
                        continue
                    fv = float(raw_v)
                    if not np.isfinite(fv):
                        continue
                    if sensor == "ls" and ch == "lst_c" and fv < LS_LST_PHYSICAL_MIN_C:
                        ls_qa_masked += 1
                        continue
                    val_arr[i, t_idx, c_idx] = fv
                    cmask_arr[i, t_idx, c_idx] = 1.0

        values_d[sensor] = val_arr
        cmask_d[sensor] = cmask_arr
        pmask_d[sensor] = pmask_arr
        toff_d[sensor] = toff_arr
        avail_d[sensor] = avail_arr
        len_post_d[sensor] = lpost
        len_raw_d[sensor] = lraw
        trunc_counts[sensor] = trunc_n

    return PackedSequenceBatch(
        values=values_d,
        channel_mask=cmask_d,
        pad_mask=pmask_d,
        time_offsets=toff_d,
        avail_mask=avail_d,
        lengths_post_cap=len_post_d,
        lengths_raw=len_raw_d,
        truncated_counts=trunc_counts,
        ls_qa_masked_items=ls_qa_masked,
    )


def normalize_packed_sequences(
    packed: PackedSequenceBatch,
    seq_sensors: tuple[str, ...],
    seq_mean: dict[str, list[float] | np.ndarray],
    seq_std: dict[str, list[float] | np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    """Transform-only sequence normalization matching `TemporalFoldPreprocessor.transform_sequences`."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for sensor in seq_sensors:
        lookback = float(SENSOR_SPECS[sensor]["lookback_days"])
        raw = packed.values[sensor].copy()
        cmask = packed.channel_mask[sensor].copy()
        pmask = packed.pad_mask[sensor].copy()
        toff = packed.time_offsets[sensor].copy()
        avail = packed.avail_mask[sensor].copy()

        mean = np.asarray(seq_mean[sensor], dtype=np.float32)[None, None, :]
        std = np.asarray(seq_std[sensor], dtype=np.float32)[None, None, :]
        norm_vals = ((raw - mean) / std) * cmask
        rel_t = (toff / lookback)[:, :, None] * pmask[:, :, None].astype(np.float32)
        feat = np.concatenate([norm_vals, cmask, rel_t], axis=-1).astype(np.float32)
        feat *= pmask[:, :, None].astype(np.float32)
        out[sensor] = {
            "x": feat,
            "pad_mask": pmask,
            "time_rel": rel_t[:, :, 0].astype(np.float32),
            "avail": avail.astype(np.float32),
        }
    return out
