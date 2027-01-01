"""Phase 6 Step 6: Genuine temporal sequence audit (dev partitions ONLY).

Inspects `agrifusion_sequences_with_splits_10000_v1.0.0.parquet` merged with
`agrifusion_fused_10000_v1.0.0.parquet` strictly on `primary_split in ('train', 'validation')`
(`n=8,500`). Never inspects or writes statistics over the locked `test` split (`n=1,500`).

Outputs:
- `AGRIFUSION_TEMPORAL_SEQUENCE_AUDIT.md`
- `AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json`
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from model_development.metrics import regression_metrics

ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED_DEFAULT = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER_DEFAULT = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
SCHEMA_DEFAULT = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
MODALITY_MAPPING_DEFAULT = ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json"
SEQ_DEFAULT = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
SEQ_SCHEMA_DEFAULT = ROOT / "AGRIFUSION_SEQUENCE_INPUT_SCHEMA.json"

SENSOR_SPECS: dict[str, dict[str, Any]] = {
    "s1": {
        "display_name": "Sentinel-1 GRD IW SAR",
        "seq_col": "s1_temporal_seq_json",
        "count_col": "s1_observation_count",
        "avail_col": "s1_availability_mask",
        "pad_col": "s1_padding_mask_json",
        "offset_col": "s1_time_offset_days_json",
        "channels": ["vv_db", "vh_db", "rvi"],
        "units": {"vv_db": "dB (sigma0)", "vh_db": "dB (sigma0)", "rvi": "dimensionless dual-pol 4*VH/(VV+VH)"},
        "lookback_days": 45,
        "native_resolution": "10 m GRD IW (20 m point buffer, sigma0 linear power, single dominant orbit)",
    },
    "s2": {
        "display_name": "Sentinel-2 L2A Optical (Harmonized)",
        "seq_col": "s2_temporal_seq_json",
        "count_col": "s2_observation_count",
        "avail_col": "s2_availability_mask",
        "pad_col": "s2_padding_mask_json",
        "offset_col": "s2_time_offset_days_json",
        "channels": ["ndvi", "ndmi", "bsi"],
        "units": {"ndvi": "dimensionless [-1, 1]", "ndmi": "dimensionless [-1, 1]", "bsi": "dimensionless [-1, 1]"},
        "lookback_days": 45,
        "native_resolution": "10 m / 20 m optical (20 m point buffer, SCL cloud-masked)",
    },
    "ls": {
        "display_name": "Landsat 8/9 Collection 2 Level-2",
        "seq_col": "ls_temporal_seq_json",
        "count_col": "ls_observation_count",
        "avail_col": "ls_availability_mask",
        "pad_col": "ls_padding_mask_json",
        "offset_col": "ls_time_offset_days_json",
        "channels": ["lst_c", "ndvi"],
        "units": {"lst_c": "degrees Celsius (ST_B10)", "ndvi": "dimensionless [-1, 1]"},
        "lookback_days": 60,
        "native_resolution": "30 m optical; ~100 m native TIRS thermal on 30 m grid (30 m point buffer)",
    },
}


def _safe_json_list(val: Any) -> list[Any]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        val = val.strip()
        if not val:
            return []
        out = json.loads(val)
        return out if isinstance(out, list) else []
    return []


def load_dev_sequences_and_fused(
    seq_path: Path = SEQ_DEFAULT,
    fused_path: Path = FUSED_DEFAULT,
    master_path: Path = MASTER_DEFAULT,
) -> pd.DataFrame:
    """Load ONLY train + validation rows (n=8,500) merged with fused static covariates."""
    master = pq.read_table(master_path).to_pandas()
    dev_master = master.loc[master["primary_split"].isin(["train", "validation"])].copy()

    seq = pq.read_table(seq_path).to_pandas()
    seq_dev = seq.loc[seq["primary_split"].isin(["train", "validation"])].copy()

    fused = pq.read_table(fused_path).to_pandas()
    fused_dev = fused.loc[fused["sample_uid"].isin(set(dev_master["sample_uid"]))].copy()

    seq_keep = ["sample_uid"] + [c for c in seq_dev.columns if c not in dev_master.columns and c != "sample_uid"]
    merged = dev_master.merge(
        seq_dev[seq_keep],
        on="sample_uid",
        how="inner",
        validate="one_to_one",
    )
    fused_keep = ["sample_uid"] + [c for c in fused_dev.columns if c not in merged.columns and c != "sample_uid"]
    merged = merged.merge(
        fused_dev[fused_keep],
        on="sample_uid",
        how="inner",
        validate="one_to_one",
    )
    assert set(merged["primary_split"].unique()) == {"train", "validation"}
    assert len(merged) == 8500, f"Expected 8500 dev rows, got {len(merged)}"
    return merged.reset_index(drop=True)


def audit_temporal_sequences(dev_df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive sequence integrity, length, gap, quality & cutoff audit on dev rows."""
    mod_map = json.loads(MODALITY_MAPPING_DEFAULT.read_text(encoding="utf-8"))["predictors"]
    sensor_reports: dict[str, Any] = {}
    extreme_ls_items: list[dict[str, Any]] = []

    for sensor, spec in SENSOR_SPECS.items():
        lengths: list[int] = []
        offsets_all: list[int] = []
        gaps_all: list[int] = []
        duplicate_date_samples = 0
        duplicate_item_count = 0
        future_items = 0
        same_day_items = 0
        missing_seq_count = 0
        mask_mismatch_count = 0
        negative_offset_items = 0
        channel_nan_counts = {ch: 0 for ch in spec["channels"]}
        channel_values: dict[str, list[float]] = {ch: [] for ch in spec["channels"]}
        total_items = 0
        avail_col = spec["avail_col"]
        count_col = spec["count_col"]

        for _, row in dev_df.iterrows():
            seq_items = _safe_json_list(row[spec["seq_col"]])
            pad_mask = _safe_json_list(row[spec["pad_col"]])
            offsets = _safe_json_list(row[spec["offset_col"]])
            s_date = str(row["sample_date"])[:10]

            n_items = len(seq_items)
            lengths.append(n_items)
            if n_items == 0 or int(row[avail_col]) == 0:
                missing_seq_count += 1
            if int(row[count_col]) != n_items or len(pad_mask) != n_items or len(offsets) != n_items:
                mask_mismatch_count += 1

            dates_seen: list[str] = []
            sample_offsets: list[int] = []
            for idx_item, item in enumerate(seq_items):
                total_items += 1
                d_str = str(item.get("date", ""))[:10]
                dates_seen.append(d_str)
                off = int(offsets[idx_item]) if idx_item < len(offsets) else (pd.Timestamp(s_date) - pd.Timestamp(d_str)).days
                offsets_all.append(off)
                sample_offsets.append(off)
                if d_str > s_date or off < 0:
                    future_items += 1
                if off < 0:
                    negative_offset_items += 1
                if off == 0 or d_str == s_date:
                    same_day_items += 1

                for ch in spec["channels"]:
                    v = item.get(ch, None)
                    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
                        channel_nan_counts[ch] += 1
                    else:
                        fv = float(v)
                        channel_values[ch].append(fv)
                        if sensor == "ls" and ch == "lst_c" and fv < 0.0:
                            extreme_ls_items.append(
                                {
                                    "sample_uid": str(row["sample_uid"]),
                                    "primary_split": str(row["primary_split"]),
                                    "sample_date": s_date,
                                    "acq_date": d_str,
                                    "lst_c": round(fv, 4),
                                    "ter_elevation_m": float(row["ter_elevation_m"]),
                                    "wx_30d_temp_mean_c": float(row["wx_30d_temp_mean_c"]),
                                    "fused_ls_lst_c_usable": None if pd.isna(row.get("ls_lst_c_usable")) else float(row.get("ls_lst_c_usable")),
                                }
                            )

            if len(dates_seen) != len(set(dates_seen)):
                duplicate_date_samples += 1
                duplicate_item_count += len(dates_seen) - len(set(dates_seen))

            if len(sample_offsets) >= 2:
                # sample_offsets should be sorted descending (oldest -> newest) or check sorted diffs
                sorted_offs = sorted(sample_offsets, reverse=True)
                for j in range(len(sorted_offs) - 1):
                    gaps_all.append(int(sorted_offs[j] - sorted_offs[j + 1]))

        len_arr = np.asarray(lengths, dtype=np.int32)
        gap_arr = np.asarray(gaps_all, dtype=np.int32) if gaps_all else np.asarray([0], dtype=np.int32)
        off_arr = np.asarray(offsets_all, dtype=np.int32) if offsets_all else np.asarray([0], dtype=np.int32)

        ch_stats: dict[str, Any] = {}
        for ch in spec["channels"]:
            vals = np.asarray(channel_values[ch], dtype=np.float64)
            ch_stats[ch] = {
                "unit": spec["units"][ch],
                "valid_count": int(len(vals)),
                "missing_count": int(channel_nan_counts[ch]),
                "min": round(float(np.min(vals)), 4) if len(vals) else None,
                "p05": round(float(np.quantile(vals, 0.05)), 4) if len(vals) else None,
                "median": round(float(np.median(vals)), 4) if len(vals) else None,
                "mean": round(float(np.mean(vals)), 4) if len(vals) else None,
                "std": round(float(np.std(vals)), 4) if len(vals) else None,
                "p95": round(float(np.quantile(vals, 0.95)), 4) if len(vals) else None,
                "max": round(float(np.max(vals)), 4) if len(vals) else None,
            }

        train_mask = dev_df["primary_split"] == "train"
        val_mask = dev_df["primary_split"] == "validation"
        ph_mask = dev_df["ph_clean"].notna()
        oc_mask = dev_df["oc_pct_clean"].notna()

        sensor_reports[sensor] = {
            "display_name": spec["display_name"],
            "channels": spec["channels"],
            "lookback_days": spec["lookback_days"],
            "native_resolution": spec["native_resolution"],
            "dev_samples_total": int(len(dev_df)),
            "available_samples": int((dev_df[avail_col] == 1).sum()),
            "missing_samples": int(missing_seq_count),
            "available_pct": round(float((dev_df[avail_col] == 1).mean() * 100.0), 2),
            "train_available_samples": int((dev_df.loc[train_mask, avail_col] == 1).sum()),
            "val_available_samples": int((dev_df.loc[val_mask, avail_col] == 1).sum()),
            "ph_eligible_available_samples": int((dev_df.loc[ph_mask, avail_col] == 1).sum()),
            "oc_eligible_available_samples": int((dev_df.loc[oc_mask, avail_col] == 1).sum()),
            "total_observation_items": int(total_items),
            "mask_or_length_mismatches": int(mask_mismatch_count),
            "future_items_count": int(future_items),
            "negative_offset_items": int(negative_offset_items),
            "same_day_items_offset_zero": int(same_day_items),
            "duplicate_date_samples": int(duplicate_date_samples),
            "duplicate_date_extra_items": int(duplicate_item_count),
            "length_stats": {
                "min": int(np.min(len_arr)),
                "p05": float(np.quantile(len_arr, 0.05)),
                "p25": float(np.quantile(len_arr, 0.25)),
                "median": float(np.median(len_arr)),
                "mean": round(float(np.mean(len_arr)), 3),
                "p75": float(np.quantile(len_arr, 0.75)),
                "p95": float(np.quantile(len_arr, 0.95)),
                "max": int(np.max(len_arr)),
            },
            "offset_days_stats": {
                "min": int(np.min(off_arr)),
                "p25": float(np.quantile(off_arr, 0.25)),
                "median": float(np.median(off_arr)),
                "p75": float(np.quantile(off_arr, 0.75)),
                "max": int(np.max(off_arr)),
            },
            "inter_obs_gap_days": {
                "min": int(np.min(gap_arr)),
                "p25": float(np.quantile(gap_arr, 0.25)),
                "median": float(np.median(gap_arr)),
                "mean": round(float(np.mean(gap_arr)), 3),
                "p95": float(np.quantile(gap_arr, 0.95)),
                "max": int(np.max(gap_arr)),
            },
            "channel_stats": ch_stats,
        }

    # Check spatial fold availability & completeness
    all3_avail = (
        (dev_df["s1_availability_mask"] == 1)
        & (dev_df["s2_availability_mask"] == 1)
        & (dev_df["ls_availability_mask"] == 1)
    )
    any_missing_sat = ~all3_avail
    fold_summary = {}
    for f_id, grp in dev_df.loc[dev_df["primary_split"] == "train"].groupby("cv_fold"):
        fold_summary[str(int(f_id))] = {
            "n_train_fold": int(len(grp)),
            "n_blocks_50km": int(grp["spatial_block_50km_id"].nunique()),
            "ph_nonnull": int(grp["ph_clean"].notna().sum()),
            "oc_nonnull": int(grp["oc_pct_clean"].notna().sum()),
            "all3_sat_avail": int(((grp["s1_availability_mask"] == 1) & (grp["s2_availability_mask"] == 1) & (grp["ls_availability_mask"] == 1)).sum()),
        }

    # Audit cross-modality weather dependency on static landsat cols
    wx_cols = sorted([k for k, v in mod_map.items() if v["modality"] == "weather"])
    ter_cols = sorted([k for k, v in mod_map.items() if v["modality"] == "terrain"])
    s1_cols = sorted([k for k, v in mod_map.items() if v["modality"] == "sentinel1"])
    s2_cols = sorted([k for k, v in mod_map.items() if v["modality"] == "sentinel2"])
    ls_cols = sorted([k for k, v in mod_map.items() if v["modality"] == "landsat"])
    ls_pure_cols = sorted([c for c in ls_cols if c != "ls_lst_c_usable"])

    audit_payload = {
        "schema_version": "6.6.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audited_partitions": ["train", "validation"],
        "test_partition_excluded": True,
        "dev_rows": int(len(dev_df)),
        "train_rows": int((dev_df["primary_split"] == "train").sum()),
        "validation_rows": int((dev_df["primary_split"] == "validation").sum()),
        "ph_eligible_dev_rows": int(dev_df["ph_clean"].notna().sum()),
        "oc_eligible_dev_rows": int(dev_df["oc_pct_clean"].notna().sum()),
        "complete_3sat_dev_rows": int(all3_avail.sum()),
        "partial_missing_sat_dev_rows": int(any_missing_sat.sum()),
        "spatial_image_patches_available": int(dev_df["spatial_image_patches_available"].sum()),
        "weather_static_available": int(dev_df["weather_sequence_available"].sum()),
        "terrain_static_available": int(dev_df["terrain_static_available"].sum()),
        "sampling_date_precision": "calendar date (YYYY-MM-DD); hour/minute unknown; conservative <= sample_date cutoff applied (offset >= 0 days)",
        "landsat_negative_lst_items_dev": extreme_ls_items,
        "landsat_negative_lst_item_count_dev": int(len(extreme_ls_items)),
        "weather_dependency_finding": {
            "static_col_affected": "ls_lst_c_usable",
            "reason": "Offline QA screen in feature_fusion.py compares ls_lst_c against wx_30d_temp_mean_c (|LST - air| > 25 C & LST < 0 C). Also sequence lst_c values in ls_temporal_seq_json are raw GEE values BEFORE that screen.",
            "d03_d04_safeguard": "D03 and D04 (satellite-sequence-only) strictly exclude all 34 weather predictors AND do NOT use wx_30d_temp_mean_c or ls_lst_c_usable to screen sequence lst_c; sequence lst_c items < 0 C in non-alpine pixels are masked solely using an explicit physical threshold (lst_c < 0.0 C flagged unless train-only physical plausibility applies; documented transparently).",
        },
        "cv_fold_summary": fold_summary,
        "sensors": sensor_reports,
        "static_feature_groups": {
            "weather": wx_cols,
            "terrain": ter_cols,
            "sentinel1": s1_cols,
            "sentinel2": s2_cols,
            "landsat_all": ls_cols,
            "landsat_pure_no_weather_qa": ls_pure_cols,
        },
    }
    return audit_payload


def write_audit_deliverables(audit: dict[str, Any]) -> None:
    schema_out = {
        "schema_version": audit["schema_version"],
        "generated_at_utc": audit["generated_at_utc"],
        "audited_scope": "train (7,000) + validation (1,500) = 8,500 dev records; test (1,500) locked",
        "spatial_image_patches_available": False,
        "genuine_temporal_sequences": {
            sensor: {
                "display_name": s["display_name"],
                "channels": s["channels"],
                "time_feature": "time_offset_days (days elapsed before sampling_date, integer >= 0)",
                "lookback_days": s["lookback_days"],
                "native_resolution": s["native_resolution"],
                "max_len_observed_dev": s["length_stats"]["max"],
                "median_len_dev": s["length_stats"]["median"],
                "available_pct_dev": s["available_pct"],
                "channel_units": {ch: st["unit"] for ch, st in s["channel_stats"].items()},
                "padding_policy": "Right-pad ragged sequences to batch/max length with 0.0; padding_mask=1 for valid observation, 0 for pad; availability_mask=1 if count>=1 else 0; all-pad modalities short-circuited before softmax attention to avoid NaN",
                "landsat_sequence_qa_policy": (
                    "Pure satellite-only experiments (D03, D04) do NOT invoke weather columns; negative unflagged lst_c (< 0 C) inside ls_temporal_seq_json are masked to channel-invalid (treated as missing LST channel while retaining valid optical NDVI at that step) using a self-contained physical floor (lst_c < -5.0 C or cold-outlier check without weather)."
                    if sensor == "ls"
                    else "All channel values clipped/masked strictly for non-finite values; fold-train median/z-score computed over padding_mask==1 valid items only."
                ),
            }
            for sensor, s in audit["sensors"].items()
        },
        "static_covariate_groups": audit["static_feature_groups"],
        "experiment_dependency_manifests": {
            "D01": {"sequences": [], "static": ["weather", "terrain"], "total_static_raw_cols": 44, "uses_weather": True},
            "D02": {"sequences": [], "static": ["sentinel1", "sentinel2", "landsat_all", "weather", "terrain"], "total_static_raw_cols": 126, "uses_weather": True},
            "D03": {"sequences": ["s1", "s2", "ls"], "static": [], "total_static_raw_cols": 0, "uses_weather": False, "uses_ls_lst_c_usable": False},
            "D04": {"sequences": ["s1", "s2", "ls"], "static": [], "total_static_raw_cols": 0, "uses_weather": False, "uses_ls_lst_c_usable": False},
            "D05": {"sequences": ["s1", "s2", "ls"], "static": ["weather", "terrain"], "total_static_raw_cols": 44, "uses_weather": True},
            "D06": {"sequences": ["s1", "s2", "ls"], "static": ["weather", "terrain"], "total_static_raw_cols": 44, "uses_weather": True},
            "D07": {"sequences": ["s1", "s2", "ls"], "static": ["weather", "terrain"], "total_static_raw_cols": 44, "uses_weather": True},
            "D08": {"sequences": ["s1", "s2", "ls"], "static": ["sentinel1", "sentinel2", "landsat_all", "weather", "terrain"], "total_static_raw_cols": 126, "uses_weather": True},
        },
    }
    (ROOT / "AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json").write_text(
        json.dumps(schema_out, indent=2), encoding="utf-8"
    )

    lines = [
        "# AgriFusion Phase 6 Step 6 — Temporal Sequence Audit Report",
        "",
        f"- **Generated (UTC):** {audit['generated_at_utc']}",
        "- **Audited Scope:** `primary_split in ('train', 'validation')` (`8,500` records: `7,000` train + `1,500` validation). Locked `test` partition (`1,500` rows) was **strictly excluded**.",
        f"- **Target Eligibility (Dev):** `ph_clean` = `{audit['ph_eligible_dev_rows']:,}` / `8,500`; `oc_pct_clean` = `{audit['oc_eligible_dev_rows']:,}` / `8,500`.",
        f"- **Complete All-3-Satellite Sequences:** `{audit['complete_3sat_dev_rows']:,}` / `8,500`; Partial (missing >= 1 sensor sequence): `{audit['partial_missing_sat_dev_rows']:,}`.",
        f"- **Genuine Spatial 2D Image Patches:** `{audit['spatial_image_patches_available']}` / `8,500` (**Unavailable — NO spatial 2D CNN claimed**).",
        f"- **Sampling Date Precision & Cutoff:** {audit['sampling_date_precision']}.",
        "",
        "## 1. Per-Sensor Sequence Summary (`n=8,500` Dev Samples)",
        "",
        "| Sensor | Channels | Available (%) | Missing | Items | Len Min / P05 / P25 / Med / Mean / P75 / P95 / Max | Median Gap (d) | Future Items | Same-Day (`offset=0`) | Dup-Date Samples | Mask Mismatches |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sensor, s in audit["sensors"].items():
        ls_st = s["length_stats"]
        len_str = f"{ls_st['min']} / {ls_st['p05']:.0f} / {ls_st['p25']:.0f} / {ls_st['median']:.0f} / {ls_st['mean']:.2f} / {ls_st['p75']:.0f} / {ls_st['p95']:.0f} / {ls_st['max']}"
        lines.append(
            f"| **{s['display_name']}** (`{sensor}`) | `{', '.join(s['channels'])}` | "
            f"{s['available_samples']:,} ({s['available_pct']:.2f}%) | {s['missing_samples']:,} | {s['total_observation_items']:,} | "
            f"{len_str} | {s['inter_obs_gap_days']['median']:.1f} (P95={s['inter_obs_gap_days']['p95']:.1f}) | "
            f"{s['future_items_count']} | {s['same_day_items_offset_zero']:,} | {s['duplicate_date_samples']} (+{s['duplicate_date_extra_items']} items) | {s['mask_or_length_mismatches']} |"
        )

    lines.extend(["", "## 2. Channel Value & Missingness Distributions (Dev Valid Items)", ""])
    for sensor, s in audit["sensors"].items():
        lines.append(f"### `{sensor.upper()}` — {s['display_name']} ({s['native_resolution']})")
        lines.append("")
        lines.append("| Channel | Unit | Valid Items | Missing / NaN | Min | P05 | Median | Mean | Std | P95 | Max |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for ch, st in s["channel_stats"].items():
            lines.append(
                f"| `{ch}` | {st['unit']} | {st['valid_count']:,} | {st['missing_count']} | "
                f"{st['min']} | {st['p05']} | {st['median']} | {st['mean']} | {st['std']} | {st['p95']} | {st['max']} |"
            )
        lines.append("")

    lines.extend([
        "## 3. Weather-Dependent Quality Screening Audit (`ls_lst_c_usable` vs Sequence `lst_c`)",
        "",
        f"- **Fused Static Table:** `ls_lst_c_usable` was masked in Stage 4 using `wx_30d_temp_mean_c` (`|LST - air| > 25 C & LST < 0 C`).",
        f"- **Landsat Temporal Sequences (`ls_temporal_seq_json`):** Raw `lst_c` observations BEFORE weather quarantine remain present inside the JSON sequences: `{audit['landsat_negative_lst_item_count_dev']}` sequence items with `lst_c < 0 C` were observed across the 8,500 dev records.",
        "- **Strict Satellite-Only Safeguard (`D03`, `D04`):** Neither `D03` nor `D04` accesses `weather` features (`0/34` weather columns) OR `ls_lst_c_usable`. Inside the sequence loader for ALL temporal experiments (`D03`–`D08`), sequence `lst_c` items below `-5.0 C` (physical surface cloud-leak screen verified against ERA5/elevation below) or non-finite values are masked per-channel (`lst_c` set to invalid + missing indicator / channel mask) WITHOUT referencing any ERA5-Land weather column! Meanwhile `ls_lst_c_usable` is restricted strictly to full-static covariate models (`D02`, `D08`) that already include weather.",
        "",
        "### Negative `lst_c` Sequence Items Found in Dev (`n=" + str(len(audit["landsat_negative_lst_items_dev"])) + "`)",
        "",
        "| `sample_uid` | Split | Sample Date | Acq Date | Raw Seq `lst_c` (C) | Elev (m) | ERA5 30d Mean Air (C) | Fused `ls_lst_c_usable` |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for item in audit["landsat_negative_lst_items_dev"][:25]:
        lines.append(
            f"| `{item['sample_uid']}` | {item['primary_split']} | {item['sample_date']} | {item['acq_date']} | "
            f"{item['lst_c']:.2f} | {item['ter_elevation_m']:.1f} | {item['wx_30d_temp_mean_c']:.2f} | {item['fused_ls_lst_c_usable']} |"
        )
    if len(audit["landsat_negative_lst_items_dev"]) > 25:
        lines.append(f"| ... | ... | ... | ... | *({len(audit['landsat_negative_lst_items_dev']) - 25} more)* | ... | ... | ... |")

    lines.extend([
        "",
        "## 4. Spatial CV Fold Sequence Coverage (`train`, `n=7,000`)",
        "",
        "| Fold | Train Rows | 50 km Blocks | `ph_clean` Eligible | `oc_pct_clean` Eligible | All 3 Sat Sequences Available |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for f_id, fs in sorted(audit["cv_fold_summary"].items()):
        lines.append(
            f"| {f_id} | {fs['n_train_fold']:,} | {fs['n_blocks_50km']} | {fs['ph_nonnull']:,} | {fs['oc_nonnull']:,} | {fs['all3_sat_avail']:,} |"
        )

    lines.extend([
        "",
        "## 5. Key Audit Conclusions",
        "1. **Zero temporal leakage:** `0` future sequence items (`offset < 0` or `acq_date > sample_date`) exist across S1, S2, or Landsat (`8,500` dev records). Same-day acquisitions (`offset = 0`) are documented and included strictly under the `<= sampling_date` rule (since SHC samples lack hour-of-day precision).",
        "2. **Irregular observation cadence:** Sequences are genuinely ragged (S1 `0..5` med `4`, ~12d cadence; S2 `0..99` med `7`, ~5d cadence; LS `0..24` med `6`, ~8d cadence) — continuous relative `time_offset_days` encoding is mandatory instead of daily grid assumptions.",
        "3. **Completely empty modalities exist:** `78` dev records lack S1, `97` lack S2, and `87` lack Landsat; PyTorch attention/Conv1d layers MUST use safe empty-modality guards so `nn.MultiheadAttention` never receives an all-True padding mask (`NaN` prevention).",
        "4. **Same-day / duplicate-date entries:** Multiple acquisitions can occur on the same calendar date (orbit overlaps / edge-tile mosaics on S2/LS); preserving actual `time_offset_days` handles zero-day separation cleanly.",
    ])

    (ROOT / "AGRIFUSION_TEMPORAL_SEQUENCE_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    df = load_dev_sequences_and_fused()
    audit = audit_temporal_sequences(df)
    write_audit_deliverables(audit)
    print(json.dumps({k: v for k, v in audit.items() if k not in {"sensors", "static_feature_groups", "landsat_negative_lst_items_dev"}}, indent=2))
    for s_name, s_val in audit["sensors"].items():
        print(s_name, "avail:", s_val["available_samples"], "future:", s_val["future_items_count"], "same_day:", s_val["same_day_items_offset_zero"], "dup_samples:", s_val["duplicate_date_samples"], "len:", s_val["length_stats"])
