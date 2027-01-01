"""Leakage-safe dataset loading for Phase 6 Step 1 baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow.parquet as pq


TARGET_UNITS = {
    "ph_clean": "pH scale",
    "oc_pct_clean": "percent organic carbon",
}


def load_approved_target(
    fused_path: str | Path,
    master_manifest_path: str | Path,
    target: str,
    approved_predictors: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/validation target rows only; never expose test rows to model code."""
    if target not in TARGET_UNITS:
        raise ValueError(f"Target '{target}' is not approved for Phase 6 Step 1")

    fused = pq.read_table(fused_path).to_pandas()
    master = pq.read_table(master_manifest_path).to_pandas()
    usable = master[["sample_uid", "primary_split", "cv_fold", "location_group_id", "spatial_block_50km_id"]].copy()
    frame = fused.merge(
        usable,
        on="sample_uid",
        how="inner",
        validate="one_to_one",
    )
    frame = frame.loc[frame["primary_split"].isin(["train", "validation"])].copy()
    frame = frame.loc[frame[target].notna()].copy()

    predictors = list(approved_predictors)
    leakage = sorted(set(predictors) & {
        "sample_uid", "location_group_id", "spatial_block_25km_id",
        "spatial_block_50km_id", "spatial_block_100km_id",
        "latitude", "longitude", "ph_clean", "oc_pct_clean",
        "avail_n_kg_ha_clean", "avail_p_kg_ha_clean",
        "avail_k_kg_ha_clean", "ec_ds_m_clean",
    })
    if leakage:
        raise ValueError(f"Predictor leakage detected: {leakage}")
    missing = sorted(set(predictors) - set(frame.columns))
    if missing:
        raise ValueError(f"Approved predictors missing from fused dataset: {missing}")

    train = frame.loc[frame["primary_split"] == "train"].copy()
    validation = frame.loc[frame["primary_split"] == "validation"].copy()
    if len(train) == 0 or len(validation) == 0:
        raise ValueError("Target has no train or validation rows")
    return train, validation
