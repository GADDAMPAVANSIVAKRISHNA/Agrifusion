"""Strict leakage-free dataset loader and integrity auditor for AgriFusion evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from model_evaluation.config import (
    EXPECTED_SPLIT_COUNTS,
    FUSED_DATA_PATH,
    MASTER_SPLIT_PATH,
    PREDICTOR_SCHEMA_PATH,
    SEQUENCES_SPLIT_PATH,
    STATE_TO_REGION,
)


@dataclass
class EvaluatedDatasetBundle:
    """Validated multimodal dataset partitions plus leakage-audit metadata."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    approved_predictors: list[str]
    audit_report: dict[str, Any]


def verify_partition_isolation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Audit split sizes, duplicate UIDs, location-group isolation, and 50 km block disjointness."""
    split_counts = {
        "train": int(len(train_df)),
        "validation": int(len(val_df)),
        "test": int(len(test_df)),
        "total": int(len(train_df) + len(val_df) + len(test_df)),
    }

    all_uids = pd.concat(
        [train_df["sample_uid"], val_df["sample_uid"], test_df["sample_uid"]],
        ignore_index=True,
    )
    duplicate_uids = int(all_uids.duplicated().sum())

    tr_blocks = set(train_df["spatial_block_50km_id"].dropna().astype(str))
    va_blocks = set(val_df["spatial_block_50km_id"].dropna().astype(str))
    te_blocks = set(test_df["spatial_block_50km_id"].dropna().astype(str))

    tr_locs = set(train_df["location_group_id"].dropna().astype(str))
    va_locs = set(val_df["location_group_id"].dropna().astype(str))
    te_locs = set(test_df["location_group_id"].dropna().astype(str))

    block_overlaps = {
        "train_val": len(tr_blocks & va_blocks),
        "train_test": len(tr_blocks & te_blocks),
        "val_test": len(va_blocks & te_blocks),
    }
    location_overlaps = {
        "train_val": len(tr_locs & va_locs),
        "train_test": len(tr_locs & te_locs),
        "val_test": len(va_locs & te_locs),
    }

    passed = (
        duplicate_uids == 0
        and all(v == 0 for v in block_overlaps.values())
        and all(v == 0 for v in location_overlaps.values())
        and split_counts["train"] == EXPECTED_SPLIT_COUNTS["train"]
        and split_counts["validation"] == EXPECTED_SPLIT_COUNTS["validation"]
        and split_counts["test"] == EXPECTED_SPLIT_COUNTS["test"]
    )
    return {
        "passed": bool(passed),
        "split_counts": split_counts,
        "expected_split_counts": EXPECTED_SPLIT_COUNTS,
        "duplicate_sample_uids": duplicate_uids,
        "spatial_block_counts": {
            "train": len(tr_blocks),
            "validation": len(va_blocks),
            "test": len(te_blocks),
        },
        "spatial_block_overlaps": block_overlaps,
        "location_group_overlaps": location_overlaps,
    }


def _enrich_eval_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Attach non-predictor evaluation metadata columns (region, completeness tier, classes)."""
    out = df.copy()
    if "state" in out.columns:
        states = out["state"].fillna("UNKNOWN").astype(str).str.upper().str.strip()
        out["region_group"] = states.map(lambda s: STATE_TO_REGION.get(s, "Other / UT"))
    else:
        out["region_group"] = "Unknown"

    if {"s1_availability_mask", "s2_availability_mask", "ls_availability_mask"}.issubset(out.columns):
        complete_sat = (
            (out["s1_availability_mask"] == 1)
            & (out["s2_availability_mask"] == 1)
            & (out["ls_availability_mask"] == 1)
        )
        out["modality_completeness"] = np.where(complete_sat, "Complete Multimodal (S1+S2+LS)", "Partial Modality")
    else:
        out["modality_completeness"] = "Unknown"

    if "ph_clean" in out.columns:
        ph = pd.to_numeric(out["ph_clean"], errors="coerce")
        out["ph_category"] = pd.cut(
            ph,
            bins=[-np.inf, 6.5, 7.5, np.inf],
            labels=["Acidic (<6.5)", "Neutral (6.5-7.5)", "Alkaline (>7.5)"],
        ).astype("object").fillna("Missing")

    if "oc_pct_clean" in out.columns:
        oc = pd.to_numeric(out["oc_pct_clean"], errors="coerce")
        out["oc_category"] = pd.cut(
            oc,
            bins=[-np.inf, 0.50, 0.75, np.inf],
            labels=["Low (<0.50%)", "Medium (0.50-0.75%)", "High (>0.75%)"],
        ).astype("object").fillna("Missing")
    return out


def load_evaluated_datasets() -> EvaluatedDatasetBundle:
    """Load fused 10,000-row dataset joined 1:1 with master split manifest and audit isolation."""
    predictors = json.loads(PREDICTOR_SCHEMA_PATH.read_text(encoding="utf-8"))["approved_predictors"]
    fused = pq.read_table(FUSED_DATA_PATH).to_pandas()
    master = pq.read_table(MASTER_SPLIT_PATH).to_pandas()

    join_cols = ["sample_uid", "primary_split", "cv_fold", "location_group_id", "spatial_block_50km_id"]
    fused_clean = fused.drop(columns=[c for c in join_cols[1:] if c in fused.columns])
    merged = fused_clean.merge(master[join_cols], on="sample_uid", how="inner", validate="one_to_one")
    merged = _enrich_eval_metadata(merged)

    train_df = merged.loc[merged["primary_split"] == "train"].copy().reset_index(drop=True)
    val_df = merged.loc[merged["primary_split"] == "validation"].copy().reset_index(drop=True)
    test_df = merged.loc[merged["primary_split"] == "test"].copy().reset_index(drop=True)

    audit = verify_partition_isolation(train_df, val_df, test_df)
    if not audit["passed"]:
        raise RuntimeError(f"Dataset split isolation audit failed: {audit}")

    # Additional target & modality coverage stats across held-out test set
    target_cov: dict[str, dict[str, int]] = {}
    for col in ("ph_clean", "oc_pct_clean", "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean", "ec_ds_m_clean"):
        if col in merged.columns:
            target_cov[col] = {
                "train": int(train_df[col].notna().sum()),
                "validation": int(val_df[col].notna().sum()),
                "test": int(test_df[col].notna().sum()),
            }

    audit["predictor_count"] = len(predictors)
    audit["test_states_count"] = int(test_df["state"].nunique()) if "state" in test_df.columns else 0
    audit["test_modality_counts"] = test_df["modality_completeness"].value_counts().to_dict()
    audit["target_nonnull_counts"] = target_cov
    return EvaluatedDatasetBundle(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        approved_predictors=list(predictors),
        audit_report=audit,
    )


def load_test_with_sequences() -> tuple[pd.DataFrame, Any]:
    """Load the held-out test partition merged 1:1 with temporal sequences for PyTorch inference."""
    from model_development.temporal_dataset import pack_sequences_from_df

    seqs = pq.read_table(SEQUENCES_SPLIT_PATH).to_pandas()
    test_seqs = seqs.loc[seqs["primary_split"] == "test"].copy()
    fused_bundle = load_evaluated_datasets()
    test_df = fused_bundle.test_df.copy()

    seq_only_cols = [c for c in test_seqs.columns if c == "sample_uid" or c not in test_df.columns]
    merged_test = test_df.merge(test_seqs[seq_only_cols], on="sample_uid", how="inner", validate="one_to_one")
    if len(merged_test) != len(test_df):
        raise RuntimeError(
            f"Test sequence merge mismatch: expected {len(test_df)}, got {len(merged_test)}"
        )
    packed = pack_sequences_from_df(merged_test)
    return merged_test, packed
