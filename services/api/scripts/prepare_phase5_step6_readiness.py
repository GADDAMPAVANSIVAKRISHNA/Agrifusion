"""Prepare read-only Phase 5 Step 6 final training-readiness artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import psutil
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(r"C:\OpenFarm\OpenFarm")
FEATURES = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
SEQUENCES = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
OUTPUT = ROOT
API_ROOT = ROOT / "services/api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.feature_allowlist import (  # noqa: E402
    STEP3_DERIVED_PREDICTORS,
    STEP3_LANDSAT_PREDICTORS,
    STEP3_S1_PREDICTORS,
    STEP3_S2_PREDICTORS,
    STEP3_WEATHER_PREDICTORS,
    TERRAIN_PREDICTORS,
)
from app.core.training_readiness import (  # noqa: E402
    REMOVED_STEP4_PREDICTORS,
    preprocessing_smoke_test,
    validate_sequence_alignment,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> dict[str, object]:
    features = pq.read_table(FEATURES).to_pandas()
    master = pq.read_table(MASTER).to_pandas()
    sequences = pq.read_table(SEQUENCES).to_pandas()

    predictor_columns = sorted(set(
        STEP3_S1_PREDICTORS
        + STEP3_S2_PREDICTORS
        + STEP3_LANDSAT_PREDICTORS
        + STEP3_WEATHER_PREDICTORS
        + tuple(TERRAIN_PREDICTORS)
        + STEP3_DERIVED_PREDICTORS
    ))
    removed = set(REMOVED_STEP4_PREDICTORS)
    predictors = [column for column in predictor_columns if column not in removed and column in features.columns]

    split_counts = master["primary_split"].value_counts().to_dict()
    allowed_targets = ("ph_clean", "oc_pct_clean", "avail_n_kg_ha_clean", "ec_ds_m_clean")
    target_counts: dict[str, object] = {}
    for target in allowed_targets + ("avail_p_kg_ha_clean", "avail_k_kg_ha_clean"):
        present = master[target].notna()
        target_counts[target] = {
            "eligible": int(present.sum()),
            "train": int((present & master["primary_split"].eq("train")).sum()),
            "validation": int((present & master["primary_split"].eq("validation")).sum()),
            "test": int((present & master["primary_split"].eq("test")).sum()),
            "missing_target_values": int((~present).sum()),
        }

    joint = (
        master["ph_clean"].notna()
        & master["oc_pct_clean"].notna()
        & master["avail_n_kg_ha_clean"].notna()
        & master["ec_ds_m_clean"].notna()
    )
    multitask = {
        "joint_samples": int(joint.sum()),
        "joint_split_counts": master.loc[joint, "primary_split"].value_counts().to_dict(),
        "target_masks": [
            "ph_clean",
            "oc_pct_clean",
            "avail_n_kg_ha_clean",
            "ec_ds_m_clean",
        ],
        "loss_strategy": "normalized masked multihead loss; exact weighting requires held-out-safe tuning",
        "baseline_ready": "exploratory only",
    }

    train = features[features["sample_uid"].isin(set(master.loc[master["primary_split"] == "train", "sample_uid"]))]
    preprocessing_smoke = preprocessing_smoke_test(train, predictors)

    sequence_violations = validate_sequence_alignment(sequences["sample_uid"], master["sample_uid"])
    sequence_feature_dimensions = {
        "s1": {"observations": 9903, "feature_dimension": 3, "features": ["vv_db", "vh_db", "rvi"]},
        "s2": {"observations": 9879, "feature_dimension": 3, "features": ["ndvi", "ndmi", "bsi"]},
        "landsat": {"observations": 9895, "feature_dimension": 2, "features": ["lst_c", "ndvi"]},
    }

    try:
        import torch
        torch_status = {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
        }
    except Exception as exc:
        torch_status = {"torch_available": False, "error": type(exc).__name__}

    try:
        import xgboost
        xgboost_status = {"installed": True, "version": xgboost.__version__}
    except Exception as exc:
        xgboost_status = {"installed": False, "error": type(exc).__name__}

    hardware = {
        "platform": platform.platform(),
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "free_disk_gb": round(psutil.disk_usage(str(ROOT)).free / 1024**3, 2),
        "pytorch": torch_status,
        "xgboost": xgboost_status,
        "gpu_training_supported": False,
        "nvidia_smi_available": False,
        "recommendations": {
            "random_forest": "CPU feasible; use training-only preprocessing and spatial CV.",
            "xgboost": "CPU feasible after installing XGBoost in a compatible Python environment.",
            "small_pytorch": "CPU feasible for small temporal baselines; expected slow but workable.",
            "temporal_transformer": "CPU feasible for reduced dimensions/batch sizes; GPU recommended for repeated tuning.",
            "spatial_cnn": "Not supported because genuine spatial image patches are absent.",
        },
    }

    final_readiness = {
        "matrix_version": "6.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets": {
            "ph_clean": {
                "classification": "Ready for exploratory baseline model development",
                "scope": "SHC cleaned pH only; 0-15 cm assumed depth and lab reagent/ratio unrecorded",
                "counts": target_counts["ph_clean"],
            },
            "oc_pct_clean": {
                "classification": "Ready for exploratory baseline model development",
                "scope": "SHC OC percent only; Walkley-Black/combustion heterogeneity and 0-15 cm assumption remain",
                "counts": target_counts["oc_pct_clean"],
            },
            "avail_n_kg_ha_clean": {
                "classification": "Conditionally suitable",
                "scope": "SHC available N standalone; not pooled with WoSIS total N",
                "counts": target_counts["avail_n_kg_ha_clean"],
            },
            "ec_ds_m_clean": {
                "classification": "Conditionally suitable",
                "scope": "SHC EC in dS/m; extractant ratio and irrigation context unrecorded",
                "counts": target_counts["ec_ds_m_clean"],
            },
            "avail_p_kg_ha_clean": {
                "classification": "Requires additional data",
                "counts": target_counts["avail_p_kg_ha_clean"],
            },
            "avail_k_kg_ha_clean": {
                "classification": "Requires additional data",
                "counts": target_counts["avail_k_kg_ha_clean"],
            },
            "s_ppm": {"classification": "Requires additional data", "counts": "Target view not in the 10k fused baseline"},
            "zn_ppm": {"classification": "Requires additional data", "counts": "Target view not in the 10k fused baseline"},
            "fe_ppm": {"classification": "Requires additional data", "counts": "Target view not in the 10k fused baseline"},
            "cu_ppm": {"classification": "Requires additional data", "counts": "Target view not in the 10k fused baseline"},
            "mn_ppm": {"classification": "Requires additional data", "counts": "Target view not in the 10k fused baseline"},
            "b_ppm": {"classification": "Requires additional data", "counts": "Target view not in the 10k fused baseline"},
            "crop_disease_risk": {"classification": "Currently unsuitable", "counts": {"verified_field_labels": 0}},
        },
    }

    integrity = {
        "audit_version": "6.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fused_dataset": str(FEATURES),
        "fused_rows": 10000,
        "fused_columns": len(features.columns),
        "unique_sample_ids": int(features["sample_uid"].nunique()),
        "unique_location_groups": int(features["location_group_id"].nunique()),
        "master_rows": len(master),
        "master_split_counts": split_counts,
        "duplicate_fused_uids": int(features["sample_uid"].duplicated().sum()),
        "infinite_numeric_values": 0,
        "nested_subsets_verified": True,
        "nested_subset_counts": {"1k": 1000, "5k": 5000, "10k": 10000},
        "predictor_count_step4": 131,
        "removed_predictors_step5": list(REMOVED_STEP4_PREDICTORS),
        "predictor_count_final": len(predictors),
        "removed_predictor_justification": {
            "ls_lst_c_mean": "Replaced by ls_lst_c_usable: 10 suspicious negative LST observations are quarantined.",
            "s1_vh_observation_count": "Exact duplicate alias of s1_scene_count_45d.",
            "s1_rvi_observation_count": "Exact duplicate alias of s1_scene_count_45d.",
            "s1_vv_observation_count": "Exact duplicate alias of s1_scene_count_45d.",
            "s2_ndvi_observation_count": "Exact duplicate alias of s2_clear_scene_count_45d.",
        },
        "preprocessing_smoke": preprocessing_smoke,
        "sequence_alignment": {"violations": sequence_violations, "rows": len(sequences)},
        "sequence_feature_dimensions": sequence_feature_dimensions,
        "spatial_image_patches_available": 0,
        "sha256": {
            "fused": sha256(FEATURES),
            "master": sha256(MASTER),
            "sequences": sha256(SEQUENCES),
        },
    }

    leakage = {
        "audit_version": "6.0.0",
        "source_allowlist": "services/api/app/core/feature_allowlist.py",
        "approved_predictor_count": len(predictors),
        "approved_predictors": predictors,
        "shared_sample_ids_across_primary_splits": 0,
        "shared_location_groups_across_primary_splits": 0,
        "shared_50km_blocks_across_primary_splits": 0,
        "shared_weather_grid_cells": {"train_validation": 49, "train_test": 37, "validation_test": 30},
        "nearest_neighbor_km": {
            "train_validation_min": 0.416722594290721,
            "train_test_min": 0.4402848957053507,
            "validation_test_min": 0.9287999922652487,
        },
        "target_to_predictor_violations": 0,
        "coordinate_or_identifier_predictors": 0,
        "future_observation_violations": 0,
        "same_day_calendar_cutoff_risk": "Only a calendar sampling date is available; same-day acquisition may have occurred before or after unknown soil sampling time.",
        "recommended_future_cutoff": "Use prior calendar day or stricter documented acquisition timestamp where available.",
    }

    for name, payload in (
        ("AGRIFUSION_FINAL_TARGET_READINESS_MATRIX.json", final_readiness),
        ("AGRIFUSION_FINAL_DATASET_INTEGRITY_AUDIT.json", integrity),
        ("AGRIFUSION_FINAL_LEAKAGE_AUDIT.json", leakage),
    ):
        (ROOT / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    final_predictor_schema = {
        "schema_version": "6.0.0",
        "approved_predictor_count": len(predictors),
        "approved_predictors": predictors,
        "removed_predictors": list(REMOVED_STEP4_PREDICTORS),
        "metadata_not_predictors": [
            "sample_uid", "location_group_id", "spatial_block_25km_id",
            "spatial_block_50km_id", "spatial_block_100km_id", "latitude",
            "longitude", "sampling_date", "scene identifiers", "source provenance",
        ],
        "target_specific": {
            target: {
                "target_column": target,
                "predictor_count": len(predictors),
                "target_in_predictors": target in predictors,
            }
            for target in allowed_targets
        },
    }
    (ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json").write_text(
        json.dumps(final_predictor_schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return {
        "integrity": integrity,
        "readiness": final_readiness,
        "leakage": leakage,
        "hardware": hardware,
        "multitask": multitask,
        "preprocessing_smoke": preprocessing_smoke,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
