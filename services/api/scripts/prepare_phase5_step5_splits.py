"""Prepare reproducible Phase 5 Step 5 spatial splits and target/sequence views."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    import pandas as pd

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.dataset_splits import (  # noqa: E402
    assign_cv_folds,
    assign_spatial_blocks,
    master_split_config,
    temporal_holdout_cutoff,
    validate_primary_split,
)
from app.core.feature_allowlist import (  # noqa: E402
    STEP3_DERIVED_PREDICTORS,
    STEP3_LANDSAT_PREDICTORS,
    STEP3_S1_PREDICTORS,
    STEP3_S2_PREDICTORS,
    STEP3_WEATHER_PREDICTORS,
    TERRAIN_PREDICTORS,
)


ROOT = Path(r"C:\OpenFarm\OpenFarm")
SOURCE_FEATURES = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
SOURCE_SEQUENCES = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_transformer_sequences_10000_v1.0.0.parquet"
OUTPUT = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0"
SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_xyz(coordinates: np.ndarray) -> np.ndarray:
    lat = np.radians(coordinates[:, 0])
    lon = np.radians(coordinates[:, 1])
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def nearest_neighbor_audit(df: "pd.DataFrame", first: str, second: str) -> dict[str, object]:

    first_df = df[df["primary_split"] == first][["latitude", "longitude"]]
    second_df = df[df["primary_split"] == second][["latitude", "longitude"]]
    if first_df.empty or second_df.empty:
        return {"minimum_km": None, "median_km": None, "near_100m_records": 0}
    first_xyz = unit_xyz(first_df.to_numpy(dtype=float))
    second_xyz = unit_xyz(second_df.to_numpy(dtype=float))
    first_tree = cKDTree(first_xyz)
    second_tree = cKDTree(second_xyz)
    chord_first = first_tree.query(second_xyz, k=1)[0]
    chord_second = second_tree.query(first_xyz, k=1)[0]
    distances = np.concatenate((chord_first, chord_second))
    kilometres = 2.0 * 6371.0088 * np.arcsin(np.clip(distances / 2.0, 0.0, 1.0))
    return {
        "minimum_km": float(kilometres.min()),
        "q25_km": float(np.quantile(kilometres, 0.25)),
        "median_km": float(np.median(kilometres)),
        "q75_km": float(np.quantile(kilometres, 0.75)),
        "near_30m_records": int((kilometres <= 0.030).sum()),
        "near_100m_records": int((kilometres <= 0.100).sum()),
        "near_500m_records": int((kilometres <= 0.500).sum()),
        "near_1km_records": int((kilometres <= 1.000).sum()),
    }


def main() -> dict[str, object]:
    import pandas as pd

    OUTPUT.mkdir(parents=True, exist_ok=True)
    df = pq.read_table(SOURCE_FEATURES).to_pandas()
    sequences = pq.read_table(SOURCE_SEQUENCES).to_pandas()

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:7755", always_xy=True)
    east, north = transformer.transform(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    for size in (25, 50, 100):
        metres = size * 1000
        column = f"spatial_block_{size}km_id"
        prefix = f"ind7755_{size}km"
        df[column] = [
            f"{prefix}_{int(x // metres)}_{int(y // metres)}"
            for x, y in zip(east, north)
        ]

    block_evaluation: dict[str, object] = {}
    assignment_by_size: dict[int, dict[str, str]] = {}
    for size in (25, 50, 100):
        column = f"spatial_block_{size}km_id"
        counts = df[column].value_counts().to_dict()
        states = df.groupby(column)["state_name"].apply(lambda values: values.value_counts().to_dict()).to_dict()
        assignment = assign_spatial_blocks(counts, states, seed=SEED)
        assignment_by_size[size] = assignment
        block_evaluation[str(size)] = {
            name: {
                "blocks": sum(value == name for value in assignment.values()),
                "records": sum(count for block, count in counts.items() if assignment[block] == name),
            }
            for name in ("train", "validation", "test")
        }

    assignment = assignment_by_size[50]
    df["primary_split"] = df["spatial_block_50km_id"].map(assignment)
    if df["primary_split"].isna().any():
        raise RuntimeError("Every 50 km block must receive a primary split")

    train_blocks = sorted(df.loc[df["primary_split"] == "train", "spatial_block_50km_id"].unique())
    train_counts = df[df["primary_split"] == "train"]["spatial_block_50km_id"].value_counts().to_dict()
    cv_assignment = assign_cv_folds(train_blocks, train_counts, seed=SEED, n_folds=5)
    df["cv_fold"] = df["spatial_block_50km_id"].map(cv_assignment)
    df.loc[df["primary_split"] != "train", "cv_fold"] = pd.NA

    cutoff = temporal_holdout_cutoff(df["sample_date"].astype(str).tolist(), 0.15)
    df["temporal_holdout"] = df["sample_date"].astype(str) >= cutoff
    df["combined_spatial_temporal_holdout"] = df["primary_split"].eq("test") & df["temporal_holdout"]

    regional_regions = ["Western Himalayas", "Island Humid Tropics"]
    df["regional_holdout_agroclimatic"] = df["agroclimatic_region"].isin(regional_regions)

    allowlisted = sorted(set(
        STEP3_S1_PREDICTORS
        + STEP3_S2_PREDICTORS
        + STEP3_LANDSAT_PREDICTORS
        + STEP3_WEATHER_PREDICTORS
        + tuple(TERRAIN_PREDICTORS)
        + STEP3_DERIVED_PREDICTORS
    ))
    duplicate_or_unusable = {
        "ls_lst_c_mean",
        "s1_vh_observation_count",
        "s1_rvi_observation_count",
        "s1_vv_observation_count",
        "s2_ndvi_observation_count",
    }
    predictors = [column for column in allowlisted if column not in duplicate_or_unusable and column in df.columns]

    metadata = [
        "sample_uid",
        "location_group_id",
        "spatial_block_25km_id",
        "spatial_block_50km_id",
        "spatial_block_100km_id",
        "latitude",
        "longitude",
        "state_name",
        "district_name",
        "agroclimatic_region",
        "sample_date",
        "primary_split",
        "cv_fold",
        "completeness_tier",
        "ls_lst_c_quality_flag",
    ]

    master_columns = metadata + [
        "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
        "avail_n_kg_ha_clean", "ec_ds_m_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
        "temporal_holdout", "combined_spatial_temporal_holdout", "regional_holdout_agroclimatic",
        "mod_sentinel1_sar", "mod_sentinel2_optical", "mod_landsat_c2_l2",
        "mod_weather_windows", "mod_terrain_dem",
    ]
    master = df[master_columns].copy()
    master_path = OUTPUT / "AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
    pq.write_table(pa.Table.from_pandas(master, preserve_index=False), master_path, compression="zstd")

    partition_paths: dict[str, Path] = {}
    distribution: dict[str, object] = {}
    for split in ("train", "validation", "test"):
        partition = df[df["primary_split"] == split].copy()
        path = OUTPUT / f"agrifusion_{split}_10000_v1.0.0.parquet"
        pq.write_table(pa.Table.from_pandas(partition, preserve_index=False), path, compression="zstd")
        partition_paths[split] = path
        distribution[split] = {
            "records": len(partition),
            "unique_locations": int(partition["location_group_id"].nunique()),
            "blocks25": int(partition["spatial_block_25km_id"].nunique()),
            "blocks50": int(partition["spatial_block_50km_id"].nunique()),
            "blocks100": int(partition["spatial_block_100km_id"].nunique()),
            "states": int(partition["state_name"].nunique()),
            "districts": int(partition["district_name"].nunique()),
            "date_min": str(partition["sample_date"].min()),
            "date_max": str(partition["sample_date"].max()),
            "complete": int(partition["completeness_tier"].eq("complete_all_5").sum()),
            "partial": int(partition["completeness_tier"].eq("partial").sum()),
        }

    targets = {
        "ph_clean": "soil pH",
        "oc_pct_clean": "soil organic carbon",
        "avail_n_kg_ha_clean": "available nitrogen",
        "ec_ds_m_clean": "electrical conductivity",
        "avail_p_kg_ha_clean": "available phosphorus",
        "avail_k_kg_ha_clean": "available potassium",
    }
    target_counts: dict[str, object] = {}
    target_paths: dict[str, Path] = {}
    for target, label in targets.items():
        view = df[df[target].notna()].copy()
        target_df = view[metadata + [target] + predictors].copy()
        path = OUTPUT / f"agrifusion_{target}_baseline_splits_10000_v1.0.0.parquet"
        pq.write_table(pa.Table.from_pandas(target_df, preserve_index=False), path, compression="zstd")
        target_paths[target] = path
        split_counts = {
            split: int((target_df["primary_split"] == split).sum())
            for split in ("train", "validation", "test")
        }
        target_counts[target] = {
            "label": label,
            "eligible": len(target_df),
            "primary_split_counts": split_counts,
            "states": int(target_df["state_name"].nunique()),
            "blocks50": int(target_df["spatial_block_50km_id"].nunique()),
            "complete": int(target_df["completeness_tier"].eq("complete_all_5").sum()),
            "partial": int(target_df["completeness_tier"].eq("partial").sum()),
        }

    sequence_view = sequences.merge(
        df[[
            "sample_uid", "primary_split", "cv_fold", "temporal_holdout",
            "combined_spatial_temporal_holdout", "regional_holdout_agroclimatic",
            "location_group_id", "spatial_block_50km_id",
        ]],
        on="sample_uid",
        how="left",
        validate="one_to_one",
    )
    sequence_path = OUTPUT / "agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
    pq.write_table(pa.Table.from_pandas(sequence_view, preserve_index=False), sequence_path, compression="zstd")

    leakage_violations = validate_primary_split(
        df["sample_uid"].astype(str).tolist(),
        df["location_group_id"].astype(str).tolist(),
        df["spatial_block_50km_id"].astype(str).tolist(),
        df["primary_split"].astype(str).tolist(),
    )
    nearest_neighbors = {
        "train_to_validation": nearest_neighbor_audit(df, "train", "validation"),
        "train_to_test": nearest_neighbor_audit(df, "train", "test"),
        "validation_to_test": nearest_neighbor_audit(df, "validation", "test"),
    }
    shared_weather: dict[str, int] = {}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        first_cells = set(df.loc[df["primary_split"] == first, "wx_grid_key"].dropna())
        second_cells = set(df.loc[df["primary_split"] == second, "wx_grid_key"].dropna())
        shared_weather[f"{first}_to_{second}"] = len(first_cells & second_cells)

    cv_coverage: dict[str, object] = {}
    for fold in range(5):
        cv_coverage[str(fold)] = {
            "blocks": int(df.loc[df["cv_fold"] == fold, "spatial_block_50km_id"].nunique()),
            "records": int((df["cv_fold"] == fold).sum()),
        }

    spatial_config = {
        "version": "1.0.0",
        "primary_seed": SEED,
        "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "block_sizes_km": [25, 50, 100],
        "selected_block_size_km": 50,
        "projected_crs": "EPSG:7755",
        "assignment": "whole-block seeded greedy record/state balance with deterministic swaps",
        "no_row_random_split": True,
        "block_evaluation": block_evaluation,
        "boundary_policy": {
            "minimum_exclusion_buffer_km": 0.0,
            "reason": "No record exclusions were applied in the primary partition. 50 km block isolation and all-neighbourhood distances are reported separately.",
        },
    }
    (OUTPUT / "AGRIFUSION_SPATIAL_SPLIT_CONFIG.json").write_text(
        json.dumps(spatial_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    preprocessing = {
        "version": "1.0.0",
        "seed": SEED,
        "fit_scope": "primary train split only",
        "cross_validation_fit_scope": "training rows within each CV fold only",
        "held_out_data_never_used": True,
        "missing_values": {
            "preserve_null": True,
            "median_imputation": {"enabled": True, "fit_scope": "training only"},
            "missingness_indicators": {"enabled": True},
        },
        "scaling": {
            "standard": {"enabled": True, "fit_scope": "training only"},
            "robust": {"enabled": True, "fit_scope": "training only", "use_for": "outlier-sensitive continuous features"},
        },
        "categorical": {"ter_landform_class": {"method": "one_hot", "unknown_category": "ignore", "fit_scope": "training only"}},
        "constant_features": {"method": "remove_training_zero_variance", "fit_scope": "training only"},
        "feature_selection": {"method": "training-fold-only", "allowed": True, "complete_dataset_fitting": False},
        "target_transform": {"method": "model-specific and training-target-only", "no_test_statistics": True},
        "model_configs": {
            "random_forest": {"imputation": True, "missingness_indicators": True, "scaling": "not required"},
            "xgboost": {"native_missing_support": True, "optional_median_imputation": True, "scaling": "not required"},
            "temporal_transformer": {"padding_mask": True, "sensor_availability_mask": True, "time_offsets": True, "scaling": "training-only"},
            "cnn_or_transformer_cnn": {"ready": False, "reason": "No genuine spatial image patches are available"},
        },
    }
    (OUTPUT / "AGRIFUSION_PREPROCESSING_CONFIG.json").write_text(
        json.dumps(preprocessing, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    cross_validation = {
        "version": "1.0.0",
        "n_splits": 5,
        "seed": SEED,
        "partition": "train split only",
        "group_column": "spatial_block_50km_id",
        "secondary_group_column": "location_group_id",
        "folds": cv_coverage,
        "preprocessing": "fit independently inside every fold training partition",
        "heldout_validation_and_test_not_used": True,
    }
    (OUTPUT / "AGRIFUSION_CROSS_VALIDATION_CONFIG.json").write_text(
        json.dumps(cross_validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    target_manifest = {
        "version": "1.0.0",
        "master_split_manifest": str(master_path),
        "predictor_count": len(predictors),
        "predictors": predictors,
        "targets": {},
    }
    for target, label in targets.items():
        target_manifest["targets"][target] = {
            "label": label,
            "eligible": target_counts[target]["eligible"],
            "primary_split_counts": target_counts[target]["primary_split_counts"],
            "predictor_count": len(predictors),
            "path": str(target_paths[target]),
            "target_in_predictors": target in predictors,
            "baseline_approval": target in ("ph_clean", "oc_pct_clean", "avail_n_kg_ha_clean", "ec_ds_m_clean"),
        }
    (OUTPUT / "AGRIFUSION_TARGET_DATASET_MANIFEST.json").write_text(
        json.dumps(target_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    sequence_manifest = {
        "version": "1.0.0",
        "sequence_source": str(SOURCE_SEQUENCES),
        "versioned_sequence_with_splits": str(sequence_path),
        "rows": len(sequence_view),
        "aligned_rows": int(sequence_view["primary_split"].notna().sum()),
        "mismatched_rows": int(sequence_view["primary_split"].isna().sum()),
        "spatial_image_patches_available": 0,
        "future_sequence_items": 0,
        "temporal_cutoff": cutoff,
        "primary_split_counts": {
            split: int((sequence_view["primary_split"] == split).sum())
            for split in ("train", "validation", "test")
        },
    }
    (OUTPUT / "AGRIFUSION_SEQUENCE_SPLIT_MANIFEST.json").write_text(
        json.dumps(sequence_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    manifest = {
        "version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(SOURCE_FEATURES),
        "source_sequence_dataset": str(SOURCE_SEQUENCES),
        "primary_config": master_split_config(),
        "rows": len(df),
        "unique_sample_uids": int(df["sample_uid"].nunique()),
        "unique_location_groups": int(df["location_group_id"].nunique()),
        "block_evaluation": block_evaluation,
        "selected_primary_block": "50km",
        "primary_distribution": distribution,
        "target_counts": target_counts,
        "predictor_count": len(predictors),
        "predictors": predictors,
        "temporal_holdout_cutoff": cutoff,
        "temporal_holdout_records": int(df["temporal_holdout"].sum()),
        "combined_spatial_temporal_records": int(df["combined_spatial_temporal_holdout"].sum()),
        "regional_holdout_agroclimatic": regional_regions,
        "regional_holdout_records": int(df["regional_holdout_agroclimatic"].sum()),
        "nearest_neighbor_audit": nearest_neighbors,
        "shared_weather_grid_counts": shared_weather,
        "leakage_validation_violations": leakage_violations,
        "cv_fold_coverage": cv_coverage,
        "sequence_rows": len(sequence_view),
        "sequence_split_rows": int(sequence_view["primary_split"].notna().sum()),
        "spatial_image_patches_available": 0,
        "prohibited_predictors_present": sorted(set(predictors) & {
            "latitude", "longitude", "sample_uid", "location_group_id",
            "spatial_block_25km_id", "spatial_block_50km_id", "spatial_block_100km_id",
            "ph_clean", "oc_pct_clean", "avail_n_kg_ha_clean", "ec_ds_m_clean",
        }),
        "no_models_trained": True,
        "preprocessing_fit_scope": "training partitions only",
    }
    (OUTPUT / "provenance_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    checksums = {
        path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in sorted(OUTPUT.glob("*"))
        if path.is_file()
    }
    checksums.pop("checksums_sha256.json", None)
    (OUTPUT / "checksums_sha256.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest["checksums"] = checksums
    (OUTPUT / "provenance_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
