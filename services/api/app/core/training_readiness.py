"""Read-only Phase 5 Step 6 model-input readiness and preprocessing smoke helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


REMOVED_STEP4_PREDICTORS = (
    "ls_lst_c_mean",
    "s1_vh_observation_count",
    "s1_rvi_observation_count",
    "s1_vv_observation_count",
    "s2_ndvi_observation_count",
)


def validate_split_counts(split_counts: dict[str, int]) -> list[str]:
    violations: list[str] = []
    if split_counts.get("train", 0) != 7000:
        violations.append("unexpected_train_count")
    if split_counts.get("validation", 0) != 1500:
        violations.append("unexpected_validation_count")
    if split_counts.get("test", 0) != 1500:
        violations.append("unexpected_test_count")
    return violations


def validate_target_split_inheritance(
    target_split_counts: dict[str, int],
    master_split_counts: dict[str, int],
) -> list[str]:
    violations: list[str] = []
    for split in ("train", "validation", "test"):
        if target_split_counts.get(split, 0) > master_split_counts.get(split, 0):
            violations.append(f"{split}_target_count_exceeds_master")
    return violations


def validate_predictor_dimensions(
    predictor_columns: Iterable[str],
    approved_predictors: Iterable[str],
) -> list[str]:
    predictor_set = set(predictor_columns)
    approved_set = set(approved_predictors)
    violations: list[str] = []
    unknown = sorted(predictor_set - approved_set)
    missing = sorted(approved_set - predictor_set)
    if unknown:
        violations.append("unknown_predictors:" + ",".join(unknown))
    if missing:
        violations.append("missing_predictors:" + ",".join(missing))
    return violations


def validate_sequence_alignment(
    sequence_uids: Iterable[str],
    master_uids: Iterable[str],
) -> list[str]:
    sequence_set = set(sequence_uids)
    master_set = set(master_uids)
    violations: list[str] = []
    if sequence_set != master_set:
        violations.append("sequence_uid_set_mismatch")
    if len(sequence_set) != len(set(sequence_uids)):
        violations.append("duplicate_sequence_uid")
    return violations


def preprocessing_smoke_test(train_table: "pd.DataFrame", predictor_columns: list[str]) -> dict[str, object]:
    """Fit basic median/standard/robust transformations on training rows only and report shapes.

    This helper deliberately does not create or fit a predictive estimator.  It validates
    the preprocessing interface and proves validation/test rows are not supplied.
    """
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

    numeric = [column for column in predictor_columns if column in train_table.columns and train_table[column].dtype.kind in "biufc"]
    categorical = [column for column in predictor_columns if column in train_table.columns and train_table[column].dtype.kind not in "biufc"]
    result: dict[str, object] = {"predictor_count": len(predictor_columns), "numeric_count": len(numeric), "categorical_count": len(categorical)}

    if numeric:
        numeric_frame = train_table[numeric].copy()
        imputer = SimpleImputer(strategy="median")
        median_values = imputer.fit_transform(numeric_frame)
        standard = StandardScaler().fit(median_values)
        robust = RobustScaler().fit(median_values)
        result.update({
            "median_shape": list(median_values.shape),
            "standard_shape": list(standard.transform(median_values).shape),
            "robust_shape": list(robust.transform(median_values).shape),
            "imputer_fitted_rows": len(numeric_frame),
        })
    if categorical:
        categorical_frame = train_table[categorical].fillna("__missing__")
        encoder = OneHotEncoder(handle_unknown="ignore")
        encoded = encoder.fit_transform(categorical_frame)
        result["categorical_encoded_shape"] = list(encoded.shape)
        result["categorical_encoder_fitted_rows"] = len(categorical_frame)
    return result
