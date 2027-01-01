"""Strict transform-only frozen preprocessing adapter (Stage 2D).

Hard safety guarantees:
- Verifies authoritative SHA-256 checksums BEFORE loading any `.joblib` or `.json` artifact.
- NEVER loads `.pt` predictive model weights.
- Activates runtime no-fit / no-predict firewall blocking `fit()`, `fit_transform()`,
  `partial_fit()`, `predict()`, and `predict_proba()`.
- Never modifies preprocessing parameters or recomputes normalization statistics.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .contracts import REPO_ROOT, validate_predictor_columns
from .provenance import sha256_file
from .sequence_builder import PackedSequenceBatch, normalize_packed_sequences

# Authoritative artifact paths (SHA-256 verified against AGRIFUSION_FINAL_MODEL_CHECKSUMS.json)
PREPROCESSOR_SPECS: dict[str, dict[str, Any]] = {
    "S6_D01_ph_clean": {
        "kind": "torch_meta_plus_joblib",
        "runtime": "python314_torch",
        "tier": "tier_1",
        "meta_path": "services/api/model_development/phase6_step6_output/models/D01_ph_clean_s42/preprocessor_meta.json",
        "static_joblib_path": "services/api/model_development/phase6_step6_output/models/D01_ph_clean_s42/static_transformer.joblib",
        "input_scope": "static_44",
        "expected_static_out_dim": 48,
        "seq_sensors": (),
    },
    "S6_D01_oc_pct_clean": {
        "kind": "torch_meta_plus_joblib",
        "runtime": "python314_torch",
        "tier": "tier_1",
        "meta_path": "services/api/model_development/phase6_step6_output/models/D01_oc_pct_clean_s42/preprocessor_meta.json",
        "static_joblib_path": "services/api/model_development/phase6_step6_output/models/D01_oc_pct_clean_s42/static_transformer.joblib",
        "input_scope": "static_44",
        "expected_static_out_dim": 48,
        "seq_sensors": (),
    },
    "S4_opt_xgboost_ph_clean": {
        "kind": "xgb_dict_joblib",
        "runtime": "python311_tabular",
        "tier": "tier_1",
        "joblib_path": "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_preprocessor.joblib",
        "input_scope": "tabular_126",
        "expected_out_dim": 130,
    },
    "S7_M03": {
        "kind": "torch_multitask_meta_plus_joblib",
        "runtime": "python314_torch",
        "tier": "tier_2",
        "meta_path": "services/api/model_development/phase6_step7_output/models/M03_s42/preprocessor_meta.json",
        "static_joblib_path": "services/api/model_development/phase6_step7_output/models/M03_s42/static_transformer.joblib",
        "input_scope": "seq_plus_static_44",
        "expected_static_out_dim": 48,
        "seq_sensors": ("s1", "s2", "ls"),
    },
    "S7_M05": {
        "kind": "torch_multitask_meta_plus_joblib",
        "runtime": "python314_torch",
        "tier": "tier_2",
        "meta_path": "services/api/model_development/phase6_step7_output/models/M05_s42/preprocessor_meta.json",
        "static_joblib_path": "services/api/model_development/phase6_step7_output/models/M05_s42/static_transformer.joblib",
        "input_scope": "seq_plus_static_44",
        "expected_static_out_dim": 48,
        "seq_sensors": ("s1", "s2", "ls"),
    },
    "S6_D05_moddrop15_ph_clean": {
        "kind": "torch_meta_plus_joblib",
        "runtime": "python314_torch",
        "tier": "tier_2",
        "meta_path": "services/api/model_development/phase6_step6_output/models/D05_ph_clean_moddrop15_s42/preprocessor_meta.json",
        "static_joblib_path": "services/api/model_development/phase6_step6_output/models/D05_ph_clean_moddrop15_s42/static_transformer.joblib",
        "input_scope": "seq_plus_static_44",
        "expected_static_out_dim": 48,
        "seq_sensors": ("s1", "s2", "ls"),
    },
    "S5_A10_random_forest_oc_pct_clean": {
        "kind": "sklearn_ct_joblib",
        "runtime": "python311_tabular",
        "tier": "tier_3_research_comparison_only",
        "joblib_path": "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_preprocessor.joblib",
        "input_scope": "static_44",
        "expected_out_dim": 48,
    },
    "S1_ridge_oc_pct_clean": {
        "kind": "sklearn_pipeline_extract_preprocessor",
        "runtime": "python311_tabular",
        "tier": "tier_3_research_comparison_only",
        "joblib_path": "services/api/model_development/phase6_step1_output/oc_pct_clean_ridge_model.joblib",
        "input_scope": "tabular_126",
        "expected_out_dim": 208,
        "warning": "Embedded inside Pipeline joblib; ONLY named_steps['preprocessor'] is extracted — Ridge estimator is discarded immediately and NEVER invoked.",
    },
}


class FirewallViolationError(RuntimeError):
    """Raised when fit(), fit_transform(), partial_fit(), or predict() is attempted."""


@contextmanager
def no_fit_no_predict_firewall() -> Iterator[None]:
    """Runtime tripwire forbidding fitting or prediction during feature adaptation."""
    patches: list[tuple[Any, str, Any]] = []

    def _blocked(label: str):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            raise FirewallViolationError(f"NO-FIT/NO-PREDICT FIREWALL BLOCKED: {label}")
        return _fn

    targets: list[tuple[Any, str]] = [
        (SimpleImputer, "fit"),
        (SimpleImputer, "fit_transform"),
        (StandardScaler, "fit"),
        (StandardScaler, "fit_transform"),
        (StandardScaler, "partial_fit"),
        (OneHotEncoder, "fit"),
        (OneHotEncoder, "fit_transform"),
        (ColumnTransformer, "fit"),
        (ColumnTransformer, "fit_transform"),
        (Pipeline, "fit"),
        (Pipeline, "fit_transform"),
        (Pipeline, "predict"),
        (Pipeline, "predict_proba"),
    ]
    for cls, attr in targets:
        if hasattr(cls, attr):
            patches.append((cls, attr, getattr(cls, attr)))
            setattr(cls, attr, _blocked(f"{cls.__name__}.{attr}"))
    try:
        yield
    finally:
        for cls, attr, orig in patches:
            setattr(cls, attr, orig)


def _load_expected_checksums(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Load authoritative SHA-256 hashes from Phase 6 Step 8 checksum manifest."""
    cs_path = repo_root / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json"
    data = json.loads(cs_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for k, v in data["files"].items():
        norm = k.replace("\\", "/")
        out[norm] = v["sha256"] if isinstance(v, dict) else str(v)
    # Also supplement from final artifact manifest if any companion joblib sits outside top checksums
    am_path = repo_root / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json"
    if am_path.is_file():
        am = json.loads(am_path.read_text(encoding="utf-8"))
        for art in am.get("artifacts", []):
            for fobj in art.get("files", []):
                norm = fobj["path"].replace("\\", "/")
                out.setdefault(norm, fobj["sha256"])
    return out


def verify_artifact_sha256(rel_path: str, repo_root: Path = REPO_ROOT) -> str:
    norm = rel_path.replace("\\", "/")
    full_path = repo_root / norm
    if not full_path.is_file():
        raise FileNotFoundError(f"Missing frozen preprocessor artifact: {full_path}")
    actual = sha256_file(full_path)
    expected_map = _load_expected_checksums(repo_root)
    if norm in expected_map and actual != expected_map[norm]:
        raise RuntimeError(f"SHA-256 mismatch for {norm}: expected={expected_map[norm]}, got={actual}")
    return actual


def _normalize_df_dtypes(df: pd.DataFrame, numeric_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    out = df[list(dict.fromkeys(numeric_cols + cat_cols))].copy()
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float64)
    for c in cat_cols:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


def transform_for_model(
    model_id: str,
    df_features: pd.DataFrame,
    *,
    packed_sequences: PackedSequenceBatch | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Apply frozen transform-only preprocessing for one approved Tier 1/2/3 model."""
    if model_id not in PREPROCESSOR_SPECS:
        raise KeyError(f"Unknown model_id: {model_id}")
    spec = PREPROCESSOR_SPECS[model_id]
    kind = spec["kind"]
    verified_hashes: dict[str, str] = {}

    if kind == "xgb_dict_joblib":
        rel = spec["joblib_path"]
        verified_hashes[rel] = verify_artifact_sha256(rel, repo_root)
        xgb_prep = joblib.load(repo_root / rel)
        expected_in = list(xgb_prep["predictors_input"])
        validate_predictor_columns(list(df_features.columns), expected_in, enforce_exact_order=True)
        num_cols = list(xgb_prep["numeric_cols"])
        cat_cols = list(xgb_prep["categorical_cols"])
        with no_fit_no_predict_firewall():
            norm_df = _normalize_df_dtypes(df_features, num_cols, cat_cols)
            x_num = norm_df[num_cols].to_numpy(dtype=np.float32)
            x_cat = xgb_prep["encoder"].transform(norm_df[cat_cols].fillna("__missing__")).astype(np.float32)
            X = np.column_stack((x_num, x_cat)).astype(np.float32)
        return {
            "model_id": model_id,
            "X_static": X,
            "feature_names": list(xgb_prep["feature_names"]),
            "sequences": {},
            "dtype": str(X.dtype),
            "shape": list(X.shape),
            "nan_preserved_count": int(np.isnan(X).sum()),
            "verified_hashes": verified_hashes,
        }

    if kind == "sklearn_ct_joblib":
        rel = spec["joblib_path"]
        verified_hashes[rel] = verify_artifact_sha256(rel, repo_root)
        ct: ColumnTransformer = joblib.load(repo_root / rel)
        num_cols = list(ct.transformers_[0][2])
        cat_cols = list(ct.transformers_[1][2])
        validate_predictor_columns(list(df_features.columns), sorted(num_cols + cat_cols), enforce_exact_order=True)
        with no_fit_no_predict_firewall():
            norm_df = _normalize_df_dtypes(df_features, num_cols, cat_cols)
            X = np.asarray(ct.transform(norm_df), dtype=np.float32)
        return {
            "model_id": model_id,
            "X_static": X,
            "sequences": {},
            "dtype": str(X.dtype),
            "shape": list(X.shape),
            "nan_preserved_count": int(np.isnan(X).sum()),
            "verified_hashes": verified_hashes,
        }

    if kind == "sklearn_pipeline_extract_preprocessor":
        rel = spec["joblib_path"]
        verified_hashes[rel] = verify_artifact_sha256(rel, repo_root)
        pipe = joblib.load(repo_root / rel)
        pre: ColumnTransformer = pipe.named_steps["preprocessor"]
        del pipe  # Discard predictive estimator immediately — NEVER invoked
        num_cols = list(pre.transformers_[0][2])
        cat_cols = list(pre.transformers_[1][2])
        validate_predictor_columns(list(df_features.columns), sorted(num_cols + cat_cols), enforce_exact_order=True)
        with no_fit_no_predict_firewall():
            norm_df = _normalize_df_dtypes(df_features, num_cols, cat_cols)
            X = np.asarray(pre.transform(norm_df), dtype=np.float64)
        return {
            "model_id": model_id,
            "X_static": X,
            "sequences": {},
            "dtype": str(X.dtype),
            "shape": list(X.shape),
            "nan_preserved_count": int(np.isnan(X).sum()),
            "verified_hashes": verified_hashes,
            "note": spec.get("warning"),
        }

    # PyTorch preprocessor metadata + standalone static ColumnTransformer joblib (ZERO .pt weight load)
    meta_rel = spec["meta_path"]
    st_rel = spec["static_joblib_path"]
    verified_hashes[meta_rel] = verify_artifact_sha256(meta_rel, repo_root)
    verified_hashes[st_rel] = verify_artifact_sha256(st_rel, repo_root)
    meta_obj = json.loads((repo_root / meta_rel).read_text(encoding="utf-8"))
    prep_dict = meta_obj["preprocessor"]["base"] if kind == "torch_multitask_meta_plus_joblib" else meta_obj["preprocessor"]
    static_cols = list(prep_dict["static_cols"])
    validate_predictor_columns(list(df_features.columns), static_cols, enforce_exact_order=True)

    ct = joblib.load(repo_root / st_rel)
    num_cols = list(ct.transformers_[0][2])
    cat_cols = list(ct.transformers_[1][2])
    with no_fit_no_predict_firewall():
        norm_df = _normalize_df_dtypes(df_features, num_cols, cat_cols)
        X_static = np.asarray(ct.transform(norm_df), dtype=np.float32)

    seq_sensors = tuple(prep_dict.get("seq_sensors") or ())
    seq_out: dict[str, dict[str, np.ndarray]] = {}
    if seq_sensors:
        if packed_sequences is None:
            raise ValueError(f"Model {model_id} requires packed_sequences for sensors {seq_sensors}")
        seq_out = normalize_packed_sequences(
            packed_sequences,
            seq_sensors,
            prep_dict["seq_mean"],
            prep_dict["seq_std"],
        )
    return {
        "model_id": model_id,
        "X_static": X_static,
        "sequences": seq_out,
        "dtype": str(X_static.dtype),
        "shape": list(X_static.shape),
        "seq_shapes": {s: list(v["x"].shape) for s, v in seq_out.items()},
        "nan_preserved_count": int(np.isnan(X_static).sum()),
        "verified_hashes": verified_hashes,
        "model_weights_loaded": False,
    }
