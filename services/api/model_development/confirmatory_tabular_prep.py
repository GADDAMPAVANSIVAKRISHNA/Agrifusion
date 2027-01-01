"""Phase 7 Step 3: Isolated Python 3.11.9 frozen tabular preprocessing & dev-parity verifier.

Strictly loads frozen preprocessing components ONLY for:
- S4_opt_xgboost_ph_clean (`ph_clean_xgboost_optimized_preprocessor.joblib`)
- S5_A10_random_forest_oc_pct_clean (`A10_oc_pct_clean_random_forest_preprocessor.joblib` + isolated pipeline check)
- S1_ridge_oc_pct_clean (isolated `pipe.named_steps['preprocessor']` from `oc_pct_clean_ridge_model.joblib`)

Hard tripwires forbid ANY `.fit()`, `.fit_transform()`, `.partial_fit()`, `.predict()`, or
`protected/` target access during confirmatory input preparation. Generates ONLY
target-free transformed input matrices and technical parity statistics.
"""

from __future__ import annotations

import hashlib
import json
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from model_development.hyperopt_search import (  # noqa: E402
    load_train_and_validation_partitions,
    transform_with_xgb_preprocessor,
)

PROHIBITED_TARGET_COLS = frozenset({
    "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
    "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
    "ec_ds_m_clean", "s_mg_kg_standardized", "zn_mg_kg_standardized",
    "fe_mg_kg_standardized", "cu_mg_kg_standardized", "mn_mg_kg_standardized",
    "b_mg_kg_standardized", "lab_vec_12_hash",
})


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def confirmatory_no_fit_no_predict_guard() -> Iterator[None]:
    """Runtime tripwire forbidding .fit(), .fit_transform(), .partial_fit(), and .predict()."""
    patches: list[tuple[Any, str, Any]] = []

    def _blocked(label: str):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"CONFIRMATORY ISOLATION VIOLATION: blocked call to {label}")
        return _fn

    targets = [
        (SimpleImputer, "fit"), (SimpleImputer, "fit_transform"),
        (StandardScaler, "fit"), (StandardScaler, "fit_transform"), (StandardScaler, "partial_fit"),
        (OneHotEncoder, "fit"), (OneHotEncoder, "fit_transform"),
        (ColumnTransformer, "fit"), (ColumnTransformer, "fit_transform"),
        (Pipeline, "fit"), (Pipeline, "fit_transform"), (Pipeline, "predict"),
        (RandomForestRegressor, "fit"), (RandomForestRegressor, "predict"),
        (Ridge, "fit"), (Ridge, "predict"),
        (xgb.XGBRegressor, "fit"), (xgb.XGBRegressor, "predict"),
    ]
    for cls, attr in targets:
        if hasattr(cls, attr):
            orig = getattr(cls, attr)
            patches.append((cls, attr, orig))
            setattr(cls, attr, _blocked(f"{cls.__name__}.{attr}"))
    try:
        yield
    finally:
        for cls, attr, orig in patches:
            setattr(cls, attr, orig)


def _normalize_tabular_frame(df: pd.DataFrame, numeric_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Copy approved columns and ensure consistent float64 numeric / object categorical dtypes."""
    cols = [c for c in df.columns if c in set(numeric_cols) | set(cat_cols)]
    out = df[cols].copy()
    for c in numeric_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float64)
    for c in cat_cols:
        if c in out.columns:
            out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


def _apply_ridge_stepwise_reference(pre: ColumnTransformer, df_in: pd.DataFrame) -> np.ndarray:
    """Independently execute Ridge SimpleImputer(add_indicator=True) -> StandardScaler -> OHE."""
    num_pipe = pre.named_transformers_["numeric"]
    cat_pipe = pre.named_transformers_["categorical"]
    num_cols = list(pre.transformers_[0][2])
    cat_cols = list(pre.transformers_[1][2])

    imp_num = num_pipe.named_steps["imputer"]
    scl_num = num_pipe.named_steps["scaler"]
    x_imp = imp_num.transform(df_in[num_cols])
    x_scl = scl_num.transform(x_imp)

    imp_cat = cat_pipe.named_steps["imputer"]
    ohe_cat = cat_pipe.named_steps["onehot"]
    x_cat = ohe_cat.transform(imp_cat.transform(df_in[cat_cols]))
    return np.hstack([x_scl, x_cat]).astype(np.float64)


def run_confirmatory_tabular_prep(out_dir: Path | None = None) -> dict[str, Any]:
    """Execute frozen transform-only tabular preparation & dev parity verification."""
    step3_dir = out_dir or (ROOT / "services/api/model_development/phase7_step3_output")
    prep_dir = step3_dir / "prepared_inputs"
    prep_dir.mkdir(parents=True, exist_ok=True)

    schema_obj = json.loads((ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json").read_text(encoding="utf-8"))
    approved_126: list[str] = list(schema_obj["approved_predictors"])
    mod_map = json.loads((ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json").read_text(encoding="utf-8"))["predictors"]
    static_44: list[str] = [c for c in approved_126 if mod_map[c]["modality"] in {"weather", "terrain"}]
    assert len(approved_126) == 126
    assert len(static_44) == 44

    # 1. Load target-free confirmatory inputs sorted canonically by sample_uid
    tab_raw = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet").to_pandas()
    stat_raw = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_STATIC_44.parquet").to_pandas()
    for name, frame in (("tabular_126", tab_raw), ("static_44", stat_raw)):
        leak = set(frame.columns) & PROHIBITED_TARGET_COLS
        if leak:
            raise RuntimeError(f"Target/hash leakage detected in {name}: {sorted(leak)}")

    tab_df = tab_raw.sort_values("sample_uid").reset_index(drop=True)
    stat_df = stat_raw.sort_values("sample_uid").reset_index(drop=True)
    assert (tab_df["sample_uid"].to_numpy() == stat_df["sample_uid"].to_numpy()).all()
    assert len(tab_df) == 948

    # 2. Load frozen artifacts & isolate preprocessor components strictly BEFORE confirmatory guard
    xgb_prep_path = ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_preprocessor.joblib"
    rf_model_path = ROOT / "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_model.joblib"
    rf_prep_path = ROOT / "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_preprocessor.joblib"
    ridge_model_path = ROOT / "services/api/model_development/phase6_step1_output/oc_pct_clean_ridge_model.joblib"

    xgb_prep: dict[str, Any] = joblib.load(xgb_prep_path)
    rf_prep_standalone: ColumnTransformer = joblib.load(rf_prep_path)
    rf_pipeline: Pipeline = joblib.load(rf_model_path)
    rf_prep_embedded: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    ridge_pipeline: Pipeline = joblib.load(ridge_model_path)
    ridge_prep_embedded: ColumnTransformer = ridge_pipeline.named_steps["preprocessor"]

    # Deterministic 24 authorized dev rows (`validation`, never `test`, never confirmatory) for Section 10 parity
    _, dev_val_ph, _ = load_train_and_validation_partitions("ph_clean")
    _, dev_val_oc, _ = load_train_and_validation_partitions("oc_pct_clean")
    dev_uids = dev_val_ph.sort_values("sample_uid").iloc[:: max(1, len(dev_val_ph) // 24)].head(24)["sample_uid"].tolist()
    dev_ph_24 = dev_val_ph[dev_val_ph["sample_uid"].isin(dev_uids)].sort_values("sample_uid").reset_index(drop=True)
    dev_oc_24 = dev_val_oc[dev_val_oc["sample_uid"].isin(dev_uids)].sort_values("sample_uid").reset_index(drop=True)
    assert len(dev_ph_24) == 24 and len(dev_oc_24) == 24

    # 3. Development-sample preprocessing parity (Section 10) BEFORE activating confirmatory guard
    dev_xgb_orig = transform_with_xgb_preprocessor(xgb_prep, dev_ph_24)
    dev_rf_orig = np.asarray(rf_prep_embedded.transform(_normalize_tabular_frame(dev_oc_24, list(rf_prep_embedded.transformers_[0][2]), list(rf_prep_embedded.transformers_[1][2]))), dtype=np.float64)
    dev_ridge_orig = np.asarray(ridge_prep_embedded.transform(_normalize_tabular_frame(dev_oc_24, list(ridge_prep_embedded.transformers_[0][2]), list(ridge_prep_embedded.transformers_[1][2]))), dtype=np.float64)
    dev_ridge_indep = _apply_ridge_stepwise_reference(ridge_prep_embedded, _normalize_tabular_frame(dev_oc_24, list(ridge_prep_embedded.transformers_[0][2]), list(ridge_prep_embedded.transformers_[1][2])))

    # 4. Run confirmatory frozen transform-only preparation inside strict NO-FIT / NO-PREDICT firewall
    sample_uids = tab_df["sample_uid"].astype(str).tolist()
    results: dict[str, Any] = {
        "schema_version": "7.3.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgb.__version__,
        "sample_count": 948,
        "confirmatory_no_fit_no_predict_guard_active": True,
        "models": {},
        "dev_parity": {},
    }

    with confirmatory_no_fit_no_predict_guard():
        # ── A. S4_opt_xgboost_ph_clean (126 raw -> 130 transformed, native NaN) ──
        assert list(xgb_prep["predictors_input"]) == approved_126
        xgb_num = list(xgb_prep["numeric_cols"])
        xgb_cat = list(xgb_prep["categorical_cols"])
        conf_xgb_in = _normalize_tabular_frame(tab_df, xgb_num, xgb_cat)
        X_conf_xgb = transform_with_xgb_preprocessor(xgb_prep, conf_xgb_in)

        # Independent reconstruction check for XGBoost
        num_arr_indep = conf_xgb_in[xgb_num].to_numpy(dtype=np.float32)
        cat_arr_indep = xgb_prep["encoder"].transform(conf_xgb_in[xgb_cat].fillna("__missing__")).astype(np.float32)
        X_conf_xgb_indep = np.column_stack((num_arr_indep, cat_arr_indep)).astype(np.float32)
        xgb_indep_diff = float(np.nanmax(np.abs(X_conf_xgb - X_conf_xgb_indep)))
        assert xgb_indep_diff == 0.0
        assert np.array_equal(np.isnan(X_conf_xgb), np.isnan(X_conf_xgb_indep))
        assert X_conf_xgb.shape == (948, 130)
        assert not np.isinf(np.nan_to_num(X_conf_xgb, nan=0.0)).any()

        dev_xgb_step3 = transform_with_xgb_preprocessor(xgb_prep, _normalize_tabular_frame(dev_ph_24, xgb_num, xgb_cat))
        dev_xgb_diff = float(np.nanmax(np.abs(dev_xgb_orig - dev_xgb_step3)))

        xgb_npz = prep_dir / "confirmatory_S4_opt_xgboost_ph_130.npz"
        np.savez_compressed(
            xgb_npz,
            sample_uid=np.asarray(sample_uids),
            X=X_conf_xgb,
            feature_names=np.asarray(xgb_prep["feature_names"]),
        )
        results["models"]["S4_opt_xgboost_ph_clean"] = {
            "raw_input_cols": 126,
            "transformed_shape": [int(X_conf_xgb.shape[0]), int(X_conf_xgb.shape[1])],
            "dtype": str(X_conf_xgb.dtype),
            "nan_cells_preserved": int(np.isnan(X_conf_xgb).sum()),
            "rows_with_any_nan": int(np.isnan(X_conf_xgb).any(axis=1).sum()),
            "rows_complete_zero_nan": int((~np.isnan(X_conf_xgb).any(axis=1)).sum()),
            "infinite_count": 0,
            "independent_reimpl_max_abs_diff": xgb_indep_diff,
            "prepared_artifact": str(xgb_npz.relative_to(ROOT)).replace("\\", "/"),
            "prepared_sha256": _sha256_file(xgb_npz),
        }
        results["dev_parity"]["S4_opt_xgboost_ph_clean"] = {
            "n_dev_samples": 24,
            "shape": list(dev_xgb_orig.shape),
            "max_abs_diff": dev_xgb_diff,
            "nan_mask_exact_match": bool(np.array_equal(np.isnan(dev_xgb_orig), np.isnan(dev_xgb_step3))),
            "shared_helper_disclosed": "transform_with_xgb_preprocessor shared + independent column_stack cross-checked",
            "passed": dev_xgb_diff == 0.0,
        }

        # ── B. S5_A10_random_forest_oc_pct_clean (44 Wx+Ter static -> 48) ───────
        rf_num = list(rf_prep_standalone.transformers_[0][2])
        rf_cat = list(rf_prep_standalone.transformers_[1][2])
        assert sorted(rf_num + rf_cat) == static_44
        conf_rf_in = _normalize_tabular_frame(stat_df, rf_num, rf_cat)
        X_conf_rf_standalone = np.asarray(rf_prep_standalone.transform(conf_rf_in), dtype=np.float32)
        X_conf_rf_embedded = np.asarray(rf_prep_embedded.transform(conf_rf_in), dtype=np.float32)
        rf_parity_diff = float(np.max(np.abs(X_conf_rf_standalone - X_conf_rf_embedded)))
        assert rf_parity_diff == 0.0
        assert X_conf_rf_standalone.shape == (948, 48)
        assert np.isfinite(X_conf_rf_standalone).all()

        rf_raw_nan_cells = int(conf_rf_in[rf_num + rf_cat].isna().sum().sum())
        rf_raw_nan_rows = int(conf_rf_in[rf_num + rf_cat].isna().any(axis=1).sum())
        dev_rf_step3 = np.asarray(rf_prep_standalone.transform(_normalize_tabular_frame(dev_oc_24, rf_num, rf_cat)), dtype=np.float64)
        dev_rf_diff = float(np.max(np.abs(dev_rf_orig - dev_rf_step3)))

        rf_npz = prep_dir / "confirmatory_S5_A10_rf_oc_48.npz"
        np.savez_compressed(
            rf_npz,
            sample_uid=np.asarray(sample_uids),
            X=X_conf_rf_standalone,
            feature_names=np.asarray([str(x) for x in rf_prep_standalone.get_feature_names_out()]),
        )
        results["models"]["S5_A10_random_forest_oc_pct_clean"] = {
            "raw_input_cols": 44,
            "transformed_shape": [int(X_conf_rf_standalone.shape[0]), int(X_conf_rf_standalone.shape[1])],
            "dtype": str(X_conf_rf_standalone.dtype),
            "post_transform_nan_count": 0,
            "infinite_count": 0,
            "training_median_imputed_cells": rf_raw_nan_cells,
            "rows_with_imputed_inputs": rf_raw_nan_rows,
            "rows_complete_unimputed": int(948 - rf_raw_nan_rows),
            "missing_indicators_active_in_fit": int(X_conf_rf_standalone.shape[1] - (len(rf_num) + len(rf_prep_standalone.named_transformers_["categorical"].named_steps["onehot"].categories_[0]))),
            "standalone_vs_pipeline_max_abs_diff": rf_parity_diff,
            "prepared_artifact": str(rf_npz.relative_to(ROOT)).replace("\\", "/"),
            "prepared_sha256": _sha256_file(rf_npz),
        }
        results["dev_parity"]["S5_A10_random_forest_oc_pct_clean"] = {
            "n_dev_samples": 24,
            "shape": list(dev_rf_orig.shape),
            "max_abs_diff": dev_rf_diff,
            "shared_helper_disclosed": "Isolated ColumnTransformer (standalone vs pipeline.named_steps['preprocessor'])",
            "passed": dev_rf_diff == 0.0,
        }

        # ── C. S1_ridge_oc_pct_clean (126 raw -> 208 transformed, isolated) ───
        ridge_num = list(ridge_prep_embedded.transformers_[0][2])
        ridge_cat = list(ridge_prep_embedded.transformers_[1][2])
        assert ridge_num + ridge_cat == [c for c in approved_126 if c != "ter_landform_class"] + ["ter_landform_class"]
        conf_ridge_in = _normalize_tabular_frame(tab_df, ridge_num, ridge_cat)
        X_conf_ridge = np.asarray(ridge_prep_embedded.transform(conf_ridge_in), dtype=np.float32)
        X_conf_ridge_indep = _apply_ridge_stepwise_reference(ridge_prep_embedded, conf_ridge_in).astype(np.float32)
        ridge_stepwise_diff = float(np.max(np.abs(X_conf_ridge - X_conf_ridge_indep)))
        assert ridge_stepwise_diff <= 1e-6
        assert X_conf_ridge.shape == (948, 208)
        assert np.isfinite(X_conf_ridge).all()

        ridge_raw_nan_cells = int(conf_ridge_in[ridge_num + ridge_cat].isna().sum().sum())
        ridge_raw_nan_rows = int(conf_ridge_in[ridge_num + ridge_cat].isna().any(axis=1).sum())
        n_ind_cols = 208 - len(ridge_num) - len(ridge_prep_embedded.named_transformers_["categorical"].named_steps["onehot"].categories_[0])
        dev_ridge_diff = float(np.max(np.abs(dev_ridge_orig - dev_ridge_indep)))

        ridge_npz = prep_dir / "confirmatory_S1_ridge_oc_208.npz"
        np.savez_compressed(
            ridge_npz,
            sample_uid=np.asarray(sample_uids),
            X=X_conf_ridge,
            feature_names=np.asarray([str(x) for x in ridge_prep_embedded.get_feature_names_out()]),
        )
        results["models"]["S1_ridge_oc_pct_clean"] = {
            "raw_input_cols": 126,
            "transformed_shape": [int(X_conf_ridge.shape[0]), int(X_conf_ridge.shape[1])],
            "dtype": str(X_conf_ridge.dtype),
            "post_transform_nan_count": 0,
            "infinite_count": 0,
            "training_median_imputed_cells": ridge_raw_nan_cells,
            "rows_with_imputed_inputs": ridge_raw_nan_rows,
            "rows_complete_unimputed": int(948 - ridge_raw_nan_rows),
            "active_missing_indicator_cols": int(n_ind_cols),
            "embedded_vs_stepwise_max_abs_diff": ridge_stepwise_diff,
            "prepared_artifact": str(ridge_npz.relative_to(ROOT)).replace("\\", "/"),
            "prepared_sha256": _sha256_file(ridge_npz),
        }
        results["dev_parity"]["S1_ridge_oc_pct_clean"] = {
            "n_dev_samples": 24,
            "shape": list(dev_ridge_orig.shape),
            "max_abs_diff": dev_ridge_diff,
            "shared_helper_disclosed": "Isolated pipeline.named_steps['preprocessor'] vs independent stepwise imputer/scaler/OHE",
            "passed": dev_ridge_diff <= 1e-12,
        }

    summary_path = step3_dir / "tabular_prep_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_confirmatory_tabular_prep()
    print(json.dumps(out, indent=2))
