"""Python 3.11.9 reproducibility & reload verification for selected Step 1-5 models.

Strictly inspects `validation` (n=1,500) ONLY; never reads or evaluates `test`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from model_development.hyperopt_search import (  # noqa: E402
    load_train_and_validation_partitions,
    transform_with_xgb_preprocessor,
)

STEP1_OUT = ROOT / "services/api/model_development/phase6_step1_output"
STEP4_OUT = ROOT / "services/api/model_development/phase6_step4_output"
STEP5_OUT = ROOT / "services/api/model_development/phase6_step5_output"
STEP8_OUT = ROOT / "services/api/model_development/phase6_step8_output"


def verify_tabular_candidates_on_validation() -> dict[str, Any]:
    """Reload selected Step 1/4/5 tabular models and verify exact validation prediction parity."""
    STEP8_OUT.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    specs = [
        (
            "S4_opt_xgboost_ph_clean",
            "ph_clean",
            STEP4_OUT / "ph_clean_xgboost_optimized_model.json",
            STEP4_OUT / "ph_clean_xgboost_optimized_preprocessor.joblib",
            STEP4_OUT / "ph_clean_xgboost_optimized_validation_predictions.parquet",
            "xgb",
        ),
        (
            "S5_A12_xgboost_ph_clean",
            "ph_clean",
            STEP5_OUT / "models/A12_ph_clean_xgboost_model.json",
            STEP5_OUT / "models/A12_ph_clean_xgboost_preprocessor.joblib",
            STEP5_OUT / "predictions/A12_ph_clean_xgboost_validation_predictions.parquet",
            "xgb",
        ),
        (
            "S5_A10_random_forest_ph_clean",
            "ph_clean",
            STEP5_OUT / "models/A10_ph_clean_random_forest_model.joblib",
            STEP5_OUT / "models/A10_ph_clean_random_forest_preprocessor.joblib",
            STEP5_OUT / "predictions/A10_ph_clean_random_forest_validation_predictions.parquet",
            "rf",
        ),
        (
            "S5_A10_random_forest_oc_pct_clean",
            "oc_pct_clean",
            STEP5_OUT / "models/A10_oc_pct_clean_random_forest_model.joblib",
            STEP5_OUT / "models/A10_oc_pct_clean_random_forest_preprocessor.joblib",
            STEP5_OUT / "predictions/A10_oc_pct_clean_random_forest_validation_predictions.parquet",
            "rf",
        ),
        (
            "S1_ridge_ph_clean",
            "ph_clean",
            STEP1_OUT / "ph_clean_ridge_model.joblib",
            None,
            STEP1_OUT / "ph_clean_ridge_validation_predictions.parquet",
            "pipe",
        ),
        (
            "S1_ridge_oc_pct_clean",
            "oc_pct_clean",
            STEP1_OUT / "oc_pct_clean_ridge_model.joblib",
            None,
            STEP1_OUT / "oc_pct_clean_ridge_validation_predictions.parquet",
            "pipe",
        ),
    ]

    val_cache: dict[str, tuple[pd.DataFrame, list[str]]] = {}
    for target in ("ph_clean", "oc_pct_clean"):
        _, val_df, preds = load_train_and_validation_partitions(target)
        val_cache[target] = (val_df, preds)

    for model_id, target, m_path, p_path, pred_path, kind in specs:
        val_df, predictors = val_cache[target]
        saved_df = pq.read_table(pred_path).to_pandas()
        pred_col = "predicted_value" if "predicted_value" in saved_df.columns else "y_pred"

        if kind == "xgb":
            model = xgb.XGBRegressor()
            model.load_model(m_path)
            prep = joblib.load(p_path)
            X_val = transform_with_xgb_preprocessor(prep, val_df)
            reloaded_pred = np.asarray(model.predict(X_val), dtype=np.float64)
            # Single-sample determinism check
            one_pred = float(model.predict(transform_with_xgb_preprocessor(prep, val_df.iloc[[0]]))[0])
            feat_count = int(len(prep.get("predictors_input", [])))
        else:
            pipe = joblib.load(m_path)
            cols = [str(c) for c in getattr(pipe, "feature_names_in_", predictors)]
            reloaded_pred = np.asarray(pipe.predict(val_df[cols]), dtype=np.float64)
            one_pred = float(pipe.predict(val_df.iloc[[0]][cols])[0])
            feat_count = len(cols)

        merged = val_df[["sample_uid"]].copy()
        merged["reloaded"] = reloaded_pred
        joined = merged.merge(
            saved_df[["sample_uid", pred_col]],
            on="sample_uid",
            how="inner",
            validate="one_to_one",
        )
        max_diff = float(np.max(np.abs(joined["reloaded"].to_numpy() - joined[pred_col].to_numpy())))
        results[model_id] = {
            "target": target,
            "validation_rows_verified": int(len(joined)),
            "raw_feature_count": feat_count,
            "reload_max_abs_diff": max_diff,
            "val0_sample_uid": str(val_df.iloc[0]["sample_uid"]),
            "val0_reproduced_pred": one_pred,
            "val0_measured_true": float(val_df.iloc[0][target]),
            "passed": bool(max_diff <= 1e-10 and len(joined) == 1500),
        }

    out_path = STEP8_OUT / "tabular_reproducibility_check.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = verify_tabular_candidates_on_validation()
    print(json.dumps(out, indent=2))

