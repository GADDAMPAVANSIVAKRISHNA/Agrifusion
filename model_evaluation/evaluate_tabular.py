"""Python 3.11 evaluator & single-sample inference CLI for Phase 6 Steps 1-5 models.

MUST run in the Python 3.11.9 environment containing exact scikit-learn 1.9.1 and
xgboost 3.2.0 versions used when Steps 1-5 pipelines and boosters were serialized.
Never retrains or alters saved weights; transforms held-out test rows ONLY with
stored training-fitted preprocessors.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_DIR = PROJECT_ROOT / "services" / "api"
for p in (str(PROJECT_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_evaluation.config import RESULTS_DIR, TARGET_CLINICAL_TOLERANCE  # noqa: E402
from model_evaluation.dataset_loader import load_evaluated_datasets  # noqa: E402
from model_evaluation.model_loader import ModelEntry, discover_trained_models  # noqa: E402
from model_evaluation.regression_metrics import (  # noqa: E402
    compute_regression_metrics,
    compute_residual_summary,
    compute_subgroup_breakdown,
)


def _prepare_step3_xgb_features(
    approved_predictors: list[str],
    train_df: pd.DataFrame,
    frame: pd.DataFrame,
    expected_feature_names: list[str] | None,
) -> np.ndarray:
    """Reconstruct exact Step 3 XGBoost feature matrix using training-only OHE."""
    from model_development.xgboost_models import prepare_xgb_inputs

    (x_frame,), feat_names = prepare_xgb_inputs(approved_predictors, train_df, [frame])
    if expected_feature_names and list(feat_names) != list(expected_feature_names):
        raise RuntimeError(
            f"Step 3 XGB feature mismatch: expected {len(expected_feature_names)}, built {len(feat_names)}"
        )
    return x_frame


def predict_tabular_entry(
    entry: ModelEntry,
    eval_df: pd.DataFrame,
    *,
    train_df: pd.DataFrame | None = None,
    approved_predictors: list[str] | None = None,
) -> tuple[np.ndarray, float, int]:
    """Load saved artifact + preprocessor and predict on eval_df without retraining."""
    t0 = time.perf_counter()
    art_path = Path(entry.artifact_path)

    if entry.artifact_path.endswith(".joblib"):
        pipeline = joblib.load(art_path)
        if hasattr(pipeline, "feature_names_in_"):
            cols = [str(c) for c in pipeline.feature_names_in_]
        elif approved_predictors is not None:
            cols = list(approved_predictors)
        else:
            raise RuntimeError(f"Cannot determine input columns for {entry.model_id}")
        preds = np.asarray(pipeline.predict(eval_df[cols]), dtype=np.float64)
        pred_ms_total = (time.perf_counter() - t0) * 1000.0
        n_features = len(cols)
        return preds, pred_ms_total, n_features

    if entry.artifact_path.endswith(".json"):
        model = xgb.XGBRegressor()
        model.load_model(art_path)
        if entry.preprocessor_path:
            from model_development.hyperopt_search import transform_with_xgb_preprocessor

            prep = joblib.load(entry.preprocessor_path)
            X_mat = transform_with_xgb_preprocessor(prep, eval_df)
            n_features = int(len(prep.get("predictors_input", [])) or X_mat.shape[1])
        else:
            if train_df is None or approved_predictors is None:
                raise RuntimeError(f"Step 3 XGB {entry.model_id} requires train_df to rebuild OHE.")
            exp_names = model.get_booster().feature_names
            X_mat = _prepare_step3_xgb_features(approved_predictors, train_df, eval_df, exp_names)
            n_features = len(approved_predictors)
        preds = np.asarray(model.predict(X_mat), dtype=np.float64)
        pred_ms_total = (time.perf_counter() - t0) * 1000.0
        return preds, pred_ms_total, n_features

    raise ValueError(f"Unsupported tabular model format: {entry.artifact_path}")


def run_all_tabular_test_evaluation() -> dict[str, Any]:
    """Evaluate every saved Step 1-5 model on the untouched held-out test split."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_evaluated_datasets()
    entries = [e for e in discover_trained_models() if e.runtime_env == "python311_tabular"]

    records: list[dict[str, Any]] = []
    subgroups: list[dict[str, Any]] = []
    pred_cols: dict[str, Any] = {
        "sample_uid": bundle.test_df["sample_uid"].astype(str).to_numpy(),
        "spatial_block_50km_id": bundle.test_df["spatial_block_50km_id"].astype(str).to_numpy(),
        "state": bundle.test_df["state"].fillna("UNKNOWN").astype(str).to_numpy()
        if "state" in bundle.test_df.columns
        else np.array(["UNKNOWN"] * len(bundle.test_df)),
        "region_group": bundle.test_df["region_group"].astype(str).to_numpy(),
        "modality_completeness": bundle.test_df["modality_completeness"].astype(str).to_numpy(),
        "ph_clean_true": bundle.test_df["ph_clean"].to_numpy(dtype=np.float64),
        "oc_pct_clean_true": bundle.test_df["oc_pct_clean"].to_numpy(dtype=np.float64),
    }

    for entry in entries:
        target = entry.targets[0]
        y_true = bundle.test_df[target].to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(y_true)
        eval_slice = bundle.test_df.loc[valid_mask].copy().reset_index(drop=True)
        yt = y_true[valid_mask]

        # Pure inference timing separated from artifact load time
        if entry.artifact_path.endswith(".joblib"):
            pipeline = joblib.load(entry.artifact_path)
            cols = [str(c) for c in getattr(pipeline, "feature_names_in_", bundle.approved_predictors)]
            t_inf0 = time.perf_counter()
            yp = np.asarray(pipeline.predict(eval_slice[cols]), dtype=np.float64)
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            n_feat = len(cols)
        else:
            model = xgb.XGBRegressor()
            model.load_model(entry.artifact_path)
            if entry.preprocessor_path:
                from model_development.hyperopt_search import transform_with_xgb_preprocessor

                prep = joblib.load(entry.preprocessor_path)
                X_mat = transform_with_xgb_preprocessor(prep, eval_slice)
                n_feat = int(len(prep.get("predictors_input", [])) or X_mat.shape[1])
            else:
                exp_names = model.get_booster().feature_names
                X_mat = _prepare_step3_xgb_features(
                    bundle.approved_predictors, bundle.train_df, eval_slice, exp_names
                )
                n_feat = len(bundle.approved_predictors)
            t_inf0 = time.perf_counter()
            yp = np.asarray(model.predict(X_mat), dtype=np.float64)
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        tol = TARGET_CLINICAL_TOLERANCE.get(target)
        met = compute_regression_metrics(yt, yp, tolerance=tol)
        res_sum = compute_residual_summary(yt, yp)

        art_bytes = Path(entry.artifact_path).stat().st_size
        records.append({
            "model_id": entry.model_id,
            "phase_step": entry.phase_step,
            "experiment_id": entry.experiment_id,
            "display_name": entry.display_name,
            "model_family": entry.model_family,
            "runtime_env": entry.runtime_env,
            "target": target,
            "modality_scope": entry.modality_scope,
            "predictor_count": n_feat,
            "artifact_bytes": int(art_bytes),
            "artifact_mb": round(art_bytes / (1024 * 1024), 4),
            "inference_total_ms": round(inf_ms, 3),
            "inference_ms_per_sample": round(inf_ms / max(len(yt), 1), 5),
            "residual_summary": res_sum,
            **met,
        })

        # Store full-length predictions keyed cleanly for comparison plots
        if len(yt) == len(bundle.test_df):
            pred_cols[entry.model_id] = yp

        for grp_col in ("modality_completeness", "region_group"):
            for sg in compute_subgroup_breakdown(eval_slice, yt, yp, group_col=grp_col, tolerance=tol):
                sg["model_id"] = entry.model_id
                sg["target"] = target
                subgroups.append(sg)

        print(
            f"[PY311] {entry.model_id:34s} | test_n={met['n_samples']} "
            f"R2={met['r2']:.4f} MAE={met['mae']:.4f} RMSE={met['rmse']:.4f} "
            f"({inf_ms:.1f} ms)",
            flush=True,
        )

    out_json = RESULTS_DIR / "tabular_test_results.json"
    out_parquet = RESULTS_DIR / "tabular_test_predictions.parquet"
    payload = {
        "model_count": len(records),
        "records": records,
        "subgroups": subgroups,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(pred_cols).to_parquet(out_parquet, index=False)
    return payload


def run_single_sample_inference(model_id: str, input_json_path: str) -> dict[str, Any]:
    """Run real inference for a single sample dict using an existing Steps 1-5 model."""
    bundle = load_evaluated_datasets()
    entries = {e.model_id: e for e in discover_trained_models() if e.runtime_env == "python311_tabular"}
    if model_id not in entries:
        raise KeyError(f"Unknown tabular model_id: {model_id}")
    entry = entries[model_id]

    raw_payload = json.loads(Path(input_json_path).read_text(encoding="utf-8"))
    row_df = pd.DataFrame([raw_payload])
    # Ensure all approved columns exist (preserve NaN where missing)
    for col in bundle.approved_predictors:
        if col not in row_df.columns:
            row_df[col] = np.nan

    preds, ms, _ = predict_tabular_entry(
        entry,
        row_df,
        train_df=bundle.train_df if entry.phase_step.startswith("Step 3") else None,
        approved_predictors=bundle.approved_predictors,
    )
    return {
        "model_id": entry.model_id,
        "target": entry.targets[0],
        "prediction": float(preds[0]),
        "inference_ms": round(ms, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AgriFusion Python 3.11 tabular held-out test evaluator.")
    parser.add_argument("--mode", choices=["evaluate", "predict-single"], default="evaluate")
    parser.add_argument("--model-id", default="")
    parser.add_argument("--input-json", default="")
    args = parser.parse_args()

    if args.mode == "evaluate":
        run_all_tabular_test_evaluation()
    else:
        res = run_single_sample_inference(args.model_id, args.input_json)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
