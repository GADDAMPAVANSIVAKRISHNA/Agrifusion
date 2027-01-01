"""Phase 7 Step 4 — Stage A Target-Blind Tabular Inference (Python 3.11.9).

Executes ONLY frozen inference (NO `.fit`, NO `.fit_transform`, NO protected label access)
for the 3 tabular selected models:
- S4_opt_xgboost_ph_clean
- S5_A10_random_forest_oc_pct_clean
- S1_ridge_oc_pct_clean

Also verifies live reload parity against Step 8 dev-validation Sample #0 reference BEFORE
writing resumable atomic prediction checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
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

from model_development.confirmatory_tabular_prep import _normalize_tabular_frame  # noqa: E402
from model_development.hyperopt_search import (  # noqa: E402
    load_train_and_validation_partitions,
    transform_with_xgb_preprocessor,
)

STEP4_DIR = ROOT / "services/api/model_development/phase7_step4_output"
CKPT_DIR = STEP4_DIR / "checkpoints"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_to_parquet(df: pd.DataFrame, out_path: Path) -> None:
    tmp = out_path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)


@contextmanager
def stage_a_tabular_guard() -> Iterator[None]:
    """Block all `.fit`, `.fit_transform`, `.partial_fit` calls during Stage A."""
    patches: list[tuple[Any, str, Any]] = []

    def _blocked(label: str):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"STAGE A NO-FIT VIOLATION: {label}")
        return _fn

    for cls in (SimpleImputer, StandardScaler, OneHotEncoder, ColumnTransformer, Pipeline, RandomForestRegressor, Ridge, xgb.XGBRegressor):
        for attr in ("fit", "fit_transform", "partial_fit"):
            if hasattr(cls, attr):
                patches.append((cls, attr, getattr(cls, attr)))
                setattr(cls, attr, _blocked(f"{cls.__name__}.{attr}"))
    try:
        yield
    finally:
        for cls, attr, orig in patches:
            setattr(cls, attr, orig)


def main() -> int:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    exec_man = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json").read_text(encoding="utf-8"))
    art_man = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    cohort = pd.read_parquet(ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet").sort_values("sample_uid").reset_index(drop=True)
    uids = cohort["sample_uid"].astype(str).tolist()
    assert len(uids) == 948

    ref_by_mid = {b["model_id"]: b["reload_verification"] for b in art_man["artifacts"]}

    # Load frozen dev validation Row 0 for live reload parity confirmation BEFORE Stage A confirmatory inference
    _, dev_val_ph, _ = load_train_and_validation_partitions("ph_clean")
    _, dev_val_oc, _ = load_train_and_validation_partitions("oc_pct_clean")
    val0_uid = ref_by_mid["S4_opt_xgboost_ph_clean"]["val0_sample_uid"]
    dev_ph_row0 = dev_val_ph[dev_val_ph["sample_uid"] == val0_uid].iloc[[0]]
    dev_oc_row0 = dev_val_oc[dev_val_oc["sample_uid"] == val0_uid].iloc[[0]]

    model_configs = [
        {
            "model_id": "S4_opt_xgboost_ph_clean",
            "target": "ph_clean",
            "artifact_path": ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_model.json",
            "preprocessor_path": ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_preprocessor.joblib",
        },
        {
            "model_id": "S5_A10_random_forest_oc_pct_clean",
            "target": "oc_pct_clean",
            "artifact_path": ROOT / "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_model.joblib",
            "preprocessor_path": ROOT / "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_preprocessor.joblib",
        },
        {
            "model_id": "S1_ridge_oc_pct_clean",
            "target": "oc_pct_clean",
            "artifact_path": ROOT / "services/api/model_development/phase6_step1_output/oc_pct_clean_ridge_model.joblib",
            "preprocessor_path": ROOT / "services/api/model_development/phase6_step1_output/oc_pct_clean_ridge_model.joblib",
        },
    ]

    scenarios_inputs = {
        "primary_inclusive": {
            mid: exec_man["primary_prepared_input_hashes"][mid]["path"]
            for mid in ["S4_opt_xgboost_ph_clean", "S5_A10_random_forest_oc_pct_clean", "S1_ridge_oc_pct_clean"]
        },
        "strict_shifted90_wx_pre_day0_sat": {
            mid: exec_man["sensitivity_scenarios"]["strict_shifted90_wx_pre_day0_sat"]["inputs"][mid]["path"]
            for mid in ["S4_opt_xgboost_ph_clean", "S5_A10_random_forest_oc_pct_clean", "S1_ridge_oc_pct_clean"]
        },
        "strict_truncated89_wx_pre_day0_sat": {
            mid: exec_man["sensitivity_scenarios"]["strict_truncated89_wx_pre_day0_sat"]["inputs"][mid]["path"]
            for mid in ["S4_opt_xgboost_ph_clean", "S5_A10_random_forest_oc_pct_clean", "S1_ridge_oc_pct_clean"]
        },
    }

    runtime_rows: list[dict[str, Any]] = []
    with stage_a_tabular_guard():
        for mc in model_configs:
            mid = mc["model_id"]
            tgt = mc["target"]
            art_path = mc["artifact_path"]
            pre_sha_before = _sha256_file(art_path)
            t_load0 = time.perf_counter()

            if mid == "S4_opt_xgboost_ph_clean":
                estimator = xgb.XGBRegressor()
                estimator.load_model(str(art_path))
                prep_obj = joblib.load(mc["preprocessor_path"])
                x_dev0 = transform_with_xgb_preprocessor(prep_obj, _normalize_tabular_frame(dev_ph_row0, list(prep_obj["numeric_cols"]), list(prep_obj["categorical_cols"])))
                pred_dev0 = float(estimator.predict(x_dev0)[0])
            elif mid == "S5_A10_random_forest_oc_pct_clean":
                pipe = joblib.load(art_path)
                prep_obj = joblib.load(mc["preprocessor_path"])
                estimator = pipe.named_steps["model"]
                x_dev0 = np.asarray(prep_obj.transform(_normalize_tabular_frame(dev_oc_row0, list(prep_obj.transformers_[0][2]), list(prep_obj.transformers_[1][2]))), dtype=np.float32)
                pred_dev0 = float(estimator.predict(x_dev0)[0])
            else:
                pipe = joblib.load(art_path)
                prep_obj = pipe.named_steps["preprocessor"]
                estimator = pipe.named_steps["model"]
                x_dev0 = np.asarray(prep_obj.transform(_normalize_tabular_frame(dev_oc_row0, list(prep_obj.transformers_[0][2]), list(prep_obj.transformers_[1][2]))), dtype=np.float32)
                pred_dev0 = float(estimator.predict(x_dev0)[0])

            t_load = time.perf_counter() - t_load0
            expected_dev0 = float(ref_by_mid[mid]["val0_reproduced_pred"])
            reload_diff = abs(pred_dev0 - expected_dev0)
            assert reload_diff <= 1e-6, f"Live reload parity failed for {mid}: {pred_dev0} vs {expected_dev0}"

            for scen_name, path_map in scenarios_inputs.items():
                ckpt_path = CKPT_DIR / f"pred_{mid}__{scen_name}.parquet"
                in_rel = path_map[mid]
                in_abs = ROOT / in_rel
                expected_sha = (
                    exec_man["primary_prepared_input_hashes"][mid]["sha256"]
                    if scen_name == "primary_inclusive"
                    else exec_man["sensitivity_scenarios"][scen_name]["inputs"][mid]["sha256"]
                )
                assert _sha256_file(in_abs) == expected_sha, f"Input hash mismatch for {mid} {scen_name}"

                z = np.load(in_abs, allow_pickle=False)
                assert z["sample_uid"].astype(str).tolist() == uids
                X = z["X"]
                assert X.shape[0] == 948

                t_inf0 = time.perf_counter()
                preds = np.asarray(estimator.predict(X), dtype=np.float64).reshape(-1)
                t_inf = time.perf_counter() - t_inf0

                assert preds.shape == (948,)
                assert np.isfinite(preds).all(), f"Non-finite prediction in {mid} {scen_name}"

                if mid == "S4_opt_xgboost_ph_clean":
                    strict_all126 = (~cohort["has_any_day0_sat"]).to_numpy() if scen_name.startswith("strict_") else np.ones(948, dtype=bool)
                    missing_mod = (cohort["missing_raw_126_count"] > 0).to_numpy()
                    incomplete_flag = (~cohort["complete_126_predictors"]).to_numpy()
                elif mid == "S1_ridge_oc_pct_clean":
                    strict_all126 = (~cohort["has_any_day0_sat"]).to_numpy() if scen_name.startswith("strict_") else np.ones(948, dtype=bool)
                    missing_mod = (cohort["missing_raw_126_count"] > 0).to_numpy()
                    incomplete_flag = (~cohort["complete_126_predictors"]).to_numpy()
                else:
                    strict_all126 = np.ones(948, dtype=bool)
                    missing_mod = (cohort["missing_raw_44_count"] > 0).to_numpy()
                    incomplete_flag = (~cohort["complete_44_predictors"]).to_numpy()

                df_pred = pd.DataFrame(
                    {
                        "sample_uid": uids,
                        "model_id": mid,
                        "target_name": tgt,
                        "prediction": preds,
                        "input_scenario": scen_name,
                        "input_completeness_flag": ~incomplete_flag,
                        "technical_eligibility": cohort[f"compat_{mid}"].to_numpy(dtype=bool),
                        "geographic_quality_flag": np.where(cohort["is_offshore_ocean_point"], "offshore_masked", "geovalid_land"),
                        "missing_modality_flag": missing_mod,
                        "strict_all_pred_pre_day0": strict_all126,
                        "physically_implausible_flag": (preds < 0.0) | (preds > 14.0) if tgt == "ph_clean" else (preds < 0.0) | (preds > 10.0),
                        "artifact_version": exec_man["schema_version"],
                    }
                )
                _atomic_to_parquet(df_pred, ckpt_path)
                runtime_rows.append(
                    {
                        "model_id": mid,
                        "target_name": tgt,
                        "input_scenario": scen_name,
                        "runtime_env": "python311_tabular",
                        "load_seconds": t_load,
                        "inference_batch_seconds": t_inf,
                        "inference_per_record_us": (t_inf * 1e6) / 948.0,
                        "artifact_bytes": art_path.stat().st_size,
                        "reload_dev0_abs_diff": reload_diff,
                        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
                    }
                )

            assert _sha256_file(art_path) == pre_sha_before, f"Weight file mutated during inference: {mid}"

    rt_path = STEP4_DIR / "metrics" / "runtime_py311.json"
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    rt_path.write_text(json.dumps(runtime_rows, indent=2), encoding="utf-8")
    print(json.dumps({"py311_stage_a_done": True, "checkpoints_written": len(runtime_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
