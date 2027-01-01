"""Phase 7 Step 4 — Sensitivity Tabular Input Preparation (Python 3.11.9).

Builds strictly pre-collection weather-updated `.npz` matrices for:
- S4_opt_xgboost_ph_clean (126 raw -> 130)
- S5_A10_random_forest_oc_pct_clean (44 raw -> 48)
- S1_ridge_oc_pct_clean (126 raw -> 208)

Uses ONLY frozen preprocessors inside the strict NO-FIT / NO-PREDICT guard.
Never calls `.fit()`, `.fit_transform()`, `.predict()`, or touches `protected/`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from model_development.confirmatory_tabular_prep import (  # noqa: E402
    PROHIBITED_TARGET_COLS,
    _normalize_tabular_frame,
    confirmatory_no_fit_no_predict_guard,
)
from model_development.hyperopt_search import transform_with_xgb_preprocessor  # noqa: E402

STEP2_DIR = ROOT / "services/api/model_development/phase7_step2_output"
STEP3_PREP = ROOT / "services/api/model_development/phase7_step3_output/prepared_inputs"
SENS_DIR = ROOT / "services/api/model_development/phase7_step4_output/sensitivity"
PREP_OUT = SENS_DIR / "prepared_inputs"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    PREP_OUT.mkdir(parents=True, exist_ok=True)
    tab_df = pq.read_table(STEP2_DIR / "features/tabular/AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
    stat_df = pq.read_table(STEP2_DIR / "features/static/AGRIFUSION_CONFIRMATORY_STATIC_44.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
    wx90_df = pq.read_table(SENS_DIR / "confirmatory_wx_90d_shifted.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
    wx89_df = pq.read_table(SENS_DIR / "confirmatory_wx_89d_truncated.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)

    for name, df in [("tab", tab_df), ("stat", stat_df), ("wx90", wx90_df), ("wx89", wx89_df)]:
        leak = set(df.columns) & PROHIBITED_TARGET_COLS
        if leak:
            raise RuntimeError(f"Forbidden target leak in {name}: {leak}")
        assert len(df) == 948
        assert list(df["sample_uid"]) == list(tab_df["sample_uid"])

    wx_cols = [c for c in stat_df.columns if c.startswith("wx_")]
    assert len(wx_cols) == 34
    uids = tab_df["sample_uid"].astype(str).tolist()

    # Load frozen preprocessors BEFORE entering firewall
    xgb_prep = joblib.load(ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_preprocessor.joblib")
    rf_prep = joblib.load(ROOT / "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_preprocessor.joblib")
    ridge_pipe = joblib.load(ROOT / "services/api/model_development/phase6_step1_output/oc_pct_clean_ridge_model.joblib")
    ridge_prep = ridge_pipe.named_steps["preprocessor"]

    manifest: dict[str, Any] = {}
    with confirmatory_no_fit_no_predict_guard():
        # Verify Step 3 parity first on unchanged inputs
        xgb_num = list(xgb_prep["numeric_cols"])
        xgb_cat = list(xgb_prep["categorical_cols"])
        rf_num = list(rf_prep.transformers_[0][2])
        rf_cat = list(rf_prep.transformers_[1][2])
        ridge_num = list(ridge_prep.transformers_[0][2])
        ridge_cat = list(ridge_prep.transformers_[1][2])

        x_xgb_check = transform_with_xgb_preprocessor(xgb_prep, _normalize_tabular_frame(tab_df, xgb_num, xgb_cat))
        x_rf_check = np.asarray(rf_prep.transform(_normalize_tabular_frame(stat_df, rf_num, rf_cat)), dtype=np.float32)
        x_ridge_check = np.asarray(ridge_prep.transform(_normalize_tabular_frame(tab_df, ridge_num, ridge_cat)), dtype=np.float32)

        assert float(np.nanmax(np.abs(x_xgb_check - np.load(STEP3_PREP / "confirmatory_S4_opt_xgboost_ph_130.npz")["X"]))) == 0.0
        assert float(np.max(np.abs(x_rf_check - np.load(STEP3_PREP / "confirmatory_S5_A10_rf_oc_48.npz")["X"]))) == 0.0
        assert float(np.max(np.abs(x_ridge_check - np.load(STEP3_PREP / "confirmatory_S1_ridge_oc_208.npz")["X"]))) == 0.0

        for scen_name, wx_df in [
            ("strict_shifted90_wx_pre_day0_sat", wx90_df),
            ("strict_truncated89_wx_pre_day0_sat", wx89_df),
        ]:
            tab_s = tab_df.copy()
            stat_s = stat_df.copy()
            for c in wx_cols:
                tab_s[c] = wx_df[c].to_numpy()
                stat_s[c] = wx_df[c].to_numpy()

            # S4 XGBoost
            X_xgb = transform_with_xgb_preprocessor(xgb_prep, _normalize_tabular_frame(tab_s, xgb_num, xgb_cat))
            assert X_xgb.shape == (948, 130)
            assert not np.isinf(np.nan_to_num(X_xgb, nan=0.0)).any()
            p_xgb = PREP_OUT / f"{scen_name}__S4_opt_xgboost_ph_clean.npz"
            np.savez_compressed(p_xgb, sample_uid=np.asarray(uids), X=X_xgb, feature_names=np.asarray(xgb_prep["feature_names"]))

            # S5 RF
            X_rf = np.asarray(rf_prep.transform(_normalize_tabular_frame(stat_s, rf_num, rf_cat)), dtype=np.float32)
            assert X_rf.shape == (948, 48) and np.isfinite(X_rf).all()
            p_rf = PREP_OUT / f"{scen_name}__S5_A10_random_forest_oc_pct_clean.npz"
            np.savez_compressed(p_rf, sample_uid=np.asarray(uids), X=X_rf, feature_names=np.asarray([str(x) for x in rf_prep.get_feature_names_out()]))

            # S1 Ridge
            X_ridge = np.asarray(ridge_prep.transform(_normalize_tabular_frame(tab_s, ridge_num, ridge_cat)), dtype=np.float32)
            assert X_ridge.shape == (948, 208) and np.isfinite(X_ridge).all()
            p_ridge = PREP_OUT / f"{scen_name}__S1_ridge_oc_pct_clean.npz"
            np.savez_compressed(p_ridge, sample_uid=np.asarray(uids), X=X_ridge, feature_names=np.asarray([str(x) for x in ridge_prep.get_feature_names_out()]))

            manifest[scen_name] = {
                "S4_opt_xgboost_ph_clean": {"path": str(p_xgb.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256_file(p_xgb), "shape": list(X_xgb.shape)},
                "S5_A10_random_forest_oc_pct_clean": {"path": str(p_rf.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256_file(p_rf), "shape": list(X_rf.shape)},
                "S1_ridge_oc_pct_clean": {"path": str(p_ridge.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256_file(p_ridge), "shape": list(X_ridge.shape)},
            }

    (SENS_DIR / "sensitivity_prep_py311_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"parity_verified": True, "scenarios": list(manifest.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
