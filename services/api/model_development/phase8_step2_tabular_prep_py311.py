"""Phase 8 Step 2 — Python 3.11 frozen tabular preprocessing parity (Level 4) & resource check.

Executes ONLY transform-only frozen preprocessing for:
- S4_opt_xgboost_ph_clean (126 -> 130, float32, native NaN)
- S5_A10_random_forest_oc_pct_clean (44 -> 48, float32)
- S1_ridge_oc_pct_clean (126 -> 208, float64; extracts named_steps['preprocessor'] ONLY)

Zero `.fit()`, zero `.predict()`, zero target columns, zero test/confirmatory rows!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import sklearn
import xgboost

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agrifusion_feature_adapter.contracts import load_frozen_feature_contract  # noqa: E402
from agrifusion_feature_adapter.parity import compare_arrays_strict  # noqa: E402
from agrifusion_feature_adapter.preprocessing_adapter import (  # noqa: E402
    PREPROCESSOR_SPECS,
    transform_for_model,
)
from agrifusion_feature_adapter.provenance import write_strict_json  # noqa: E402

OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output"
LOGS_DIR = OUT_DIR / "logs"
VAL48_PATH = OUT_DIR / "cache_private" / "val_48_dev_for_py311_prep_private.parquet"


def main() -> None:
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024 ** 2)
    t0 = time.perf_counter()

    contract = load_frozen_feature_contract()
    approved_126 = contract["approved_predictors_126"]
    static_44 = contract["approved_static_44"]
    df = pq.read_table(VAL48_PATH).to_pandas()
    assert len(df) == 48

    rows: list[dict[str, Any]] = []

    # 1. S4_opt_xgboost_ph_clean (126 -> 130 float32, native NaN)
    mid = "S4_opt_xgboost_ph_clean"
    spec = PREPROCESSOR_SPECS[mid]
    res = transform_for_model(mid, df[approved_126], repo_root=REPO_ROOT)
    xgb_prep = joblib.load(REPO_ROOT / spec["joblib_path"])
    nc, cc = list(xgb_prep["numeric_cols"]), list(xgb_prep["categorical_cols"])
    sub = df[nc + cc].copy()
    for c in nc:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
    for c in cc:
        sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
    x_ref = np.column_stack((
        sub[nc].to_numpy(dtype=np.float32),
        xgb_prep["encoder"].transform(sub[cc].fillna("__missing__")).astype(np.float32),
    )).astype(np.float32)
    cmp_xgb = compare_arrays_strict(x_ref, res["X_static"], atol=1e-6, rtol=1e-6)
    rows.append({
        "model_id": mid,
        "tier": spec["tier"],
        "runtime": spec["runtime"],
        "n_samples": len(df),
        "static_shape": str(res["shape"]),
        "seq_shapes": "{}",
        "dtype": res["dtype"],
        "static_passed": cmp_xgb["passed"],
        "static_max_abs_diff": cmp_xgb["max_abs_diff"],
        "seq_passed": True,
        "seq_max_abs_diff": 0.0,
        "nan_preserved_count": res["nan_preserved_count"],
        "model_weights_loaded": False,
        "checksums_verified_count": len(res["verified_hashes"]),
    })

    # 2. S5_A10_random_forest_oc_pct_clean (44 -> 48 float32)
    mid = "S5_A10_random_forest_oc_pct_clean"
    spec = PREPROCESSOR_SPECS[mid]
    res = transform_for_model(mid, df[static_44], repo_root=REPO_ROOT)
    ct_ref = joblib.load(REPO_ROOT / spec["joblib_path"])
    nc, cc = list(ct_ref.transformers_[0][2]), list(ct_ref.transformers_[1][2])
    sub = df[nc + cc].copy()
    for c in nc:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
    for c in cc:
        sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
    x_ref = np.asarray(ct_ref.transform(sub), dtype=np.float32)
    cmp_rf = compare_arrays_strict(x_ref, res["X_static"], atol=1e-6, rtol=1e-6)
    rows.append({
        "model_id": mid,
        "tier": spec["tier"],
        "runtime": spec["runtime"],
        "n_samples": len(df),
        "static_shape": str(res["shape"]),
        "seq_shapes": "{}",
        "dtype": res["dtype"],
        "static_passed": cmp_rf["passed"],
        "static_max_abs_diff": cmp_rf["max_abs_diff"],
        "seq_passed": True,
        "seq_max_abs_diff": 0.0,
        "nan_preserved_count": res["nan_preserved_count"],
        "model_weights_loaded": False,
        "checksums_verified_count": len(res["verified_hashes"]),
    })

    # 3. S1_ridge_oc_pct_clean (126 -> 208 float64; preprocessor extracted safely)
    mid = "S1_ridge_oc_pct_clean"
    spec = PREPROCESSOR_SPECS[mid]
    res = transform_for_model(mid, df[approved_126], repo_root=REPO_ROOT)
    pipe = joblib.load(REPO_ROOT / spec["joblib_path"])
    pre = pipe.named_steps["preprocessor"]
    del pipe
    nc, cc = list(pre.transformers_[0][2]), list(pre.transformers_[1][2])
    sub = df[nc + cc].copy()
    for c in nc:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
    for c in cc:
        sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
    # Stepwise independent verification: SimpleImputer(add_indicator=True) -> StandardScaler -> OHE
    x_num = pre.named_transformers_["numeric"].named_steps["scaler"].transform(
        pre.named_transformers_["numeric"].named_steps["imputer"].transform(sub[nc])
    )
    x_cat = pre.named_transformers_["categorical"].named_steps["onehot"].transform(
        pre.named_transformers_["categorical"].named_steps["imputer"].transform(sub[cc])
    )
    x_ref = np.hstack([x_num, x_cat]).astype(np.float64)
    cmp_rd = compare_arrays_strict(x_ref, res["X_static"], atol=1e-12, rtol=1e-10)
    rows.append({
        "model_id": mid,
        "tier": spec["tier"],
        "runtime": spec["runtime"],
        "n_samples": len(df),
        "static_shape": str(res["shape"]),
        "seq_shapes": "{}",
        "dtype": res["dtype"],
        "static_passed": cmp_rd["passed"],
        "static_max_abs_diff": cmp_rd["max_abs_diff"],
        "seq_passed": True,
        "seq_max_abs_diff": 0.0,
        "nan_preserved_count": res["nan_preserved_count"],
        "model_weights_loaded": False,
        "checksums_verified_count": len(res["verified_hashes"]),
    })

    rss_end_mb = proc.memory_info().rss / (1024 ** 2)
    payload = {
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "runtime_s": round(time.perf_counter() - t0, 3),
        "rss_start_mb": round(rss_start_mb, 2),
        "rss_end_mb": round(rss_end_mb, 2),
        "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
        "all_passed": all(r["static_passed"] for r in rows),
        "results": rows,
    }
    write_strict_json(LOGS_DIR / "preprocessing_parity_py311.json", payload)
    pd.DataFrame(rows).to_csv(LOGS_DIR / "preprocessing_parity_py311.csv", index=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
