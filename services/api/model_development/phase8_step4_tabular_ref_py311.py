"""Independent Python 3.11.9 reference runner & isolated per-model memory benchmark (Stage 4D/4F).

Strictly:
- Authorized dev-only feature fixtures (`private/dev_128_features_private.parquet`, ZERO targets).
- NO model fitting (`fit` / `fit_transform`), NO laboratory evaluation metrics.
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
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step4_output"
PRIV_DIR = OUT_DIR / "private"
LOGS_DIR = OUT_DIR / "logs"


def _peak_rss_mb(proc: psutil.Process) -> float:
    mi = proc.memory_info()
    pw = getattr(mi, "peak_wset", mi.rss)
    return float(max(pw, mi.rss)) / (1024 ** 2)


def _norm_df(df: pd.DataFrame, nc: list[str], cc: list[str]) -> pd.DataFrame:
    out = df[list(dict.fromkeys(nc + cc))].copy()
    for c in nc:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float64)
    for c in cc:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


def main() -> None:
    model_id = sys.argv[1]
    proc = psutil.Process()
    rss_base = proc.memory_info().rss / (1024 ** 2)
    df = pd.read_parquet(PRIV_DIR / "dev_128_features_private.parquet")

    t_l0 = time.perf_counter()
    if model_id == "S4_opt_xgboost_ph_clean":
        ap = REPO_ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_model.json"
        pp = REPO_ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_preprocessor.joblib"
        est = xgb.XGBRegressor(n_jobs=1)
        est.load_model(str(ap))
        prep = joblib.load(pp)
        load_ms = (time.perf_counter() - t_l0) * 1000.0
        t_p0 = time.perf_counter()
        nc, cc = list(prep["numeric_cols"]), list(prep["categorical_cols"])
        sub = _norm_df(df, nc, cc)
        X = np.column_stack((sub[nc].to_numpy(dtype=np.float32), prep["encoder"].transform(sub[cc].fillna("__missing__")).astype(np.float32))).astype(np.float32)
        prep_ms = (time.perf_counter() - t_p0) * 1000.0
        target = "ph_clean"
    elif model_id == "S5_A10_random_forest_oc_pct_clean":
        ap = REPO_ROOT / "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_model.joblib"
        pp = REPO_ROOT / "services/api/model_development/phase6_step5_output/models/A10_oc_pct_clean_random_forest_preprocessor.joblib"
        pipe = joblib.load(ap)
        prep = joblib.load(pp)
        est = pipe.named_steps["model"]
        est.n_jobs = 1
        load_ms = (time.perf_counter() - t_l0) * 1000.0
        t_p0 = time.perf_counter()
        nc, cc = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
        X = np.asarray(prep.transform(_norm_df(df, nc, cc)), dtype=np.float32)
        prep_ms = (time.perf_counter() - t_p0) * 1000.0
        target = "oc_pct_clean"
    elif model_id == "S1_ridge_oc_pct_clean":
        ap = REPO_ROOT / "services/api/model_development/phase6_step1_output/oc_pct_clean_ridge_model.joblib"
        pipe = joblib.load(ap)
        prep = pipe.named_steps["preprocessor"]
        est = pipe.named_steps["model"]
        load_ms = (time.perf_counter() - t_l0) * 1000.0
        t_p0 = time.perf_counter()
        nc, cc = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
        X = np.asarray(prep.transform(_norm_df(df, nc, cc)), dtype=np.float32)
        prep_ms = (time.perf_counter() - t_p0) * 1000.0
        target = "oc_pct_clean"
    else:
        raise ValueError(model_id)

    rss_after_load = proc.memory_info().rss / (1024 ** 2)
    # Cold single-row
    t_c0 = time.perf_counter()
    p_single0 = float(est.predict(X[:1])[0])
    cold_single_ms = (time.perf_counter() - t_c0) * 1000.0

    # Warm single-row repeats (25 runs for median & p95)
    warm_1_ms = []
    for _ in range(25):
        ti = time.perf_counter()
        _ = est.predict(X[:1])
        warm_1_ms.append((time.perf_counter() - ti) * 1000.0)

    # Batch sizes 1, 8, 32, 64, 128
    batch_lat = {}
    preds_by_bs = {}
    for bs in (1, 8, 32, 64, 128):
        tb = time.perf_counter()
        chunks = [np.asarray(est.predict(X[i : i + bs]), dtype=np.float64) for i in range(0, len(X), bs)]
        batch_lat[str(bs)] = round((time.perf_counter() - tb) * 1000.0, 3)
        preds_by_bs[str(bs)] = np.concatenate(chunks, axis=0)

    # Thread sensitivity (threads=2 if supported)
    if model_id == "S4_opt_xgboost_ph_clean":
        est.set_params(nthread=2)
        preds_t2 = np.asarray(est.predict(X), dtype=np.float64)
        thread_diff = float(np.max(np.abs(preds_t2 - preds_by_bs["128"])))
    else:
        thread_diff = 0.0

    # Same-process repeat
    preds_rep = np.asarray(est.predict(X), dtype=np.float64)
    rep_diff = float(np.max(np.abs(preds_rep - preds_by_bs["128"])))
    bs1_vs_bs64_diff = float(np.max(np.abs(preds_by_bs["1"] - preds_by_bs["64"])))

    out = {
        "model_id": model_id,
        "runtime_id": "python311_tabular",
        "target": target,
        "n_rows": len(X),
        "transformed_shape": [int(X.shape[0]), int(X.shape[1])],
        "rss_start_mb": round(rss_base, 2),
        "rss_after_load_mb": round(rss_after_load, 2),
        "rss_end_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
        "peak_rss_mb": round(_peak_rss_mb(proc), 2),
        "load_ms": round(load_ms, 3),
        "prep_ms": round(prep_ms, 3),
        "cold_single_ms": round(cold_single_ms, 3),
        "warm_single_median_ms": round(float(np.median(warm_1_ms)), 3),
        "warm_single_p95_ms": round(float(np.percentile(warm_1_ms, 95)), 3),
        "batch_latencies_ms": batch_lat,
        "throughput_bs64_rows_per_s": round(len(X) / max(batch_lat["64"] / 1000.0, 1e-6), 1),
        "rep_max_abs_diff": rep_diff,
        "bs1_vs_bs64_max_abs_diff": bs1_vs_bs64_diff,
        "thread_1v2_max_abs_diff": thread_diff,
        "val0_like_first_pred": p_single0,
        "ref_predictions": [float(v) for v in preds_by_bs["128"]],
    }
    (PRIV_DIR / f"ref_py311_{model_id}.json").write_text(json.dumps(out, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "ref_predictions"}, indent=2))


if __name__ == "__main__":
    main()
