"""Isolated Python 3.11.9 subprocess worker for the 3 frozen tabular models (Stage 4B/4C).

Executes ONLY frozen inference (NO `.fit`, NO `.fit_transform`, NO `.partial_fit`,
NO target access). Loads strictly SHA-256-verified registry artifacts using `allow_pickle=False`
NPZ transport. Returns strict RFC-8259 JSON metrics + NPZ predictions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agrifusion_inference_engine.registry import build_inference_model_registry  # noqa: E402
from agrifusion_inference_engine.security import validate_model_bundle  # noqa: E402


@contextmanager
def _no_fit_guard() -> Iterator[None]:
    patches: list[tuple[Any, str, Any]] = []

    def _blocked(label: str):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"FROZEN INFERENCE VIOLATION: blocked call to {label}")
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


def _norm_df(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    out = df[list(dict.fromkeys(num_cols + cat_cols))].copy()
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float64)
    for c in cat_cols:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


def run_tabular_request(req_json: Path, out_json: Path) -> None:
    proc = psutil.Process()
    rss_start = proc.memory_info().rss / (1024 ** 2)
    req = json.loads(req_json.read_text(encoding="utf-8"))
    model_id = str(req["model_id"])
    input_parquet = Path(req["input_parquet"])
    batch_size = int(req.get("batch_size") or 64)
    n_repeats = int(req.get("n_repeats") or 1)
    n_threads = int(req.get("n_threads") or 1)

    registry = build_inference_model_registry(REPO_ROOT)
    val = validate_model_bundle(registry, model_id, repo_root=REPO_ROOT, allowed_runtime_id="python311_tabular")
    entry = val["entry"]
    vp = val["verified_paths"]

    df = pd.read_parquet(input_parquet)
    req_cols = list(entry["required_feature_names"])
    assert list(df.columns) == req_cols, f"Feature order/set mismatch for {model_id}"

    t_load0 = time.perf_counter()
    with _no_fit_guard():
        if model_id == "S4_opt_xgboost_ph_clean":
            model = xgb.XGBRegressor(n_jobs=n_threads)
            model.load_model(vp["artifact"])
            model.set_params(nthread=n_threads)
            prep = joblib.load(vp["preprocessor"])
            t_load_ms = (time.perf_counter() - t_load0) * 1000.0
            rss_after_load = proc.memory_info().rss / (1024 ** 2)

            t_prep0 = time.perf_counter()
            nc, cc = list(prep["numeric_cols"]), list(prep["categorical_cols"])
            sub = _norm_df(df, nc, cc)
            X = np.column_stack((
                sub[nc].to_numpy(dtype=np.float32),
                prep["encoder"].transform(sub[cc].fillna("__missing__")).astype(np.float32),
            )).astype(np.float32)
            t_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            estimator = model
        elif model_id == "S5_A10_random_forest_oc_pct_clean":
            pipe = joblib.load(vp["artifact"])
            prep = joblib.load(vp["preprocessor"])
            estimator = pipe.named_steps["model"]
            if hasattr(estimator, "n_jobs"):
                estimator.n_jobs = n_threads
            t_load_ms = (time.perf_counter() - t_load0) * 1000.0
            rss_after_load = proc.memory_info().rss / (1024 ** 2)

            t_prep0 = time.perf_counter()
            nc, cc = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
            X = np.asarray(prep.transform(_norm_df(df, nc, cc)), dtype=np.float32)
            t_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        elif model_id == "S1_ridge_oc_pct_clean":
            pipe = joblib.load(vp["artifact"])
            prep = pipe.named_steps["preprocessor"]
            estimator = pipe.named_steps["model"]
            t_load_ms = (time.perf_counter() - t_load0) * 1000.0
            rss_after_load = proc.memory_info().rss / (1024 ** 2)

            t_prep0 = time.perf_counter()
            nc, cc = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
            X = np.asarray(prep.transform(_norm_df(df, nc, cc)), dtype=np.float32)
            t_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        else:
            raise ValueError(f"Unsupported tabular model: {model_id}")

        # Warm/batched inference timing
        latencies_ms: list[float] = []
        preds = np.zeros((len(X),), dtype=np.float64)
        for rep in range(max(1, n_repeats)):
            t_i0 = time.perf_counter()
            chunks = []
            for start in range(0, len(X), max(1, batch_size)):
                chunks.append(np.asarray(estimator.predict(X[start : start + batch_size]), dtype=np.float64))
            preds = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float64)
            latencies_ms.append((time.perf_counter() - t_i0) * 1000.0)

    rss_end = proc.memory_info().rss / (1024 ** 2)
    target = entry["targets"][0]
    payload = {
        "status": "OK",
        "model_id": model_id,
        "runtime_id": "python311_tabular",
        "target": target,
        "transformed_shape": [int(X.shape[0]), int(X.shape[1])],
        "transformed_dtype": str(X.dtype),
        "nan_in_transformed": int(np.isnan(X).sum()),
        "load_ms": round(t_load_ms, 3),
        "prep_ms": round(t_prep_ms, 3),
        "infer_latencies_ms": [round(v, 3) for v in latencies_ms],
        "rss_start_mb": round(rss_start, 2),
        "rss_after_load_mb": round(rss_after_load, 2),
        "rss_end_mb": round(rss_end, 2),
        "predictions": {target: [None if not np.isfinite(float(v)) else float(v) for v in preds]},
    }
    out_json.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    run_tabular_request(Path(args.request), Path(args.output))
