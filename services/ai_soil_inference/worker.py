"""Dedicated Isolated CPU AI Soil Inference Worker (Option D — Phase 8 Step 6).

Consumes strict allowlist JSON jobs from Redis queue `ai_soil_inference` (`concurrency=1`),
verifies SHA-256 checksums before loading ANY model/preprocessor from read-only mounts,
enforces Step 5 7-pillar reliability assessment, suppresses research-only Ridge/RF models
and implausible outputs, keeps Gate 10/15 BLOCKED (null calibrated intervals/confidence),
and writes results exclusively to `ai_soil_prediction_jobs` & `ai_soil_predictions`.

NEVER touches `soil_profiles`, `soil_field_summary`, `shc_samples`, `wosis_*`, or `fields`.
NEVER performs external GEE RPCs or prints raw coordinates/credentials.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import signal
import socket
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import psycopg2
import psycopg2.extras
import redis
import torch

WORKSPACE = Path(os.environ.get("AGRIFUSION_WORKSPACE", "/workspace"))
API_DIR = WORKSPACE / "services" / "api"
for p in (str(WORKSPACE), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agrifusion_feature_adapter.contracts import load_frozen_feature_contract  # noqa: E402
from agrifusion_feature_adapter.sequence_builder import (  # noqa: E402
    SENSOR_CAPS,
    build_transformer_sequence_row,
    normalize_packed_sequences,
    pack_sequences,
)
from agrifusion_inference_engine.executors import load_pytorch_handle, run_pytorch_inference  # noqa: E402
from agrifusion_inference_engine.lifecycle import BoundedModelCache  # noqa: E402
from agrifusion_inference_engine.registry import TARGET_UNITS, build_inference_model_registry, get_model_entry  # noqa: E402
from agrifusion_inference_engine.security import ArtifactSecurityError, validate_model_bundle  # noqa: E402
from agrifusion_reliability.feature_readiness import (  # noqa: E402
    assess_feature_readiness,
    assess_spatial_compatibility,
    assess_temporal_usability,
)
from agrifusion_reliability.ood_diagnostics import evaluate_multimethod_ood  # noqa: E402
from agrifusion_reliability.policy_engine import evaluate_composite_reliability  # noqa: E402

QUEUE_NAME = os.environ.get("AI_SOIL_QUEUE_NAME", "ai_soil_inference")
HEARTBEAT_KEY = f"{QUEUE_NAME}:heartbeat"
CANCEL_PREFIX = f"{QUEUE_NAME}:cancel:"
IDEM_PREFIX = f"{QUEUE_NAME}:idem:"
WORKER_ID = os.environ.get("WORKER_ID", f"ai-soil-{socket.gethostname()}")
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
DATABASE_URL_SYNC = os.environ.get("DATABASE_URL_SYNC", "")
MAX_CACHED_MODELS = int(os.environ.get("MAX_CACHED_MODELS", "1"))
MAX_PAYLOAD_BYTES = 65536

REQUIRED_JOB_KEYS = {
    "contract_version", "job_id", "org_id", "field_id", "model_id",
    "input_mode", "fixture_index", "sampling_mode", "reference_date",
    "timeout_s", "execution_mode", "experimental_authorized", "submitted_at_utc",
}
ALLOWED_INPUT_MODES = {"dev_fixture", "cached_feature_snapshot"}
ALLOWED_SAMPLING_MODES = {"centroid", "max_interior"}

EXPERIMENTAL_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH ESTIMATE ONLY — NOT scientifically validated for operational "
    "agronomic decisions, fertilizer dosing, or replacing accredited soil laboratory testing. "
    "Gate 10 (conformal prediction intervals) and Gate 15 (independent field-level lab validation) "
    "remain BLOCKED. Organic carbon units are % OC (NOT carbon stock t/ha)."
)

_STOP_EVENT = threading.Event()


def _log(event: str, **fields: Any) -> None:
    """Structured JSON log line strictly free of coordinates, secrets, or tokens."""
    blocked = {"latitude", "longitude", "lat", "lon", "password", "secret", "token", "authorization", "geom"}
    clean = {k: v for k, v in fields.items() if k.lower() not in blocked}
    clean["ts_utc"] = datetime.now(timezone.utc).isoformat()
    clean["worker_id"] = WORKER_ID
    clean["event"] = event
    print(json.dumps(clean, default=str), flush=True)


def _peak_rss_mb() -> float:
    p = psutil.Process()
    mi = p.memory_info()
    return round(float(mi.rss) / (1024 ** 2), 2)


def _validate_job_payload(raw_bytes: str | bytes, allowed_models: set[str]) -> dict[str, Any]:
    raw_str = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else raw_bytes
    if len(raw_str.encode("utf-8")) > MAX_PAYLOAD_BYTES:
        raise ValueError("PAYLOAD_TOO_LARGE")
    obj = json.loads(raw_str)
    if not isinstance(obj, dict):
        raise ValueError("INVALID_PAYLOAD_TYPE")
    if set(obj.keys()) != REQUIRED_JOB_KEYS:
        raise ValueError("UNEXPECTED_OR_MISSING_KEYS")
    if obj["execution_mode"] != "offline_experimental" or obj["experimental_authorized"] is not True:
        raise ValueError("PRODUCTION_MODE_FORBIDDEN")
    if obj["model_id"] not in allowed_models:
        raise ValueError("UNREGISTERED_MODEL")
    if obj["input_mode"] not in ALLOWED_INPUT_MODES:
        raise ValueError("UNSUPPORTED_INPUT_MODE")
    if obj["sampling_mode"] not in ALLOWED_SAMPLING_MODES:
        raise ValueError("UNSUPPORTED_SAMPLING_MODE")
    fi = obj["fixture_index"]
    if fi is not None and (not isinstance(fi, int) or fi < 0 or fi > 127):
        raise ValueError("INVALID_FIXTURE_INDEX")
    # Validate UUID format strictly (prevents injection/path traversal)
    uuid.UUID(str(obj["job_id"]))
    uuid.UUID(str(obj["org_id"]))
    uuid.UUID(str(obj["field_id"]))
    if not (5 <= int(obj["timeout_s"]) <= 120):
        raise ValueError("INVALID_TIMEOUT")
    return obj


class IsolatedAiSoilRunner:
    """In-container unified CPU inference runner supporting ALL 8 frozen bundles / 10 heads."""

    def __init__(self, workspace: Path = WORKSPACE) -> None:
        self.workspace = workspace
        self.registry = build_inference_model_registry(workspace)
        self.allowed_models = {m["model_id"] for m in self.registry["models"]}
        f_ctr = load_frozen_feature_contract()
        self.modality_map = {f["feature_name"]: f["modality"] for f in f_ctr["features"]}
        prof_path = workspace / "services/api/model_development/phase8_step5_output/logs/train_reference_profiles_v1.json"
        profs = json.loads(prof_path.read_text(encoding="utf-8"))
        self.profiles_by_dim = {126: profs["profile_126"], 44: profs["profile_44"]}
        self.fix_path = workspace / "services/api/model_development/phase8_step4_output/private/dev_128_full_private.parquet"
        self.dev_df = pd.read_parquet(self.fix_path)
        self.model_cache = BoundedModelCache(max_cached=MAX_CACHED_MODELS)

    def _load_tabular_handle(self, model_id: str) -> dict[str, Any]:
        """Verify SHA-256 checksums before deserializing frozen XGBoost / RF / Ridge bundles."""
        import joblib
        import xgboost as xgb

        val = validate_model_bundle(self.registry, model_id, repo_root=self.workspace)
        vp = val["verified_paths"]
        entry = val["entry"]
        if model_id == "S4_opt_xgboost_ph_clean":
            est = xgb.XGBRegressor(n_jobs=1)
            est.load_model(str(vp["artifact"]))
            prep = joblib.load(vp["preprocessor"])
            return {"entry": entry, "kind": "xgb", "est": est, "prep": prep}
        if model_id == "S5_A10_random_forest_oc_pct_clean":
            pipe = joblib.load(vp["artifact"])
            prep = joblib.load(vp["preprocessor"])
            est = pipe.named_steps["model"]
            est.n_jobs = 1
            return {"entry": entry, "kind": "rf", "est": est, "prep": prep}
        if model_id == "S1_ridge_oc_pct_clean":
            pipe = joblib.load(vp["artifact"])
            return {"entry": entry, "kind": "ridge", "est": pipe.named_steps["model"], "prep": pipe.named_steps["preprocessor"]}
        raise ArtifactSecurityError(f"Unsupported tabular model_id: {model_id}")

    def _run_tabular_inference(self, handle: dict[str, Any], df_in: pd.DataFrame, batch_size: int = 64) -> dict[str, np.ndarray]:
        kind = handle["kind"]
        prep = handle["prep"]
        est = handle["est"]
        tgt = handle["entry"]["targets"][0]
        if kind == "xgb":
            nc, cc = list(prep["numeric_cols"]), list(prep["categorical_cols"])
            sub = df_in[list(dict.fromkeys(nc + cc))].copy()
            for c in nc:
                sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
            for c in cc:
                sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
            X = np.column_stack((sub[nc].to_numpy(dtype=np.float32), prep["encoder"].transform(sub[cc].fillna("__missing__")).astype(np.float32))).astype(np.float32)
        else:
            nc, cc = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
            sub = df_in[list(dict.fromkeys(nc + cc))].copy()
            for c in nc:
                sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
            for c in cc:
                sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
            X = np.asarray(prep.transform(sub), dtype=np.float32)
        chunks = [np.asarray(est.predict(X[i : i + batch_size]), dtype=np.float64) for i in range(0, len(X), batch_size)]
        return {tgt: np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float64)}

    def predict_rows(self, model_id: str, df_sub: pd.DataFrame, ref_dates: list[str], *, batch_size: int = 64) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        entry = get_model_entry(self.registry, model_id)
        req_cols = list(entry["required_feature_names"])
        uses_seq = len(entry["required_temporal_sequences"]) > 0
        t0 = time.perf_counter()

        if entry["runtime_id"] == "python314_torch":
            handle, cache_hit, load_ms = self.model_cache.get_or_load(
                model_id, lambda: load_pytorch_handle(self.registry, model_id, repo_root=self.workspace)
            )
            prep = handle["prep"]
            base_prep = prep.base if handle["is_multitask"] else prep
            sub = df_sub[req_cols].copy()
            for c in req_cols:
                if c == "ter_landform_class":
                    sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
                else:
                    sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
            static_x = np.asarray(base_prep.static_transformer.transform(sub), dtype=np.float32)
            seq_norm = None
            seq_recs = None
            if uses_seq:
                seq_recs = [
                    build_transformer_sequence_row(
                        reference_date=ref_dates[i],
                        s1_seq_raw=df_sub.iloc[i]["s1_temporal_seq_json"],
                        s2_seq_raw=df_sub.iloc[i]["s2_temporal_seq_json"],
                        ls_seq_raw=df_sub.iloc[i]["ls_temporal_seq_json"],
                    )
                    for i in range(len(df_sub))
                ]
                packed = pack_sequences(seq_recs, caps=SENSOR_CAPS, enforce_cutoff_check=True)
                seq_norm = normalize_packed_sequences(packed, handle["seq_sensors"], base_prep.seq_mean, base_prep.seq_std)
            exec_res = run_pytorch_inference(handle, static_x, seq_norm, batch_size=batch_size, n_threads=1)
            preds = exec_res["predictions"]
        else:
            handle, cache_hit, load_ms = self.model_cache.get_or_load(
                model_id, lambda: self._load_tabular_handle(model_id)
            )
            preds = self._run_tabular_inference(handle, df_sub[req_cols], batch_size=batch_size)
            seq_recs = None

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return preds, {
            "entry": entry,
            "cache_hit": cache_hit,
            "load_ms": round(load_ms, 3),
            "total_ms": total_ms,
            "seq_records": seq_recs,
        }

    def assess_field_fixture(
        self,
        *,
        job_id: str,
        model_id: str,
        fixture_index: int,
        sampling_mode: str,
        geometry_metrics: dict[str, Any] | None,
        ref_date_override: str | None = None,
    ) -> list[dict[str, Any]]:
        row_df = self.dev_df.iloc[[fixture_index]].reset_index(drop=True)
        row_date = str(row_df.iloc[0]["sample_date"])[:10]
        preds, meta = self.predict_rows(model_id, row_df, [row_date], batch_size=1)
        entry = meta["entry"]
        req_cols = list(entry["required_feature_names"])
        row_dict = {c: (None if pd.isna(row_df.iloc[0][c]) else row_df.iloc[0][c]) for c in req_cols}
        uses_seq = len(entry["required_temporal_sequences"]) > 0
        seq_rec = meta["seq_records"][0] if (uses_seq and meta["seq_records"]) else None
        prof = self.profiles_by_dim[len(req_cols)]

        fr = assess_feature_readiness(
            row_dict, required_cols=req_cols, modality_map=self.modality_map,
            uses_sequences=uses_seq, sequence_record=seq_rec,
        )
        tu = assess_temporal_usability(seq_rec, required_sensors=tuple(entry["required_temporal_sequences"]))
        sc = assess_spatial_compatibility(geometry_metrics, sampling_mode=sampling_mode)
        # Dev fixtures are verified inside India bbox in Step 3 addendum; coordinates never leave container.
        ood = evaluate_multimethod_ood(row_dict, prof, in_india_bbox=True)

        art_hash = str(entry.get("artifact_sha256") or "")
        out_records: list[dict[str, Any]] = []
        for tgt in entry["targets"]:
            rv = float(preds[tgt][0])
            prov_ref = hashlib.sha256(f"{job_id}|{model_id}|{tgt}|{fixture_index}".encode("utf-8")).hexdigest()[:20]
            rel = evaluate_composite_reliability(
                request_id=job_id,
                model_entry=entry,
                target=tgt,
                raw_value=rv,
                feature_readiness=fr,
                temporal_usability=tu,
                spatial_compatibility=sc,
                ood_diagnostics=ood,
                operational_date_status="OFFLINE_DEV_FIXTURE_NOT_LIVE_FIELD_GEE",
                provenance_ref=prov_ref,
            )
            rel["model_checksum_sha256_prefix16"] = art_hash[:16]
            rel["runtime_id"] = "linux_cpu_py311_container"
            rel["reference_date"] = ref_date_override or row_date
            rel["latency_ms"] = meta["total_ms"]
            rel["cache_hit"] = meta["cache_hit"]
            rel["load_ms"] = meta["load_ms"]
            out_records.append(rel)
        return out_records


def _compute_field_geom_metrics_in_memory(conn, field_id: str, org_id: str) -> dict[str, Any] | None:
    """Compute non-coordinate UTM geometry metrics strictly inside worker (zero external GPS)."""
    from pyproj import Transformer
    from shapely import wkb
    from shapely.ops import polylabel, transform

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT ST_AsBinary(geom), ST_Y(ST_Centroid(geom)), ST_X(ST_Centroid(geom))
            FROM fields
            WHERE id = %s AND org_id = %s AND deleted_at IS NULL
            """,
            (field_id, org_id),
        )
        row = cur.fetchone()
    if not row or not row[0]:
        return None
    geom = wkb.loads(bytes(row[0]))
    lat_c, lon_c = float(row[1]), float(row[2])
    zone = int(math.floor((lon_c + 180.0) / 6.0) + 1)
    epsg = (32600 if lat_c >= 0 else 32700) + zone
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    g_utm = transform(tf.transform, geom)
    if not g_utm.is_valid:
        g_utm = g_utm.buffer(0)
    polys = list(g_utm.geoms) if hasattr(g_utm, "geoms") else [g_utm]
    holes = sum(len(p.interiors) for p in polys)
    centroid = g_utm.centroid
    c_dist = float(g_utm.boundary.distance(centroid)) if g_utm.contains(centroid) else -float(g_utm.boundary.distance(centroid))
    main_poly = max(polys, key=lambda p: p.area)
    mip = polylabel(main_poly, tolerance=0.5)
    mi_dist = float(main_poly.boundary.distance(mip))
    return {
        "field_alias": "authorized_field_in_memory",
        "area_ha_utm": round(float(g_utm.area) / 10000.0, 6),
        "interior_hole_count": holes,
        "centroid_signed_dist_to_boundary_m": round(c_dist, 3),
        "max_interior_point_clearance_m": round(mi_dist, 3),
    }


def _run_selftest() -> None:
    """In-container real CPU benchmark & numerical parity check vs sealed Step 4 predictions."""
    import pyarrow.parquet as pq

    runner = IsolatedAiSoilRunner(WORKSPACE)
    s4_pq = WORKSPACE / "services/api/model_development/phase8_step4_output/private/dev_128_predictions_private.parquet"
    ref_df = pq.read_table(s4_pq).to_pandas()
    ref_dates = runner.dev_df["sample_date"].astype(str).str.slice(0, 10).tolist()

    results = []
    rss_start = _peak_rss_mb()
    for m in runner.registry["models"]:
        mid = m["model_id"]
        runner.model_cache.clear_all()
        t_cold = time.perf_counter()
        preds_c, meta_c = runner.predict_rows(mid, runner.dev_df, ref_dates, batch_size=64)
        cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 3)
        t_warm = time.perf_counter()
        preds_w, _ = runner.predict_rows(mid, runner.dev_df, ref_dates, batch_size=64)
        warm_ms = round((time.perf_counter() - t_warm) * 1000.0, 3)
        rss_after = _peak_rss_mb()
        for tgt in m["targets"]:
            ref_v = ref_df[f"{mid}__{tgt}"].to_numpy(dtype=np.float64)
            got_v = np.asarray(preds_w[tgt], dtype=np.float64)
            max_diff = float(np.max(np.abs(got_v - ref_v)))
            rep_diff = float(np.max(np.abs(got_v - np.asarray(preds_c[tgt], dtype=np.float64))))
            tol = 1e-4 if m["runtime_id"] == "python314_torch" else 1e-5
            results.append({
                "model_id": mid,
                "target": tgt,
                "n_rows": len(got_v),
                "load_ms": meta_c["load_ms"],
                "cold_128_ms": cold_ms,
                "warm_128_ms": warm_ms,
                "throughput_rows_per_s": round(len(got_v) / max(warm_ms / 1000.0, 1e-6), 1),
                "max_abs_diff_vs_step4": round(max_diff, 10),
                "repeat_diff": round(rep_diff, 10),
                "tol_check": max_diff <= tol,
                "rss_mb": rss_after,
                "non_finite": int((~np.isfinite(got_v)).sum()),
            })
    summary = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "rss_start_mb": rss_start,
        "rss_end_mb": _peak_rss_mb(),
        "all_tol_pass": all(r["tol_check"] for r in results),
        "heads": results,
    }
    print(json.dumps(summary, indent=2), flush=True)


def _heartbeat_loop(r: redis.Redis) -> None:
    while not _STOP_EVENT.is_set():
        try:
            r.setex(HEARTBEAT_KEY, 30, json.dumps({"worker_id": WORKER_ID, "rss_mb": _peak_rss_mb()}))
        except Exception:
            pass
        _STOP_EVENT.wait(10.0)


def _process_job(runner: IsolatedAiSoilRunner, r: redis.Redis, raw_msg: bytes) -> None:
    try:
        payload = _validate_job_payload(raw_msg, runner.allowed_models)
    except Exception as exc:
        _log("job_rejected", error_code=str(exc)[:60])
        return

    job_id = payload["job_id"]
    org_id = payload["org_id"]
    field_id = payload["field_id"]
    model_id = payload["model_id"]
    timeout_s = int(payload["timeout_s"])

    # Duplicate delivery lock in Redis
    idem_key = f"{IDEM_PREFIX}{job_id}"
    if not r.set(idem_key, "1", nx=True, ex=3600):
        _log("job_duplicate_skipped", job_id=job_id)
        return

    conn = psycopg2.connect(DATABASE_URL_SYNC)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT status, cancel_requested FROM ai_soil_prediction_jobs WHERE id = %s AND org_id = %s",
                (job_id, org_id),
            )
            jrow = cur.fetchone()
            if not jrow:
                _log("job_not_found_in_db", job_id=job_id)
                return
            if jrow[1] or jrow[0] == "cancelled" or r.exists(f"{CANCEL_PREFIX}{job_id}"):
                cur.execute(
                    "UPDATE ai_soil_prediction_jobs SET status='cancelled', completed_at=now(), updated_at=now() WHERE id=%s",
                    (job_id,),
                )
                conn.commit()
                _log("job_cancelled_before_start", job_id=job_id)
                return
            cur.execute(
                "UPDATE ai_soil_prediction_jobs SET status='running', worker_id=%s, attempt_count=attempt_count+1, started_at=now(), updated_at=now() WHERE id=%s",
                (WORKER_ID, job_id),
            )
            conn.commit()

        geom_metrics = _compute_field_geom_metrics_in_memory(conn, field_id, org_id)

        def _execute() -> list[dict[str, Any]]:
            return runner.assess_field_fixture(
                job_id=job_id,
                model_id=model_id,
                fixture_index=int(payload["fixture_index"] or 0),
                sampling_mode=payload["sampling_mode"],
                geometry_metrics=geom_metrics,
                ref_date_override=payload["reference_date"],
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_execute)
            try:
                records = fut.result(timeout=timeout_s)
            except concurrent.futures.TimeoutError:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE ai_soil_prediction_jobs SET status='timed_out', error_code='INFERENCE_TIMEOUT', error_message='Job exceeded timeout budget', completed_at=now(), updated_at=now() WHERE id=%s",
                        (job_id,),
                    )
                    conn.commit()
                _log("job_timed_out", job_id=job_id, timeout_s=timeout_s)
                return

        # Re-check cooperative cancel before persisting
        if r.exists(f"{CANCEL_PREFIX}{job_id}"):
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE ai_soil_prediction_jobs SET status='cancelled', completed_at=now(), updated_at=now() WHERE id=%s",
                    (job_id,),
                )
                conn.commit()
            _log("job_cancelled_after_infer", job_id=job_id)
            return

        any_withheld = any(not rec["display_eligible"] for rec in records)
        final_status = "completed_withheld" if any_withheld else "succeeded"

        with conn.cursor() as cur:
            for rec in records:
                cur.execute(
                    """
                    INSERT INTO ai_soil_predictions (
                        job_id, org_id, field_id, model_id, model_artifact_version,
                        model_checksum_sha256_prefix16, runtime_id, target_variable,
                        output_unit, predicted_value, raw_value_available, display_eligible,
                        reliability_tier, reliability_flags_json, suppression_reasons_json,
                        feature_availability_json, ood_warnings_json, spatial_compatibility_json,
                        temporal_usability_json, reference_date, data_provenance_json,
                        scientific_context_json, calibration_status,
                        calibrated_prediction_interval_json, calibrated_confidence_pct,
                        experimental_disclaimer, experimental_only, production_serving_authorized,
                        execution_latency_ms
                    ) VALUES (
                        %s,%s,%s,%s,%s,
                        %s,%s,%s,
                        %s,%s,%s,%s,
                        %s,%s,%s,
                        %s,%s,%s,
                        %s,%s,%s,
                        %s,'CALIBRATION_UNAVAILABLE_BLOCKED',
                        NULL,NULL,
                        %s,true,false,
                        %s
                    )
                    ON CONFLICT (job_id, target_variable) DO NOTHING
                    """,
                    (
                        job_id, org_id, field_id, rec["model_id"], "phase6_step8_frozen_v1",
                        rec["model_checksum_sha256_prefix16"], rec["runtime_id"], rec["target_variable"],
                        rec["output_unit"], rec["public_predicted_value"], rec["raw_predicted_value_available"], rec["display_eligible"],
                        rec["reliability_tier"], json.dumps(rec["reliability_flags"]), json.dumps(rec["suppression_reasons"]),
                        json.dumps(rec["feature_readiness"]), json.dumps(rec["ood_diagnostics"]), json.dumps(rec["spatial_compatibility"]),
                        json.dumps(rec["temporal_usability"]), rec["reference_date"],
                        json.dumps({"source_mode": payload["input_mode"], "provenance_ref": rec["provenance_ref"], "external_gee_called": False}),
                        json.dumps(rec["scientific_context"]),
                        EXPERIMENTAL_DISCLAIMER,
                        rec["latency_ms"],
                    ),
                )
            cur.execute(
                "UPDATE ai_soil_prediction_jobs SET status=%s, completed_at=now(), updated_at=now() WHERE id=%s",
                (final_status, job_id),
            )
            conn.commit()
        _log("job_completed", job_id=job_id, model_id=model_id, status=final_status, n_heads=len(records), rss_mb=_peak_rss_mb())
    except Exception as exc:
        try:
            conn.rollback()
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE ai_soil_prediction_jobs SET status='failed', error_code='WORKER_ERROR', error_message=%s, completed_at=now(), updated_at=now() WHERE id=%s",
                    (str(type(exc).__name__), job_id),
                )
                conn.commit()
        except Exception:
            pass
        _log("job_failed", job_id=job_id, error_type=type(exc).__name__)
    finally:
        conn.close()


def main() -> None:
    if "--selftest" in sys.argv:
        _run_selftest()
        return

    def _sig(_signum, _frame):
        _STOP_EVENT.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    _log("worker_starting", queue=QUEUE_NAME, max_cached=MAX_CACHED_MODELS, torch=torch.__version__)
    runner = IsolatedAiSoilRunner(WORKSPACE)
    r = redis.from_url(REDIS_URL, socket_connect_timeout=5, socket_timeout=10)
    hb = threading.Thread(target=_heartbeat_loop, args=(r,), daemon=True)
    hb.start()
    _log("worker_ready", model_count=len(runner.allowed_models), rss_mb=_peak_rss_mb())

    while not _STOP_EVENT.is_set():
        try:
            item = r.blpop(QUEUE_NAME, timeout=2)
            if item is not None:
                _, raw_msg = item
                _process_job(runner, r, raw_msg)
        except redis.RedisError:
            _log("redis_transient_error")
            time.sleep(2.0)

    r.delete(HEARTBEAT_KEY)
    _log("worker_stopped")


if __name__ == "__main__":
    main()
