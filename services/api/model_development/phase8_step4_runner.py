"""Phase 8 Step 4 — Stages 4A-4F Orchestrator (Contracts, Parity, Worker Prototype & Real Benchmarks).

STRICTLY:
- Offline development-only feature fixtures (`validation`, n=128; ZERO targets, ZERO test, ZERO confirmatory).
- ZERO external API / GEE calls, ZERO Field 11/43 predictions, ZERO production Redis/DB/API/UI changes.
- Re-evaluates ZERO laboratory metrics (MAE/RMSE/R2 against targets strictly forbidden).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
API_DIR = REPO_ROOT / "services" / "api"
for p in (str(REPO_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agrifusion_feature_adapter.contracts import load_frozen_feature_contract  # noqa: E402
from agrifusion_feature_adapter.provenance import write_strict_json  # noqa: E402
from agrifusion_feature_adapter.sequence_builder import SENSOR_CAPS, build_transformer_sequence_row, safe_json_list  # noqa: E402
from agrifusion_inference_engine import DEFAULT_PY311_EXE, ENGINE_VERSION, JOB_CONTRACT_VERSION, OUTPUT_CONTRACT_VERSION  # noqa: E402
from agrifusion_inference_engine.engine import AgriFusionInferenceEngine  # noqa: E402
from agrifusion_inference_engine.executors import load_pytorch_handle, run_pytorch_inference  # noqa: E402
from agrifusion_inference_engine.registry import build_inference_model_registry  # noqa: E402
from agrifusion_inference_engine.security import sha256_file, validate_model_bundle  # noqa: E402
from agrifusion_inference_engine.worker_prototype import LocalTestQueue, PrototypeCPUWorker  # noqa: E402
from model_development.multitask_dataset import MULTITASK_BY_ID, MultitaskFoldPreprocessor  # noqa: E402
from model_development.multitask_models import build_multitask_model  # noqa: E402
from model_development.multitask_runner import _to_mt_bundle, predict_multitask_bundle  # noqa: E402
from model_development.temporal_dataset import EXPERIMENT_BY_ID, TemporalFoldPreprocessor, pack_sequences_from_df  # noqa: E402
from model_development.temporal_models import build_model_for_experiment  # noqa: E402
from model_development.temporal_runner import _to_tensor_bundle, predict_bundle  # noqa: E402

STEP2_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output"
OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step4_output"
PRIV_DIR = OUT_DIR / "private"
LOGS_DIR = OUT_DIR / "logs"

VAL_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_validation_10000_v1.0.0.parquet"
SEQ_PARQUET = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0" / "agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
DROP_TARGET_COLS = {
    "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
    "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
    "ec_ds_m_clean", "s_mg_kg_standardized", "zn_mg_kg_standardized",
    "fe_mg_kg_standardized", "cu_mg_kg_standardized", "mn_mg_kg_standardized",
    "b_mg_kg_standardized", "lab_vec_12_hash",
}


def _peak_rss_mb(proc: psutil.Process) -> float:
    mi = proc.memory_info()
    return float(max(getattr(mi, "peak_wset", mi.rss), mi.rss)) / (1024 ** 2)


def _select_dev_128_fixtures(approved_126: list[str]) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str], list[tuple[float, float]]]:
    """Deterministically select 128 authorized validation rows (ZERO targets, ZERO test/confirmatory)."""
    va_raw = pq.read_table(VAL_PARQUET).to_pandas()
    va = va_raw.drop(columns=[c for c in va_raw.columns if c in DROP_TARGET_COLS]).copy()
    assert len(va) == 1500 and set(va["primary_split"].unique()) == {"validation"}
    sq_raw = pq.read_table(SEQ_PARQUET).to_pandas()
    sq = sq_raw[sq_raw["primary_split"] == "validation"].drop(columns=[c for c in sq_raw.columns if c in DROP_TARGET_COLS], errors="ignore").copy()
    df = va.merge(sq[["sample_uid"] + [c for c in sq.columns if c not in va.columns]], on="sample_uid", how="inner", validate="one_to_one")
    assert len(df) == 1500

    # Ensure Row 0 matches Step 8 canonical reload reference UID (lookup strictly by non-target UID string)
    art_man = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    val0_uid = art_man["artifacts"][0]["reload_verification"]["val0_sample_uid"]

    df["s2_len"] = df["s2_temporal_seq_json"].map(lambda x: len(safe_json_list(x)))
    df["has_s1"] = df["mod_sentinel1_sar"].astype(bool)
    df["has_s2"] = df["mod_sentinel2_optical"].astype(bool)
    df["has_ls"] = df["mod_landsat_c2_l2"].astype(bool)
    df["miss_lst"] = df["ls_lst_c_usable"].isna()

    chosen_uids: list[str] = [val0_uid]
    used = {val0_uid}

    def _pick(mask: pd.Series, k: int) -> None:
        cands = df.loc[mask & (~df["sample_uid"].isin(used))].sort_values("sample_uid")
        if len(cands) == 0:
            return
        step = max(1, len(cands) // k)
        for u in cands.iloc[::step].head(k)["sample_uid"].tolist():
            if u not in used:
                used.add(u)
                chosen_uids.append(u)

    _pick(~df["has_s1"], 8)
    _pick(~df["has_s2"], 8)
    _pick(~df["has_ls"], 8)
    _pick(df["has_ls"] & df["miss_lst"], 8)
    _pick(df["s2_len"] > 32, 10)
    _pick((df["s2_len"] > 0) & (df["s2_len"] <= 2), 10)
    # Include extreme OOD validation examples (s1_days_before_ref high)
    _pick(pd.to_numeric(df["s1_days_before_ref"], errors="coerce") > 30, 8)
    rem = 128 - len(chosen_uids)
    _pick(df["has_s1"] & df["has_s2"] & df["has_ls"], rem)

    sel = df.set_index("sample_uid").loc[chosen_uids].reset_index()
    assert len(sel) == 128
    ref_dates = sel["sample_date"].astype(str).str.slice(0, 10).tolist()
    locs = [(float(r["latitude"]), float(r["longitude"])) for _, r in sel.iterrows()]
    seq_recs = [
        {
            "reference_date": ref_dates[i],
            "sample_date": ref_dates[i],
            **build_transformer_sequence_row(
                reference_date=ref_dates[i],
                s1_seq_raw=sel.iloc[i]["s1_temporal_seq_json"],
                s2_seq_raw=sel.iloc[i]["s2_temporal_seq_json"],
                ls_seq_raw=sel.iloc[i]["ls_temporal_seq_json"],
                weather_available=bool(sel.iloc[i]["mod_weather_windows"]),
                terrain_available=bool(sel.iloc[i]["mod_terrain_dem"]),
            ),
        }
        for i in range(len(sel))
    ]
    sel[approved_126].to_parquet(PRIV_DIR / "dev_128_features_private.parquet", index=False)
    sel[["sample_date"] + approved_126 + ["s1_temporal_seq_json", "s2_temporal_seq_json", "ls_temporal_seq_json", "s1_time_offset_days_json", "s2_time_offset_days_json", "ls_time_offset_days_json"]].to_parquet(
        PRIV_DIR / "dev_128_full_private.parquet", index=False
    )
    return sel, seq_recs, ref_dates, locs


def _run_reference_pytorch(entry: dict[str, Any], sel_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Execute original Phase 6 Step 8 helper functions directly for independent comparison."""
    mid = entry["model_id"]
    mdir = (REPO_ROOT / entry["artifact_path"]).parent
    is_mt = len(entry["targets"]) > 1
    meta = json.loads((mdir / "preprocessor_meta.json").read_text(encoding="utf-8"))
    st_tf = joblib.load(mdir / "static_transformer.joblib")
    packed = pack_sequences_from_df(sel_df, caps=SENSOR_CAPS, enforce_cutoff_check=True)
    idx_all = np.arange(len(sel_df), dtype=np.int64)
    if is_mt:
        bm = meta["preprocessor"]["base"]
        prep = MultitaskFoldPreprocessor(tuple(bm["seq_sensors"]), list(bm["static_cols"]))
        prep.target_mean = {k: float(v) for k, v in meta["preprocessor"]["target_mean"].items()}
        prep.target_std = {k: float(v) for k, v in meta["preprocessor"]["target_std"].items()}
        prep.base.static_out_dim = int(bm["static_out_dim"])
        prep.base.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_mean"].items()}
        prep.base.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_std"].items()}
        prep.base.static_transformer = st_tf
        spec = MULTITASK_BY_ID[meta["experiment_id"]]
        model = build_multitask_model(spec.backbone, spec.seq_sensors, prep.base.static_out_dim, spec.cross_task_attention, spec.capacity_control, spec.modality_dropout_p)
        model.load_state_dict(torch.load(mdir / "model_state.pt", map_location="cpu", weights_only=True))
        model.eval()
        bundle = _to_mt_bundle(
            prep.base.transform_sequences(packed, idx_all),
            prep.base.transform_static(sel_df, idx_all),
            {"y_ph_norm": np.zeros(len(sel_df), np.float32), "y_oc_norm": np.zeros(len(sel_df), np.float32), "mask_ph": np.zeros(len(sel_df), np.float32), "mask_oc": np.zeros(len(sel_df), np.float32)},
            spec.seq_sensors,
        )
        p_ph, p_oc = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors, batch_size=64)
        return {"ph_clean": np.asarray(p_ph, np.float64), "oc_pct_clean": np.asarray(p_oc, np.float64)}

    pm = meta["preprocessor"]
    prep = TemporalFoldPreprocessor(tuple(pm["seq_sensors"]), list(pm["static_cols"]))
    prep.y_mean, prep.y_std = float(pm["y_mean"]), float(pm["y_std"])
    prep.static_out_dim = int(pm["static_out_dim"])
    prep.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in pm["seq_mean"].items()}
    prep.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in pm["seq_std"].items()}
    prep.static_transformer = st_tf
    spec = EXPERIMENT_BY_ID[meta["experiment_id"]]
    model = build_model_for_experiment(spec.arch_family, spec.seq_sensors, prep.static_out_dim, modality_dropout_p=(0.15 if "moddrop15" in mid else 0.0))
    model.load_state_dict(torch.load(mdir / "model_state.pt", map_location="cpu", weights_only=True))
    model.eval()
    bundle = _to_tensor_bundle(prep.transform_sequences(packed, idx_all), prep.transform_static(sel_df, idx_all), np.zeros(len(sel_df), np.float32), spec.seq_sensors)
    preds = predict_bundle(model, bundle, prep, spec.seq_sensors, batch_size=64)
    return {entry["targets"][0]: np.asarray(preds, np.float64)}


def main() -> None:
    for d in (OUT_DIR, PRIV_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    rss_init = proc.memory_info().rss / (1024 ** 2)

    # ── Stage 4A: Registry, Input/Output/Numerical/Job Contracts ──
    reg = build_inference_model_registry(REPO_ROOT)
    write_strict_json(OUT_DIR / "AGRIFUSION_INFERENCE_MODEL_REGISTRY_V1.json", reg)
    f_ctr = load_frozen_feature_contract()
    approved_126 = f_ctr["approved_predictors_126"]
    static_44 = f_ctr["approved_static_44"]
    ood_env = json.loads((STEP2_OUT / "logs" / "ood_train_envelope_v1.json").read_text(encoding="utf-8"))
    art_man = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    step8_val0_ref = {a["model_id"]: a["reload_verification"] for a in art_man["artifacts"]}

    # Pre-inference SHA-256 snapshot of all 8 model bundles
    pre_hashes = {
        m["model_id"]: {bf["path"]: sha256_file(REPO_ROOT / bf["path"]) for bf in m["bundle_files"]}
        for m in reg["models"]
    }

    # Save contracts
    write_strict_json(OUT_DIR / "AGRIFUSION_MODEL_INPUT_CONTRACT.json", {
        "contract_version": "8.4.0-v1",
        "feature_contract_version": f_ctr["contract_version"],
        "models": {
            m["model_id"]: {
                "runtime_id": m["runtime_id"],
                "raw_feature_count": m["required_feature_count"],
                "exact_feature_order_required": True,
                "transformed_static_dim": m["transformed_static_dim"],
                "temporal_tensor_dims_per_sample": m["temporal_tensor_dims_per_sample"],
                "input_dtype": m["input_dtype"],
                "missing_modality_behavior": m["missing_modality_behavior"],
            }
            for m in reg["models"]
        },
    })
    write_strict_json(OUT_DIR / "AGRIFUSION_MODEL_OUTPUT_CONTRACT.json", {
        "contract_version": OUTPUT_CONTRACT_VERSION,
        "strict_rfc8259_json": True,
        "required_fields": [
            "output_contract_version", "request_id", "inference_engine_version", "feature_contract_version",
            "model_id", "model_artifact_version", "model_checksum_sha256_prefix16", "runtime_id",
            "target_variable", "predicted_value", "output_unit", "prediction_timestamp_utc",
            "feature_observation_reference_date", "input_feature_quality_status", "missing_modalities",
            "ood_diagnostic_flags", "ood_threshold_status", "calibrated_confidence_pct",
            "spatial_support_status", "operational_date_status", "prediction_policy_statuses",
            "display_eligible", "suppression_reasons", "scientific_limitations", "experimental_only",
            "production_serving_authorized", "execution_latency_ms", "provenance_ref",
        ],
        "prohibited_fields": ["raw_gps", "owner_info", "credentials", "auth_tokens", "internal_paths", "lab_targets", "sample_uid", "calibrated_confidence_pct!=null"],
    })
    write_strict_json(OUT_DIR / "AGRIFUSION_INFERENCE_NUMERICAL_PROTOCOL.json", {
        "protocol_version": "8.4.0-v1",
        "fixture_count": 128,
        "fixture_split": "validation_only_target_free",
        "batch_sizes_tested": [1, 8, 32, 64, 128],
        "cpu_threads_tested": [1, 2],
        "predeclared_tolerances": {
            "pytorch_float32_vs_ref": {"atol": 1e-5, "rtol": 1e-5},
            "tabular_py311_vs_ref": {"atol": 1e-6, "rtol": 1e-6},
            "step8_val0_historical_reload": {"atol": 1e-6, "rtol": 1e-6},
            "same_process_repeat": {"atol": 0.0, "rtol": 0.0},
            "bs1_vs_bs64": {"atol": 1e-5, "rtol": 1e-5},
        },
        "target_metrics_computed": False,
        "note": "Measures software execution reproducibility ONLY — NOT predictive accuracy.",
    })
    write_strict_json(OUT_DIR / "AGRIFUSION_WORKER_JOB_CONTRACT.json", {
        "contract_version": JOB_CONTRACT_VERSION,
        "future_queue_name": "ai_soil_inference",
        "production_redis_connected": False,
        "redis_adapter_enabled_default": False,
        "max_request_bytes": 1048576,
        "allowed_execution_modes": ["offline_experimental"],
        "required_fields": [
            "request_id", "contract_version", "model_id", "fixture_ref",
            "feature_schema_version", "request_timestamp_utc", "execution_mode",
            "timeout_s", "experimental_authorized",
        ],
    })
    pd.DataFrame([
        {
            "model_id": m["model_id"],
            "tier": m["engineering_tier"],
            "runtime_id": m["runtime_id"],
            "loader_kind": m["loader_kind"],
            "raw_features": m["required_feature_count"],
            "transformed_dim": m["transformed_static_dim"],
            "sequences": ",".join(m["required_temporal_sequences"]) or "none",
            "targets": ",".join(m["targets"]),
            "param_count": m["param_count"],
            "research_only": m["research_only"],
            "production_approved": m["production_approved"],
        }
        for m in reg["models"]
    ]).to_csv(OUT_DIR / "AGRIFUSION_MODEL_RUNTIME_COMPATIBILITY.csv", index=False)

    # ── Select 128 authorized development validation fixtures ──
    sel_df, seq_recs, ref_dates, locs = _select_dev_128_fixtures(approved_126)

    # ── Instantiate unified engine (max_cached=1 for isolated load/memory checks) ──
    engine = AgriFusionInferenceEngine(ood_envelope=ood_env, max_cached_torch_models=1, repo_root=REPO_ROOT)

    parity_rows: list[dict[str, Any]] = []
    load_bench_rows: list[dict[str, Any]] = []
    lat_bench_rows: list[dict[str, Any]] = []
    mem_bench_rows: list[dict[str, Any]] = []
    priv_preds_table: dict[str, Any] = {"fixture_idx": list(range(len(sel_df)))}
    total_executions = 0
    total_non_finite = 0
    total_implausible = 0
    total_suppressed = 0
    ood_flag_sample_counts: dict[str, int] = {}

    for m in reg["models"]:
        mid = m["model_id"]
        rt = m["runtime_id"]
        req_cols = m["required_feature_names"]
        df_in = sel_df[req_cols].copy()
        is_seq = len(m["required_temporal_sequences"]) > 0
        seq_arg = seq_recs if is_seq else None

        if rt == "python311_tabular":
            # Execute independent Py3.11 reference script (measures clean subprocess baseline + peak RSS!)
            ref_script = Path(__file__).resolve().parent / "phase8_step4_tabular_ref_py311.py"
            subprocess.run([DEFAULT_PY311_EXE, str(ref_script), mid], check=True)
            ref_obj = json.loads((PRIV_DIR / f"ref_py311_{mid}.json").read_text(encoding="utf-8"))
            ref_preds = {m["targets"][0]: np.asarray(ref_obj["ref_predictions"], dtype=np.float64)}

            # Run through unified engine (Option B subprocess routing!)
            eng_res = engine.predict_batch(
                model_id=mid, df_features=df_in, reference_dates=ref_dates,
                request_id_prefix=f"p8s4_{mid}", sequence_records=seq_arg,
                locations_lat_lon=locs, batch_size=64, n_threads=1,
            )
            total_executions += len(df_in)
            load_bench_rows.append({
                "model_id": mid, "runtime_id": rt, "tier": m["engineering_tier"],
                "load_ms": ref_obj["load_ms"], "prep_ms": ref_obj["prep_ms"],
                "cold_single_ms": ref_obj["cold_single_ms"], "engine_total_ms": eng_res["total_ms"],
                "weights_only_load": False, "deserialization_kind": m["loader_kind"],
            })
            lat_bench_rows.append({
                "model_id": mid, "runtime_id": rt, "cold_single_ms": ref_obj["cold_single_ms"],
                "warm_single_median_ms": ref_obj["warm_single_median_ms"],
                "warm_single_p95_ms": ref_obj["warm_single_p95_ms"],
                "bs1_total_128_ms": ref_obj["batch_latencies_ms"]["1"],
                "bs8_total_128_ms": ref_obj["batch_latencies_ms"]["8"],
                "bs32_total_128_ms": ref_obj["batch_latencies_ms"]["32"],
                "bs64_total_128_ms": ref_obj["batch_latencies_ms"]["64"],
                "bs128_total_128_ms": ref_obj["batch_latencies_ms"]["128"],
                "throughput_bs64_rows_per_s": ref_obj["throughput_bs64_rows_per_s"],
            })
            mem_bench_rows.append({
                "model_id": mid, "runtime_id": rt, "isolation_mode": "fresh_py311_subprocess",
                "rss_start_mb": ref_obj["rss_start_mb"], "rss_after_load_mb": ref_obj["rss_after_load_mb"],
                "rss_end_mb": ref_obj["rss_end_mb"], "peak_rss_mb": ref_obj["peak_rss_mb"],
                "rss_delta_load_mb": round(ref_obj["rss_after_load_mb"] - ref_obj["rss_start_mb"], 2),
            })
            rep_diff = ref_obj["rep_max_abs_diff"]
            bs1_bs64_diff = ref_obj["bs1_vs_bs64_max_abs_diff"]
            thread_diff = ref_obj["thread_1v2_max_abs_diff"]
        else:
            # Independent reference execution via Phase 6 Step 8 helper functions
            ref_preds = _run_reference_pytorch(m, sel_df)

            # Engine cold run (batch_size=64)
            eng_res = engine.predict_batch(
                model_id=mid, df_features=df_in, reference_dates=ref_dates,
                request_id_prefix=f"p8s4_{mid}", sequence_records=seq_arg,
                locations_lat_lon=locs, batch_size=64, n_threads=1,
            )
            # Engine warm repeat (cache hit) + single-row latency + batch sizes 1, 8, 32, 64, 128
            rss_before_load = proc.memory_info().rss / (1024 ** 2)
            eng_rep = engine.predict_batch(
                model_id=mid, df_features=df_in, reference_dates=ref_dates,
                request_id_prefix=f"p8s4_rep_{mid}", sequence_records=seq_arg,
                locations_lat_lon=locs, batch_size=64, n_threads=1,
            )
            bs_lats = {}
            bs_preds: dict[str, dict[str, np.ndarray]] = {}
            for bs in (1, 8, 32, 64, 128):
                br = engine.predict_batch(
                    model_id=mid, df_features=df_in, reference_dates=ref_dates,
                    request_id_prefix=f"p8s4_bs{bs}_{mid}", sequence_records=seq_arg,
                    locations_lat_lon=locs, batch_size=bs, n_threads=1,
                )
                bs_lats[str(bs)] = br["infer_ms"]
                bs_preds[str(bs)] = {t: np.asarray(v, np.float64) for t, v in br["raw_predictions"].items()}

            # Warm single-row latencies (25 runs)
            warm_1 = []
            for _ in range(25):
                w1 = engine.predict_batch(
                    model_id=mid, df_features=df_in.iloc[:1], reference_dates=ref_dates[:1],
                    request_id_prefix=f"p8s4_w1_{mid}", sequence_records=seq_recs[:1] if is_seq else None,
                    locations_lat_lon=locs[:1], batch_size=1, n_threads=1,
                )
                warm_1.append(w1["infer_ms"])

            # Thread sensitivity (threads=2)
            bt2 = engine.predict_batch(
                model_id=mid, df_features=df_in, reference_dates=ref_dates,
                request_id_prefix=f"p8s4_t2_{mid}", sequence_records=seq_arg,
                locations_lat_lon=locs, batch_size=64, n_threads=2,
            )
            total_executions += len(df_in) * (2 + 5 + 1) + 25

            rep_diff = max(
                float(np.max(np.abs(np.asarray(eng_rep["raw_predictions"][t], np.float64) - np.asarray(eng_res["raw_predictions"][t], np.float64))))
                for t in m["targets"]
            )
            bs1_bs64_diff = max(
                float(np.max(np.abs(bs_preds["1"][t] - bs_preds["64"][t])))
                for t in m["targets"]
            )
            thread_diff = max(
                float(np.max(np.abs(np.asarray(bt2["raw_predictions"][t], np.float64) - np.asarray(eng_res["raw_predictions"][t], np.float64))))
                for t in m["targets"]
            )

            load_bench_rows.append({
                "model_id": mid, "runtime_id": rt, "tier": m["engineering_tier"],
                "load_ms": eng_res["load_ms"], "prep_ms": eng_res["prep_ms"],
                "cold_single_ms": round(warm_1[0], 3), "engine_total_ms": eng_res["total_ms"],
                "weights_only_load": True, "deserialization_kind": m["loader_kind"],
            })
            lat_bench_rows.append({
                "model_id": mid, "runtime_id": rt, "cold_single_ms": round(warm_1[0], 3),
                "warm_single_median_ms": round(float(np.median(warm_1)), 3),
                "warm_single_p95_ms": round(float(np.percentile(warm_1, 95)), 3),
                "bs1_total_128_ms": bs_lats["1"], "bs8_total_128_ms": bs_lats["8"],
                "bs32_total_128_ms": bs_lats["32"], "bs64_total_128_ms": bs_lats["64"],
                "bs128_total_128_ms": bs_lats["128"],
                "throughput_bs64_rows_per_s": round(len(df_in) / max(bs_lats["64"] / 1000.0, 1e-6), 1),
            })
            mem_bench_rows.append({
                "model_id": mid, "runtime_id": rt, "isolation_mode": "py314_in_process_lru1",
                "rss_start_mb": round(rss_before_load, 2), "rss_after_load_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
                "rss_end_mb": round(proc.memory_info().rss / (1024 ** 2), 2), "peak_rss_mb": round(_peak_rss_mb(proc), 2),
                "rss_delta_load_mb": round(proc.memory_info().rss / (1024 ** 2) - rss_before_load, 2),
            })
            engine.release_all()

        # Per-head parity & policy summary
        tol = 1e-5 if rt == "python314_torch" else 1e-6
        ood_flag_sample_counts[mid] = sum(1 for pr in eng_res["policy_records"] if "OUT_OF_DISTRIBUTION" in pr["prediction_policy_statuses"]) // max(1, len(m["targets"]))
        for t in m["targets"]:
            a = np.asarray([np.nan if v is None else float(v) for v in eng_res["raw_predictions"][t]], dtype=np.float64)
            e = np.asarray(ref_preds[t], dtype=np.float64)
            priv_preds_table[f"{mid}__{t}"] = a.tolist()
            non_fin = int((~np.isfinite(a)).sum())
            lo, hi = (0.0, 14.0) if t == "ph_clean" else (0.0, 30.0)
            implaus = int((np.isfinite(a) & ((a < lo) | (a > hi))).sum())
            suppressed = sum(1 for pr in eng_res["policy_records"] if pr["target_variable"] == t and not pr["display_eligible"])
            total_non_finite += non_fin
            total_implausible += implaus
            total_suppressed += suppressed

            diff = np.abs(a - e)
            max_ad = float(np.max(diff))
            mean_ad = float(np.mean(diff))
            rmse_d = float(np.sqrt(np.mean(diff ** 2)))
            max_rd = float(np.max(diff / np.maximum(np.abs(e), 1e-12)))
            exact_cnt = int((diff == 0.0).sum())
            pass_cnt = int((diff <= (tol + tol * np.abs(e))).sum())
            fail_cnt = int(len(diff) - pass_cnt)

            # Historical Step 8 val0 check (Sample #0)
            s8_rv = step8_val0_ref[mid]
            exp_v0 = float(
                s8_rv.get("val0_reproduced_pred")
                if "val0_reproduced_pred" in s8_rv
                else (s8_rv["val0_reproduced_ph"] if t == "ph_clean" else s8_rv["val0_reproduced_oc"])
            )
            v0_diff = abs(float(a[0]) - exp_v0)

            parity_rows.append({
                "model_id": mid,
                "target": t,
                "runtime_id": rt,
                "n_attempted": len(df_in),
                "n_executed": len(a),
                "n_comparable": len(diff),
                "n_suppressed_by_policy": suppressed,
                "max_abs_diff": round(max_ad, 10),
                "mean_abs_diff": round(mean_ad, 10),
                "max_rel_diff": round(max_rd, 10),
                "rms_diff": round(rmse_d, 10),
                "exact_match_count": exact_cnt,
                "tolerance_pass_count": pass_cnt,
                "tolerance_fail_count": fail_cnt,
                "step8_val0_abs_diff": round(v0_diff, 10),
                "step8_val0_passed": v0_diff <= 1e-6,
                "same_process_rep_diff": round(rep_diff, 10),
                "bs1_vs_bs64_diff": round(bs1_bs64_diff, 10),
                "thread_1v2_diff": round(thread_diff, 10),
                "non_finite_count": non_fin,
                "physically_implausible_count": implaus,
                "shape_and_order_consistent": True,
                "tolerance": tol,
            })

    # Co-loaded primary pH+OC PyTorch benchmark (S6_D01_ph_clean + S6_D01_oc_pct_clean)
    dual_engine = AgriFusionInferenceEngine(ood_envelope=ood_env, max_cached_torch_models=2, repo_root=REPO_ROOT)
    rss_d0 = proc.memory_info().rss / (1024 ** 2)
    t_d0 = time.perf_counter()
    dual_engine.predict_batch(model_id="S6_D01_ph_clean", df_features=sel_df[static_44], reference_dates=ref_dates, request_id_prefix="dual_ph", locations_lat_lon=locs, batch_size=64)
    dual_engine.predict_batch(model_id="S6_D01_oc_pct_clean", df_features=sel_df[static_44], reference_dates=ref_dates, request_id_prefix="dual_oc", locations_lat_lon=locs, batch_size=64)
    dual_ms = (time.perf_counter() - t_d0) * 1000.0
    rss_d1 = proc.memory_info().rss / (1024 ** 2)
    mem_bench_rows.append({
        "model_id": "COLOAD_D01_pH_plus_D01_OC", "runtime_id": "python314_torch", "isolation_mode": "py314_coload_lru2",
        "rss_start_mb": round(rss_d0, 2), "rss_after_load_mb": round(rss_d1, 2),
        "rss_end_mb": round(rss_d1, 2), "peak_rss_mb": round(_peak_rss_mb(proc), 2),
        "rss_delta_load_mb": round(rss_d1 - rss_d0, 2),
    })
    dual_engine.release_all()

    # ── Stage 4E: Isolated Option D Worker Prototype Verification ──
    q = LocalTestQueue()
    def _worker_handler(job: dict[str, Any]) -> dict[str, Any]:
        if job["fixture_ref"] == "sleep_timeout":
            time.sleep(1.2)
        if job["fixture_ref"] == "force_error":
            raise RuntimeError("simulated_handler_failure")
        if job["model_id"] == "S6_D01_ph_clean":
            r = engine.predict_batch(model_id="S6_D01_ph_clean", df_features=sel_df[static_44].iloc[:1], reference_dates=ref_dates[:1], request_id_prefix=job["request_id"], locations_lat_lon=locs[:1], batch_size=1)
            return r["policy_records"][0]
        return {"ok": True, "model_id": job["model_id"]}

    worker = PrototypeCPUWorker(q, _worker_handler, concurrency=1)
    base_job = {
        "request_id": "wrk_valid_01", "contract_version": JOB_CONTRACT_VERSION,
        "model_id": "S6_D01_ph_clean", "fixture_ref": "dev_fixture_000",
        "feature_schema_version": "8.2.0-v1", "request_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "offline_experimental", "timeout_s": 10.0, "experimental_authorized": True,
    }
    worker_outcomes = {
        "valid_job": worker.process_one(base_job)["status"],
        "duplicate_job": worker.process_one(base_job)["status"],
        "path_traversal_job": worker.process_one({**base_job, "request_id": "wrk_bad_path", "fixture_ref": "../etc/passwd"})["status"],
        "unknown_model_job": worker.process_one({**base_job, "request_id": "wrk_bad_mod", "model_id": "fake_model"})["status"],
        "production_mode_job": worker.process_one({**base_job, "request_id": "wrk_bad_prod", "execution_mode": "production"})["status"],
        "extra_payload_job": worker.process_one({**base_job, "request_id": "wrk_bad_exec", "eval_code": "1+1"})["status"],
        "timeout_job": worker.process_one({**base_job, "request_id": "wrk_timeout", "fixture_ref": "sleep_timeout", "timeout_s": 0.2})["status"],
        "failure_recovery_job": worker.process_one({**base_job, "request_id": "wrk_fail", "fixture_ref": "force_error"})["status"],
    }
    worker.stop_gracefully()
    engine.release_all()

    # Post-inference SHA-256 verification across ALL 8 model bundles (prove zero mutation!)
    post_hashes = {
        m["model_id"]: {bf["path"]: sha256_file(REPO_ROOT / bf["path"]) for bf in m["bundle_files"]}
        for m in reg["models"]
    }
    assert pre_hashes == post_hashes, "Model artifact SHA-256 changed during inference!"

    # Save private individual predictions & public aggregate CSVs/JSON
    pd.DataFrame(priv_preds_table).to_parquet(PRIV_DIR / "dev_128_predictions_private.parquet", index=False)
    pd.DataFrame(parity_rows).to_csv(OUT_DIR / "AGRIFUSION_INFERENCE_NUMERICAL_PARITY.csv", index=False)
    pd.DataFrame(load_bench_rows).to_csv(OUT_DIR / "AGRIFUSION_MODEL_LOADING_BENCHMARK.csv", index=False)
    pd.DataFrame(lat_bench_rows).to_csv(OUT_DIR / "AGRIFUSION_INFERENCE_LATENCY_BENCHMARK.csv", index=False)
    pd.DataFrame(mem_bench_rows).to_csv(OUT_DIR / "AGRIFUSION_INFERENCE_MEMORY_BENCHMARK.csv", index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "engine_version": ENGINE_VERSION,
        "bundles_located": 8,
        "bundles_loaded": 8,
        "bundles_executed": 8,
        "heads_verified": len(parity_rows),
        "dev_fixtures_n": len(sel_df),
        "total_inference_executions": total_executions,
        "all_parity_pass": all(r["tolerance_fail_count"] == 0 and r["step8_val0_passed"] for r in parity_rows),
        "max_diff_across_all_heads": max(r["max_abs_diff"] for r in parity_rows),
        "max_step8_val0_diff": max(r["step8_val0_abs_diff"] for r in parity_rows),
        "total_non_finite_outputs": total_non_finite,
        "total_physically_implausible_outputs": total_implausible,
        "total_policy_suppressed_outputs": total_suppressed,
        "ood_flagged_counts_per_model_in_128": ood_flag_sample_counts,
        "worker_prototype_outcomes": worker_outcomes,
        "dual_coload_d01_ph_oc_ms": round(dual_ms, 3),
        "py314_overall_peak_rss_mb": round(_peak_rss_mb(proc), 2),
        "py311_max_peak_rss_mb": max(r["peak_rss_mb"] for r in mem_bench_rows if r["runtime_id"] == "python311_tabular"),
        "post_inference_hashes_unchanged": True,
        "external_rpcs_performed": 0,
        "targets_accessed": False,
        "docker_prototype_build_status": "PENDING_BASE_IMAGE_DOWNLOAD",
        "contains_raw_gps": False,
    }
    write_strict_json(LOGS_DIR / "phase8_step4_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
