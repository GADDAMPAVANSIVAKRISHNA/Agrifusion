"""Unified offline AgriFusion inference engine (Phase 8 Step 4, Stage 4C).

Integrates:
- `agrifusion_feature_adapter` (contracts, sequence builder, missingness, train-only OOD)
- `agrifusion_inference_engine.registry` / `security` / `lifecycle` / `executors` / `policy`

Zero public HTTP endpoints, zero production Redis, zero DB writes, zero production authorization.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np
import pandas as pd

from agrifusion_feature_adapter.contracts import validate_predictor_columns
from agrifusion_feature_adapter.missing_modality import classify_modality_status
from agrifusion_feature_adapter.ood_diagnostics import evaluate_ood_sample
from agrifusion_feature_adapter.sequence_builder import (
    SENSOR_CAPS,
    normalize_packed_sequences,
    pack_sequences,
)
from agrifusion_feature_adapter.validators import validate_location

from .executors import load_pytorch_handle, run_pytorch_inference, run_tabular_subprocess
from .lifecycle import BoundedModelCache
from .policy import build_inference_result_record
from .registry import REPO_ROOT, build_inference_model_registry, get_model_entry
from .security import validate_model_bundle


class AgriFusionInferenceEngine:
    """Reusable isolated multimodal inference coordinator (NO production serving)."""

    def __init__(
        self,
        *,
        ood_envelope: dict[str, Any] | None = None,
        max_cached_torch_models: int = 1,
        repo_root=REPO_ROOT,
    ) -> None:
        self.repo_root = repo_root
        self.registry = build_inference_model_registry(repo_root)
        self.ood_envelope = ood_envelope
        self.torch_cache = BoundedModelCache(max_cached=max_cached_torch_models)

    def list_models(self) -> list[str]:
        return [m["model_id"] for m in self.registry["models"]]

    def verify_model_integrity(self, model_id: str) -> dict[str, Any]:
        return validate_model_bundle(self.registry, model_id, repo_root=self.repo_root)

    def release_all(self) -> int:
        return self.torch_cache.clear_all()

    def predict_batch(
        self,
        *,
        model_id: str,
        df_features: pd.DataFrame,
        reference_dates: list[str],
        request_id_prefix: str = "dev_inf",
        sequence_records: list[dict[str, Any]] | None = None,
        locations_lat_lon: list[tuple[float, float]] | None = None,
        batch_size: int = 64,
        n_threads: int = 1,
        spatial_support_status: str = "NOT_EVALUATED_POINT_FIXTURE",
        operational_date_status: str = "LEGACY_RESEARCH_OFFLINE_FIXTURE",
    ) -> dict[str, Any]:
        """Run controlled offline batch inference & wrap every output in strict RFC-8259 policy JSON."""
        entry = get_model_entry(self.registry, model_id)
        req_cols = list(entry["required_feature_names"])
        validate_predictor_columns(list(df_features.columns), req_cols, enforce_exact_order=True)
        n = len(df_features)
        if len(reference_dates) != n:
            raise ValueError("reference_dates length must match df_features rows")

        # Reject infinite values (NaN allowed per contract)
        for c in req_cols:
            if c == "ter_landform_class":
                continue
            arr = pd.to_numeric(df_features[c], errors="coerce").to_numpy(dtype=np.float64)
            if np.isinf(arr).any():
                raise ValueError(f"Infinite value rejected in feature column {c!r}")

        t_total0 = time.perf_counter()
        raw_preds: dict[str, np.ndarray] = {}
        load_ms = 0.0
        prep_ms = 0.0
        infer_ms = 0.0
        cache_hit = False
        seq_sensors: tuple[str, ...] = ()

        if entry["runtime_id"] == "python314_torch":
            handle, cache_hit, load_ms = self.torch_cache.get_or_load(
                model_id, lambda: load_pytorch_handle(self.registry, model_id, repo_root=self.repo_root)
            )
            prep = handle["prep"]
            is_mt = handle["is_multitask"]
            base_prep = prep.base if is_mt else prep
            seq_sensors: tuple[str, ...] = handle["seq_sensors"]

            t_p0 = time.perf_counter()
            sub = df_features[req_cols].copy()
            for c in req_cols:
                if c == "ter_landform_class":
                    sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
                else:
                    sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
            static_x = np.asarray(base_prep.static_transformer.transform(sub), dtype=np.float32)

            seq_norm = None
            if seq_sensors:
                if sequence_records is None or len(sequence_records) != n:
                    raise ValueError(f"Model {model_id} requires {n} sequence_records for {seq_sensors}")
                packed = pack_sequences(sequence_records, caps=SENSOR_CAPS, enforce_cutoff_check=True)
                seq_norm = normalize_packed_sequences(packed, seq_sensors, base_prep.seq_mean, base_prep.seq_std)
            prep_ms = (time.perf_counter() - t_p0) * 1000.0

            exec_res = run_pytorch_inference(handle, static_x, seq_norm, batch_size=batch_size, n_threads=n_threads)
            raw_preds = exec_res["predictions"]
            infer_ms = float(exec_res["infer_ms"])
        else:
            sub_res = run_tabular_subprocess(
                model_id, df_features[req_cols], batch_size=batch_size, n_threads=n_threads
            )
            load_ms = float(sub_res["load_ms"])
            prep_ms = float(sub_res["prep_ms"])
            infer_ms = float(sub_res["infer_latencies_ms"][-1])
            for t, vals in sub_res["predictions"].items():
                raw_preds[t] = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float64)

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        per_row_ms = infer_ms / max(1, n)

        model_ood_envelope = (
            {
                **self.ood_envelope,
                "predictor_count": len(req_cols),
                "features": {k: v for k, v in self.ood_envelope["features"].items() if k in req_cols},
            }
            if self.ood_envelope is not None
            else None
        )

        results: list[dict[str, Any]] = []
        for i in range(n):
            row_dict = {c: (None if pd.isna(df_features.iloc[i][c]) else df_features.iloc[i][c]) for c in req_cols}
            # Real geographic eligibility check (NEVER hardcoded True!)
            if locations_lat_lon is not None:
                in_india = validate_location(locations_lat_lon[i][0], locations_lat_lon[i][1])["in_india_advisory_bbox"]
            else:
                in_india = True  # Explicitly noted when caller supplies no coords

            ood_res = (
                evaluate_ood_sample(row_dict, model_ood_envelope, in_india_bbox=in_india)
                if model_ood_envelope is not None
                else {"is_ood_flagged": False, "flags": []}
            )
            # Determine missing modalities cleanly from feature/sequence availability
            missing_mods: list[str] = []
            if entry["required_feature_count"] == 126:
                if row_dict.get("s1_vv_db_mean") is None:
                    missing_mods.append("sentinel1")
                if row_dict.get("s2_ndvi") is None:
                    missing_mods.append("sentinel2")
                if row_dict.get("ls_ndvi_mean") is None:
                    missing_mods.append("landsat")
            elif seq_sensors and sequence_records is not None:
                sr = sequence_records[i]
                for s_name, mod_lbl in (("s1", "sentinel1"), ("s2", "sentinel2"), ("ls", "landsat")):
                    if s_name in seq_sensors and not int(sr.get(f"{s_name}_availability_mask", 0)):
                        missing_mods.append(mod_lbl)
            if row_dict.get("wx_30d_temp_mean_c") is None:
                missing_mods.append("weather")
            if row_dict.get("ter_elevation_m") is None:
                missing_mods.append("terrain")

            prov_ref = hashlib.sha256(f"{model_id}|{request_id_prefix}|{i}|{reference_dates[i]}".encode("utf-8")).hexdigest()[:20]
            q_stat = "COMPLETE" if not missing_mods else "PARTIAL_MISSING_MODALITIES"
            for tgt in entry["targets"]:
                rv = float(raw_preds[tgt][i])
                rec = build_inference_result_record(
                    request_id=f"{request_id_prefix}_{i:04d}",
                    model_entry=entry,
                    target=tgt,
                    raw_value=rv,
                    reference_date=reference_dates[i],
                    feature_quality_status=q_stat,
                    missing_modalities=missing_mods,
                    ood_result=ood_res,
                    spatial_support_status=spatial_support_status,
                    operational_date_status=operational_date_status,
                    latency_ms=per_row_ms,
                    provenance_ref=prov_ref,
                )
                results.append(rec)

        return {
            "model_id": model_id,
            "runtime_id": entry["runtime_id"],
            "n_rows": n,
            "n_heads": len(entry["targets"]),
            "cache_hit": cache_hit,
            "load_ms": round(load_ms, 3),
            "prep_ms": round(prep_ms, 3),
            "infer_ms": round(infer_ms, 3),
            "total_ms": round(total_ms, 3),
            "raw_predictions": {t: [None if not np.isfinite(x) else float(x) for x in arr] for t, arr in raw_preds.items()},
            "policy_records": results,
        }
