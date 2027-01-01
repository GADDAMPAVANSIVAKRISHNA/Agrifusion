"""Isolated read-only wrapper combining sealed `AgriFusionInferenceEngine` + `agrifusion_reliability`."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from agrifusion_feature_adapter.validators import validate_location
from agrifusion_inference_engine.engine import AgriFusionInferenceEngine
from agrifusion_inference_engine.registry import REPO_ROOT, get_model_entry

from .feature_readiness import assess_feature_readiness, assess_spatial_compatibility, assess_temporal_usability
from .ood_diagnostics import evaluate_multimethod_ood
from .policy_engine import evaluate_composite_reliability


class AgriFusionReliabilityAssessor:
    """Non-invasive reliability wrapper (modifies ZERO sealed Step 4 files)."""

    def __init__(
        self,
        *,
        profiles_by_dim: dict[int, dict[str, Any]],
        modality_map: dict[str, str],
        engine: AgriFusionInferenceEngine | None = None,
        repo_root=REPO_ROOT,
    ) -> None:
        self.profiles_by_dim = profiles_by_dim
        self.modality_map = modality_map
        self.engine = engine or AgriFusionInferenceEngine(max_cached_torch_models=1, repo_root=repo_root)

    def assess_batch(
        self,
        *,
        model_id: str,
        df_features: pd.DataFrame,
        reference_dates: list[str],
        request_id_prefix: str = "rel_dev",
        sequence_records: list[dict[str, Any]] | None = None,
        locations_lat_lon: list[tuple[float, float]] | None = None,
        geometry_metrics_list: list[dict[str, Any] | None] | None = None,
        sampling_mode: str = "centroid",
        operational_date_status: str = "LEGACY_RESEARCH_OFFLINE_FIXTURE",
        batch_size: int = 64,
        n_threads: int = 1,
    ) -> dict[str, Any]:
        entry = get_model_entry(self.engine.registry, model_id)
        req_cols = list(entry["required_feature_names"])
        prof = self.profiles_by_dim[len(req_cols)]
        uses_seq = len(entry["required_temporal_sequences"]) > 0
        seq_sensors = tuple(entry["required_temporal_sequences"])

        eng_res = self.engine.predict_batch(
            model_id=model_id,
            df_features=df_features,
            reference_dates=reference_dates,
            request_id_prefix=request_id_prefix,
            sequence_records=sequence_records,
            locations_lat_lon=locations_lat_lon,
            batch_size=batch_size,
            n_threads=n_threads,
            operational_date_status=operational_date_status,
        )

        n = len(df_features)
        rel_records: list[dict[str, Any]] = []
        for i in range(n):
            row_dict = {c: (None if pd.isna(df_features.iloc[i][c]) else df_features.iloc[i][c]) for c in req_cols}
            in_india = (
                validate_location(locations_lat_lon[i][0], locations_lat_lon[i][1])["in_india_advisory_bbox"]
                if locations_lat_lon is not None
                else True
            )
            seq_rec = sequence_records[i] if (uses_seq and sequence_records is not None) else None
            fr = assess_feature_readiness(
                row_dict, required_cols=req_cols, modality_map=self.modality_map,
                uses_sequences=uses_seq, sequence_record=seq_rec,
            )
            tu = assess_temporal_usability(seq_rec, required_sensors=seq_sensors)
            gm = geometry_metrics_list[i] if geometry_metrics_list is not None else None
            sc = assess_spatial_compatibility(gm, sampling_mode=sampling_mode)
            ood = evaluate_multimethod_ood(row_dict, prof, in_india_bbox=in_india)
            prov = hashlib.sha256(f"rel|{model_id}|{request_id_prefix}|{i}|{reference_dates[i]}".encode("utf-8")).hexdigest()[:20]
            for tgt in entry["targets"]:
                rv = eng_res["raw_predictions"][tgt][i]
                rel_records.append(
                    evaluate_composite_reliability(
                        request_id=f"{request_id_prefix}_{i:04d}",
                        model_entry=entry,
                        target=tgt,
                        raw_value=rv,
                        feature_readiness=fr,
                        temporal_usability=tu,
                        spatial_compatibility=sc,
                        ood_diagnostics=ood,
                        operational_date_status=operational_date_status,
                        provenance_ref=prov,
                    )
                )

        return {
            "model_id": model_id,
            "runtime_id": entry["runtime_id"],
            "n_rows": n,
            "n_heads": len(entry["targets"]),
            "raw_predictions": eng_res["raw_predictions"],
            "engine_latency_ms": eng_res["infer_ms"],
            "reliability_records": rel_records,
        }
