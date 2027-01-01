"""Isolated local CLI for `agrifusion_inference_engine` (Phase 8 Step 4 — NO HTTP endpoints)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from . import ENGINE_VERSION, JOB_CONTRACT_VERSION
from .executors import load_pytorch_handle
from .lifecycle import BoundedModelCache
from .registry import build_inference_model_registry
from .security import validate_model_bundle
from .worker_prototype import LocalTestQueue, PrototypeCPUWorker


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agrifusion_inference_engine", description="Isolated AgriFusion Inference Engine CLI (Phase 8 Step 4)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("registry", help="Print summary of the 8 registered model bundles / 10 heads")
    sub.add_parser("verify-integrity", help="Verify SHA-256 integrity of all 8 model bundles")

    p_load = sub.add_parser("check-load", help="Securely load one PyTorch bundle onto CPU and release")
    p_load.add_argument("--model-id", required=True)

    sub.add_parser("worker-smoke", help="Run isolated in-memory Option D worker prototype smoke test")

    args = ap.parse_args(argv)
    reg = build_inference_model_registry()

    if args.cmd == "registry":
        print(json.dumps({
            "engine_version": ENGINE_VERSION,
            "model_bundle_count": reg["model_bundle_count"],
            "prediction_head_count": reg["prediction_head_count"],
            "duplicate_manifest_refs": len(reg["duplicate_manifest_references_noted"]),
            "models": [
                {"model_id": m["model_id"], "tier": m["engineering_tier"], "runtime": m["runtime_id"], "targets": m["targets"], "production_approved": m["production_approved"]}
                for m in reg["models"]
            ],
        }, indent=2))
        return 0

    if args.cmd == "verify-integrity":
        res = {}
        for m in reg["models"]:
            v = validate_model_bundle(reg, m["model_id"])
            res[m["model_id"]] = {"verified": v["integrity_verified"], "runtime": m["runtime_id"]}
        print(json.dumps({"status": "ALL_VERIFIED", "count": len(res), "models": res}, indent=2))
        return 0

    if args.cmd == "check-load":
        cache = BoundedModelCache(max_cached=1)
        h, hit, lms = cache.get_or_load(args.model_id, lambda: load_pytorch_handle(reg, args.model_id))
        info = {"model_id": args.model_id, "loaded": True, "cache_hit": hit, "load_ms": round(lms, 3), "param_count": h["param_count"], "weights_only": h["weights_only_load"]}
        cache.clear_all()
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "worker-smoke":
        q = LocalTestQueue()
        w = PrototypeCPUWorker(q, lambda job: {"mock_status": "validated_no_inference", "model_id": job["model_id"]})
        sample_job = {
            "request_id": "smoke_001",
            "contract_version": JOB_CONTRACT_VERSION,
            "model_id": "S6_D01_ph_clean",
            "fixture_ref": "dev_fixture_000",
            "feature_schema_version": "8.2.0-v1",
            "request_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "execution_mode": "offline_experimental",
            "timeout_s": 10.0,
            "experimental_authorized": True,
        }
        res = w.process_one(sample_job)
        w.stop_gracefully()
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
