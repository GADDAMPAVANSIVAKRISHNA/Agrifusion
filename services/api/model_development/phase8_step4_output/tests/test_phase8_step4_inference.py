"""Comprehensive isolated automated tests for Phase 8 Step 4 (`agrifusion_inference_engine`).

Compatible with BOTH Python 3.14 (`pytest`) and Python 3.11 (`unittest`, skipping torch-only tests cleanly).
Zero model training, zero parameter updates, zero lab target access, zero protected eval access,
zero production Redis/DB/API/Docker changes.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1]
MODEL_DEV_DIR = OUT_DIR.parent
REPO_ROOT = MODEL_DEV_DIR.parents[2]
PKG_DIR = REPO_ROOT / "agrifusion_inference_engine"
HAS_TORCH = bool(importlib.util.find_spec("torch"))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agrifusion_inference_engine import JOB_CONTRACT_VERSION  # noqa: E402
from agrifusion_inference_engine.policy import PolicyStatus, build_inference_result_record, evaluate_output_safety  # noqa: E402
from agrifusion_inference_engine.registry import build_inference_model_registry  # noqa: E402
from agrifusion_inference_engine.security import ArtifactSecurityError, resolve_safe_registered_path, validate_model_bundle  # noqa: E402
from agrifusion_inference_engine.worker_prototype import (  # noqa: E402
    DisabledRedisAdapter,
    JobValidationError,
    LocalTestQueue,
    PrototypeCPUWorker,
    validate_worker_job,
)


def _load_strict_json(path: Path):
    def _reject(val: str):
        raise ValueError(f"Non-RFC-8259 constant {val!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


class TestPhase8Step4Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = build_inference_model_registry(REPO_ROOT)

    def test_01_registry_has_8_bundles_10_heads_and_integrity_passes(self) -> None:
        self.assertEqual(self.reg["model_bundle_count"], 8)
        self.assertEqual(self.reg["prediction_head_count"], 10)
        self.assertTrue(self.reg["preserves_phase6_step8_formal_selection"])
        for m in self.reg["models"]:
            self.assertFalse(m["production_approved"])
            v = validate_model_bundle(self.reg, m["model_id"], repo_root=REPO_ROOT)
            self.assertTrue(v["integrity_verified"])

    def test_02_security_rejects_unknown_traversal_tampered_and_runtime_mismatch(self) -> None:
        with self.assertRaises(ArtifactSecurityError):
            validate_model_bundle(self.reg, "unregistered_model_xyz", repo_root=REPO_ROOT)
        with self.assertRaises(ArtifactSecurityError):
            validate_model_bundle(self.reg, "S4_opt_xgboost_ph_clean", repo_root=REPO_ROOT, allowed_runtime_id="python314_torch")
        with self.assertRaises(ArtifactSecurityError):
            resolve_safe_registered_path("../.env", "0" * 64, repo_root=REPO_ROOT)
        with self.assertRaises(ArtifactSecurityError):
            resolve_safe_registered_path("services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_model.json", "0" * 64, repo_root=REPO_ROOT)

        # Synthetic tampered copy rejection (never touches original artifact!)
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "tampered.json"
            tf.write_text('{"tampered": true}', encoding="utf-8")
            with self.assertRaises(ArtifactSecurityError):
                resolve_safe_registered_path(tf, "a" * 64, repo_root=Path(td))
            bad_ext = Path(td) / "evil.pkl"
            bad_ext.write_bytes(b"123")
            with self.assertRaises(ArtifactSecurityError):
                resolve_safe_registered_path(bad_ext, hashlib.sha256(b"123").hexdigest(), repo_root=Path(td))

    def test_03_scientific_safety_policy_and_strict_json(self) -> None:
        oc_entry = next(m for m in self.reg["models"] if m["model_id"] == "S6_D01_oc_pct_clean")
        ridge_entry = next(m for m in self.reg["models"] if m["model_id"] == "S1_ridge_oc_pct_clean")
        ph_entry = next(m for m in self.reg["models"] if m["model_id"] == "S6_D01_ph_clean")

        # Negative OC suppressed, NEVER clipped silently
        neg = evaluate_output_safety(raw_value=-0.12, target="oc_pct_clean", model_entry=oc_entry)
        self.assertFalse(neg["display_eligible"])
        self.assertIsNone(neg["public_predicted_value"])
        self.assertIn(PolicyStatus.PHYSICALLY_IMPLAUSIBLE_OUTPUT.value, neg["policy_statuses"])

        # Invalid pH > 14 suppressed
        bad_ph = evaluate_output_safety(raw_value=15.5, target="ph_clean", model_entry=ph_entry)
        self.assertFalse(bad_ph["display_eligible"])
        self.assertIn(PolicyStatus.PHYSICALLY_IMPLAUSIBLE_OUTPUT.value, bad_ph["policy_statuses"])

        # NaN / Inf rejected
        nan_out = evaluate_output_safety(raw_value=float("nan"), target="ph_clean", model_entry=ph_entry)
        self.assertFalse(nan_out["raw_value_finite"])
        self.assertIn(PolicyStatus.NUMERICALLY_INVALID_OUTPUT.value, nan_out["policy_statuses"])

        # Ridge always research-only
        rd = evaluate_output_safety(raw_value=0.45, target="oc_pct_clean", model_entry=ridge_entry)
        self.assertFalse(rd["display_eligible"])
        self.assertIn(PolicyStatus.RESEARCH_ONLY_MODEL.value, rd["policy_statuses"])

        # Strict RFC-8259 record, no calibrated confidence %, OC unit clarifies NOT t/ha
        rec = build_inference_result_record(
            request_id="req_test_01", model_entry=oc_entry, target="oc_pct_clean", raw_value=0.48,
            reference_date="2024-05-01", feature_quality_status="COMPLETE", missing_modalities=[],
            ood_result={"is_ood_flagged": True, "flags": ["EXTREME_Z_GT_5"]},
            spatial_support_status="NOT_EVALUATED_POINT_FIXTURE",
            operational_date_status="OPERATIONAL_DATE_UNVERIFIED",
            latency_ms=1.2, provenance_ref="abc123",
        )
        self.assertIsNone(rec["calibrated_confidence_pct"])
        self.assertFalse(rec["production_serving_authorized"])
        self.assertIn("NOT carbon stock", rec["output_unit"])
        self.assertIn(PolicyStatus.OUT_OF_DISTRIBUTION.value, rec["prediction_policy_statuses"])
        json.dumps(rec, allow_nan=False)

    def test_04_worker_prototype_validation_timeout_idempotency_and_redis_disabled(self) -> None:
        with self.assertRaises(RuntimeError):
            DisabledRedisAdapter(enabled=True)
        with self.assertRaises(RuntimeError):
            DisabledRedisAdapter(enabled=False).enqueue({})

        q = LocalTestQueue()
        w = PrototypeCPUWorker(q, lambda j: {"sleep": time.sleep(0.5)} if j["fixture_ref"] == "slow" else {"err": 1/0} if j["fixture_ref"] == "boom" else {"ok": True}, concurrency=1)
        base = {
            "request_id": "t_job_01", "contract_version": JOB_CONTRACT_VERSION,
            "model_id": "S6_D01_ph_clean", "fixture_ref": "dev_fix_01",
            "feature_schema_version": "8.2.0-v1", "request_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "execution_mode": "offline_experimental", "timeout_s": 5.0, "experimental_authorized": True,
        }
        self.assertEqual(w.process_one(base)["status"], "SUCCEEDED")
        self.assertEqual(w.process_one(base)["status"], "REJECTED")  # duplicate ID
        self.assertEqual(w.process_one({**base, "request_id": "t_job_02", "fixture_ref": "../secret"})["status"], "REJECTED")
        self.assertEqual(w.process_one({**base, "request_id": "t_job_03", "execution_mode": "production"})["status"], "REJECTED")
        self.assertEqual(w.process_one({**base, "request_id": "t_job_04", "model_id": "bad"})["status"], "REJECTED")
        self.assertEqual(w.process_one({**base, "request_id": "t_job_05", "payload": "eval()"})["status"], "REJECTED")
        self.assertEqual(w.process_one({**base, "request_id": "t_job_06", "fixture_ref": "slow", "timeout_s": 0.15})["status"], "TIMED_OUT")
        self.assertEqual(w.process_one({**base, "request_id": "t_job_07", "fixture_ref": "boom"})["status"], "FAILED")
        w.stop_gracefully()

    @unittest.skipUnless(HAS_TORCH, "torch not installed in Python 3.11 runtime")
    def test_05_pytorch_eval_mode_no_grad_and_lru_lifecycle(self) -> None:
        from agrifusion_inference_engine.executors import load_pytorch_handle
        from agrifusion_inference_engine.lifecycle import BoundedModelCache

        cache = BoundedModelCache(max_cached=1)
        h1, hit1, _ = cache.get_or_load("S6_D01_ph_clean", lambda: load_pytorch_handle(self.reg, "S6_D01_ph_clean", repo_root=REPO_ROOT))
        self.assertFalse(hit1)
        self.assertFalse(h1["model"].training)
        self.assertTrue(all(not p.requires_grad for p in h1["model"].parameters()))
        self.assertTrue(h1["weights_only_load"])
        _, hit2, _ = cache.get_or_load("S6_D01_ph_clean", lambda: load_pytorch_handle(self.reg, "S6_D01_ph_clean", repo_root=REPO_ROOT))
        self.assertTrue(hit2)
        cache.get_or_load("S6_D01_oc_pct_clean", lambda: load_pytorch_handle(self.reg, "S6_D01_oc_pct_clean", repo_root=REPO_ROOT))
        self.assertEqual(cache.status()["currently_loaded"], ["S6_D01_oc_pct_clean"])
        self.assertEqual(cache.status()["stats"]["evictions"], 1)
        self.assertEqual(cache.clear_all(), 1)

    def test_06_verified_parity_and_benchmarks_when_present(self) -> None:
        sum_p = OUT_DIR / "logs" / "phase8_step4_summary.json"
        if not sum_p.is_file():
            self.skipTest("phase8_step4_summary.json not generated yet")
        s = _load_strict_json(sum_p)
        self.assertEqual(s["bundles_executed"], 8)
        self.assertEqual(s["heads_verified"], 10)
        self.assertTrue(s["all_parity_pass"])
        self.assertEqual(s["total_non_finite_outputs"], 0)
        self.assertTrue(s["post_inference_hashes_unchanged"])
        self.assertEqual(s["external_rpcs_performed"], 0)
        self.assertFalse(s["targets_accessed"])
        self.assertEqual(s["worker_prototype_outcomes"]["valid_job"], "SUCCEEDED")
        self.assertEqual(s["worker_prototype_outcomes"]["duplicate_job"], "REJECTED")
        self.assertEqual(s["worker_prototype_outcomes"]["path_traversal_job"], "REJECTED")
        self.assertEqual(s["worker_prototype_outcomes"]["timeout_job"], "TIMED_OUT")
        for m44 in ("S6_D01_ph_clean", "S6_D01_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean", "S7_M03", "S7_M05", "S6_D05_moddrop15_ph_clean"):
            self.assertLess(s["ood_flagged_counts_per_model_in_128"][m44], 128, f"False-positive full OOD on 44-col model {m44}")
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_INFERENCE_NUMERICAL_PARITY.csv")), 10)

    def test_07_ast_no_training_backward_redis_or_db_writes(self) -> None:
        forbidden_imports = {"redis", "celery", "sqlalchemy", "psycopg", "psycopg2", "fastapi", "ee", "earthengine"}
        forbidden_tokens = (".fit(", ".fit_transform(", ".partial_fit(", ".backward(", "optimizer.step(")
        forbidden_sql = re.compile(r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|ALTER\s+TABLE)\b", re.I)
        for pf in list(PKG_DIR.glob("*.py")) + sorted(MODEL_DEV_DIR.glob("phase8_step4_*.py")):
            src = pf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], forbidden_imports, f"Forbidden import {a.name} in {pf.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden_imports, f"Forbidden import {node.module} in {pf.name}")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, src, f"Forbidden training token {tok} in {pf.name}")
            self.assertIsNone(forbidden_sql.search(src), f"Forbidden SQL write in {pf.name}")

    def test_08_strict_json_privacy_and_step1_2_3_checksums_intact(self) -> None:
        gps_re = re.compile(r"\b(?:[6-9]|[1-3]\d)\.\d{5,}\s*,\s*(?:[6-9]\d)\.\d{5,}\b")
        uid_re = re.compile(r"shc_slusi_gps:\S+")
        for p in sorted(OUT_DIR.rglob("*")):
            if not p.is_file() or "private" in p.parts:
                continue
            if p.suffix == ".json":
                _load_strict_json(p)
            if p.suffix in {".md", ".csv", ".json"}:
                txt = p.read_text(encoding="utf-8")
                self.assertIsNone(gps_re.search(txt), f"Raw GPS leak in {p.name}")
                self.assertIsNone(uid_re.search(txt), f"sample_uid leak in {p.name}")

        for step_dir, fn in (
            ("phase8_step1_output", "AGRIFUSION_PHASE_8_STEP_1_CHECKSUMS.json"),
            ("phase8_step2_output", "AGRIFUSION_PHASE_8_STEP_2_CHECKSUMS.json"),
            ("phase8_step3_output", "AGRIFUSION_PHASE_8_STEP_3_CHECKSUMS.json"),
        ):
            mp = MODEL_DEV_DIR / step_dir / fn
            cs = _load_strict_json(mp)
            for rel, exp in cs["files"].items():
                fp = mp.parent / rel
                self.assertTrue(fp.is_file(), f"Missing {step_dir}/{rel}")
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), exp, f"Broken hash {step_dir}/{rel}")


if __name__ == "__main__":
    unittest.main()
