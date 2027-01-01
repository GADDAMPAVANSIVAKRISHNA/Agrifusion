"""Comprehensive isolated automated tests for Phase 8 Step 5 (`agrifusion_reliability`).

Compatible with BOTH Python 3.14 (`pytest`) and Python 3.11 (`unittest`).
Zero model training, zero real target access, zero test/confirmatory access,
zero production Redis/API/DB/UI/Docker modifications.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1]
MODEL_DEV_DIR = OUT_DIR.parent
REPO_ROOT = MODEL_DEV_DIR.parents[2]
PKG_DIR = REPO_ROOT / "agrifusion_reliability"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agrifusion_reliability import RELIABILITY_CONTRACT_VERSION  # noqa: E402
from agrifusion_reliability.calibration_readiness import (  # noqa: E402
    compute_real_calibration_status,
    compute_required_calibration_sample_size,
    compute_split_conformal_quantile,
    evaluate_empirical_coverage,
    predict_conformal_interval,
    run_synthetic_conformal_self_test,
)
from agrifusion_reliability.contracts import CalibrationStatus, ReliabilityTier, build_reliability_contract  # noqa: E402
from agrifusion_reliability.disagreement import compute_sample_disagreement  # noqa: E402
from agrifusion_reliability.feature_readiness import (  # noqa: E402
    assess_feature_readiness,
    assess_spatial_compatibility,
    assess_temporal_usability,
)
from agrifusion_reliability.ood_diagnostics import compute_ks_2samp, compute_psi, evaluate_multimethod_ood  # noqa: E402
from agrifusion_reliability.policy_engine import evaluate_composite_reliability  # noqa: E402
from agrifusion_reliability.reference_stats import build_train_reference_profile  # noqa: E402
from agrifusion_reliability.stability import apply_numeric_noise_perturbation, summarize_stability_deltas  # noqa: E402


def _load_strict_json(path: Path):
    def _reject(val: str):
        raise ValueError(f"Non-RFC-8259 constant {val!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


class TestPhase8Step5Reliability(unittest.TestCase):
    def test_01_contracts_and_real_calibration_blocked(self) -> None:
        ctr = build_reliability_contract()
        self.assertEqual(ctr["contract_version"], RELIABILITY_CONTRACT_VERSION)
        self.assertFalse(ctr["production_serving_authorized"])
        self.assertFalse(ctr["calibrated_confidence_supported"])
        self.assertFalse(ctr["calibrated_prediction_intervals_supported"])
        self.assertEqual(ctr["calibration_status"], CalibrationStatus.CALIBRATION_UNAVAILABLE_BLOCKED.value)
        json.dumps(ctr, allow_nan=False)

        cal = compute_real_calibration_status()
        self.assertEqual(cal["gate_10_status"], "BLOCKED")
        self.assertFalse(cal["untouched_real_calibration_pool_available"])
        self.assertFalse(cal["calibrated_prediction_interval_available"])

    def test_02_reference_profile_rejects_non_train_and_targets(self) -> None:
        df_bad_split = pd.DataFrame({"primary_split": ["validation"], "wx_a": [1.0]})
        with self.assertRaises(ValueError):
            build_train_reference_profile(df_bad_split, ["wx_a"], {"wx_a": "weather"}, profile_id="bad")

        df_bad_tgt = pd.DataFrame({"primary_split": ["train"], "wx_a": [1.0], "ph_clean": [6.5]})
        with self.assertRaises(ValueError):
            build_train_reference_profile(df_bad_tgt, ["wx_a"], {"wx_a": "weather"}, profile_id="bad")

        rng = np.random.default_rng(7)
        df_ok = pd.DataFrame({
            "primary_split": ["train"] * 60,
            "wx_a": rng.normal(25.0, 2.0, 60),
            "ter_b": rng.normal(300.0, 50.0, 60),
            "ter_landform_class": ["flat"] * 40 + ["slope"] * 20,
        })
        prof = build_train_reference_profile(
            df_ok, ["wx_a", "ter_b", "ter_landform_class"],
            {"wx_a": "weather", "ter_b": "terrain", "ter_landform_class": "terrain"},
            profile_id="test_ok",
        )
        self.assertTrue(prof["target_free"])
        self.assertEqual(prof["source_split"], "train_only")
        in_d = evaluate_multimethod_ood({"wx_a": 25.0, "ter_b": 300.0, "ter_landform_class": "flat"}, prof)
        self.assertFalse(in_d["is_ood_flagged"])
        self.assertIsNone(in_d["calibrated_confidence_pct"])
        out_d = evaluate_multimethod_ood({"wx_a": 60.0, "ter_b": 300.0, "ter_landform_class": "unknown_cat"}, prof, in_india_bbox=False)
        self.assertIn("OUT_OF_DISTRIBUTION_UNIVARIATE", out_d["flags"])
        self.assertIn("UNSEEN_CATEGORY", out_d["flags"])
        self.assertIn("GEOGRAPHIC_EXTRAPOLATION", out_d["flags"])

        ks_same = compute_ks_2samp(np.arange(100.0), np.arange(100.0))
        ks_diff = compute_ks_2samp(np.zeros(50), np.ones(50))
        self.assertAlmostEqual(ks_same, 0.0, places=6)
        self.assertAlmostEqual(ks_diff, 1.0, places=6)
        self.assertAlmostEqual(compute_psi(np.linspace(0, 1, 200), np.linspace(0, 1, 200)), 0.0, places=4)

    def test_03_feature_temporal_and_spatial_readiness(self) -> None:
        fr = assess_feature_readiness(
            {"wx_30d_temp_mean_c": None, "ter_elevation_m": 150.0},
            required_cols=["wx_30d_temp_mean_c", "ter_elevation_m"],
            modality_map={"wx_30d_temp_mean_c": "weather", "ter_elevation_m": "terrain"},
        )
        self.assertIn("MISSING_REQUIRED_MODALITY", fr["flags"])
        self.assertIn("EXCESSIVE_MISSINGNESS", fr["flags"])

        tu = assess_temporal_usability(
            {
                "s1_temporal_seq_json": '[{"date":"2024-01-01"}]',
                "s1_time_offset_days_json": "[-2]",
                "s2_temporal_seq_json": "[]",
                "s2_time_offset_days_json": "[]",
                "ls_temporal_seq_json": '[{"date":"2023-12-01","lst_c":-20.0}]',
                "ls_time_offset_days_json": "[50]",
            },
            required_sensors=("s1", "s2", "ls"),
        )
        self.assertIn("FUTURE_OBSERVATION_DETECTED", tu["flags"])
        self.assertIn("PARTIAL_MISSING_SATELLITE_MODALITY", tu["flags"])
        self.assertIn("LANDSAT_THERMAL_UNUSABLE", tu["flags"])
        self.assertIn("STALE_SATELLITE_OBSERVATION", tu["flags"])

        f43 = {"field_alias": "Field_43_populated", "area_ha_utm": 4.47293, "interior_hole_count": 5, "centroid_signed_dist_to_boundary_m": 1.665, "max_interior_point_clearance_m": 53.978}
        sc_c = assess_spatial_compatibility(f43, sampling_mode="centroid")
        sc_m = assess_spatial_compatibility(f43, sampling_mode="max_interior")
        self.assertIn("UNSUITABLE_SPATIAL_SUPPORT", sc_c["flags"])
        self.assertEqual(sc_m["tier"], "COMPATIBLE_INTERIOR_ANCHORED")

    def test_04_stability_disagreement_and_policy_engine(self) -> None:
        df = pd.DataFrame({"s2_ndvi": [0.5, np.nan, 0.99], "ter_landform_class": ["flat", "flat", "slope"]})
        pert = apply_numeric_noise_perturbation(
            df, ["s2_ndvi", "ter_landform_class"],
            {"s2_ndvi": "sentinel2", "ter_landform_class": "terrain"},
            {"s2_ndvi": 0.2}, sigma_frac=0.05, seed=1,
        )
        self.assertTrue(pd.isna(pert.loc[1, "s2_ndvi"]))
        self.assertLessEqual(float(pert.loc[2, "s2_ndvi"]), 1.0)
        sd = summarize_stability_deltas(np.array([0.4, 0.1]), np.array([0.4, -0.05]), target="oc_pct_clean")
        self.assertEqual(sd["n_bound_flips"], 1)

        # Disagreement keeps active OC separate from research-only OC
        dis = compute_sample_disagreement({
            "S6_D01_oc_pct_clean": 0.40, "S7_M03": 0.45, "S7_M05": 0.42,
            "S1_ridge_oc_pct_clean": -0.30, "S5_A10_random_forest_oc_pct_clean": 0.50,
        }, target="oc_pct_clean")
        self.assertEqual(dis["n_active_models"], 3)
        self.assertAlmostEqual(dis["disagreement_range"], 0.05, places=6)
        self.assertTrue(dis["research_only_physical_violation"])

        # Negative OC strictly WITHHELD_UNRELIABLE (never clipped!)
        ok_fr = {"flags": []}
        ok_tu = {"flags": []}
        ok_sc = {"flags": []}
        ok_ood = {"flags": []}
        rec_neg = evaluate_composite_reliability(
            request_id="r1", model_entry={"model_id": "S6_D01_oc_pct_clean", "research_only": False},
            target="oc_pct_clean", raw_value=-0.05,
            feature_readiness=ok_fr, temporal_usability=ok_tu, spatial_compatibility=ok_sc, ood_diagnostics=ok_ood,
        )
        self.assertEqual(rec_neg["reliability_tier"], ReliabilityTier.WITHHELD_UNRELIABLE.value)
        self.assertIsNone(rec_neg["public_predicted_value"])
        self.assertFalse(rec_neg["display_eligible"])
        self.assertIsNone(rec_neg["calibrated_prediction_interval"])
        self.assertIsNone(rec_neg["calibrated_confidence_pct"])
        self.assertIn("NOT carbon stock", rec_neg["output_unit"])

        # Research-only model suppressed even when valid
        rec_rd = evaluate_composite_reliability(
            request_id="r2", model_entry={"model_id": "S1_ridge_oc_pct_clean", "research_only": True},
            target="oc_pct_clean", raw_value=0.45,
            feature_readiness=ok_fr, temporal_usability=ok_tu, spatial_compatibility=ok_sc, ood_diagnostics=ok_ood,
        )
        self.assertEqual(rec_rd["reliability_tier"], ReliabilityTier.RESEARCH_ONLY_SUPPRESSED.value)
        self.assertIsNone(rec_rd["public_predicted_value"])

    def test_05_synthetic_conformal_framework_only(self) -> None:
        st = run_synthetic_conformal_self_test(seed=2026)
        self.assertEqual(st["provenance_tag"], CalibrationStatus.SYNTHETIC_FRAMEWORK_TEST_ONLY.value)
        self.assertFalse(st["real_data_used"])
        self.assertGreaterEqual(st["split_eval"]["empirical_coverage"], 0.85)
        self.assertGreaterEqual(st["block_eval"]["empirical_coverage"], 0.85)

        q = compute_split_conformal_quantile(np.array([1.0, 2.0, 3.0]), np.array([1.1, 2.2, 3.3]), alpha=0.10)
        self.assertTrue(np.isinf(q))  # Finite-sample guarantee for n=3, alpha=0.10!
        iv = predict_conformal_interval(np.array([5.0]), 0.5, physical_bounds=(0.0, 14.0), provenance_tag=CalibrationStatus.SYNTHETIC_FRAMEWORK_TEST_ONLY.value)
        ev = evaluate_empirical_coverage(np.array([5.2]), iv["lower"], iv["upper"])
        self.assertEqual(ev["empirical_coverage"], 1.0)
        pwr = compute_required_calibration_sample_size(target_coverage=0.90, half_width_ci=0.05, intraclass_corr_icc=0.15, samples_per_block=5)
        self.assertGreater(pwr["n_clustered_samples_required"], pwr["n_iid_required"])

    def test_06_verified_step5_outputs_when_present(self) -> None:
        sp = OUT_DIR / "logs" / "phase8_step5_summary.json"
        if not sp.is_file():
            self.skipTest("phase8_step5_summary.json not generated yet")
        s = _load_strict_json(sp)
        self.assertEqual(s["train_ref_rows"], 7000)
        self.assertEqual(s["validation_screened_rows"], 1500)
        self.assertEqual(s["dev_fixtures_assessed"], 128)
        self.assertEqual(s["total_head_decisions"], 1280)
        self.assertLessEqual(s["parity_vs_step4_max_abs_diff"], 1e-6)
        self.assertTrue(s["post_run_model_hashes_unchanged"])
        self.assertFalse(s["targets_accessed"])
        self.assertFalse(s["test_or_confirmatory_accessed"])
        self.assertEqual(s["external_rpcs_performed"], 0)
        self.assertEqual(s["calibration_status"], CalibrationStatus.CALIBRATION_UNAVAILABLE_BLOCKED.value)
        self.assertEqual(s["ood_126_legacy_union"], 151)

    def test_07_ast_no_training_forbidden_imports_or_sql(self) -> None:
        forbidden_imports = {"redis", "celery", "sqlalchemy", "psycopg", "psycopg2", "fastapi", "ee", "earthengine"}
        forbidden_tokens = (".fit(", ".fit_transform(", ".partial_fit(", ".backward(", "optimizer.step(")
        forbidden_sql = re.compile(r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|ALTER\s+TABLE)\b", re.I)
        for pf in list(PKG_DIR.glob("*.py")) + sorted(MODEL_DEV_DIR.glob("phase8_step5_*.py")):
            src = pf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], forbidden_imports, f"Forbidden import {a.name} in {pf.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden_imports, f"Forbidden import {node.module} in {pf.name}")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, src, f"Forbidden token {tok} in {pf.name}")
            self.assertIsNone(forbidden_sql.search(src), f"Forbidden SQL write in {pf.name}")

    def test_08_strict_json_privacy_and_step1_to_4_checksums_intact(self) -> None:
        # Match same-line GPS coordinate pairs (avoid multi-line precision matrix floats)
        gps_re = re.compile(r"\b(?:[6-9]|[1-3]\d)\.\d{5,}[ \t]*,[ \t]*(?:[6-9]\d)\.\d{5,}\b")
        uid_re = re.compile(r"shc_slusi_gps:\S+")
        for p in sorted(OUT_DIR.rglob("*")):
            if not p.is_file() or "private" in p.parts:
                continue
            if p.suffix == ".json":
                obj = _load_strict_json(p)
                raw_s = json.dumps(obj)
                self.assertNotIn('"latitude"', raw_s, f"latitude key leak in {p.name}")
                self.assertNotIn('"longitude"', raw_s, f"longitude key leak in {p.name}")
            if p.suffix in {".md", ".csv", ".json"}:
                txt = p.read_text(encoding="utf-8")
                self.assertIsNone(gps_re.search(txt), f"Raw GPS leak in {p.name}")
                self.assertIsNone(uid_re.search(txt), f"sample_uid leak in {p.name}")

        for step_dir, fn in (
            ("phase8_step1_output", "AGRIFUSION_PHASE_8_STEP_1_CHECKSUMS.json"),
            ("phase8_step2_output", "AGRIFUSION_PHASE_8_STEP_2_CHECKSUMS.json"),
            ("phase8_step3_output", "AGRIFUSION_PHASE_8_STEP_3_CHECKSUMS.json"),
            ("phase8_step4_output", "AGRIFUSION_PHASE_8_STEP_4_CHECKSUMS.json"),
        ):
            mp = MODEL_DEV_DIR / step_dir / fn
            cs = _load_strict_json(mp)
            for rel, exp in cs["files"].items():
                fp = mp.parent / rel
                self.assertTrue(fp.is_file(), f"Missing {step_dir}/{rel}")
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), exp, f"Broken hash {step_dir}/{rel}")


if __name__ == "__main__":
    unittest.main()
