"""Isolated automated tests for Phase 8 Step 3 (`agrifusion_spatial_validation` & Step 3 outputs).

Compatible with Python 3.14 (`pytest`) and notes cleanly if optional spatial deps
(`shapely`/`pyproj`) are absent in Python 3.11 (`unittest` skips only spatial-geom tests).

ZERO model training, ZERO predictions, ZERO external calls, ZERO DB writes,
ZERO protected test/confirmatory dataset usage.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1]
MODEL_DEV_DIR = OUT_DIR.parent
REPO_ROOT = MODEL_DEV_DIR.parents[2]
SPATIAL_PKG = REPO_ROOT / "agrifusion_spatial_validation"
HAS_SPATIAL = bool(importlib.util.find_spec("shapely") and importlib.util.find_spec("pyproj"))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_strict_json(path: Path):
    def _reject(val: str):
        raise ValueError(f"Non-RFC-8259 constant {val!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


class TestPhase8Step3Spatial(unittest.TestCase):
    @unittest.skipUnless(HAS_SPATIAL, "shapely/pyproj not installed in this Python env")
    def test_01_geometry_area_perimeter_holes_and_repair(self) -> None:
        from shapely.geometry import Polygon
        from agrifusion_spatial_validation.geometry_audit import audit_geometry
        from agrifusion_spatial_validation.synthetic_fixtures import build_synthetic_fixtures

        sq = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
        ga = audit_geometry(sq, alias="unit_sq", is_projected_input=True, utm_epsg=0)
        self.assertAlmostEqual(ga["area_ha_utm"], 1.0, places=6)
        self.assertAlmostEqual(ga["perimeter_m_utm"], 400.0, places=4)
        self.assertTrue(ga["centroid_inside_polygon"])
        self.assertAlmostEqual(ga["max_interior_point_clearance_m"], 50.0, delta=0.5)

        fixtures = build_synthetic_fixtures()
        self.assertEqual(len(fixtures), 10)
        by_name = {a: g for a, g, _ in fixtures}
        # Hole swallows centroid; bowtie repaired on isolated copy
        gh = audit_geometry(by_name["SYN_06_polygon_with_hole"], alias="h", is_projected_input=True)
        self.assertEqual(gh["interior_hole_count"], 1)
        self.assertFalse(gh["centroid_inside_polygon"])
        self.assertTrue(gh["rep_point_inside_polygon"])
        gb = audit_geometry(by_name["SYN_10_invalid_self_intersect"], alias="b", is_projected_input=True)
        self.assertFalse(gb["is_valid_raw"])
        self.assertTrue(gb["repaired_on_isolated_copy"])
        # Multipolygon gap centroid outside
        gm = audit_geometry(by_name["SYN_07_multipolygon_gap"], alias="m", is_projected_input=True)
        self.assertTrue(gm["is_multipart"])
        self.assertFalse(gm["centroid_inside_polygon"])

    @unittest.skipUnless(HAS_SPATIAL, "shapely/pyproj not installed in this Python env")
    def test_02_sampling_determinism_spacing_containment_and_buffers(self) -> None:
        from shapely.geometry import Polygon, Point
        from agrifusion_spatial_validation.geometry_audit import audit_geometry
        from agrifusion_spatial_validation.sampling_methods import (
            analyze_buffer_containment,
            method_a_centroid,
            method_c_distributed_interior,
            method_d_aggregation_order_demo,
        )

        # Synthetic 200x200m field (4 ha)
        poly = Polygon([(0, 0), (200, 0), (200, 200), (0, 200)])
        ga = audit_geometry(poly, alias="s", is_projected_input=True)
        gl = ga["_geom_local"]
        c1 = method_c_distributed_interior(gl, 5, min_spacing_m=20.0, seed_point=ga["_pole_local"])
        c2 = method_c_distributed_interior(gl, 5, min_spacing_m=20.0, seed_point=ga["_pole_local"])
        self.assertEqual(c1["points"], c2["points"])
        self.assertEqual(c1["k_achieved"], 5)
        self.assertGreaterEqual(c1["min_pairwise_dist_m"], 20.0)
        for x, y in c1["points"]:
            self.assertTrue(gl.contains(Point(x, y)))

        # Center point (100,100) has 100% containment for 20/30/45m buffers
        ma = method_a_centroid(gl)
        bc = analyze_buffer_containment(gl, [ma["point"]], 45.0, field_alias="s", strategy_label="A", modality="terrain")
        self.assertAlmostEqual(bc["mean_inside_field_pct"], 100.0, places=2)
        self.assertEqual(bc["full_containment_count"], 1)

        # Narrow 20m strip cannot contain 20m buffer at any point
        narrow = Polygon([(0, 0), (200, 0), (200, 20), (0, 20)])
        bc_n = analyze_buffer_containment(narrow, [(100.0, 10.0)], 20.0, field_alias="n", strategy_label="B", modality="sentinel2")
        self.assertLess(bc_n["mean_inside_field_pct"], 100.0)
        self.assertEqual(bc_n["full_containment_count"], 0)

        # Nonlinear Jensen inequality demo
        d_demo = method_d_aggregation_order_demo()
        self.assertFalse(d_demo["interchangeable"])
        self.assertGreater(d_demo["abs_difference"], 0.01)

    @unittest.skipUnless(HAS_SPATIAL, "shapely/pyproj not installed in this Python env")
    def test_03_pixel_support_and_eligibility_policy(self) -> None:
        from shapely.geometry import Polygon
        from agrifusion_spatial_validation.eligibility_policy import EligibilityStatus, evaluate_field_operational_eligibility
        from agrifusion_spatial_validation.spatial_support import estimate_pixel_grid_support

        sq = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])  # 1 ha
        est = estimate_pixel_grid_support(sq, 100.0)
        self.assertAlmostEqual(est["area_native_pixel_equivalents"], 1.0, places=4)
        self.assertFalse(est["grid_alignment_known"])

        el = evaluate_field_operational_eligibility(
            requested_ref_date=date(2026, 12, 18),
            latest_eligible_wx_date=None,
            latest_eligible_sat_date=date(2026, 12, 3),
            wx_90d_coverage_days=0,
            sat_modalities_available=3,
            max_interior_clearance_m=15.0,
            s2_buf_inside_pct=70.0,
            landsat_native_tirs_px_equiv=0.8,
            today=date(2026, 12, 19),
        )
        self.assertIn(EligibilityStatus.FIELD_TOO_NARROW.value, el["statuses"])
        self.assertIn(EligibilityStatus.BOUNDARY_CONTAMINATION_RISK.value, el["statuses"])
        self.assertIn(EligibilityStatus.INSUFFICIENT_NATIVE_PIXEL_SUPPORT.value, el["statuses"])
        self.assertIn(EligibilityStatus.WEATHER_PUBLICATION_PENDING.value, el["statuses"])
        self.assertFalse(el["ready_for_operational_prediction"])

    def test_04_ood_correction_exact_counts_and_consistency(self) -> None:
        ood = _load_strict_json(OUT_DIR / "logs" / "step2_ood_reaudit.json")
        self.assertEqual(ood["train_reference_rows"], 7000)
        self.assertEqual(ood["validation_rows_screened"], 1500)
        self.assertEqual(ood["validation_rows_flagged_any"], 151)
        self.assertAlmostEqual(ood["validation_rows_flagged_pct"], 10.07, places=2)
        self.assertEqual(ood["rows_with_multiple_ood_reasons"], 10)
        self.assertTrue(ood["consistency_check"]["parity_summary_json_matches_recomputed"])
        self.assertTrue(ood["consistency_check"]["step2_markdown_matches_recomputed"])
        self.assertEqual(sum(ood["flag_combinations"].values()), 151)
        self.assertEqual(ood["geographic_extrapolation_note"]["actual_val_rows_outside_india_bbox"], 0)

    def test_05_feature_contract_preserved_and_zero_external_calls(self) -> None:
        from agrifusion_feature_adapter.contracts import load_frozen_feature_contract

        c = load_frozen_feature_contract()
        self.assertEqual(len(c["approved_predictors_126"]), 126)
        self.assertEqual(len(c["approved_static_44"]), 44)
        s3 = _load_strict_json(OUT_DIR / "logs" / "phase8_step3_summary.json")
        self.assertEqual(s3["external_rpcs_performed"], 0)
        self.assertEqual(s3["field_fresh_extraction_status"], "WAITING_FOR_AUTHORIZATION")
        self.assertFalse(s3["model_weights_loaded"])
        self.assertFalse(s3["contains_raw_gps"])

    def test_06_deliverables_strict_json_and_privacy_scan(self) -> None:
        required_files = [
            "PHASE_8_STEP_3_SPATIAL_VALIDATION_REPORT.md",
            "PHASE_8_STEP_3_PROGRESS_HANDOVER.md",
            "AGRIFUSION_STEP_2_OOD_CORRECTIVE_ADDENDUM.md",
            "AGRIFUSION_FIELD_GEOMETRY_AUDIT.md",
            "AGRIFUSION_FIELD_GEOMETRY_METRICS.csv",
            "AGRIFUSION_SPATIAL_SUPPORT_ANALYSIS.md",
            "AGRIFUSION_NATIVE_PIXEL_SUPPORT.csv",
            "AGRIFUSION_SPATIAL_SAMPLING_CONTRACT.json",
            "AGRIFUSION_SPATIAL_SAMPLING_METHODS.md",
            "AGRIFUSION_SPATIAL_SAMPLING_COMPARISON.csv",
            "AGRIFUSION_BUFFER_CONTAINMENT_ANALYSIS.csv",
            "AGRIFUSION_SPATIAL_FEATURE_HETEROGENEITY.csv",
            "AGRIFUSION_SAMPLING_STABILITY_REPORT.md",
            "AGRIFUSION_POINT_TO_POLYGON_COMPATIBILITY.md",
            "AGRIFUSION_OPERATIONAL_DATE_SHIFT_REPORT.md",
            "AGRIFUSION_OPERATIONAL_DATE_SENSITIVITY.csv",
            "AGRIFUSION_OPERATIONAL_FEATURE_ELIGIBILITY_POLICY.md",
            "AGRIFUSION_SPATIAL_OOD_DIAGNOSTICS.md",
            "AGRIFUSION_SPATIAL_RELIABILITY_MATRIX.csv",
            "AGRIFUSION_RECOMMENDED_FIELD_SAMPLING_STRATEGY.md",
            "AGRIFUSION_INDEPENDENT_FIELD_VALIDATION_PLAN.md",
            "AGRIFUSION_PHASE_8_STEP_3_UPDATED_GATES.csv",
            "AGRIFUSION_PHASE_8_STEP_4_INFERENCE_HANDOVER.md",
        ]
        for rf in required_files:
            p = OUT_DIR / rf
            self.assertTrue(p.is_file(), f"Missing deliverable: {rf}")
            self.assertGreater(p.stat().st_size, 300, f"Deliverable unexpectedly small: {rf}")

        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_FIELD_GEOMETRY_METRICS.csv")), 3)
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_NATIVE_PIXEL_SUPPORT.csv")), 24)
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_OPERATIONAL_DATE_SENSITIVITY.csv")), 68)
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_PHASE_8_STEP_3_UPDATED_GATES.csv")), 15)

        gps_re = re.compile(r"\b(?:[6-9]|[1-3]\d)\.\d{5,}\s*,\s*(?:[6-9]\d)\.\d{5,}\b")
        uid_re = re.compile(r"shc_slusi_gps:\S+")
        uuid_re = re.compile(r"\b(?:0286c521|53397b93|a59c6675)-[0-9a-f-]+\b", re.I)
        for p in sorted(OUT_DIR.rglob("*")):
            if not p.is_file() or "cache_private" in p.parts:
                continue
            if p.suffix == ".json":
                _load_strict_json(p)
            if p.suffix in {".md", ".csv", ".json"}:
                txt = p.read_text(encoding="utf-8")
                if p.name == "normalized_geoms_local.json":
                    self.assertNotIn("latitude", txt.lower())
                    self.assertNotIn("longitude", txt.lower())
                    self.assertNotIn("4326", txt)
                    ng = json.loads(txt)
                    for alias, entry in ng.items():
                        self.assertEqual(entry["geom_local_geojson"]["type"], "MultiPolygon" if "Multi" in entry["geom_local_geojson"]["type"] else "Polygon")
                        # Confirm local-meter origin anchor (SW corner = 0,0)
                        coords = entry["geom_local_geojson"]["coordinates"]
                        flat = []
                        def _walk(o):
                            if isinstance(o, (list, tuple)) and len(o) == 2 and isinstance(o[0], (int, float)):
                                flat.append(o)
                            elif isinstance(o, (list, tuple)):
                                for item in o:
                                    _walk(item)
                        _walk(coords)
                        self.assertAlmostEqual(min(c[0] for c in flat), 0.0, places=3, msg=f"{alias} not shifted to x=0")
                        self.assertAlmostEqual(min(c[1] for c in flat), 0.0, places=3, msg=f"{alias} not shifted to y=0")
                else:
                    self.assertIsNone(gps_re.search(txt), f"Raw GPS leak in {p.name}")
                self.assertIsNone(uid_re.search(txt), f"sample_uid leak in {p.name}")
                self.assertIsNone(uuid_re.search(txt), f"Field DB UUID leak in {p.name}")

    def test_07_ast_safety_no_training_inference_external_or_db_writes(self) -> None:
        forbidden_imports = {"torch", "xgboost", "ee", "earthengine", "redis", "celery", "psycopg", "psycopg2", "sqlalchemy", "fastapi", "httpx", "requests"}
        forbidden_sql = re.compile(r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|ALTER\s+TABLE)\b", re.I)
        scripts = list(SPATIAL_PKG.glob("*.py")) + sorted(MODEL_DEV_DIR.glob("phase8_step3_*.py"))
        for pf in scripts:
            src = pf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], forbidden_imports, f"Forbidden import {a.name} in {pf.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden_imports, f"Forbidden import {node.module} in {pf.name}")
            self.assertIsNone(forbidden_sql.search(src), f"Forbidden SQL write in {pf.name}")

    def test_08_step1_and_step2_checksums_untouched(self) -> None:
        for step_dir, fn in (
            ("phase8_step1_output", "AGRIFUSION_PHASE_8_STEP_1_CHECKSUMS.json"),
            ("phase8_step2_output", "AGRIFUSION_PHASE_8_STEP_2_CHECKSUMS.json"),
        ):
            mp = MODEL_DEV_DIR / step_dir / fn
            cs = _load_strict_json(mp)
            for rel, exp in cs["files"].items():
                fp = mp.parent / rel
                self.assertTrue(fp.is_file(), f"Missing {step_dir}/{rel}")
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), exp, f"Broken hash {step_dir}/{rel}")


if __name__ == "__main__":
    unittest.main()
