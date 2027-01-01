"""Isolated verification tests for Phase 8 Step 1 (Deployment Readiness Audit).

Compatible with both pytest (Python 3.14) and stdlib unittest (Python 3.11).
Strictly read-only: performs zero model inference, zero training, zero
external satellite/weather extraction, zero protected label access, and zero
database writes.
"""

from __future__ import annotations

import ast
import csv
import json
import re
import unittest
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]  # phase8_step1_output
MODEL_DEV_DIR = BASE_DIR.parent  # services/api/model_development
MATRICES_DIR = BASE_DIR / "matrices"
LOGS_DIR = BASE_DIR / "logs"
DIAGRAMS_DIR = BASE_DIR / "diagrams"


def _load_strict_json(path: Path):
    def _reject_nan(val: str):
        raise ValueError(f"Non-RFC-8259 constant {val!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nan)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class TestPhase8Step1Audit(unittest.TestCase):
    def test_01_historical_checksum_suites_all_pass(self) -> None:
        audit_path = LOGS_DIR / "historical_checksum_audit.json"
        self.assertTrue(audit_path.is_file(), f"Missing {audit_path}")
        data = _load_strict_json(audit_path)
        expected_totals = {
            "Phase6_Step8": 37,
            "Phase7_Step1": 26,
            "Phase7_Step2": 44,
            "Phase7_Step3": 56,
            "Phase7_Step4": 66,
            "Phase7_Step5": 71,
            "Phase7_Step6": 70,
            "Step4_Predictions": 28,
            "Selected_Models_Preprocessors": 25,
        }
        self.assertEqual(set(data.keys()), set(expected_totals.keys()))
        for suite, expected in expected_totals.items():
            entry = data[suite]
            self.assertEqual(entry["total"], expected, f"{suite} total mismatch")
            self.assertEqual(entry["ok"], expected, f"{suite} ok mismatch")
            self.assertEqual(entry["bad"], 0, f"{suite} had bad hashes")
            self.assertEqual(entry["miss"], 0, f"{suite} had missing files")

    def test_02_126_feature_matrix_completeness_order_and_counts(self) -> None:
        repo_root = MODEL_DEV_DIR.parents[2]
        schema_path = repo_root / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
        self.assertTrue(schema_path.is_file(), f"Missing {schema_path}")
        schema = _load_strict_json(schema_path)
        expected_names = list(schema.get("approved_predictors", []))
        self.assertEqual(len(expected_names), 126)

        rows = _read_csv_rows(MATRICES_DIR / "AGRIFUSION_LIVE_126_FEATURE_COMPATIBILITY_MATRIX.csv")
        self.assertEqual(len(rows), 126)
        actual_names = [r["research_feature_name"] for r in rows]
        self.assertEqual(len(set(actual_names)), 126, "Duplicate features found")
        self.assertEqual(actual_names, expected_names, "Feature list or order mismatch")

        modality_counts = Counter(r["modality"] for r in rows)
        self.assertEqual(
            dict(modality_counts),
            {"weather": 34, "sentinel2": 33, "landsat": 25, "sentinel1": 24, "terrain": 10},
        )
        status_counts = Counter(r["primary_status"] for r in rows)
        self.assertEqual(sum(status_counts.values()), 126)
        self.assertEqual(
            dict(status_counts),
            {
                "PARTIAL_MATCH": 35,
                "SPATIAL_MISMATCH": 15,
                "MISSING": 60,
                "TRANSFORM_REQUIRED": 4,
                "SOURCE_MISMATCH": 12,
            },
        )

    def test_03_44_static_feature_matrix(self) -> None:
        rows = _read_csv_rows(MATRICES_DIR / "AGRIFUSION_LIVE_44_STATIC_FEATURE_COMPATIBILITY_MATRIX.csv")
        self.assertEqual(len(rows), 44)
        names = [r["research_feature_name"] for r in rows]
        self.assertEqual(len(set(names)), 44)
        self.assertEqual(set(r["modality"] for r in rows), {"weather", "terrain"})
        status_counts = Counter(r["primary_status"] for r in rows)
        self.assertEqual(sum(status_counts.values()), 44)
        self.assertEqual(
            dict(status_counts),
            {
                "PARTIAL_MATCH": 26,
                "SPATIAL_MISMATCH": 9,
                "SOURCE_MISMATCH": 6,
                "TRANSFORM_REQUIRED": 3,
            },
        )

    def test_04_selected_models_matrix_8_bundles_10_heads(self) -> None:
        rows = _read_csv_rows(MATRICES_DIR / "AGRIFUSION_MODEL_SERVING_COMPATIBILITY_MATRIX.csv")
        self.assertEqual(len(rows), 8)
        model_ids = [r["model_id"] for r in rows]
        self.assertEqual(len(set(model_ids)), 8)
        total_heads = 0
        for r in rows:
            targets = [t.strip() for t in re.split(r"[,;/+|]+", r["targets"]) if t.strip()]
            total_heads += len(targets)
            self.assertRegex(r["primary_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(total_heads, 10, f"Expected 10 target heads across 8 bundles, got {total_heads}")

    def test_05_deployment_gates_matrix(self) -> None:
        rows = _read_csv_rows(MATRICES_DIR / "AGRIFUSION_PHASE_8_DEPLOYMENT_GATES.csv")
        self.assertEqual(len(rows), 15)
        gate_ids = [r["gate_id"] for r in rows]
        self.assertEqual(len(set(gate_ids)), 15)
        status_counts = Counter(r["status"] for r in rows)
        self.assertEqual(
            dict(status_counts),
            {"PASS": 1, "PARTIAL": 5, "BLOCKED": 5, "NOT_TESTED": 4},
        )

    def test_06_required_reports_and_diagrams_exist_and_nonempty(self) -> None:
        expected_reports = [
            "PHASE_8_STEP_1_DEPLOYMENT_READINESS_AUDIT.md",
            "AGRIFUSION_EXISTING_APPLICATION_ARCHITECTURE.md",
            "AGRIFUSION_EXISTING_APPLICATION_DATA_FLOW.md",
            "AGRIFUSION_SENTINEL1_DEPLOYMENT_AUDIT.md",
            "AGRIFUSION_SENTINEL2_DEPLOYMENT_AUDIT.md",
            "AGRIFUSION_LANDSAT_DEPLOYMENT_AUDIT.md",
            "AGRIFUSION_WEATHER_DEPLOYMENT_AUDIT.md",
            "AGRIFUSION_TERRAIN_DEPLOYMENT_AUDIT.md",
            "AGRIFUSION_TEMPORAL_SEQUENCE_COMPATIBILITY_REPORT.md",
            "AGRIFUSION_POINT_TO_POLYGON_VALIDATION_PLAN.md",
            "AGRIFUSION_PREDICTION_UNCERTAINTY_READINESS.md",
            "AGRIFUSION_MODEL_SERVING_ARCHITECTURE_RECOMMENDATION.md",
            "AGRIFUSION_PROPOSED_INFERENCE_API_CONTRACT.md",
            "AGRIFUSION_PROPOSED_FRONTEND_INTEGRATION_PLAN.md",
            "AGRIFUSION_ORIGINAL_OBJECTIVES_GAP_ANALYSIS.md",
            "AGRIFUSION_DISEASE_AND_NUTRIENT_FUTURE_ROADMAP.md",
            "AGRIFUSION_PHASE_8_DETAILED_IMPLEMENTATION_PLAN.md",
        ]
        for name in expected_reports:
            p = BASE_DIR / name
            self.assertTrue(p.is_file(), f"Missing report {name}")
            self.assertGreater(p.stat().st_size, 500, f"Report too small: {name}")

        for stem in ("existing_01_application_architecture", "proposed_01_future_integration_architecture"):
            for ext in ("png", "svg"):
                p = DIAGRAMS_DIR / f"{stem}.{ext}"
                self.assertTrue(p.is_file(), f"Missing diagram {p.name}")
                self.assertGreater(p.stat().st_size, 1000, f"Diagram too small: {p.name}")

    def test_07_ast_no_inference_training_extraction_or_db_writes(self) -> None:
        forbidden_imports = {
            "torch",
            "xgboost",
            "sklearn",
            "joblib",
            "ee",
            "earthengine",
            "planetary_computer",
            "pystac_client",
            "celery",
            "psycopg",
            "psycopg2",
            "sqlalchemy",
        }
        forbidden_sql = re.compile(r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|ALTER\s+TABLE)\b", re.I)
        scripts = sorted(MODEL_DEV_DIR.glob("phase8_step1_*.py"))
        self.assertGreaterEqual(len(scripts), 3)
        for script in scripts:
            src = script.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(script))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(root, forbidden_imports, f"Forbidden import {root} in {script.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, forbidden_imports, f"Forbidden import {root} in {script.name}")
            self.assertIsNone(forbidden_sql.search(src), f"Forbidden SQL write pattern in {script.name}")

    def test_08_strict_rfc8259_json_all_outputs(self) -> None:
        json_files = sorted(BASE_DIR.rglob("*.json"))
        self.assertGreaterEqual(len(json_files), 2)
        for jf in json_files:
            _load_strict_json(jf)

    def test_09_no_private_sample_uid_or_raw_gps_leaks(self) -> None:
        # SHC sample_uid format is typically UUID or 20+ hex/alphanumeric after sample_uid=
        uid_pattern = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
        # Raw 5+ decimal Indian lat/lon coordinate pair on the same line (e.g., 16.51234, 80.64812)
        gps_pair_pattern = re.compile(r"\b(?:[6-9]|[1-3]\d)\.\d{5,}\s*,\s*(?:[6-9]\d)\.\d{5,}\b")
        targets = list(BASE_DIR.glob("*.md")) + list(MATRICES_DIR.glob("*.csv"))
        self.assertGreaterEqual(len(targets), 20)
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(uid_pattern.search(text), f"UUID-like identifier leak in {path.name}")
            self.assertIsNone(gps_pair_pattern.search(text), f"Raw GPS coordinate pair leak in {path.name}")


if __name__ == "__main__":
    unittest.main()
