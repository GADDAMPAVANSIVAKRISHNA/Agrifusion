"""Static, schema, migration & security unit tests for Phase 8 Step 6 (offline, zero DB mutations)."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

OUT_DIR = Path(__file__).resolve().parents[1]
API_DIR = OUT_DIR.parents[1]
REPO_ROOT = API_DIR.parents[1]

for p in (str(API_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.schemas.ai_soil import (  # noqa: E402
    AI_SOIL_QUEUE_NAME,
    MODEL_CATALOG_META,
    AiSoilModelCatalogResponse,
    AiSoilPredictionCreateRequest,
)


class TestPhase8Step6ApiAndMigration(unittest.TestCase):
    def test_01_schema_allowlist_and_extra_forbid(self) -> None:
        self.assertEqual(AI_SOIL_QUEUE_NAME, "ai_soil_inference")
        self.assertEqual(len(MODEL_CATALOG_META), 8)
        self.assertTrue(MODEL_CATALOG_META["S1_ridge_oc_pct_clean"]["research_only"])
        self.assertTrue(MODEL_CATALOG_META["S5_A10_random_forest_oc_pct_clean"]["research_only"])

        ok = AiSoilPredictionCreateRequest(model_id="S6_D01_ph_clean", idempotency_key="job_ok_001")
        self.assertEqual(ok.sampling_mode, "max_interior")

        # Reject unregistered model
        with self.assertRaises(ValidationError):
            AiSoilPredictionCreateRequest(model_id="evil_model", idempotency_key="job_bad_001")

        # Reject extra injected keys
        with self.assertRaises(ValidationError):
            AiSoilPredictionCreateRequest(model_id="S6_D01_ph_clean", idempotency_key="job_bad_002", eval_code="1+1")

        # Reject path traversal in idempotency_key
        with self.assertRaises(ValidationError):
            AiSoilPredictionCreateRequest(model_id="S6_D01_ph_clean", idempotency_key="../etc/passwd")

        # Reject out-of-range timeout
        with self.assertRaises(ValidationError):
            AiSoilPredictionCreateRequest(model_id="S6_D01_ph_clean", idempotency_key="job_bad_003", timeout_s=9999)

        # Catalog cannot advertise prod approval or calibrated intervals
        cat = AiSoilModelCatalogResponse(worker_online=False, models=[])
        self.assertEqual(cat.gate_10_status, "BLOCKED")
        self.assertEqual(cat.gate_15_status, "BLOCKED")

    def test_02_migration_0020_is_non_destructive_and_enforces_constraints(self) -> None:
        mig_path = API_DIR / "alembic" / "versions" / "0020_add_ai_soil_predictions.py"
        self.assertTrue(mig_path.is_file())
        src = mig_path.read_text(encoding="utf-8")
        self.assertIn('revision: str = "0020"', src)
        self.assertIn('down_revision: Union[str, None] = "0019"', src)
        # Upgrade must ONLY create the 2 isolated AI tables, never alter/drop existing tables
        up_src = src.split("def downgrade()")[0]
        self.assertNotIn("op.drop_table(", up_src)
        self.assertNotIn("op.drop_column(", up_src)
        self.assertNotIn("op.alter_column(", up_src)
        self.assertIn("ck_ai_soil_preds_experimental_only", up_src)
        self.assertIn("ck_ai_soil_preds_no_prod_auth", up_src)
        self.assertIn("ck_ai_soil_preds_no_fake_conf", up_src)
        self.assertIn("ck_ai_soil_preds_no_fake_pi", up_src)

    def test_03_compose_override_is_isolated_hardened_and_disabled_by_default(self) -> None:
        comp_path = REPO_ROOT / "docker-compose.ai-inference.yml"
        txt = comp_path.read_text(encoding="utf-8")
        self.assertIn('profiles: ["ai-inference"]', txt)
        self.assertIn("read_only: true", txt)
        self.assertIn("no-new-privileges:true", txt)
        self.assertIn("mem_limit: 2g", txt)
        self.assertIn("cpus: 1.0", txt)
        self.assertIn('user: "10001:10001"', txt)
        self.assertNotIn("ports:", txt)
        self.assertNotIn(".env", txt.split("services:")[1])  # never mounts .env
        self.assertNotIn("phase7_step4_output", txt.split("services:")[1])

    def test_04_worker_payload_validator_source_and_step5_checksums_intact(self) -> None:
        w_src = (REPO_ROOT / "services" / "ai_soil_inference" / "worker.py").read_text(encoding="utf-8")
        self.assertIn("PRODUCTION_MODE_FORBIDDEN", w_src)
        self.assertIn("UNREGISTERED_MODEL", w_src)
        self.assertIn("CALIBRATION_UNAVAILABLE_BLOCKED", w_src)
        self.assertNotIn("PRODUCTION_APPROVED", w_src)

        cs_p = API_DIR / "model_development" / "phase8_step5_output" / "AGRIFUSION_PHASE_8_STEP_5_CHECKSUMS.json"
        cs = json.loads(cs_p.read_text(encoding="utf-8"))
        for rel, exp in cs["files"].items():
            self.assertEqual(hashlib.sha256((cs_p.parent / rel).read_bytes()).hexdigest(), exp, f"Broken Step 5 hash {rel}")


if __name__ == "__main__":
    unittest.main()
