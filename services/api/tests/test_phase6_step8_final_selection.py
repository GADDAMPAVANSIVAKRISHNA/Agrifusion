"""Phase 6 Step 8: Final model selection, integrity, reproducibility & deliverable contract tests."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = API_ROOT.parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

try:
    import numpy as np
    import pandas as pd

    _HAS_TABULAR = True
    _TABULAR_ERR = ""
except Exception as exc:  # pragma: no cover - slim container path
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]
    _HAS_TABULAR = False
    _TABULAR_ERR = repr(exc)

try:
    import torch
    from model_development.multitask_dataset import MULTITASK_BY_ID, MultitaskFoldPreprocessor, load_dev_multitask_dataframe
    from model_development.multitask_models import build_multitask_model
    from model_development.multitask_runner import _to_mt_bundle, predict_multitask_bundle
    from model_development.temporal_dataset import pack_sequences_from_df

    _HAS_TORCH = True
    _TORCH_ERR = ""
except Exception as exc:  # pragma: no cover - Python 3.11 / slim container path
    _HAS_TORCH = False
    _TORCH_ERR = repr(exc)

_HAS_HOST_OUTPUTS = (REPO_ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").exists()


@unittest.skipUnless(_HAS_HOST_OUTPUTS and _HAS_TABULAR, f"Host outputs/tabular deps unavailable: {_TABULAR_ERR}")
class Phase6Step8FinalSelectionTests(unittest.TestCase):
    def test_unified_comparison_csv_has_exact_98_heads(self) -> None:
        comp_df = pd.read_csv(REPO_ROOT / "AGRIFUSION_FINAL_MODEL_COMPARISON.csv")
        self.assertEqual(len(comp_df), 98)
        self.assertEqual(int((comp_df["target"] == "ph_clean").sum()), 49)
        self.assertEqual(int((comp_df["target"] == "oc_pct_clean").sum()), 49)
        self.assertFalse(comp_df["dev_val_mae"].isna().any())
        self.assertFalse(comp_df["retrospective_test_mae"].isna().any())
        self.assertFalse(comp_df["dev_val_rank_by_mae"].isna().any())

    def test_final_registry_selections_exposure_and_deployment_guard(self) -> None:
        def _reject_nan(token: str) -> None:
            raise ValueError(f"Non-RFC JSON constant found: {token}")

        registry = json.loads(
            (REPO_ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").read_text(encoding="utf-8"),
            parse_constant=_reject_nan,
        )
        manifest = json.loads(
            (REPO_ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"),
            parse_constant=_reject_nan,
        )

        exp = registry["test_set_exposure_status"]
        self.assertTrue(exp["exposed"])
        self.assertEqual(exp["exposure_date"], "2026-12-17")
        self.assertFalse(exp["used_for_step8_selection"])
        self.assertTrue(exp["confirmatory_phase7_required"])

        inv = registry["model_inventory"]
        self.assertEqual(inv["total_saved_bundles"], 92)
        self.assertEqual(inv["single_target_bundles"], 86)
        self.assertEqual(inv["dual_head_multitask_bundles"], 6)
        self.assertEqual(inv["total_prediction_heads"], 98)
        self.assertEqual(inv["ph_clean_heads"], 49)
        self.assertEqual(inv["oc_pct_clean_heads"], 49)
        self.assertEqual(inv["production_deployed_models"], 0)

        expected_roles = {
            "recommended_soil_ph_model": "S4_opt_xgboost_ph_clean",
            "recommended_soil_oc_model": "S6_D01_oc_pct_clean",
            "recommended_unbiased_oc_tree": "S5_A10_random_forest_oc_pct_clean",
            "recommended_unified_multitask_model": "S7_M03",
            "recommended_lightweight_baseline_ph": "S6_D01_ph_clean",
            "recommended_linear_interpretable_oc": "S1_ridge_oc_pct_clean",
            "recommended_missing_modality_fallback_multitask": "S7_M05",
            "recommended_missing_modality_fallback_single": "S6_D05_moddrop15_ph_clean",
        }
        sels = registry["selections"]
        self.assertEqual(set(sels.keys()), set(expected_roles.keys()))
        for role_key, model_id in expected_roles.items():
            rec = sels[role_key]
            self.assertEqual(rec["model_id"], model_id)
            self.assertTrue(rec["reproducibility_verified"], f"Reload verification failed for {role_key}")
            self.assertNotIn("live deployed", rec["deployment_readiness"].lower())
            self.assertTrue((REPO_ROOT / rec["artifact_path"]).exists())
            if rec["preprocessor_path"] is not None:
                self.assertTrue((REPO_ROOT / rec["preprocessor_path"]).exists())

        self.assertEqual(manifest["total_selected_bundles"], len(manifest["artifacts"]))
        self.assertGreaterEqual(manifest["total_selected_bundles"], 7)

    def test_step8_checksums_non_self_referential_and_exact(self) -> None:
        csum_path = REPO_ROOT / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json"
        doc = json.loads(csum_path.read_text(encoding="utf-8"))
        self.assertTrue(doc.get("self_referential_checksum_excluded"))
        files_map = doc["files"]
        self.assertNotIn("AGRIFUSION_FINAL_MODEL_CHECKSUMS.json", files_map)
        self.assertEqual(doc["file_count"], len(files_map))

        for rel, info in files_map.items():
            target = REPO_ROOT / rel
            self.assertTrue(target.exists(), f"Missing checksummed deliverable: {rel}")
            data = target.read_bytes()
            self.assertEqual(len(data), info["bytes"], f"Byte-length mismatch for {rel}")
            self.assertEqual(hashlib.sha256(data).hexdigest(), info["sha256"], f"SHA-256 mismatch for {rel}")

    def test_step3_xgboost_audit_only_manifest_json_metadata_differs(self) -> None:
        cs_path = API_ROOT / "model_development/phase6_step3_output/AGRIFUSION_XGBOOST_CHECKSUMS.json"
        doc = json.loads(cs_path.read_text(encoding="utf-8"))
        files_map = doc["files"] if "files" in doc and isinstance(doc["files"], dict) else doc
        mismatched = []
        for rel, info in files_map.items():
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing Step 3 file: {rel}")
            exp_sha = info["sha256"] if isinstance(info, dict) else str(info)
            if hashlib.sha256(p.read_bytes()).hexdigest() != exp_sha:
                mismatched.append(rel)
        self.assertEqual(
            set(mismatched),
            {
                "services/api/model_development/phase6_step3_output/AGRIFUSION_XGBOOST_CHECKSUMS.json",
                "services/api/model_development/phase6_step3_output/AGRIFUSION_XGBOOST_PROVENANCE_MANIFEST.json",
            },
        )

    def test_step8_reports_and_charts_exist_nonempty(self) -> None:
        reports = [
            "PHASE_6_STEP_8_FINAL_MODEL_SELECTION_REPORT.md",
            "AGRIFUSION_FINAL_MODEL_SELECTION_CRITERIA.md",
            "AGRIFUSION_FINAL_RESEARCH_FINDINGS.md",
            "AGRIFUSION_FINAL_REPRODUCIBILITY_GUIDE.md",
            "AGRIFUSION_TEST_SET_EXPOSURE_AUDIT.md",
            "AGRIFUSION_FINAL_INFERENCE_COMPATIBILITY_MATRIX.md",
            "AGRIFUSION_MODEL_DEPLOYMENT_READINESS_REPORT.md",
            "AGRIFUSION_SCIENTIFIC_LIMITATIONS_REPORT.md",
            "AGRIFUSION_GUIDE_DEMONSTRATION_REPORT.md",
            "PHASE_6_STEP_8_PROGRESS_HANDOVER.md",
        ]
        for fn in reports:
            p = REPO_ROOT / fn
            self.assertTrue(p.exists(), f"Missing report: {fn}")
            self.assertGreater(p.stat().st_size, 1000, f"Report unexpectedly tiny: {fn}")

        charts_dir = API_ROOT / "model_development/phase6_step8_output/charts"
        for stem in ("fig01_step8_full_progression_mae", "fig02_step8_oc_bias_vs_r2_tradeoff"):
            for ext in (".png", ".svg"):
                cp = charts_dir / f"{stem}{ext}"
                self.assertTrue(cp.exists(), f"Missing chart: {cp}")
                self.assertGreater(cp.stat().st_size, 1000)

    def test_reproducibility_check_logs_all_passed(self) -> None:
        step8_dir = API_ROOT / "model_development/phase6_step8_output"
        tab = json.loads((step8_dir / "tabular_reproducibility_check.json").read_text(encoding="utf-8"))
        trch = json.loads((step8_dir / "torch_reproducibility_check.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(tab), 6)
        self.assertGreaterEqual(len(trch), 12)
        for mid, rec in tab.items():
            self.assertTrue(rec["passed"], f"Tabular parity failed for {mid}")
            self.assertLessEqual(rec["reload_max_abs_diff"], 1e-10)
        for mid, rec in trch.items():
            self.assertTrue(rec["passed"], f"Torch parity failed for {mid}")

    @unittest.skipUnless(_HAS_TORCH, f"PyTorch runtime required for live single-sample torch check: {_TORCH_ERR}")
    def test_selected_multitask_m03_single_sample_validation_parity(self) -> None:
        import joblib

        dev_df = load_dev_multitask_dataframe()
        val_df = dev_df.loc[dev_df["primary_split"] == "validation"].copy().reset_index(drop=True)
        packed = pack_sequences_from_df(val_df.iloc[[0]])
        m_dir = API_ROOT / "model_development/phase6_step7_output/models/M03_s42"
        meta = json.loads((m_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
        bm = meta["preprocessor"]["base"]
        prep = MultitaskFoldPreprocessor(tuple(bm["seq_sensors"]), list(bm["static_cols"]))
        prep.target_mean = {k: float(v) for k, v in meta["preprocessor"]["target_mean"].items()}
        prep.target_std = {k: float(v) for k, v in meta["preprocessor"]["target_std"].items()}
        prep.base.y_mean, prep.base.y_std = float(bm["y_mean"]), float(bm["y_std"])
        prep.base.static_out_dim = int(bm["static_out_dim"])
        prep.base.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_mean"].items()}
        prep.base.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_std"].items()}
        prep.base.static_transformer = joblib.load(m_dir / "static_transformer.joblib")

        spec = MULTITASK_BY_ID["M03"]
        model = build_multitask_model(
            spec.backbone, spec.seq_sensors, prep.base.static_out_dim,
            spec.cross_task_attention, spec.capacity_control, spec.modality_dropout_p,
        )
        model.load_state_dict(torch.load(m_dir / "model_state.pt", map_location="cpu", weights_only=True))
        model.eval()
        idx = np.array([0], dtype=np.int64)
        dummy = {
            "y_ph_norm": np.zeros(1, dtype=np.float32),
            "y_oc_norm": np.zeros(1, dtype=np.float32),
            "mask_ph": np.ones(1, dtype=np.float32),
            "mask_oc": np.ones(1, dtype=np.float32),
        }
        bundle = _to_mt_bundle(prep.transform_sequences(packed, idx), prep.transform_static(val_df.iloc[[0]], idx), dummy, spec.seq_sensors)
        p_ph, p_oc = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors)

        trch = json.loads((API_ROOT / "model_development/phase6_step8_output/torch_reproducibility_check.json").read_text(encoding="utf-8"))
        self.assertEqual(str(val_df.iloc[0]["sample_uid"]), trch["S7_M03"]["val0_sample_uid"])
        self.assertAlmostEqual(float(p_ph[0]), float(trch["S7_M03"]["val0_reproduced_ph"]), places=5)
        self.assertAlmostEqual(float(p_oc[0]), float(trch["S7_M03"]["val0_reproduced_oc"]), places=5)
