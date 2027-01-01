"""Phase 6 Step 5 multimodal feature ablation unit and deliverable contract tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = API_ROOT.parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))


class Phase6Step5AblationTests(unittest.TestCase):
    def test_predictor_mapping_accounts_for_all_126_without_leakage(self) -> None:
        try:
            from model_development.ablation_schema import (
                build_ablation_experiment_matrix,
                build_predictor_modality_catalog,
            )
            from model_development.hyperopt_search import PROHIBITED_PREDICTOR_COLS
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        schema = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json").read_text(encoding="utf-8"))
        catalog = build_predictor_modality_catalog(REPO_ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json")
        self.assertEqual(len(catalog), 126)
        self.assertEqual(set(catalog.keys()), set(schema["approved_predictors"]))
        self.assertEqual(len(set(catalog.keys()) & PROHIBITED_PREDICTOR_COLS), 0)

        # Verify documented cross-modality QA dependency on ls_lst_c_usable
        lst_meta = catalog["ls_lst_c_usable"]
        self.assertEqual(lst_meta.modality, "landsat")
        self.assertTrue(lst_meta.has_cross_modality_dependency)
        self.assertIn("weather", ",".join(lst_meta.modality_dependencies).lower())

        # Verify exact A01-A16 configs and observation-count indicator exclusion
        exps = {e["experiment_id"]: e for e in build_ablation_experiment_matrix()}
        self.assertEqual(len(exps), 16)
        self.assertEqual(exps["A11"]["predictor_count"], 126)
        self.assertNotIn("s1_scene_count_45d", exps["A12"]["predictors"])
        self.assertNotIn("s2_clear_scene_count_45d", exps["A13"]["predictors"])
        self.assertNotIn("ls_clear_scene_count_60d", exps["A14"]["predictors"])
        self.assertNotIn("ls_lst_observation_count", exps["A14"]["predictors"])
        self.assertFalse(any(p.startswith("wx_") for p in exps["A15"]["predictors"]))
        self.assertFalse(any(p.startswith("ter_") for p in exps["A16"]["predictors"]))

        # Verify duplicate configuration detection (A15==A09, A16==A08)
        self.assertEqual(exps["A15"]["duplicate_of_experiment_id"], "A09")
        self.assertEqual(exps["A16"]["duplicate_of_experiment_id"], "A08")

    def test_spatial_isolation_and_training_only_preprocessing_and_masking(self) -> None:
        try:
            import numpy as np
            import pandas as pd
            import xgboost as xgb
            import joblib
            from model_development.ablation_analysis import (
                _apply_modality_mask,
                holm_bonferroni_adjust,
                spatial_block_bootstrap_with_pvalue,
            )
            from model_development.ablation_runner import _validate_rf_max_features
            from model_development.ablation_schema import build_predictor_modality_catalog
            from model_development.hyperopt_search import (
                build_rf_pipeline,
                prepare_xgb_preprocessor_and_matrices,
                transform_with_xgb_preprocessor,
                verify_fold_spatial_isolation,
            )
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        # 1. Verify spatial isolation guard raises on shared block or UID
        f_tr = pd.DataFrame({"sample_uid": ["a", "b"], "location_group_id": ["g1", "g2"], "spatial_block_50km_id": ["b1", "b2"]})
        f_va_bad = pd.DataFrame({"sample_uid": ["c"], "location_group_id": ["g3"], "spatial_block_50km_id": ["b2"]})
        with self.assertRaises(AssertionError):
            verify_fold_spatial_isolation(f_tr, f_va_bad)

        # 2. Verify training-only median imputation and RF max_features safety on small terrain-like frame
        tr = pd.DataFrame({
            "ter_elevation_m": [100.0, 200.0, 300.0, np.nan, 400.0, 500.0],
            "ter_slope_deg": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "ter_landform_class": ["flat", "ridge", "flat", "valley", "ridge", "flat"],
            "y": [6.5, 7.0, 6.8, 7.2, 7.5, 6.9],
        })
        va = pd.DataFrame({
            "ter_elevation_m": [np.nan, 99999.0],
            "ter_slope_deg": [2.0, 3.0],
            "ter_landform_class": ["unknown_class", "flat"],
            "y": [7.0, 7.1],
        })
        preds = ["ter_elevation_m", "ter_slope_deg", "ter_landform_class"]
        rf_pipe, _, _, _ = build_rf_pipeline(
            preds, tr,
            {"n_estimators": 10, "max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 0.5, "max_samples": 1.0},
            n_jobs=1, seed=42,
        )
        rf_pipe.fit(tr[preds], tr["y"])
        # Training median of [100, 200, 300, 400, 500] = 300.0 must be unaffected by val 99999.0
        imp = rf_pipe.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["imputer"]
        self.assertAlmostEqual(float(imp.statistics_[0]), 300.0)
        self.assertGreaterEqual(_validate_rf_max_features(5, 0.5), 1)

        with tempfile.TemporaryDirectory() as tmpd:
            mp = Path(tmpd) / "rf.joblib"
            joblib.dump(rf_pipe, mp)
            diff_rf = float(np.max(np.abs(joblib.load(mp).predict(va[preds]) - rf_pipe.predict(va[preds]))))
            self.assertLessEqual(diff_rf, 1e-12)

            prep_b, (X_tr, X_va), _, _ = prepare_xgb_preprocessor_and_matrices(preds, tr, [tr, va])
            xb = xgb.XGBRegressor(n_estimators=10, max_depth=3, tree_method="hist", device="cpu", random_state=42, n_jobs=1)
            xb.fit(X_tr, tr["y"])
            xmp = Path(tmpd) / "xgb.json"
            xb.save_model(xmp)
            xb2 = xgb.XGBRegressor()
            xb2.load_model(xmp)
            diff_xgb = float(np.max(np.abs(xb2.predict(transform_with_xgb_preprocessor(prep_b, va)) - xb.predict(X_va))))
            self.assertEqual(diff_xgb, 0.0)

        # 3. Verify masking helper & Holm-Bonferroni bootstrap stats
        cat = build_predictor_modality_catalog(REPO_ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json")
        orig = pd.DataFrame({
            "s1_vv_db_mean": [-10.0, -11.0],
            "s1_scene_count_45d": [3, 2],
            "wx_30d_temp_mean_c": [25.0, 26.0],
        })
        masked = _apply_modality_mask(orig, {"sentinel1"}, cat)
        self.assertTrue(masked["s1_vv_db_mean"].isna().all())
        self.assertEqual(masked["s1_scene_count_45d"].tolist(), [0, 0])
        self.assertEqual(masked["wx_30d_temp_mean_c"].tolist(), [25.0, 26.0])
        self.assertEqual(orig["s1_scene_count_45d"].tolist(), [3, 2])

        meta = pd.DataFrame({"spatial_block_50km_id": [f"b{i//2}" for i in range(10)]})
        st = spatial_block_bootstrap_with_pvalue(meta, np.ones(10) * 0.2, np.ones(10) * 0.5, n_replicates=200, seed=42)
        self.assertLess(st["observed_mean_diff"], 0.0)
        self.assertEqual(len(holm_bonferroni_adjust([0.01, 0.04, 0.20])), 3)

    def test_step5_deliverables_and_test_set_lock_when_present(self) -> None:
        try:
            import pandas as pd
            from model_development.ablation_reports import _sha256
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        csum_path = REPO_ROOT / "AGRIFUSION_ABLATION_CHECKSUMS.json"
        if not csum_path.exists():
            self.skipTest("Step 5 deliverables not yet finalized")

        # Development-stage test-lock check: model_development must never contain test predictions/metrics.
        dev_dir = REPO_ROOT / "services" / "api" / "model_development"
        dev_test_files = list(dev_dir.rglob("*test_prediction*")) + list(dev_dir.rglob("*test_metric*"))
        self.assertEqual(len(dev_test_files), 0)

        # If authorized post-development evaluation exists under model_evaluation/, verify zero leakage/retraining.
        eval_json = REPO_ROOT / "model_evaluation" / "results" / "evaluation_results.json"
        if eval_json.exists():
            ev_data = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertFalse(ev_data["evaluation_protocol"]["retraining_performed"])
            self.assertTrue(ev_data["evaluation_protocol"]["spatial_isolation_passed"])
            self.assertEqual(ev_data["evaluation_protocol"]["duplicate_sample_uids"], 0)
            self.assertEqual(ev_data["evaluation_protocol"]["spatial_block_overlaps"], {"train_val": 0, "train_test": 0, "val_test": 0})

        metrics = pd.read_csv(REPO_ROOT / "AGRIFUSION_ABLATION_METRICS.csv")
        self.assertEqual(len(metrics), 64)
        self.assertEqual(set(metrics["target"]), {"ph_clean", "oc_pct_clean"})
        self.assertEqual(metrics["validation_records"].unique().tolist(), [1500])

        cv = pd.read_csv(REPO_ROOT / "AGRIFUSION_ABLATION_CV_RESULTS.csv")
        self.assertEqual(len(cv[cv["split"] == "spatial_cv_fold"]), 320)

        art = json.loads((REPO_ROOT / "AGRIFUSION_ABLATION_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertTrue(art["independent_test_locked"])
        self.assertFalse(art["test_predictions_generated"])
        self.assertFalse(art["test_metrics_generated"])
        self.assertGreaterEqual(len(art["charts"]), 16)

        checksums = json.loads(csum_path.read_text(encoding="utf-8"))
        for rel, info in checksums.items():
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing tracked file: {rel}")
            self.assertEqual(_sha256(p), info["sha256"], f"Checksum mismatch on {rel}")
