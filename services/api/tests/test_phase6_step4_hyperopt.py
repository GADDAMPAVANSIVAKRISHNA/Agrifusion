"""Phase 6 Step 4 spatial CV hyperparameter optimization unit & contract tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))


class Phase6Step4HyperoptTests(unittest.TestCase):
    def test_candidate_reproducibility_and_original_ref_inclusion(self) -> None:
        try:
            from model_development.hyperopt_search import (
                RF_UNTUNED_REF,
                XGB_UNTUNED_REF,
                _is_valid_candidate_budget_pair,
                generate_candidate_list,
            )
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        rf1 = generate_candidate_list("ph_clean", "random_forest", n_candidates=10, seed=42)
        rf2 = generate_candidate_list("ph_clean", "random_forest", n_candidates=10, seed=42)
        self.assertEqual(rf1, rf2)
        self.assertEqual(len(rf1), 10)
        self.assertEqual(rf1[0], RF_UNTUNED_REF)

        xg1 = generate_candidate_list("oc_pct_clean", "xgboost", n_candidates=12, seed=42)
        xg2 = generate_candidate_list("oc_pct_clean", "xgboost", n_candidates=12, seed=42)
        self.assertEqual(xg1, xg2)
        self.assertEqual(xg1[0], XGB_UNTUNED_REF)
        self.assertFalse(_is_valid_candidate_budget_pair("xgboost", {"learning_rate": 0.01, "n_estimators": 200, "max_depth": 5}))

    def test_spatial_isolation_and_allowlist_enforcement(self) -> None:
        try:
            import pandas as pd
            from model_development.hyperopt_search import (
                validate_predictors_leakage_free,
                verify_fold_spatial_isolation,
            )
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        f_tr = pd.DataFrame({
            "sample_uid": ["a", "b"],
            "location_group_id": ["loc1", "loc2"],
            "spatial_block_50km_id": ["blk1", "blk1"],
        })
        f_va_ok = pd.DataFrame({
            "sample_uid": ["c"],
            "location_group_id": ["loc3"],
            "spatial_block_50km_id": ["blk2"],
        })
        verify_fold_spatial_isolation(f_tr, f_va_ok)

        f_va_bad_blk = pd.DataFrame({
            "sample_uid": ["d"],
            "location_group_id": ["loc4"],
            "spatial_block_50km_id": ["blk1"],
        })
        with self.assertRaises(AssertionError):
            verify_fold_spatial_isolation(f_tr, f_va_bad_blk)

        with self.assertRaises(ValueError):
            validate_predictors_leakage_free(["ph_clean", "s2_ndvi"], {"ph_clean", "s2_ndvi"})
        with self.assertRaises(ValueError):
            validate_predictors_leakage_free(["latitude", "s2_ndvi"], {"latitude", "s2_ndvi"})

    def test_training_only_preprocessing_and_constant_handling(self) -> None:
        try:
            import numpy as np
            import pandas as pd
            from model_development.hyperopt_search import (
                XGB_UNTUNED_REF,
                build_rf_pipeline,
                prepare_xgb_preprocessor_and_matrices,
                transform_with_xgb_preprocessor,
            )
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        tr = pd.DataFrame({
            "f_num": [1.0, 2.0, np.nan, 4.0],
            "f_const": [9.0, 9.0, 9.0, 9.0],
            "ter_landform_class": ["flat", "valley", "flat", "ridge"],
        })
        # Make validation non-constant on f_const to verify constant drop was fit ONLY on train!
        va = pd.DataFrame({
            "f_num": [3.0, np.nan],
            "f_const": [1.0, 5.0],
            "ter_landform_class": ["unseen_landform", "flat"],
        })
        prep, (X_tr, X_va), names, dropped = prepare_xgb_preprocessor_and_matrices(
            ["f_num", "f_const", "ter_landform_class"], tr, [tr, va]
        )
        self.assertEqual(dropped, ["f_const"])
        self.assertNotIn("f_const", names)
        self.assertEqual(X_tr.shape[1], X_va.shape[1])
        self.assertTrue(np.isnan(X_tr[2, 0]))  # native NaN preserved for XGB
        X_va2 = transform_with_xgb_preprocessor(prep, va)
        self.assertTrue(np.allclose(X_va, X_va2, equal_nan=True))

        pipe, num_c, cat_c, rf_drop = build_rf_pipeline(
            ["f_num", "f_const", "ter_landform_class"],
            tr,
            {"n_estimators": 10, "max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0, "bootstrap": True, "max_samples": 1.0},
            n_jobs=1,
        )
        self.assertEqual(rf_drop, ["f_const"])
        pipe.fit(tr[["f_num", "f_const", "ter_landform_class"]], [5.5, 6.0, 6.5, 7.0])
        preds = pipe.predict(va[["f_num", "f_const", "ter_landform_class"]])
        self.assertEqual(len(preds), 2)

    def test_locked_test_exclusion_and_search_budget_rejection(self) -> None:
        try:
            from model_development.hyperopt_search import load_training_partition_only
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        with self.assertRaises(ValueError):
            load_training_partition_only("avail_n_kg_ha_clean")

        master_p = Path(r"C:\OpenFarm\OpenFarm\services\api\data\features\stage_10000_splits_v1.0.0\AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet")
        if master_p.exists():
            tr, _ = load_training_partition_only("ph_clean")
            self.assertEqual(len(tr), 7000)
            self.assertEqual(set(tr["primary_split"].unique()), {"train"})

    def test_candidate_ranking_tie_break_and_failed_candidate_resumption(self) -> None:
        try:
            import pandas as pd
            from model_development.hyperopt_search import (
                CHECKPOINT_COLUMNS,
                canonical_candidate_key,
                select_best_candidate_row,
            )
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        rows = [
            {
                "candidate_key": "k0",
                "target": "ph_clean",
                "algorithm": "xgboost",
                "candidate_index": 0,
                "status": "failed",
                "mean_fold_mae": float("nan"),
                "runtime_seconds": 0.0,
                "parameters_json": json.dumps({"n_estimators": 200, "max_depth": 3}),
            },
            {
                "candidate_key": "k1",
                "target": "ph_clean",
                "algorithm": "xgboost",
                "candidate_index": 1,
                "status": "success",
                "mean_fold_mae": 0.55005,
                "runtime_seconds": 30.0,
                "parameters_json": json.dumps({"n_estimators": 500, "max_depth": 6}),
            },
            {
                "candidate_key": "k2",
                "target": "ph_clean",
                "algorithm": "xgboost",
                "candidate_index": 2,
                "status": "success",
                "mean_fold_mae": 0.55010,  # within 1e-4 tie_tol of k1, simpler/faster!
                "runtime_seconds": 12.0,
                "parameters_json": json.dumps({"n_estimators": 200, "max_depth": 4}),
            },
        ]
        winner = select_best_candidate_row(rows, tie_tol=1e-4)
        self.assertEqual(winner["candidate_key"], "k2")
        self.assertEqual(len(CHECKPOINT_COLUMNS), 18)
        self.assertIn("ph_clean|xgboost|", canonical_candidate_key("ph_clean", "xgboost", {"a": 1}))

    def test_synthetic_xgboost_and_rf_serialize_reload_exact_and_bootstrap(self) -> None:
        try:
            import joblib
            import numpy as np
            import pandas as pd
            import xgboost as xgb
            from sklearn.ensemble import RandomForestRegressor
            from model_development.train_optimized_models import (
                improvement_pct,
                spatial_block_bootstrap_diff,
            )
        except ImportError:
            self.skipTest("host ML dependencies unavailable")

        self.assertAlmostEqual(improvement_pct(0.50, 0.45), 10.0, places=6)
        df = pd.DataFrame({"spatial_block_50km_id": [f"b{i//5}" for i in range(50)]})
        b1 = spatial_block_bootstrap_diff(df, np.full(50, 0.2), np.full(50, 0.3), n_replicates=50, seed=42)
        b2 = spatial_block_bootstrap_diff(df, np.full(50, 0.2), np.full(50, 0.3), n_replicates=50, seed=42)
        self.assertEqual(b1["p05"], b2["p05"])
        self.assertAlmostEqual(b1["observed_mean_diff"], -0.1, places=6)

        rng = np.random.default_rng(42)
        X = rng.normal(size=(40, 4)).astype(np.float32)
        y = (X[:, 0] * 1.5 - X[:, 1]).astype(np.float32)
        rf = RandomForestRegressor(n_estimators=10, random_state=42).fit(X, y)
        xm = xgb.XGBRegressor(n_estimators=15, max_depth=3, tree_method="hist", device="cpu", random_state=42).fit(X, y)

        with tempfile.TemporaryDirectory() as td:
            rf_p = Path(td) / "rf.joblib"
            xg_p = Path(td) / "xgb.json"
            joblib.dump(rf, rf_p)
            xm.save_model(xg_p)
            rf2 = joblib.load(rf_p)
            xm2 = xgb.XGBRegressor()
            xm2.load_model(xg_p)
            self.assertTrue(np.allclose(rf.predict(X), rf2.predict(X), atol=1e-10))
            self.assertTrue(np.allclose(xm.predict(X), xm2.predict(X), atol=1e-6))

    def test_step4_deliverables_and_test_lock_when_present(self) -> None:
        root = Path(r"C:\OpenFarm\OpenFarm")
        manifest_p = root / "AGRIFUSION_OPTIMIZED_MODEL_ARTIFACT_MANIFEST.json"
        if not manifest_p.exists():
            self.skipTest("Step 4 artifacts not yet generated")
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertTrue(data["independent_test_locked"])
        self.assertFalse(data["test_predictions_generated"])
        self.assertFalse(data["test_metrics_generated"])
        self.assertEqual(len(data["artifacts"]), 4)
        for art in data["artifacts"]:
            self.assertLess(art["reload_max_abs_diff"], 1e-5)
            self.assertTrue((root / art["model_artifact_path"]).exists())
            self.assertTrue((root / art["preprocessor_artifact_path"]).exists())


if __name__ == "__main__":
    unittest.main()
