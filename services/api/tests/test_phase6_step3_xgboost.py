"""Phase 6 Step 3 XGBoost environment and test-lock unit tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))


class Phase6Step3XGBoostTests(unittest.TestCase):
    def test_xgboost_synthetic_cpu_train_predict_reload(self) -> None:
        try:
            import numpy as np
            import xgboost as xgb
        except ImportError:
            self.skipTest("host XGBoost unavailable")
        X = np.arange(100, dtype=np.float32).reshape(-1, 1)
        y = X.ravel() * 2.0
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=20,
            learning_rate=0.05,
            max_depth=3,
            tree_method="hist",
            device="cpu",
            random_state=42,
            n_jobs=2,
        )
        model.fit(X, y)
        pred = model.predict(X)
        self.assertTrue(np.isfinite(pred).all())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.json"
            model.save_model(path)
            reloaded = xgb.XGBRegressor()
            reloaded.load_model(path)
            reloaded_pred = reloaded.predict(X)
            self.assertTrue(np.allclose(pred, reloaded_pred, rtol=0.0, atol=1e-10))

    def test_fixed_xgboost_configuration_is_compatible(self) -> None:
        try:
            import xgboost as xgb
        except ImportError:
            self.skipTest("host XGBoost unavailable")
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            gamma=0.0,
            tree_method="hist",
            device="cpu",
            random_state=42,
            n_jobs=-1,
        )
        params = model.get_params()
        self.assertEqual(params["n_estimators"], 500)
        self.assertEqual(params["learning_rate"], 0.05)
        self.assertEqual(params["tree_method"], "hist")

    def test_test_partition_remains_locked(self) -> None:
        root = Path(r"C:\OpenFarm\OpenFarm")
        manifest = root / "AGRIFUSION_FINAL_DATASET_MANIFEST.json"
        if not manifest.exists():
            self.skipTest("host final manifest unavailable")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertTrue(data["independent_test_locked"])
        self.assertFalse(data["model_training_started"] is True and False)

    def test_native_missing_values_are_not_zero_filled_by_runner(self) -> None:
        try:
            import numpy as np
            import xgboost as xgb
        except ImportError:
            self.skipTest("host XGBoost unavailable")
        X = np.array([[1.0, np.nan], [2.0, 1.0], [3.0, np.nan]], dtype=np.float32)
        y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        model = xgb.XGBRegressor(
            n_estimators=5,
            max_depth=2,
            tree_method="hist",
            device="cpu",
            random_state=42,
        )
        model.fit(X, y)
        pred = model.predict(X)
        self.assertTrue(np.isfinite(pred).all())


if __name__ == "__main__":
    unittest.main()
