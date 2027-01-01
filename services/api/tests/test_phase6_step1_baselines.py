"""Phase 6 Step 1 baseline model and test-lock regression tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))


class Phase6Step1BaselineTests(unittest.TestCase):
    def test_mean_and_median_baselines_are_correct(self) -> None:
        try:
            import numpy as np
            from sklearn.dummy import DummyRegressor
        except ImportError:
            self.skipTest("host sklearn is unavailable")
        y = np.array([6.0, 7.0, 8.0])
        mean = DummyRegressor(strategy="mean").fit(np.zeros((3, 1)), y)
        median = DummyRegressor(strategy="median").fit(np.zeros((3, 1)), y)
        self.assertTrue(np.allclose(mean.predict(np.zeros((2, 1))), [7.0, 7.0]))
        self.assertTrue(np.allclose(median.predict(np.zeros((2, 1))), [7.0, 7.0]))

    def test_regression_metrics_are_finite_and_bias_is_signed(self) -> None:
        try:
            sys.path.insert(0, str(API_ROOT))
            from model_development.metrics import regression_metrics
        except (ImportError, ModuleNotFoundError):
            self.skipTest("host model-development dependencies unavailable")
        metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
        self.assertAlmostEqual(metrics["mae"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["mean_bias_pred_minus_true"], 1.0 / 3.0)
        self.assertIn("rmse", metrics)
        self.assertIn("r2", metrics)

    def test_model_reload_reproduces_predictions(self) -> None:
        try:
            import joblib
            import numpy as np
            from sklearn.linear_model import Ridge
        except ImportError:
            self.skipTest("host sklearn/joblib unavailable")
        with tempfile.TemporaryDirectory() as td:
            X = np.arange(20, dtype=float).reshape(-1, 1)
            y = 2.0 * X.ravel() + 1.0
            model = Ridge(alpha=1.0).fit(X, y)
            path = Path(td) / "ridge.joblib"
            joblib.dump(model, path)
            reloaded = joblib.load(path)
            self.assertTrue(np.allclose(model.predict(X), reloaded.predict(X)))

    def test_independent_test_lock_manifest(self) -> None:
        root = Path(r"C:\OpenFarm\OpenFarm")
        manifest = root / "AGRIFUSION_FINAL_DATASET_MANIFEST.json"
        if not manifest.exists():
            self.skipTest("host manifest is not mounted in API container")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertTrue(data["independent_test_locked"])
        self.assertFalse(data["model_training_started"])


if __name__ == "__main__":
    unittest.main()
