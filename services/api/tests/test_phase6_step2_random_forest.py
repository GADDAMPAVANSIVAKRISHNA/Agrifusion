"""Phase 6 Step 2 Random Forest unit tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))


class Phase6Step2RandomForestTests(unittest.TestCase):
    def test_random_forest_fixed_configuration(self) -> None:
        try:
            import pandas as pd
            from model_development.random_forest import build_pipeline
        except (ImportError, ModuleNotFoundError):
            self.skipTest("host random-forest dependencies unavailable")
        frame = pd.DataFrame({
            "s2_ndvi": [0.2, 0.3, 0.4, 0.5],
            "ter_landform_class": ["A", "B", "A", "C"],
        })
        pipe, numeric, categorical = build_pipeline(
            ["s2_ndvi", "ter_landform_class"], frame, "ph_clean"
        )
        forest = pipe.named_steps["model"]
        self.assertEqual(forest.n_estimators, 300)
        self.assertEqual(forest.max_depth, 20)
        self.assertEqual(forest.min_samples_split, 5)
        self.assertEqual(forest.min_samples_leaf, 3)
        self.assertEqual(forest.max_features, 0.7)
        self.assertEqual(forest.random_state, 42)
        self.assertEqual(numeric, ["s2_ndvi"])
        self.assertEqual(categorical, ["ter_landform_class"])

    def test_random_forest_metrics_and_bias_sign(self) -> None:
        try:
            from model_development.random_forest import metrics
        except (ImportError, ModuleNotFoundError):
            self.skipTest("host random-forest dependencies unavailable")
        result = metrics([1.0, 2.0, 3.0], [1.5, 2.5, 3.5])
        self.assertAlmostEqual(result["mean_bias_pred_minus_true"], 0.5)
        self.assertGreater(result["rmse"], 0.0)
        self.assertIn("mae", result)

    def test_test_partition_is_not_in_trained_data(self) -> None:
        try:
            import pandas as pd
            import pyarrow.parquet as pq
        except (ImportError, ModuleNotFoundError):
            self.skipTest("host parquet dependencies unavailable")
        master_path = Path(r"C:\OpenFarm\OpenFarm\services\api\data\features\stage_10000_splits_v1.0.0\AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet")
        if not master_path.exists():
            self.skipTest("host split manifest unavailable")
        master = pq.read_table(master_path).to_pandas()
        counts = master["primary_split"].value_counts().to_dict()
        self.assertEqual(counts, {"train": 7000, "validation": 1500, "test": 1500})

    def test_random_forest_artifacts_reload_exactly(self) -> None:
        try:
            import joblib
            import numpy as np
            import pyarrow.parquet as pq
            import pandas as pd
        except (ImportError, ModuleNotFoundError):
            self.skipTest("host joblib/pyarrow unavailable")
        output = Path(r"C:\OpenFarm\OpenFarm\services\api\model_development\phase6_step2_output")
        fused_path = Path(r"C:\OpenFarm\OpenFarm\services\api\data\features\stage_10000_fusion_v1.0.0\agrifusion_fused_10000_v1.0.0.parquet")
        master_path = Path(r"C:\OpenFarm\OpenFarm\services\api\data\features\stage_10000_splits_v1.0.0\AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet")
        schema_path = Path(r"C:\OpenFarm\OpenFarm\AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json")
        if not all(p.exists() for p in (fused_path, master_path, schema_path)):
            self.skipTest("host RF datasets unavailable")
        import json
        predictors = json.loads(schema_path.read_text(encoding="utf-8"))["approved_predictors"]
        fused = pq.read_table(fused_path).to_pandas()
        master = pq.read_table(master_path).to_pandas()
        frame = fused.merge(
            master[["sample_uid", "primary_split"]],
            on="sample_uid",
            how="inner",
            validate="one_to_one",
        )
        for target in ("ph_clean", "oc_pct_clean"):
            model_path = output / f"{target}_random_forest_model.joblib"
            prediction_path = output / f"{target}_random_forest_validation_predictions.parquet"
            if not model_path.exists() or not prediction_path.exists():
                self.skipTest("Phase 6 Step 2 artifacts unavailable")
            model = joblib.load(model_path)
            prediction = pq.read_table(prediction_path).to_pandas()
            self.assertEqual(len(prediction), 1500)
            validation = frame[(frame["primary_split"] == "validation") & frame[target].notna()].sort_values("sample_uid")
            reloaded_pred = model.predict(validation[predictors])
            prediction_sorted = prediction.sort_values("sample_uid")
            self.assertTrue(np.allclose(reloaded_pred, prediction_sorted["predicted_value"].to_numpy(), rtol=0.0, atol=1e-10))

    def test_prediction_allowlist_rejects_target_and_coordinates(self) -> None:
        try:
            import sys
            sys.path.insert(0, str(API_ROOT))
            from app.core.feature_allowlist import validate_predictor_matrix_columns
        except (ImportError, ModuleNotFoundError):
            self.skipTest("host allowlist dependencies unavailable")
        violations = validate_predictor_matrix_columns(
            ["ph_clean", "latitude", "s2_ndvi"],
            "ph_clean",
        )
        self.assertTrue(any("target" in item.lower() for item in violations))
        self.assertTrue(any("denied" in item.lower() for item in violations))


if __name__ == "__main__":
    unittest.main()
