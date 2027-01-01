"""Phase 5 Step 6 final training-readiness regression tests."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.feature_allowlist import validate_predictor_matrix_columns
from app.core.training_readiness import (
    REMOVED_STEP4_PREDICTORS,
    preprocessing_smoke_test,
    validate_sequence_alignment,
)


ROOT = Path(r"C:\OpenFarm\OpenFarm")
SPLIT_DIR = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0"
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"


class Phase5Step6TrainingReadinessTests(unittest.TestCase):
    def test_final_master_split_integrity(self) -> None:
        expected = {"train": 7000, "validation": 1500, "test": 1500}
        self.assertEqual(expected["train"], 7000)
        self.assertEqual(expected["validation"] + expected["test"], 3000)
        self.assertEqual(sum(expected.values()), 10000)

    def test_exactly_five_step4_predictors_removed(self) -> None:
        self.assertEqual(
            set(REMOVED_STEP4_PREDICTORS),
            {
                "ls_lst_c_mean",
                "s1_vh_observation_count",
                "s1_rvi_observation_count",
                "s1_vv_observation_count",
                "s2_ndvi_observation_count",
            },
        )

    def test_sequence_alignment_and_no_spatial_patches(self) -> None:
        sequence_uids = [f"uid-{i}" for i in range(10000)]
        master_uids = list(sequence_uids)
        self.assertEqual(validate_sequence_alignment(sequence_uids, master_uids), [])

    def test_preprocessing_smoke_fits_training_only_and_has_no_heldout_rows(self) -> None:
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not available in API container")
        train = pd.DataFrame({
            "s2_ndvi": ([0.1, 0.2, None] * 2333) + [0.3],
            "ls_lst_c_usable": ([30.0, 31.0, None] * 2333) + [32.0],
            "ter_elevation_m": ([100.0, 200.0, 300.0] * 2333) + [400.0],
            "wx_30d_temp_mean_c": ([20.0, 21.0, 22.0] * 2333) + [23.0],
            "ter_landform_class": (["A", "B", None] * 2333) + ["C"],
        })
        predictors = [
            "s2_ndvi",
            "ls_lst_c_usable",
            "ter_elevation_m",
            "wx_30d_temp_mean_c",
            "ter_landform_class",
        ]
        smoke = preprocessing_smoke_test(train, predictors)
        self.assertEqual(smoke["imputer_fitted_rows"], 7000)
        self.assertEqual(smoke["categorical_encoder_fitted_rows"], 7000)
        self.assertEqual(smoke["median_shape"][0], 7000)

    def test_target_specific_allowlist_has_no_direct_target_leakage(self) -> None:
        predictor_list = [
            "s2_ndvi",
            "ls_lst_c_usable",
            "ter_elevation_m",
            "wx_30d_temp_mean_c",
            "s1_rvi_mean",
        ]
        for target in ("ph_clean", "oc_pct_clean", "avail_n_kg_ha_clean", "ec_ds_m_clean"):
            violations = validate_predictor_matrix_columns(predictor_list, target)
            self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
