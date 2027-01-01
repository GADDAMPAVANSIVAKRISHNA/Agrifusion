"""Phase 5 Step 4 deterministic feature fusion and leakage tests."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.feature_allowlist import validate_predictor_matrix_columns
from app.core.feature_fusion import (
    build_transformer_sequence_row,
    engineer_sequence_features,
    engineer_weather_differences,
    quarantine_landsat_lst,
)


class Phase5Step4FusionTests(unittest.TestCase):
    def test_s1_and_sensor_temporal_stats_are_computed(self) -> None:
        row = {
            "s1_temporal_seq_json": json.dumps([
                {"date": "2024-03-01", "vv_db": -10.0, "vh_db": -16.0, "rvi": 0.5},
                {"date": "2024-03-10", "vv_db": -8.0, "vh_db": -14.0, "rvi": 0.7},
            ]),
            "s2_temporal_seq_json": json.dumps([
                {"date": "2024-03-01", "ndvi": 0.4, "ndmi": 0.1, "bsi": -0.2},
                {"date": "2024-03-10", "ndvi": 0.6, "ndmi": 0.2, "bsi": -0.1},
            ]),
            "ls_temporal_seq_json": json.dumps([
                {"date": "2024-03-01", "lst_c": 30.0, "ndvi": 0.5},
                {"date": "2024-03-10", "lst_c": 32.0, "ndvi": 0.7},
            ]),
        }
        out = engineer_sequence_features(row)
        self.assertEqual(out["s1_vv_temporal_mean_db"], -9.0)
        self.assertEqual(out["s1_vv_temporal_std_db"], 1.0)
        self.assertEqual(out["s1_rvi_temporal_mean"], 0.6)
        self.assertEqual(out["s2_ndvi_temporal_mean"], 0.5)
        self.assertEqual(out["ls_lst_temporal_mean_c"], 31.0)
        self.assertEqual(out["ls_lst_observation_count"], 2)

    def test_weather_differences_preserve_units(self) -> None:
        out = engineer_weather_differences({
            "wx_7d_temp_mean_c": 30.0,
            "wx_30d_temp_mean_c": 28.0,
            "wx_90d_temp_mean_c": 25.0,
            "wx_7d_precip_sum_mm": 20.0,
            "wx_30d_precip_sum_mm": 100.0,
            "wx_90d_precip_sum_mm": 300.0,
            "wx_30d_et0_sum_mm": 120.0,
            "wx_90d_et0_sum_mm": 350.0,
            "wx_30d_water_balance_mm": -20.0,
            "wx_90d_water_balance_mm": -50.0,
        })
        self.assertEqual(out["wx_temp_7d_minus_30d_c"], 2.0)
        self.assertEqual(out["wx_temp_30d_minus_90d_c"], 3.0)
        self.assertEqual(out["wx_precip_7d_minus_30d_mm"], -80.0)
        self.assertEqual(out["wx_et0_30d_minus_90d_mm"], -230.0)

    def test_landsat_cold_outlier_is_quarantined_not_deleted(self) -> None:
        preserved = quarantine_landsat_lst({
            "ls_lst_c_mean": -1.638,
            "wx_30d_temp_mean_c": 8.168,
        })
        self.assertEqual(preserved["ls_lst_c_quality_flag"], "preserved")
        self.assertEqual(preserved["ls_lst_c_usable"], -1.638)

        quarantined = quarantine_landsat_lst({
            "ls_lst_c_mean": -59.313,
            "wx_30d_temp_mean_c": 28.476,
        })
        self.assertEqual(
            quarantined["ls_lst_c_quality_flag"],
            "quarantined_negative_lst_air_difference_gt25c",
        )
        self.assertIsNone(quarantined["ls_lst_c_usable"])

    def test_transformer_sequence_masks_offsets_and_no_fake_patches(self) -> None:
        row = {
            "sample_uid": "test:1",
            "sample_date": "2024-06-01",
            "s1_temporal_seq_json": '[{"date":"2024-05-20"}]',
            "s2_temporal_seq_json": "[]",
            "ls_temporal_seq_json": '[{"date":"2024-05-30"}]',
            "mod_weather_windows": True,
            "mod_terrain_dem": True,
        }
        out = build_transformer_sequence_row(row)
        self.assertEqual(out["s1_observation_count"], 1)
        self.assertEqual(out["s1_availability_mask"], 1)
        self.assertEqual(json.loads(out["s1_time_offset_days_json"]), [12])
        self.assertEqual(out["s2_availability_mask"], 0)
        self.assertEqual(out["spatial_image_patches_available"], 0)
        self.assertEqual(out["weather_sequence_available"], 1)

    def test_target_allowlist_rejects_target_and_identifier_leakage(self) -> None:
        violations = validate_predictor_matrix_columns(
            ["ph_clean", "latitude", "ls_lst_c_mean"],
            "ph_clean",
        )
        self.assertTrue(any("Direct target" in item for item in violations))
        self.assertTrue(any("Denied column" in item for item in violations))


if __name__ == "__main__":
    unittest.main()
