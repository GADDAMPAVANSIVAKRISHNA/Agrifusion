"""Phase 5 Step 1 regression tests: weather temporal provenance, target allowlists, and leakage guards."""

from __future__ import annotations

import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.feature_allowlist import (  # noqa: E402
    TERRAIN_PREDICTORS,
    build_target_allowlist_spec,
    validate_predictor_matrix_columns,
)
from app.core.pilot_batch import flatten_pilot_record, summarize_pilot_rows  # noqa: E402
from app.core.weather_features import (  # noqa: E402
    aggregate_weather_window,
    compute_multi_window_features,
)


class Phase5Step1BlockerTests(unittest.TestCase):
    def test_weather_window_retains_full_temporal_provenance_and_blocks_future(self) -> None:
        ref_d = date(2024, 6, 15)
        records = [
            {"date": "2024-06-10", "temperature_2m_mean": 30.0, "temperature_2m_max": 35.0, "temperature_2m_min": 25.0, "precipitation_sum": 2.0, "et0_fao_mm": 5.0},
            {"date": "2024-06-15", "temperature_2m_mean": 31.0, "temperature_2m_max": 36.0, "temperature_2m_min": 26.0, "precipitation_sum": 0.0, "et0_fao_mm": 5.5},
            # Future relative to ref_d (2024-06-16) and forecast row MUST both be excluded and counted
            {"date": "2024-06-16", "temperature_2m_mean": 39.0, "temperature_2m_max": 44.0, "temperature_2m_min": 30.0, "precipitation_sum": 0.0, "et0_fao_mm": 7.0},
            {"date": "2024-06-12", "is_forecast": True, "temperature_2m_mean": 40.0, "temperature_2m_max": 45.0, "temperature_2m_min": 31.0, "precipitation_sum": 0.0, "et0_fao_mm": 7.0},
        ]
        win7 = aggregate_weather_window(records, ref_d, 7)
        self.assertTrue(win7["available"])
        self.assertEqual(win7["window_start_date"], "2024-06-09")
        self.assertEqual(win7["window_end_date"], "2024-06-15")
        self.assertEqual(win7["earliest_obs_date"], "2024-06-10")
        self.assertEqual(win7["latest_obs_date"], "2024-06-15")
        self.assertEqual(win7["valid_obs_count"], 2)
        self.assertEqual(win7["expected_obs_count"], 7)
        self.assertAlmostEqual(win7["coverage_pct"], 28.57, places=2)
        self.assertEqual(win7["weather_source"], "open_meteo_era5_land_archive")
        self.assertEqual(win7["reference_date"], "2024-06-15")
        self.assertEqual(win7["future_obs_excluded_count"], 2)
        self.assertEqual(win7["temporal_validation_status"], "valid_strict_cutoff_le_ref")
        # Future temps (39, 40) did not enter mean temp of 30.5 C
        self.assertEqual(win7["temp_mean_c"], 30.5)

        multi = compute_multi_window_features(records, ref_d)
        self.assertEqual(multi["earliest_obs_date"], "2024-06-10")
        self.assertEqual(multi["latest_obs_date"], "2024-06-15")
        self.assertEqual(multi["future_obs_excluded_count"], 2)
        self.assertEqual(multi["temporal_validation_status"], "valid_strict_cutoff_le_ref")

    def test_flatten_and_summarize_detect_future_weather_violation(self) -> None:
        raw_clean = {
            "sample_type": "shc_slusi_gps",
            "sample_id": "WX_PROV_1",
            "region_info": "state=Andhra Pradesh",
            "latitude": 16.5,
            "longitude": 80.6,
            "coordinate_valid": True,
            "sampling_date": "2024-06-15",
            "sampling_date_precision": "exact_day",
            "spatial_uncertainty": "plot_gps_reported_unverified",
            "ml_eligible_flag": True,
            "suitability_warnings": [],
            "modality_availability": {
                "sentinel1_sar": False,
                "sentinel2_optical": False,
                "landsat_c2_l2": False,
                "weather_windows": True,
                "terrain_dem": True,
                "soil_lab": True,
            },
            "completeness_tier": "partial_modality_availability",
            "source_provenance": "slusi_bharatlas",
            "soil_targets": {"ph": 7.2},
            "sentinel1_sar": {"available": False},
            "sentinel2_optical": {"available": False},
            "landsat_c2_l2": {"available": False},
            "weather_windows": {
                "available": True,
                "reference_date": "2024-06-15",
                "source": "open_meteo_era5_land_archive",
                "earliest_obs_date": "2024-03-18",
                "latest_obs_date": "2024-06-15",
                "future_obs_excluded_count": 0,
                "temporal_validation_status": "valid_strict_cutoff_le_ref",
                "windows": {
                    "7d": {"available": True, "temp_mean_c": 31.0},
                    "30d": {
                        "available": True,
                        "window_start_date": "2024-05-17",
                        "window_end_date": "2024-06-15",
                        "earliest_obs_date": "2024-05-17",
                        "latest_obs_date": "2024-06-15",
                        "valid_obs_count": 30,
                        "expected_obs_count": 30,
                        "coverage_pct": 100.0,
                        "temp_mean_c": 32.0,
                    },
                    "90d": {
                        "available": True,
                        "window_start_date": "2024-03-18",
                        "window_end_date": "2024-06-15",
                        "earliest_obs_date": "2024-03-18",
                        "latest_obs_date": "2024-06-15",
                        "valid_obs_count": 90,
                        "expected_obs_count": 90,
                        "coverage_pct": 100.0,
                        "temp_mean_c": 30.2,
                    },
                },
            },
            "terrain": {"available": True, "elevation_m": 25.0},
        }
        flat_clean = flatten_pilot_record(raw_clean)
        self.assertEqual(flat_clean["wx_30d_valid_obs_count"], 30)
        self.assertEqual(flat_clean["wx_90d_coverage_pct"], 100.0)
        self.assertEqual(flat_clean["wx_temporal_validation_status"], "valid_strict_cutoff_le_ref")
        summary_ok = summarize_pilot_rows([flat_clean], 0.1)
        self.assertEqual(summary_ok["future_weather_observation_violations"], 0)

        # Simulate leaked weather row to assert violation detector works
        bad_row = dict(flat_clean)
        bad_row["wx_latest_obs_date"] = "2024-06-16"
        summary_bad = summarize_pilot_rows([bad_row], 0.1)
        self.assertEqual(summary_bad["future_weather_observation_violations"], 1)

    def test_target_allowlist_and_leakage_guards(self) -> None:
        spec_ph = build_target_allowlist_spec("soil_shc_ph", mode="dynamic_multimodal")
        allowed = spec_ph["allowed_predictors"]
        self.assertEqual(validate_predictor_matrix_columns(allowed, "soil_shc_ph", mode="dynamic_multimodal"), [])

        # Direct self leakage, co-lab leakage, spatial split leakage, date leakage must all fail
        for leaky_col in (
            "soil_shc_ph",
            "soil_shc_ec_ds_m",
            "soil_wosis_ph_h2o",
            "latitude",
            "spatial_block_10km_id",
            "sampling_date",
            "s2_acquisition_date",
            "wx_latest_obs_date",
        ):
            v = validate_predictor_matrix_columns(allowed + [leaky_col], "soil_shc_ph", mode="dynamic_multimodal")
            self.assertTrue(len(v) >= 1, f"Expected leakage guard to catch '{leaky_col}'")

        # Blocked disease risk permits zero predictors
        spec_dis = build_target_allowlist_spec("crop_disease_risk", mode="blocked_no_labels")
        self.assertEqual(spec_dis["allowed_predictors"], [])
        self.assertTrue(
            len(validate_predictor_matrix_columns(["s2_ndvi_mean"], "crop_disease_risk", mode="blocked_no_labels")) > 0
        )

        # Static environmental rejects subannual satellite NDVI
        self.assertEqual(validate_predictor_matrix_columns(list(TERRAIN_PREDICTORS), "soil_shc_oc_pct", mode="static_environmental"), [])
        self.assertTrue(
            len(validate_predictor_matrix_columns(["s2_ndvi_mean"], "soil_shc_oc_pct", mode="static_environmental")) > 0
        )


if __name__ == "__main__":
    unittest.main()
