"""Phase 4 Step 6 validation, splitting-group, temporal-guard, and schema tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.multimodal_features import (  # noqa: E402
    _process_single_pilot_point,
    check_sensor_temporal_eligibility,
    parse_exact_sampling_date,
    parse_shc_sampling_date,
)
from app.core.pilot_batch import (  # noqa: E402
    compute_profile_or_survey_group_id,
    compute_spatial_block_10km_id,
    compute_spatial_block_50km_id,
    flatten_pilot_record,
    run_resumable_pilot_batch,
    summarize_pilot_rows,
)
from app.core import pilot_batch  # noqa: E402


class Phase4ValidationTests(unittest.TestCase):
    def test_future_date_typo_strictly_rejected(self) -> None:
        future_d = date.today() + timedelta(days=30)
        elig = check_sensor_temporal_eligibility(future_d, "exact_day", future_d.year)
        for mod in ("sentinel1_sar", "sentinel2_optical", "landsat_c2_l2", "weather_windows"):
            self.assertFalse(elig[mod][0], f"{mod} must reject future date {future_d}")
            self.assertEqual(elig[mod][1], "future_sampling_date_rejected")

    def test_today_clamped_to_yesterday_weather_only(self) -> None:
        today_d = date.today()
        elig = check_sensor_temporal_eligibility(today_d, "exact_day", today_d.year)
        self.assertTrue(elig["weather_windows"][0])
        self.assertEqual(elig["weather_windows"][1], "clamped_to_yesterday_archive_only")

    def test_year_only_and_legacy_wosis_excluded_from_modern_satellites(self) -> None:
        d_none, prec = parse_exact_sampling_date("1990")
        self.assertIsNone(d_none)
        self.assertEqual(prec, "year_only")
        elig = check_sensor_temporal_eligibility(d_none, prec, 1990)
        self.assertFalse(elig["sentinel1_sar"][0])
        self.assertFalse(elig["sentinel2_optical"][0])
        self.assertFalse(elig["landsat_c2_l2"][0])
        self.assertFalse(elig["weather_windows"][0])

    def test_shc_cycle_mismatch_blocks_temporal_features(self) -> None:
        exact_date, precision = parse_shc_sampling_date("2022-12-01", "2023-24")
        self.assertEqual(exact_date, date(2022, 12, 1))
        self.assertEqual(precision, "cycle_mismatch")
        self.assertEqual(parse_shc_sampling_date("2024-02-15", "2023-24")[1], "exact_day")
        self.assertEqual(parse_shc_sampling_date("2024-02-15", None)[1], "cycle_unknown")

        item = {
            "sample_type": "shc_slusi_gps",
            "sample_id": "SLUSI_CYCLE_MISMATCH",
            "cycle_or_dataset": "2023-24",
            "latitude": 16.3,
            "longitude": 80.4,
            "raw_date": "2022-12-01",
            "sampling_year": 2022,
            "spatial_uncertainty": "plot_gps_reported_unverified",
            "ml_eligible_flag": True,
            "source_provenance": "test fixture",
            "soil_targets": {"ph": 7.1},
        }
        with (
            patch("app.core.multimodal_features.extract_s1_point_window_sync") as s1,
            patch("app.core.multimodal_features.extract_s2_point_window_sync") as s2,
            patch("app.core.multimodal_features.extract_landsat_point_window_sync") as landsat,
            patch("app.core.multimodal_features.extract_open_meteo_point_weather_sync") as weather,
            patch(
                "app.core.multimodal_features.extract_terrain_for_geometry_sync",
                return_value={"available": False},
            ),
        ):
            result = _process_single_pilot_point(item, "", "")

        s1.assert_not_called()
        s2.assert_not_called()
        landsat.assert_not_called()
        weather.assert_not_called()
        self.assertEqual(result["sampling_date_precision"], "cycle_mismatch")
        self.assertFalse(result["ml_eligible_flag"])
        self.assertEqual(result["sentinel2_optical"]["excluded_reason"], "sampling_date_cycle_mismatch")

    def test_spatial_block_and_profile_grouping_leakage_safety(self) -> None:
        # Two horizons from the same WoSIS profile must share profile group AND 10 km block
        g1 = compute_profile_or_survey_group_id(
            "wosis_india_horizon", "layer_10", "profile=42, site=9, dataset=IN-SOC", 16.51234, 80.61234
        )
        g2 = compute_profile_or_survey_group_id(
            "wosis_india_horizon", "layer_11", "profile=42, site=9, dataset=IN-SOC", 16.51234, 80.61234
        )
        self.assertEqual(g1, "wosis_prof_42")
        self.assertEqual(g1, g2)
        self.assertEqual(
            compute_spatial_block_10km_id(16.51234, 80.61234),
            compute_spatial_block_10km_id(16.58999, 80.68999),
        )
        self.assertEqual(
            compute_spatial_block_50km_id(16.51234, 80.61234),
            compute_spatial_block_50km_id(16.81, 80.89),
        )

        # Repeated SHC records at same rounded coordinate share group ID
        shc_a = compute_profile_or_survey_group_id("shc_slusi_gps", "A1", None, 22.123451, 77.654321)
        shc_b = compute_profile_or_survey_group_id("shc_slusi_gps", "A2", None, 22.123454, 77.654324)
        self.assertEqual(shc_a, shc_b)

    def test_flatten_preserves_nulls_and_source_separation(self) -> None:
        shc_raw = {
            "sample_type": "shc_slusi_gps",
            "sample_id": "SLUSI_TEST_1",
            "region_info": "state=Andhra Pradesh, district=Guntur, cycle=2023-24",
            "latitude": 16.3,
            "longitude": 80.4,
            "coordinate_valid": True,
            "sampling_date": "2024-02-15",
            "sampling_date_precision": "exact_day",
            "spatial_uncertainty": "plot_gps_reported_unverified",
            "ml_eligible_flag": True,
            "suitability_warnings": [],
            "modality_availability": {
                "sentinel1_sar": True,
                "sentinel2_optical": False,
                "landsat_c2_l2": False,
                "weather_windows": True,
                "terrain_dem": True,
                "soil_lab": True,
            },
            "completeness_tier": "partial_modality_availability",
            "source_provenance": "slusi_bharatlas (CC0-1.0)",
            "soil_targets": {
                "n_kg_ha": 240.0,
                "p_kg_ha": None,  # missing nutrient MUST remain None, never 0
                "k_kg_ha": 310.0,
                "oc_pct": 0.55,
                "ph": 7.6,
            },
            "sentinel1_sar": {"available": True, "vv_db_mean": -10.2, "vh_db_mean": -17.4, "rvi_mean": 0.42},
            "sentinel2_optical": {"available": False, "excluded_reason": "No clear S2 L2A scenes"},
            "landsat_c2_l2": {"available": False, "excluded_reason": "cloud_masked"},
            "weather_windows": {"available": True, "windows": {"30d": {"available": True, "temp_mean_c": 27.5}}},
            "terrain": {"available": True, "elevation_m": 42.1, "slope_deg": 0.6},
        }
        flat = flatten_pilot_record(shc_raw, meta={"state_name": "Andhra Pradesh", "depth_top_cm": 0.0, "depth_bottom_cm": 15.0})
        self.assertEqual(flat["sample_uid"], "shc_slusi_gps:SLUSI_TEST_1")
        self.assertIsNone(flat["soil_shc_avail_p_kg_ha"])
        self.assertEqual(flat["soil_shc_avail_n_kg_ha"], 240.0)
        self.assertIsNone(flat["soil_wosis_total_n_g_kg"])
        self.assertIsNone(flat["s2_ndvi_mean"])
        self.assertEqual(flat["s1_vv_db_mean"], -10.2)
        self.assertEqual(flat["wx_30d_temp_mean_c"], 27.5)
        self.assertEqual(flat["ter_elevation_m"], 42.1)

        summary = summarize_pilot_rows([flat], elapsed_sec=1.23)
        self.assertEqual(summary["total_locations"], 1)
        self.assertEqual(summary["completeness_tiers"]["partial_modality_availability"], 1)
        self.assertEqual(summary["nutrient_specific_usable_counts"]["shc_avail_p_kg_ha"]["total_present"], 0)
        self.assertEqual(summary["nutrient_specific_usable_counts"]["shc_avail_n_kg_ha"]["eligible_with_satellite"], 1)

    def test_flatten_redacts_credentials_from_status_text(self) -> None:
        raw = {
            "sample_type": "shc_slusi_gps",
            "sample_id": "SLUSI_SECRET_TEST",
            "latitude": 16.3,
            "longitude": 80.4,
            "suitability_warnings": [
                "request https://example.invalid/raster?sv=1&sig=pilot-secret",
                "Authorization: Bearer bearer-secret",
            ],
            "sentinel2_optical": {
                "available": False,
                "excluded_reason": "request https://example.invalid/item?token=scene-secret",
            },
        }

        flat = flatten_pilot_record(raw)
        persisted_text = json.dumps(flat)
        self.assertNotIn("pilot-secret", persisted_text)
        self.assertNotIn("bearer-secret", persisted_text)
        self.assertNotIn("scene-secret", persisted_text)
        self.assertIn("[REDACTED]", persisted_text)

    def test_resumable_pilot_reuses_checkpointed_records(self) -> None:
        selected = [{
            "sample_type": "shc_slusi_gps",
            "sample_id": "SLUSI_RESUME_1",
            "cycle_or_dataset": "2023-24",
            "latitude": 16.3,
            "longitude": 80.4,
            "raw_date": "2024-02-15",
            "sampling_year": 2024,
            "spatial_uncertainty": "plot_gps_reported_unverified",
            "ml_eligible_flag": True,
            "suitability_warnings": [],
            "source_provenance": "test fixture",
            "soil_targets": {"ph": 7.1},
        }]
        extracted = {
            "sample_type": "shc_slusi_gps",
            "sample_id": "SLUSI_RESUME_1",
            "latitude": 16.3,
            "longitude": 80.4,
            "coordinate_valid": True,
            "sampling_date": "2024-02-15",
            "sampling_date_precision": "exact_day",
            "spatial_uncertainty": "plot_gps_reported_unverified",
            "ml_eligible_flag": True,
            "suitability_warnings": [],
            "modality_availability": {
                "sentinel1_sar": False,
                "sentinel2_optical": False,
                "landsat_c2_l2": False,
                "weather_windows": False,
                "terrain_dem": False,
                "soil_lab": True,
            },
            "completeness_tier": "failed_all_external_modalities",
            "source_provenance": "test fixture",
            "soil_targets": {"ph": 7.1},
            "sentinel1_sar": {"available": False, "excluded_reason": "test"},
            "sentinel2_optical": {"available": False, "excluded_reason": "test"},
            "landsat_c2_l2": {"available": False, "excluded_reason": "test"},
            "weather_windows": {"available": False, "excluded_reason": "test", "windows": {}},
            "terrain": {"available": False, "reason": "test"},
        }

        async def run_test() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / "checkpoint.jsonl"
                output = Path(tmp) / "flat.jsonl"
                with (
                    patch.object(pilot_batch, "select_stratified_pilot_points", new=AsyncMock(return_value=selected)),
                    patch.object(pilot_batch, "_get_pc_sas_token", return_value=""),
                    patch.object(pilot_batch, "_get_landsat_sas_token", return_value=""),
                    patch.object(pilot_batch, "_process_single_pilot_point", return_value=extracted) as extract,
                ):
                    first = await run_resumable_pilot_batch(
                        None,
                        checkpoint_jsonl=checkpoint,
                        flat_jsonl=output,
                        shc_target=1,
                        wosis_target=0,
                        max_workers=1,
                    )
                    self.assertEqual(first["total_locations"], 1)
                    self.assertEqual(first["extracted_this_run"], 1)
                    self.assertEqual(extract.call_count, 1)

                with (
                    patch.object(pilot_batch, "select_stratified_pilot_points", new=AsyncMock(return_value=selected)),
                    patch.object(pilot_batch, "_process_single_pilot_point") as extract,
                ):
                    resumed = await run_resumable_pilot_batch(
                        None,
                        checkpoint_jsonl=checkpoint,
                        flat_jsonl=output,
                        shc_target=1,
                        wosis_target=0,
                        max_workers=1,
                    )
                    extract.assert_not_called()
                    self.assertEqual(resumed["total_locations"], 1)
                    self.assertEqual(resumed["checkpoint_reused_records"], 1)
                    self.assertEqual(resumed["extracted_this_run"], 0)
                    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(rows[0]["sample_uid"], "shc_slusi_gps:SLUSI_RESUME_1")

                stale_rows = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
                stale_rows[0]["sampling_date_precision"] = "cycle_mismatch"
                checkpoint.write_text(
                    "".join(json.dumps(row) + "\n" for row in stale_rows),
                    encoding="utf-8",
                )
                with (
                    patch.object(pilot_batch, "select_stratified_pilot_points", new=AsyncMock(return_value=selected)),
                    patch.object(pilot_batch, "_get_pc_sas_token", return_value=""),
                    patch.object(pilot_batch, "_get_landsat_sas_token", return_value=""),
                    patch.object(pilot_batch, "_process_single_pilot_point", return_value=extracted) as extract,
                ):
                    refreshed = await run_resumable_pilot_batch(
                        None,
                        checkpoint_jsonl=checkpoint,
                        flat_jsonl=output,
                        shc_target=1,
                        wosis_target=0,
                        max_workers=1,
                    )
                    self.assertEqual(refreshed["total_locations"], 1)
                    self.assertEqual(refreshed["extracted_this_run"], 1)
                    self.assertEqual(extract.call_count, 1)
                    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(rows[0]["sampling_date_precision"], "exact_day")

                checkpoint_rows = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
                checkpoint_rows[0]["s2_status_or_reason"] = "https://example.invalid/tile?sig=old-secret"
                checkpoint_rows[0]["exclusion_reasons_json"] = json.dumps(["api_key=old-secret"])
                checkpoint.write_text(
                    "".join(json.dumps(row) + "\n" for row in checkpoint_rows),
                    encoding="utf-8",
                )
                with (
                    patch.object(pilot_batch, "select_stratified_pilot_points", new=AsyncMock(return_value=selected)),
                    patch.object(pilot_batch, "_process_single_pilot_point") as extract,
                ):
                    resumed = await run_resumable_pilot_batch(
                        None,
                        checkpoint_jsonl=checkpoint,
                        flat_jsonl=output,
                        shc_target=1,
                        wosis_target=0,
                        max_workers=1,
                    )
                    extract.assert_not_called()
                    self.assertEqual(resumed["total_locations"], 1)
                    self.assertEqual(resumed["checkpoint_reused_records"], 1)
                    self.assertNotIn("old-secret", output.read_text(encoding="utf-8"))
                    self.assertNotIn("old-secret", checkpoint.read_text(encoding="utf-8"))

        import asyncio

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
