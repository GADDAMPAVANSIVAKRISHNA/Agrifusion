"""Phase 5 Step 3 unit tests: multispectral physics, SAR linear/dB, cache/resume, and temporal/target leakage."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.batch_extractor import (  # noqa: E402
    ExtractionConfig,
    SqliteFeatureCache,
    audit_extracted_feature_rows,
    compute_landsat_spectral_indices,
    compute_s1_from_linear_power,
    compute_s2_multispectral_indices,
)


class Phase5Step3BatchExtractionTests(unittest.TestCase):
    def test_s2_10_band_indices_and_scale_guard(self) -> None:
        bands = {
            "B2": 0.06, "B3": 0.09, "B4": 0.12,
            "B5": 0.16, "B6": 0.24, "B7": 0.28,
            "B8": 0.32, "B8A": 0.34, "B11": 0.28, "B12": 0.20,
        }
        res = compute_s2_multispectral_indices(bands)
        self.assertAlmostEqual(res["s2_ndvi"], (0.32 - 0.12) / (0.32 + 0.12), places=3)
        self.assertAlmostEqual(res["s2_ndwi"], (0.09 - 0.32) / (0.09 + 0.32), places=3)
        self.assertAlmostEqual(res["s2_ndmi"], (0.32 - 0.28) / (0.32 + 0.28), places=3)
        self.assertIsNotNone(res["s2_bsi"])
        self.assertAlmostEqual(res["s2_ndre1"], (0.34 - 0.16) / (0.34 + 0.16), places=3)
        self.assertIsNotNone(res["s2_ci_rededge"])

        # Double-scaled / unscaled DN (>1.5 reflectance) MUST be rejected as None
        bad = compute_s2_multispectral_indices({"B4": 1200.0, "B8": 3200.0})
        self.assertIsNone(bad["s2_b4_red"])
        self.assertIsNone(bad["s2_ndvi"])

    def test_s1_linear_power_to_db_ratios_and_same_orbit_delta(self) -> None:
        res = compute_s1_from_linear_power(0.10, 0.02, prev_vv_lin=0.05, prev_vh_lin=0.01)
        self.assertAlmostEqual(res["s1_vv_db_mean"], -10.0, places=3)
        self.assertAlmostEqual(res["s1_vh_db_mean"], -16.9897, places=3)
        self.assertAlmostEqual(res["s1_vv_vh_ratio_linear"], 5.0, places=3)
        self.assertAlmostEqual(res["s1_vh_vv_ratio_linear"], 0.2, places=3)
        self.assertAlmostEqual(res["s1_rvi_mean"], 4 * 0.02 / 0.12, places=3)
        self.assertAlmostEqual(res["s1_delta_vv_db"], 3.0103, places=3)

        # Negative/zero linear power rejected cleanly
        bad = compute_s1_from_linear_power(-12.0, 0.02)
        self.assertIsNone(bad["s1_vv_db_mean"])

    def test_landsat_indices_and_thermal_bounds(self) -> None:
        res = compute_landsat_spectral_indices({
            "blue": 0.05, "green": 0.08, "red": 0.14,
            "nir": 0.26, "swir1": 0.30, "swir2": 0.22,
            "lst_c": 38.45, "st_qa_k": 1.92,
        })
        self.assertAlmostEqual(res["ls_ndvi_mean"], (0.26 - 0.14) / (0.26 + 0.14), places=3)
        self.assertEqual(res["ls_lst_c_mean"], 38.45)
        self.assertEqual(res["ls_st_qa_k_mean"], 1.92)
        # Unscaled Kelvin (>90 C) rejected cleanly
        bad_lst = compute_landsat_spectral_indices({"red": 0.1, "nir": 0.2, "lst_c": 310.0})
        self.assertIsNone(bad_lst["ls_lst_c_mean"])

    def test_sqlite_persistent_cache_roundtrip_and_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = SqliteFeatureCache(Path(td) / "test_cache.sqlite")
            try:
                self.assertIsNone(cache.get("weather", "k1"))
                cache.set("weather", "k1", {"temp": 29.5})
                self.assertEqual(cache.get("weather", "k1"), {"temp": 29.5})
                cache.set("weather", "k1", {"temp": 30.1})
                self.assertEqual(cache.get("weather", "k1"), {"temp": 30.1})
                self.assertEqual(cache.count("weather"), 1)
            finally:
                cache.close()

    def test_audit_detects_future_sequences_duplicates_and_zero_allowlist_leaks(self) -> None:
        clean_row = {
            "sample_uid": "shc_slusi_gps:A",
            "sample_date": "2024-03-15",
            "s1_acquisition_date": "2024-03-10",
            "s2_acquisition_date": "2024-03-15",
            "ls_acquisition_date": "2024-03-01",
            "wx_latest_obs_date": "2024-03-15",
            "s2_temporal_seq_json": json.dumps([{"date": "2024-02-15"}, {"date": "2024-03-15"}]),
            "mod_sentinel1_sar": True,
            "mod_sentinel2_optical": True,
            "mod_landsat_c2_l2": True,
            "mod_weather_windows": True,
            "mod_terrain_dem": True,
        }
        rep_ok = audit_extracted_feature_rows([clean_row])
        self.assertEqual(rep_ok["duplicate_sample_uid_count"], 0)
        self.assertEqual(rep_ok["temporal_leakage_audit"]["total_temporal_violations"], 0)
        self.assertEqual(rep_ok["predictor_allowlist_leak_count"], 0)
        self.assertEqual(rep_ok["complete_all_modalities"], 1)

        # Future sequence date + duplicate UID must both trigger audit alarms
        bad_row = dict(clean_row)
        bad_row["s2_temporal_seq_json"] = json.dumps([{"date": "2024-03-16"}])
        rep_bad = audit_extracted_feature_rows([clean_row, bad_row])
        self.assertEqual(rep_bad["duplicate_sample_uid_count"], 1)
        self.assertEqual(rep_bad["temporal_leakage_audit"]["future_sequence_items"], 1)

        cfg = ExtractionConfig()
        self.assertIn("conformal", cfg.spatial_crs_blocking)


if __name__ == "__main__":
    unittest.main()
