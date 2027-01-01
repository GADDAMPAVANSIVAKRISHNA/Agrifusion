"""Unit and scientific verification tests for Phase 4 Step 3: Sentinel-1 SAR integration."""

from __future__ import annotations

import unittest
from datetime import date

import numpy as np

from app.core.sar_processing import (
    SAR_DISPLAY_CONFIG,
    classify_sar_proxies,
    compute_dual_pol_rvi,
    compute_sar_features,
    db_to_linear,
    lee_speckle_filter,
    linear_to_db,
    normalize_to_linear_power,
)


class TestSentinel1PhysicsAndPreprocessing(unittest.TestCase):
    def test_linear_db_round_trip_and_bounds(self):
        arr_lin = np.array([[0.1, 0.01], [-32768.0, 0.0]], dtype=np.float32)
        norm = normalize_to_linear_power(arr_lin, provider="planetary_computer_s1_rtc", nodata=-32768.0)
        self.assertAlmostEqual(float(norm[0, 0]), 0.1, places=5)
        self.assertAlmostEqual(float(norm[0, 1]), 0.01, places=5)
        self.assertTrue(np.isnan(norm[1, 0]))
        self.assertTrue(np.isnan(norm[1, 1]))

        db = linear_to_db(norm)
        self.assertAlmostEqual(float(db[0, 0]), -10.0, places=4)
        self.assertAlmostEqual(float(db[0, 1]), -20.0, places=4)
        back = db_to_linear(db)
        self.assertAlmostEqual(float(back[0, 0]), 0.1, places=5)

    def test_provider_double_preprocessing_guard(self):
        # GEE COPERNICUS/S1_GRD is already in dB; converting to linear recovers true amplitude
        gee_db = np.array([[-10.0, -17.0]], dtype=np.float32)
        lin = normalize_to_linear_power(gee_db, provider="gee_s1_grd", nodata=None)
        self.assertAlmostEqual(float(lin[0, 0]), 0.1, places=5)
        self.assertAlmostEqual(float(lin[0, 1]), 10.0 ** (-1.7), places=5)
        with self.assertRaises(ValueError):
            normalize_to_linear_power(gee_db, provider="unknown_provider")

    def test_lee_speckle_filter_reduces_variance_in_linear_power(self):
        rng = np.random.default_rng(42)
        noisy = (0.15 * rng.gamma(shape=4.4, scale=1.0 / 4.4, size=(20, 20))).astype(np.float32)
        noisy[0, 0] = np.nan
        filtered = lee_speckle_filter(noisy, window_size=3, enl=4.4)
        self.assertTrue(np.isnan(filtered[0, 0]))
        self.assertLess(float(np.nanstd(filtered)), float(np.nanstd(noisy)))

    def test_dual_pol_rvi_and_ratios_computed_in_linear_power(self):
        vv = np.full((6, 6), 0.20, dtype=np.float32)
        vh = np.full((6, 6), 0.05, dtype=np.float32)
        rvi = compute_dual_pol_rvi(vv, vh)
        # 4 * 0.05 / (0.20 + 0.05) = 0.80
        self.assertAlmostEqual(float(np.nanmean(rvi)), 0.80, places=4)

        mask = np.ones((6, 6), dtype=bool)
        mask[0, :] = False
        res = compute_sar_features(
            vv, vh, field_mask=mask, provider="planetary_computer_s1_rtc", apply_speckle_filter=False
        )
        self.assertAlmostEqual(res.vv_vh_ratio_linear or 0.0, 4.0, places=3)
        self.assertAlmostEqual(res.vh_vv_ratio_linear or 0.0, 0.25, places=3)
        self.assertAlmostEqual(res.rvi_mean or 0.0, 0.80, places=3)
        self.assertAlmostEqual(res.vv_db_mean or 0.0, 10.0 * np.log10(0.20), places=3)

    def test_proxy_labels_avoid_direct_soil_moisture_or_disease_claims(self):
        veg, moist = classify_sar_proxies(0.75, -8.0)
        self.assertIn("proxy", veg or "")
        self.assertIn("proxy", moist or "")
        self.assertNotIn("soil_moisture_pct", moist or "")
        self.assertNotIn("disease", veg or "")
        self.assertIn("vv", SAR_DISPLAY_CONFIG)
        self.assertIn("vh", SAR_DISPLAY_CONFIG)
        self.assertIn("rvi", SAR_DISPLAY_CONFIG)


if __name__ == "__main__":
    unittest.main()
