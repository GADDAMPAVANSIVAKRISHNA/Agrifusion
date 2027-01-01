"""Unit and regression tests for Phase 4 Step 5: Historical Weather, Terrain & Temporal Guards."""

from __future__ import annotations

import math
import unittest
from datetime import date, timedelta

import numpy as np

from app.core.multimodal_features import (
    check_sensor_temporal_eligibility,
    parse_exact_sampling_date,
)
from app.core.terrain_features import (
    compute_terrain_metrics_from_utm_grid,
    utm_epsg_for_lon_lat,
)
from app.core.weather_features import (
    DEFAULT_WEATHER_WINDOWS,
    aggregate_weather_window,
    compute_multi_window_features,
    compute_vpd_kpa,
)


class TestWeatherAndTerrainFeatures(unittest.TestCase):
    def test_vpd_and_multi_window_excludes_forecasts_and_future_dates(self):
        # T=30C, RH=50%: es = 0.6108 * exp(17.27*30/267.3) = 4.243 kPa -> VPD ~ 2.12 kPa
        vpd = compute_vpd_kpa(30.0, 50.0)
        self.assertIsNotNone(vpd)
        self.assertAlmostEqual(vpd or 0.0, 2.122, places=1)

        ref = date(2024, 5, 10)
        rows = []
        # 90 valid archive days ending on ref
        for i in range(90):
            d = ref - timedelta(days=i)
            rows.append({
                "date": d,
                "temperature_2m_mean": 28.0,
                "temperature_2m_min": 22.0,
                "temperature_2m_max": 36.0 if i < 5 else 33.0,  # 5 heat days > 35 C
                "precipitation_sum": 2.0 if i % 3 == 0 else 0.0,
                "et0_fao_mm": 5.0,
                "shortwave_radiation_sum": 21.0,
                "wind_speed_10m_max": 14.0,
                "relative_humidity_mean": 55.0,
                "vapor_pressure_deficit": 1.65,
                "soil_temperature_0_7cm": 31.0,
                "soil_moisture_0_7cm": 0.22,
                "soil_moisture_7_28cm": 0.25,
                "soil_moisture_28_100cm": 0.28,
                "is_forecast": False,
            })
        # Inject forbidden forecast row & post-reference future row that MUST be ignored
        rows.append({
            "date": ref - timedelta(days=1),
            "temperature_2m_mean": 99.0,
            "temperature_2m_max": 99.0,
            "is_forecast": True,
        })
        rows.append({
            "date": ref + timedelta(days=1),
            "temperature_2m_mean": 99.0,
            "temperature_2m_max": 99.0,
            "is_forecast": False,
        })

        mw = compute_multi_window_features(rows, ref, DEFAULT_WEATHER_WINDOWS)
        self.assertEqual(set(mw["windows"].keys()), {"7d", "14d", "30d", "60d", "90d"})
        w7 = mw["windows"]["7d"]
        self.assertTrue(w7["available"])
        self.assertEqual(w7["coverage_days"], 7)
        self.assertAlmostEqual(w7["temp_mean_c"], 28.0, places=2)
        self.assertEqual(w7["heat_stress_days_gt35c"], 5)
        self.assertAlmostEqual(w7["soil_moisture_0_7cm_mean"], 0.22, places=3)
        self.assertAlmostEqual(w7["rh_mean_pct"], 55.0, places=2)
        # Daily GDD for days with tmax=33, tmin=22 => avg=27.5 => 17.5; 5 days tmax=36 => avg=29 => 19.0
        # 5*19 + 2*17.5 = 130.0
        self.assertAlmostEqual(w7["gdd_sum_c_days"], 130.0, places=1)

    def test_projected_utm_horn_slope_aspect_and_twi_valley(self):
        # Andhra Pradesh / Tirupati -> UTM 44N (EPSG:32644)
        self.assertEqual(utm_epsg_for_lon_lat(79.287573, 13.632542), 32644)

        # Synthetic East-facing slope: West higher than East at 0.10 rise/m -> 5.71 deg, aspect 90 E
        cell = 30.0
        x = np.arange(15) * cell
        dem_e = np.tile((200.0 - 0.10 * x), (15, 1))
        mask = np.zeros((15, 15), dtype=bool)
        mask[4:11, 4:11] = True
        m_e = compute_terrain_metrics_from_utm_grid(dem_e, cell_m=cell, mask=mask)
        self.assertTrue(m_e["available"])
        self.assertAlmostEqual(m_e["slope_deg"], math.degrees(math.atan(0.10)), places=1)
        self.assertAlmostEqual(m_e["aspect_deg"], 90.0, places=1)
        self.assertAlmostEqual(m_e["eastness"], 1.0, places=2)
        self.assertAlmostEqual(m_e["northness"], 0.0, places=2)

        # Synthetic South-facing slope: Top (North) higher than Bottom (South) -> aspect 180 S
        y = np.arange(15)[:, None] * cell
        dem_s = np.tile((200.0 - 0.10 * y), (1, 15))
        m_s = compute_terrain_metrics_from_utm_grid(dem_s, cell_m=cell, mask=mask)
        self.assertAlmostEqual(m_s["aspect_deg"], 180.0, places=1)
        self.assertAlmostEqual(m_s["northness"], -1.0, places=2)

        # Synthetic V-valley running North-South (center column col=7 lowest -> high TWI, negative TPI)
        dist_col = np.abs(np.arange(15) - 7) * cell
        dem_v = np.tile(100.0 + 0.05 * dist_col, (15, 1))
        valley_mask = np.zeros((15, 15), dtype=bool)
        valley_mask[5:10, 7:8] = True
        ridge_mask = np.zeros((15, 15), dtype=bool)
        ridge_mask[5:10, 2:3] = True
        m_val = compute_terrain_metrics_from_utm_grid(dem_v, cell_m=cell, mask=valley_mask)
        m_rdg = compute_terrain_metrics_from_utm_grid(dem_v, cell_m=cell, mask=ridge_mask)
        self.assertGreater(m_val["twi_mean"], m_rdg["twi_mean"])
        self.assertLess(m_val["tpi_300m"], 0.0)
        self.assertIn("not_measured_drainage", m_val["drainage_proxy_label"])

    def test_inconsistency_1_regression_1990_wosis_excluded_from_modern_satellites(self):
        d_1990, prec = parse_exact_sampling_date("1990")
        self.assertIsNone(d_1990)
        self.assertEqual(prec, "year_only")
        elig = check_sensor_temporal_eligibility(d_1990, prec, 1990)
        for mod in ("sentinel1_sar", "sentinel2_optical", "landsat_c2_l2", "weather_windows"):
            ok, reason = elig[mod]
            self.assertFalse(ok)
            self.assertTrue(len(reason) > 0)

        # Exact modern SHC date 2023-11-26 is eligible for all modalities
        d_shc, prec_shc = parse_exact_sampling_date("2023-11-26")
        self.assertEqual(d_shc, date(2023, 11, 26))
        self.assertEqual(prec_shc, "exact_day")
        elig_shc = check_sensor_temporal_eligibility(d_shc, prec_shc, 2023)
        for mod in ("sentinel1_sar", "sentinel2_optical", "landsat_c2_l2", "weather_windows"):
            self.assertTrue(elig_shc[mod][0])


if __name__ == "__main__":
    unittest.main()
