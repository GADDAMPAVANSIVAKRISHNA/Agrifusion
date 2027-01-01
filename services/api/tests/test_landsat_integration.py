"""Unit and scientific verification tests for Phase 4 Step 4: Landsat C2 L2 integration."""

from __future__ import annotations

import unittest

import numpy as np

from app.core.landsat_processing import (
    LANDSAT_DISPLAY_CONFIG,
    build_landsat_qa_masks,
    classify_thermal_stress_proxy,
    compute_independent_thermal_pixels,
    compute_landsat_features,
    resolve_landsat_scaling,
    scale_landsat_reflectance,
    scale_landsat_surface_temp,
)


class TestLandsatScalingAndQuality(unittest.TestCase):
    def test_collection2_sr_and_st_scaling_and_nodata(self):
        # Raw uint16 SR DN: 10000 -> 10000*0.0000275 - 0.2 = 0.075; 20000 -> 0.35; 0 -> nodata
        sr_dn = np.array([[10000, 20000], [0, 7272]], dtype=np.uint16)
        sr = scale_landsat_reflectance(sr_dn)
        self.assertAlmostEqual(float(sr[0, 0]), 0.075, places=5)
        self.assertAlmostEqual(float(sr[0, 1]), 0.35, places=5)
        self.assertTrue(np.isnan(sr[1, 0]))
        # 7272 * 0.0000275 - 0.2 = -0.00002 -> slightly negative -> clipped/masked NaN
        self.assertTrue(np.isnan(sr[1, 1]))

        # Raw uint16 ST_B10 DN: 45100 -> 45100*0.00341802 + 149 = 303.1527 K -> 30.0027 C
        st_dn = np.array([[45100, 0]], dtype=np.uint16)
        lst_c, lst_k = scale_landsat_surface_temp(st_dn)
        self.assertAlmostEqual(float(lst_k[0, 0]), 303.1527, places=2)
        self.assertAlmostEqual(float(lst_c[0, 0]), 30.0027, places=2)
        self.assertTrue(np.isnan(lst_c[0, 1]))

    def test_no_double_scaling_guard(self):
        sr_already = np.array([[0.12, 0.42]], dtype=np.float32)
        sc, off, done = resolve_landsat_scaling("sr", arr_sample=sr_already)
        self.assertTrue(done)
        self.assertEqual((sc, off), (1.0, 0.0))
        out_sr = scale_landsat_reflectance(sr_already, scale=sc, offset=off, already_scaled=done)
        self.assertAlmostEqual(float(out_sr[0, 0]), 0.12, places=5)

        st_kelvin = np.array([[304.5, 306.0]], dtype=np.float32)
        sc2, off2, done2 = resolve_landsat_scaling("st", arr_sample=st_kelvin)
        self.assertTrue(done2)
        c2, _ = scale_landsat_surface_temp(st_kelvin, scale=sc2, offset=off2, already_scaled_kelvin=done2)
        self.assertAlmostEqual(float(c2[0, 0]), 304.5 - 273.15, places=2)

    def test_qa_pixel_and_radsat_masking_preserves_water(self):
        # Clear=21824 (bits 0..5=0), Water=(1<<7)|64=192, Cloud=(1<<3)|64=72, Shadow=(1<<4)|64=80, Fill=1
        qa_px = np.array([[21824, 192, 72], [80, 1, 21824]], dtype=np.uint16)
        qa_rad = np.array([[0, 0, 0], [0, 0, (1 << 3)]], dtype=np.uint16)  # Red saturated at [1,2]
        clear, cloud_cnt, radsat_cnt = build_landsat_qa_masks(qa_px, qa_rad)
        self.assertTrue(bool(clear[0, 0]))
        self.assertTrue(bool(clear[0, 1]))  # Surface water preserved for NDWI
        self.assertFalse(bool(clear[0, 2]))  # Cloud masked
        self.assertFalse(bool(clear[1, 0]))  # Cloud shadow masked
        self.assertFalse(bool(clear[1, 1]))  # Fill masked
        self.assertFalse(bool(clear[1, 2]))  # Saturation masked
        self.assertEqual(cloud_cnt, 3)
        self.assertEqual(radsat_cnt, 1)

    def test_indices_bsi_st_qa_and_resolution_warning(self):
        shape = (4, 4)
        # Choose reflectances: Blue=0.05, Green=0.08, Red=0.10, NIR=0.40, SWIR1=0.20, SWIR2=0.12
        dn = lambda ref: np.full(shape, int(round((ref + 0.2) / 0.0000275)), dtype=np.uint16)
        st_dn = np.full(shape, 46000, dtype=np.uint16)  # ~306.23 K = 33.08 C
        qa_px = np.full(shape, 21824, dtype=np.uint16)
        st_qa = np.full(shape, 215, dtype=np.int16)  # 2.15 K
        emis = np.full(shape, 9850, dtype=np.int16)  # 0.985

        res = compute_landsat_features(
            blue_raw=dn(0.05),
            green_raw=dn(0.08),
            red_raw=dn(0.10),
            nir_raw=dn(0.40),
            swir1_raw=dn(0.20),
            swir2_raw=dn(0.12),
            st_raw=st_dn,
            qa_pixel=qa_px,
            st_qa_raw=st_qa,
            emis_raw=emis,
        )
        # NDVI = (0.40 - 0.10)/(0.40 + 0.10) = 0.60
        self.assertAlmostEqual(res.ndvi_mean or 0.0, 0.60, places=2)
        # NDMI = (0.40 - 0.20)/(0.40 + 0.20) = 0.3333
        self.assertAlmostEqual(res.ndmi_mean or 0.0, 0.3333, places=2)
        # NDWI = (0.08 - 0.40)/(0.08 + 0.40) = -0.6667
        self.assertAlmostEqual(res.ndwi_mean or 0.0, -0.6667, places=2)
        # BSI = ((0.20 + 0.10) - (0.40 + 0.05)) / ((0.20 + 0.10) + (0.40 + 0.05)) = -0.15/0.75 = -0.20
        self.assertAlmostEqual(res.bsi_mean or 0.0, -0.20, places=2)
        self.assertAlmostEqual(res.st_qa_kelvin_mean or 0.0, 2.15, places=2)
        self.assertAlmostEqual(res.emissivity_mean or 0.0, 0.985, places=3)
        self.assertEqual(res.rgb_uint8_array.shape, (3, 4, 4))

        # Inconsistency #2 regression check: Field 43 = 4.47 ha with 82 all_touched 30m pixels
        ind43, ha43, warn43 = compute_independent_thermal_pixels(
            82, total_pixel_count=82, field_area_ha=4.47
        )
        self.assertAlmostEqual(ha43, 7.38, places=2)  # gross 30m intersecting grid footprint
        self.assertAlmostEqual(ind43, 4.47, places=2)  # capped at true field area (1 native 100m px = 1 ha)
        self.assertFalse(warn43)

        # Field 11 = 0.98 ha -> < 3 native thermal pixel equivalents -> warning True
        ind11, ha11, warn11 = compute_independent_thermal_pixels(
            21, total_pixel_count=21, field_area_ha=0.98
        )
        self.assertAlmostEqual(ha11, 1.89, places=2)
        self.assertAlmostEqual(ind11, 0.98, places=2)
        self.assertTrue(warn11)

        p = classify_thermal_stress_proxy(37.0, 0.35, -0.05, 90.0)
        self.assertIn("proxy", p)
        self.assertNotIn("disease", p)
        self.assertIn("landsat_rgb", LANDSAT_DISPLAY_CONFIG)
        self.assertIn("landsat_lst", LANDSAT_DISPLAY_CONFIG)


if __name__ == "__main__":
    unittest.main()
