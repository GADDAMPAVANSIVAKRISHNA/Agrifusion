"""Unit and regression tests for OpenFarm scientific and technical fixes."""

from __future__ import annotations

import os
import unittest

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon

# Ensure imports work cleanly without external services
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://openfarm:openfarm_dev@db:5432/openfarm")

from app.core.soil_intelligence import (  # noqa: E402
    assess_crop_suitability,
    classify_nutrient_risk,
    compute_sampling_zones,
    compute_soil_weather_stress,
    estimate_sequestration_potential,
    evaluate_soil_alerts,
)
from app.tasks.indices import INDEX_REGISTRY, INDEX_TASK_MAP  # noqa: E402
from app.tasks.pipeline import resolve_band_scaling  # noqa: E402
from app.tasks.soil import (  # noqa: E402
    _classify_drainage,
    _compute_field_summary,
    _compute_layer_awc_mm,
    _compute_soc_stock,
)
from app.tasks.weather import _calculate_gdd  # noqa: E402


def _field43_layers() -> list[dict]:
    """Representative Field 43 SoilGrids 250 m layers."""
    return [
        {
            "depth_top_cm": 0,
            "depth_bottom_cm": 5,
            "sand_pct": 37.9,
            "silt_pct": 29.0,
            "clay_pct": 33.1,
            "ph": 7.1,
            "soc_g_kg": 28.6,
            "bd_kg_dm3": 1.39,
            "cec_cmol_kg": 27.5,
            "nitrogen_g_kg": 2.06,
            "cfvo_pct": 10.5,
            "fc_vol_pct": 32.43,
            "wp_vol_pct": 17.04,
            "ksat_cm_day": 13.5379,
            "texture_class": "clay loam",
            "sand_q05": 7.3,
            "sand_q95": 74.0,
            "clay_q05": 2.8,
            "clay_q95": 81.6,
            "ph_q05": 4.8,
            "ph_q95": 9.2,
            "soc_q05": 3.0,
            "soc_q95": 70.8,
        },
        {
            "depth_top_cm": 5,
            "depth_bottom_cm": 15,
            "sand_pct": 36.9,
            "silt_pct": 28.3,
            "clay_pct": 34.9,
            "ph": 7.1,
            "soc_g_kg": 16.4,
            "bd_kg_dm3": 1.42,
            "cec_cmol_kg": 29.1,
            "cfvo_pct": 11.7,
            "fc_vol_pct": 32.41,
            "wp_vol_pct": 17.48,
            "ksat_cm_day": 11.4989,
            "texture_class": "clay loam",
        },
        {
            "depth_top_cm": 15,
            "depth_bottom_cm": 30,
            "sand_pct": 35.6,
            "silt_pct": 27.4,
            "clay_pct": 37.0,
            "ph": 7.1,
            "soc_g_kg": 9.7,
            "bd_kg_dm3": 1.46,
            "cec_cmol_kg": 29.5,
            "cfvo_pct": 12.3,
            "fc_vol_pct": 32.34,
            "wp_vol_pct": 18.02,
            "ksat_cm_day": 9.3354,
            "texture_class": "clay loam",
        },
        {
            "depth_top_cm": 30,
            "depth_bottom_cm": 60,
            "sand_pct": 35.8,
            "silt_pct": 27.5,
            "clay_pct": 36.7,
            "ph": 7.2,
            "soc_g_kg": 7.2,
            "bd_kg_dm3": 1.48,
            "cec_cmol_kg": 29.8,
            "cfvo_pct": 16.0,
            "fc_vol_pct": 31.99,
            "wp_vol_pct": 17.94,
            "ksat_cm_day": 8.465,
            "texture_class": "clay loam",
        },
        {
            "depth_top_cm": 60,
            "depth_bottom_cm": 100,
            "sand_pct": 35.0,
            "silt_pct": 27.5,
            "clay_pct": 37.6,
            "ph": 7.3,
            "soc_g_kg": 6.6,
            "bd_kg_dm3": 1.48,
            "cec_cmol_kg": 30.3,
            "cfvo_pct": 16.6,
            "fc_vol_pct": 32.21,
            "wp_vol_pct": 18.17,
            "ksat_cm_day": 8.3272,
            "texture_class": "clay loam",
        },
        {
            "depth_top_cm": 100,
            "depth_bottom_cm": 200,
            "sand_pct": 36.2,
            "silt_pct": 27.0,
            "clay_pct": 36.8,
            "ph": 7.4,
            "soc_g_kg": 5.3,
            "bd_kg_dm3": 1.49,
            "cec_cmol_kg": 28.7,
            "cfvo_pct": 17.3,
            "fc_vol_pct": 31.84,
            "wp_vol_pct": 17.97,
            "ksat_cm_day": 8.1541,
            "texture_class": "clay loam",
        },
    ]


class TestSentinel2ScalingAndIndices(unittest.TestCase):
    def test_boa_offset_not_double_applied_on_harmonized_cogs(self):
        # 1) GeoTIFF header carries official C1 scaling (-0.1)
        scale, offset = resolve_band_scaling(
            stac_scale=0.0001,
            stac_offset=-0.1,
            src_scales=(0.0001,),
            src_offsets=(-0.1,),
            boa_offset_applied=None,
            collection_id="sentinel-2-c1-l2a",
        )
        self.assertAlmostEqual(scale, 0.0001)
        self.assertAlmostEqual(offset, -0.1)

        # 2) Earth-Search sentinel-2-l2a with boa_offset_applied=True must ignore STAC -0.1
        scale, offset = resolve_band_scaling(
            stac_scale=0.0001,
            stac_offset=-0.1,
            src_scales=(1.0,),
            src_offsets=(0.0,),
            boa_offset_applied=True,
            collection_id="sentinel-2-l2a",
            valid_dn=np.array([390.0, 636.0, 1200.0]),
        )
        self.assertAlmostEqual(scale, 0.0001)
        self.assertAlmostEqual(offset, 0.0)

        # 3) Buggy boa_offset_applied=False item in sentinel-2-l2a where DNs < 950
        scale, offset = resolve_band_scaling(
            stac_scale=0.0001,
            stac_offset=-0.1,
            src_scales=(1.0,),
            src_offsets=(0.0,),
            boa_offset_applied=False,
            collection_id="sentinel-2-l2a",
            valid_dn=np.array([219.0, 570.5, 1028.0]),
        )
        self.assertAlmostEqual(offset, 0.0)

        # 4) True un-harmonized PB04+ item with all DNs >= 950 keeps -0.1
        scale, offset = resolve_band_scaling(
            stac_scale=0.0001,
            stac_offset=-0.1,
            src_scales=(1.0,),
            src_offsets=(0.0,),
            boa_offset_applied=False,
            collection_id="sentinel-2-l2a",
            valid_dn=np.array([1235.0, 1620.0, 2900.0]),
        )
        self.assertAlmostEqual(offset, -0.1)

    def test_vegetation_indices_and_ndmi_registration(self):
        self.assertIn("ndmi", INDEX_REGISTRY)
        self.assertEqual(INDEX_TASK_MAP["ndmi"], "app.tasks.vegetation.process_ndmi")

        bands = {
            "B02": np.array([[0.04]], dtype=np.float32),
            "B03": np.array([[0.06]], dtype=np.float32),
            "B04": np.array([[0.05]], dtype=np.float32),
            "B08": np.array([[0.35]], dtype=np.float32),
            "B11": np.array([[0.22]], dtype=np.float32),
        }
        ndvi = float(INDEX_REGISTRY["ndvi"].formula(bands)[0, 0])
        evi = float(INDEX_REGISTRY["evi"].formula(bands)[0, 0])
        savi = float(INDEX_REGISTRY["savi"].formula(bands)[0, 0])
        ndwi = float(INDEX_REGISTRY["ndwi"].formula(bands)[0, 0])
        ndmi = float(INDEX_REGISTRY["ndmi"].formula(bands)[0, 0])

        self.assertAlmostEqual(ndvi, (0.35 - 0.05) / (0.35 + 0.05), places=4)
        self.assertAlmostEqual(evi, 2.5 * (0.30) / (0.35 + 0.30 - 0.30 + 1.0), places=4)
        self.assertAlmostEqual(savi, ((0.30) / (0.40 + 0.5)) * 1.5, places=4)
        # McFeeters NDWI: healthy crop green < NIR -> negative
        self.assertAlmostEqual(ndwi, (0.06 - 0.35) / (0.06 + 0.35), places=4)
        self.assertLess(ndwi, 0.0)
        # Gao NDMI: NIR > SWIR1 in moist canopy -> positive
        self.assertAlmostEqual(ndmi, (0.35 - 0.22) / (0.35 + 0.22), places=4)
        self.assertGreater(ndmi, 0.0)

        # Open water pixel: Green > NIR -> positive McFeeters NDWI
        water_ndwi = float(
            INDEX_REGISTRY["ndwi"].formula(
                {"B03": np.array([[0.12]], dtype=np.float32), "B08": np.array([[0.03]], dtype=np.float32)}
            )[0, 0]
        )
        self.assertAlmostEqual(water_ndwi, 0.60, places=4)


class TestWeatherCalculations(unittest.TestCase):
    def test_daily_gdd_formula(self):
        self.assertAlmostEqual(_calculate_gdd(28.5, 18.1, 10.0), 13.3)
        self.assertEqual(_calculate_gdd(12.0, 4.0, 10.0), 0.0)
        self.assertIsNone(_calculate_gdd(None, 10.0, 10.0))


class TestSoilPhysicsAndIntelligence(unittest.TestCase):
    def test_soc_stock_and_coarse_fragment_awc_and_drainage(self):
        layers = _field43_layers()
        for lyr in layers:
            lyr["awc_mm"] = _compute_layer_awc_mm(
                lyr["fc_vol_pct"],
                lyr["wp_vol_pct"],
                lyr["depth_top_cm"],
                lyr["depth_bottom_cm"],
                cfvo_pct=lyr["cfvo_pct"],
            )

        # Top 0-5 cm: 28.6 * 1.39 * 5 * (1 - 0.105) * 0.1 = 17.7897 t/ha (not 1.78!)
        top5 = _compute_soc_stock(layers[:1], max_depth=5)
        self.assertAlmostEqual(top5, 17.79, places=1)

        top30 = _compute_soc_stock(layers, max_depth=30)
        full200 = _compute_soc_stock(layers, max_depth=200)
        self.assertGreater(top30, 50.0)
        self.assertGreater(full200, 150.0)

        # 0-5 cm AWC with cfvo=10.5%: (32.43 - 17.04) * 5 * 0.1 * 0.895 = 6.887 mm (not 7.695)
        self.assertAlmostEqual(layers[0]["awc_mm"], 6.887, places=2)

        # Harmonic Ksat weighting favors deeper lower-Ksat horizons (< 10 -> moderately well drained)
        self.assertEqual(_classify_drainage(layers), "moderately well drained")

        summary = _compute_field_summary(layers)
        self.assertEqual(summary["dominant_texture"], "clay loam")
        self.assertGreater(summary["rootzone_awc_mm"], 100.0)
        self.assertLess(summary["rootzone_awc_mm"], 142.4)  # CFVO deduction reduces AWC

    def test_carbon_saturation_unavailable_when_fine_mineral_missing(self):
        layers = _field43_layers()
        summary = {"total_soc_stock_t_ha": 181.7, "topsoil_soc_stock_t_ha": 57.0}
        est = estimate_sequestration_potential(summary, layers, annual_precip_mm=577.1, annual_temp_c=27.5)
        self.assertEqual(est.status, "unavailable")
        self.assertIsNone(est.saturation_pct)
        self.assertIsNone(est.estimated_soc_saturation_t_ha)
        self.assertIsNotNone(est.unavailable_reason)

        # Depth-matched 0-30 cm Hassink calculation works when <20um fine mineral % IS supplied
        est_measured = estimate_sequestration_potential(
            summary, layers, annual_precip_mm=577.1, annual_temp_c=27.5, fine_silt_clay_pct=48.0
        )
        self.assertEqual(est_measured.status, "computed_topsoil_hassink")
        self.assertIsNotNone(est_measured.saturation_pct)
        self.assertIsNotNone(est_measured.estimated_soc_saturation_t_ha)

    def test_nutrient_confidence_never_100pct_on_low_quality_soilgrids(self):
        layers = _field43_layers()
        summary = {"avg_ph": 7.31, "leaching_risk": 0.295, "data_quality_score": 0.0}
        res = classify_nutrient_risk(summary, layers, data_quality_score=0.0)
        self.assertEqual(res.zone_class, "nutrient_retentive")
        self.assertEqual(res.rule_score, 1.0)
        self.assertLessEqual(res.confidence, 0.5)  # Never 100%!
        self.assertEqual(res.input_data_quality, 0.0)

    def test_sampling_zones_separate_uncertainty_and_stay_inside_l_shape(self):
        layers = _field43_layers()
        # Non-convex L-shaped polygon whose bounding-box center lies outside polygon!
        l_poly = MultiPolygon([
            Polygon([
                (79.280, 13.630),
                (79.286, 13.630),
                (79.286, 13.632),
                (79.282, 13.632),
                (79.282, 13.636),
                (79.280, 13.636),
                (79.280, 13.630),
            ])
        ])
        zones = compute_sampling_zones(layers, 13.633, 79.283, area_ha=15.0, field_geom=l_poly)
        self.assertGreaterEqual(len(zones), 2)

        for feat in zones:
            lon, lat = feat["geometry"]["coordinates"]
            self.assertTrue(
                l_poly.contains(Point(lon, lat)),
                f"Point {(lon, lat)} escaped polygon boundary: {feat['properties']}",
            )
            rat = feat["properties"]["rationale"]
            self.assertNotIn("varies by 4.4 units across depth", rat)
            if feat["properties"]["zone_type"] == "ph_variability":
                self.assertEqual(feat["properties"]["variability_source"], "model_uncertainty")

    def test_drought_stress_message_consistency_and_soil_alerts(self):
        # Field 43: wb = -62.27 mm vs AWC = 122 mm -> must NOT claim deficit exceeds AWC!
        stress = compute_soil_weather_stress(
            {"rootzone_awc_mm": 122.0, "drainage_class": "moderately well drained"},
            water_balance_30d_mm=-62.27,
            drought_index=-0.55,
            soil_moisture_top=0.232,
        )
        self.assertNotEqual(stress.status, "drought_stress")
        self.assertNotIn("exceeds rootzone", stress.moisture_status.lower())

        # Genuine extreme deficit exceeding AWC -> drought_stress
        severe = compute_soil_weather_stress(
            {"rootzone_awc_mm": 122.0, "drainage_class": "moderately well drained"},
            water_balance_30d_mm=-180.0,
            drought_index=-0.85,
            soil_moisture_top=0.08,
        )
        self.assertEqual(severe.status, "drought_stress")
        self.assertIn("exceeds rootzone", severe.moisture_status.lower())

        # Verify evaluate_soil_alerts returns SoilAlertCandidate with valid soil_context
        acid_layers = [{"depth_top_cm": 0, "depth_bottom_cm": 15, "soc_g_kg": 4.2, "sand_pct": 85.0, "cec_cmol_kg": 4.0}]
        candidates = evaluate_soil_alerts({"avg_ph": 4.3, "compaction_risk": 0.72, "waterlogging_risk": 0.2}, acid_layers)
        self.assertGreaterEqual(len(candidates), 4)
        for c in candidates:
            self.assertIsInstance(c.soil_context, dict)
            self.assertIn("threshold", c.soil_context)

    def test_indian_crop_suitability_seasonality_and_chill_guard(self):
        layers = _field43_layers()
        summary = {"avg_ph": 7.31, "rootzone_awc_mm": 122.0, "dominant_texture": "clay loam", "drainage_class": "moderately well drained"}
        weather = {
            "annual_rainfall_mm": 577.1,
            "avg_temp_c": 27.5,
            "min_temp_c": 14.3,
            "max_temp_c": 41.5,
            "water_balance_30d_mm": -62.27,
            "drought_index": -0.55,
            "drought_severity": 0.55,
            "seasons": {
                "kharif": {"rainfall_mm": 380.0, "avg_temp_c": 28.5, "min_temp_c": 21.0, "max_temp_c": 36.0},
                "rabi": {"rainfall_mm": 110.0, "avg_temp_c": 24.5, "min_temp_c": 14.3, "max_temp_c": 32.0},
                "zaid": {"rainfall_mm": 120.0, "avg_temp_c": 31.0, "min_temp_c": 23.0, "max_temp_c": 41.5},
            },
        }
        all_crops = assess_crop_suitability(summary, layers, weather, target_season="all", irrigated=True)
        by_key = {c.crop: c for c in all_crops}
        # Olive fails chill requirement in tropical Chittoor (min_temp = 14.3°C) -> must NOT rank top
        self.assertLess(by_key["olive"].score, 40.0)
        self.assertGreater(by_key["sorghum"].score, by_key["olive"].score)
        self.assertGreater(by_key["sorghum"].score, 75.0)
        self.assertTrue(any("chill" in f.lower() for f in by_key["olive"].limiting_factors))

        # Kharif filter excludes purely Rabi crops like wheat
        kharif = assess_crop_suitability(summary, layers, weather, target_season="kharif", irrigated=True)
        self.assertNotIn("wheat", {c.crop for c in kharif})
        self.assertIn("sorghum", {c.crop for c in kharif})


if __name__ == "__main__":
    unittest.main()
