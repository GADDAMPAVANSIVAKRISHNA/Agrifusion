"""Phase 5 Step 2 unit tests: soil unit standardization, coordinate QC, outlier taxonomy, metric blocks, and leakage."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.feature_allowlist import validate_predictor_matrix_columns  # noqa: E402
from app.core.multimodal_features import parse_shc_sampling_date  # noqa: E402
from app.core.soil_candidate_builder import (  # noqa: E402
    compare_target_distributions,
    select_representative_candidates,
)
from app.core.soil_standardization import (  # noqa: E402
    SOIL_CLEANING_RULES,
    classify_target_value,
    convert_kg_ha_to_mg_kg,
    convert_oc_pct_to_g_kg,
    convert_ppm_to_mg_kg,
    convert_soc_g_kg_to_pct,
    make_location_group_id,
    project_to_india_metric_blocks,
    validate_india_coordinate,
)


class Phase5Step2SoilCleaningTests(unittest.TestCase):
    def test_unit_conversions_and_unverified_kg_ha_guard(self) -> None:
        self.assertEqual(convert_oc_pct_to_g_kg(0.75), 7.5)
        self.assertEqual(convert_soc_g_kg_to_pct(12.5), 1.25)
        self.assertEqual(convert_ppm_to_mg_kg(14.32), 14.32)
        self.assertIsNone(convert_oc_pct_to_g_kg(None))

        # Must refuse kg/ha -> mg/kg unless BOTH verified depth_cm and bulk_density_g_cm3 are passed
        with self.assertRaises(ValueError):
            convert_kg_ha_to_mg_kg(240.0)
        with self.assertRaises(ValueError):
            convert_kg_ha_to_mg_kg(240.0, depth_cm=15.0, bulk_density_g_cm3=None)
        with self.assertRaises(ValueError):
            convert_kg_ha_to_mg_kg(240.0, depth_cm=0.0, bulk_density_g_cm3=1.35)

        # Exact verified conversion: 240 kg/ha / (1.5 g/cm3 * 15 cm * 0.1) = 106.6667 mg/kg
        self.assertAlmostEqual(
            convert_kg_ha_to_mg_kg(240.0, depth_cm=15.0, bulk_density_g_cm3=1.5),
            106.6667,
            places=4,
        )

    def test_coordinate_qc_and_rohtak_transposition_quarantine(self) -> None:
        # Null island
        c_zero = validate_india_coordinate(0.0, 0.0)
        self.assertFalse(c_zero["coord_valid"])
        self.assertEqual(c_zero["quarantine_reason"], "null_island_placeholder")

        # Swapped lat/lon
        c_swap = validate_india_coordinate(80.6, 16.5)
        self.assertFalse(c_swap["coord_valid"])
        self.assertEqual(c_swap["quarantine_reason"], "suspected_swapped_lat_lon")

        # Verified Rohtak anomaly (lon 67.577251 E < 68.0 E) must be quarantined cleanly
        c_rohtak = validate_india_coordinate(28.744531, 67.577251)
        self.assertFalse(c_rohtak["coord_valid"])
        self.assertEqual(c_rohtak["quarantine_reason"], "outside_strict_india_bbox_6_38N_68_98E")

        # District centroid distance outlier (>250 km)
        c_dist = validate_india_coordinate(24.5, 77.3, dist_to_district_km=320.5)
        self.assertFalse(c_dist["coord_valid"])
        self.assertIn("district_centroid_outlier", str(c_dist["quarantine_reason"]))

        # Coarse <=2 dec vs High >=4 dec precision
        c_coarse = validate_india_coordinate(16.51, 80.62, dist_to_district_km=12.0)
        self.assertTrue(c_coarse["coord_valid"])
        self.assertEqual(c_coarse["precision_tier"], "coarse_le_2dec_ge_1km")

        c_hi = validate_india_coordinate(16.51234, 80.62345, dist_to_district_km=12.0)
        self.assertTrue(c_hi["coord_valid"])
        self.assertEqual(c_hi["precision_tier"], "high_ge4dec_sub_15m")

    def test_outlier_separation_preserves_valid_extremes_and_rejects_placeholders(self) -> None:
        # Valid unusual extremes MUST be retained cleanly with unusual tail flag
        ph_acid = classify_target_value("shc_ph", 3.8)
        self.assertTrue(ph_acid["is_valid"])
        self.assertEqual(ph_acid["clean_val"], 3.8)
        self.assertEqual(ph_acid["quality_flag"], "valid_statistically_unusual_tail")

        ec_saline = classify_target_value("shc_ec_ds_m", 11.2)
        self.assertTrue(ec_saline["is_valid"])
        self.assertEqual(ec_saline["quality_flag"], "valid_statistically_unusual_tail")

        # Valid 0 EC vs zero-placeholder N / OC / Boron
        ec_zero = classify_target_value("shc_ec_ds_m", 0.0)
        self.assertTrue(ec_zero["is_valid"])
        n_zero = classify_target_value("shc_avail_n_kg_ha", 0.0)
        self.assertFalse(n_zero["is_valid"])
        self.assertEqual(n_zero["quality_flag"], "physically_invalid_placeholder")

        ph_bad = classify_target_value("shc_ph", 12.8)
        self.assertFalse(ph_bad["is_valid"])
        self.assertEqual(len(SOIL_CLEANING_RULES), 12)

    def test_projected_metric_blocks_and_location_grouping(self) -> None:
        b1 = project_to_india_metric_blocks(16.5123, 80.6234)
        b2 = project_to_india_metric_blocks(16.5150, 80.6250)
        self.assertEqual(b1["metric_crs"], "EPSG:7755")
        self.assertEqual(b1["spatial_block_25km_id"], b2["spatial_block_25km_id"])
        self.assertEqual(b1["spatial_block_50km_id"], b2["spatial_block_50km_id"])

        g_w1 = make_location_group_id("wosis_india_horizon", 16.5, 80.6, profile_id=99)
        g_w2 = make_location_group_id("wosis_india_horizon", 16.5, 80.6, profile_id=99)
        self.assertEqual(g_w1, "wosis_prof_99")
        self.assertEqual(g_w1, g_w2)

        # Within ~11m (4 decimals) shares SHC location group
        g_s1 = make_location_group_id("shc_slusi_gps", 16.51234, 80.62344)
        g_s2 = make_location_group_id("shc_slusi_gps", 16.51231, 80.62342)
        self.assertEqual(g_s1, g_s2)

    def test_standardized_metadata_cols_blocked_from_predictors(self) -> None:
        v = validate_predictor_matrix_columns(
            ["s2_ndvi_mean", "soil_shc_ph", "soil_shc_oc_pct", "spatial_block_50km_id"],
            "soil_shc_ph",
            mode="dynamic_multimodal",
        )
        self.assertTrue(len(v) >= 3)

    def test_reproducible_candidate_sampling_and_distribution_audit(self) -> None:
        rows = []
        for i in range(60):
            rows.append({
                "slusi_id": f"S_{i:03d}",
                "state_name": "Andhra Pradesh" if i < 40 else "Punjab",
                "district_code": str(i % 5),
                "location_group_id": f"loc_{i if i < 50 else 0}",  # 10 repeated location groups
                "spatial_block_25km_id": f"blk25_{i % 6}",
                "spatial_block_50km_id": f"blk50_{i % 4}",
                "dup_class": "same_site_date_conflicting_lab" if i == 5 else "unique_singleton",
                "ph_clean": 6.5 + (i % 10) * 0.15,
                "oc_pct_clean": 0.3 + (i % 8) * 0.08,
                "avail_n_kg_ha_clean": 180.0 + i * 2.0,
                "ec_ds_m_clean": 0.25 + (i % 5) * 0.1,
            })
        cand_a, meta_a = select_representative_candidates(rows, 20, seed=42)
        cand_b, _ = select_representative_candidates(rows, 20, seed=42)
        self.assertEqual(len(cand_a), 20)
        self.assertEqual([r["slusi_id"] for r in cand_a], [r["slusi_id"] for r in cand_b])
        # Strictly one row per location_group_id and conflicting row skipped when enough non-conflicting exist
        self.assertEqual(len({r["location_group_id"] for r in cand_a}), 20)
        self.assertNotIn("S_005", {r["slusi_id"] for r in cand_a})
        self.assertEqual(meta_a["seed"], 42)

        dist = compare_target_distributions(rows, cand_a, cols=("ph_clean", "oc_pct_clean"))
        self.assertIn("ph_clean", dist)
        self.assertIsNotNone(dist["ph_clean"]["candidate"]["median"])

    def test_shc_date_depth_and_wosis_method_segregation(self) -> None:
        # Cycle-consistent exact date allowed; off-cycle and missing rejected
        _, p_ok = parse_shc_sampling_date("2024-03-15", "2023-24")
        self.assertEqual(p_ok, "exact_day")
        _, p_mis = parse_shc_sampling_date("2021-05-01", "2023-24")
        self.assertEqual(p_mis, "cycle_mismatch")
        _, p_none = parse_shc_sampling_date(None, "2017-19")
        self.assertEqual(p_none, "missing")

        # Verify N total (WoSIS g/kg) vs N available (SHC kg/ha) strict separation in rules
        self.assertIn("NEVER pooled with WoSIS Total N", SOIL_CLEANING_RULES["shc_avail_n_kg_ha"]["method_note"])
        self.assertIn("NEVER equivalent to SOM", SOIL_CLEANING_RULES["shc_oc_pct"]["method_note"])


if __name__ == "__main__":
    unittest.main()
