"""Unit and data-cleaning tests for Phase 4 Step 2: India Soil Health Card integration."""

from __future__ import annotations

import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path

from app.core.shc_etl import (
    ML_SUITABILITY_ASSESSMENT,
    clean_nutrient_value,
    is_valid_india_coord,
    parse_shc_sample_date,
    pivot_village_csv,
)


class TestShcCleaningAndValidation(unittest.TestCase):
    def test_india_coordinate_validation(self):
        self.assertTrue(is_valid_india_coord(13.681742, 79.539880))  # Tirupati
        self.assertFalse(is_valid_india_coord(0.236656, 0.425565))  # Equator junk
        self.assertFalse(is_valid_india_coord(8.684196, 17.845518))  # Africa/Yemen placeholder
        self.assertFalse(is_valid_india_coord(79.5, 13.6))  # Swapped lat/lon
        self.assertFalse(is_valid_india_coord(None, 79.5))

    def test_nutrient_bounds_and_zero_placeholder_rejection(self):
        # Zeros in N/P/K/OC/micronutrients are rejected as portal placeholders
        val, reason = clean_nutrient_value("n_kg_ha", "0")
        self.assertIsNone(val)
        self.assertIn("non_positive", reason or "")

        # Extreme entry typo rejected
        val_big, reason_big = clean_nutrient_value("ph", "224020122311248871424.0")
        self.assertIsNone(val_big)
        self.assertIn("above_max", reason_big or "")

        # Zero EC is genuinely non-saline valid measurement; pH=7.3 is valid
        self.assertEqual(clean_nutrient_value("ec_ds_m", "0.0"), (0.0, None))
        self.assertEqual(clean_nutrient_value("ph", "7.3"), (7.3, None))
        self.assertEqual(clean_nutrient_value("p_kg_ha", "32.0"), (32.0, None))
        self.assertEqual(clean_nutrient_value("k_kg_ha", "147.0"), (147.0, None))

    def test_date_parsing(self):
        self.assertEqual(parse_shc_sample_date("5/26/23, 12:00 AM"), date(2023, 5, 26))
        self.assertEqual(parse_shc_sample_date("12/21/23, 12:00 AM"), date(2023, 12, 21))
        self.assertIsNone(parse_shc_sample_date("nan"))
        self.assertIsNone(parse_shc_sample_date(None))

    def test_village_csv_pivoting_preserves_counts_without_fake_gps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shc.csv"
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([
                    "id", "year", "state_name", "state_code", "district_name",
                    "district_code", "block_name", "block_code", "village_name",
                    "village_code", "nutrient_type", "nutrient_name", "nutrient_level", "value",
                ])
                w.writerow([1, "2024-25", "Andhra Pradesh", "28", "Chittoor", "503", "Nindra", "4776", "Agaram", "596363", "Macro", "Phosphorus", "Medium", "29"])
                w.writerow([2, "2024-25", "Andhra Pradesh", "28", "Chittoor", "503", "Nindra", "4776", "Agaram", "596363", "Macro", "Potassium", "High", "5"])
                w.writerow([3, "2024-25", "Andhra Pradesh", "28", "Chittoor", "503", "Nindra", "4776", "Agaram", "596363", "Macro", "Potassium", "Low", "6"])
                w.writerow([4, "2024-25", "Andhra Pradesh", "28", "Chittoor", "503", "Nindra", "4776", "Agaram", "596363", "Micro", "Zinc", "Deficient", "11"])

            rows, s_map, d_map, stats = pivot_village_csv(p)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r["p_medium"], 29)
            self.assertEqual(r["k_high"], 5)
            self.assertEqual(r["k_low"], 6)
            self.assertEqual(r["zn_deficient"], 11)
            self.assertIsNone(r["n_high"])  # Unmeasured stays None, never 0
            self.assertEqual(r["total_macro_samples"], 29)
            self.assertEqual(s_map["28"], "Andhra Pradesh")
            self.assertEqual(d_map[("28", "503")], "Chittoor")
            self.assertEqual(stats["pivoted_village_year_rows"], 1)

    def test_ml_pk_suitability_classification(self):
        self.assertIn("oc_pct", ML_SUITABILITY_ASSESSMENT["tier_1_spectrally_supported"])
        self.assertIn("p_kg_ha", ML_SUITABILITY_ASSESSMENT["tier_3_management_sensitive_auxiliary"])
        self.assertIn("k_kg_ha", ML_SUITABILITY_ASSESSMENT["tier_3_management_sensitive_auxiliary"])


if __name__ == "__main__":
    unittest.main()
