"""Unit and data-integrity tests for Phase 4 Step 1: ISRIC WoSIS India integration."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from app.core.wosis_etl import (
    PROPERTY_SPECS,
    parse_pg_value_array,
    parse_positional_uncertainty,
    run_wosis_cleaning,
    summarize_method,
)


class TestWosisParsingAndUncertainty(unittest.TestCase):
    def test_pg_array_parsing(self):
        self.assertEqual(parse_pg_value_array("{1.70,1.69,1.85}"), [1.7, 1.69, 1.85])
        self.assertEqual(parse_pg_value_array("{NULL}"), [])
        self.assertEqual(parse_pg_value_array(""), [])

    def test_positional_uncertainty_flags(self):
        lbl, mn, mx, unc = parse_positional_uncertainty("Circa 100 m")
        self.assertEqual((lbl, mn, mx, unc), ("Circa 100 m", 0, 100, False))

        lbl2, mn2, mx2, unc2 = parse_positional_uncertainty("1 km - 10 km")
        self.assertEqual((lbl2, mn2, mx2, unc2), ("1 km - 10 km", 1000, 10000, True))

        lbl3, mn3, mx3, unc3 = parse_positional_uncertainty("Over 10 km")
        self.assertEqual((lbl3, mn3, mx3, unc3), ("Over 10 km", 10000, None, True))

    def test_method_distinction_preserved(self):
        ph_h2o_1_25 = summarize_method(
            "phaq", '{"ratio = [ 1:2.5 ] solution = [ water [H2O] ]"}'
        )
        ph_h2o_1_1 = summarize_method(
            "phaq", '{"instrument = [ electrode ] ratio = [ 1:1 ] solution = [ water [H2O] ]"}'
        )
        clay_nodisp = summarize_method(
            "clay", '{"dispersion = [ no dispersion ] instrument = [ pipette ]"}'
        )
        clay_disp = summarize_method(
            "clay", '{"dispersion = [ Calgon ] instrument = [ pipette ]"}'
        )
        self.assertIn("1:2.5", ph_h2o_1_25)
        self.assertIn("1:1", ph_h2o_1_1)
        self.assertNotEqual(ph_h2o_1_25, ph_h2o_1_1)
        self.assertIn("no dispersion", clay_nodisp)
        self.assertNotEqual(clay_nodisp, clay_disp)


class TestWosisCleaningPipeline(unittest.TestCase):
    def test_filters_non_india_preserves_nulls_and_distinct_layer_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw"
            out = Path(tmp) / "clean"
            src.mkdir()

            # Write minimal sites
            with open(src / "wosis_india_sites.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(
                    ["site_id", "longitude", "latitude", "positional_uncertainty", "country_name", "region", "continent"]
                )
                w.writerow([101, 79.1, 13.5, "Circa 100 m", "India", "Southern Asia", "Asia"])
                w.writerow([102, 77.7, 13.1, "Over 10 km", "India", "Southern Asia", "Asia"])

            # Write profiles
            p_cols = [
                "profile_id", "profile_code", "dataset_code", "year", "month", "day",
                "site_id", "positional_uncertainty", "country_name", "region", "continent",
                "longitude", "latitude", "wrb_reference_soil_group_code", "wrb_reference_soil_group",
                "wrb_prefix_qualifiers", "wrb_suffix_qualifiers", "wrb_principal_qualifiers",
                "wrb_supplementary_qualifiers", "wrb_publication_year", "fao_major_group_code",
                "fao_major_group", "fao_soil_unit_code", "fao_soil_unit", "fao_publication_year",
                "usda_order_name", "usda_suborder", "usda_subgroup", "usda_great_group", "usda_publication_year",
            ]
            with open(src / "wosis_india_profiles.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(p_cols)
                w.writerow([1001, "IN-A", "WD-WISE", 2005, 6, 15, 101, "Circa 100 m", "India", "Southern Asia", "Asia", 79.1, 13.5, "LV", "Luvisols", "", "", "", "", 2015, "", "", "", "", "", "Alfisols", "", "", "", ""])
                w.writerow([1002, "IN-B", "US-NCSS", 1990, "", "", 102, "Over 10 km", "India", "Southern Asia", "Asia", 77.7, 13.1, "", "", "", "", "", "", "", "", "", "", "", "", "Vertisols", "", "", "", ""])

            obs_cols = [
                "profile_id", "layer_id", "profile_code", "layer_name", "upper_depth", "lower_depth",
                "organic_surface", "value", "method_options", "value_avg", "dataset_id",
                "country_name", "positional_uncertainty", "region", "continent", "date", "licence",
            ]
            # pH KCl file includes a non-India row that MUST be excluded
            with open(src / "wosis_india_ph_kcl.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(obs_cols)
                w.writerow([1001, 5001, "IN-A", "Ap", 0, 15, "false", "{5.4}", '{"ratio = [ 1:2.5 ] solution = [ Potassium chloride [KCl] ]"}', 5.4, "WD-WISE", "India", "Circa 100 m", "Southern Asia", "Asia", "2005-6-15", "CC BY 3.0"])
                w.writerow([9999, 99999, "BE-1", "Ap", 0, 15, "false", "{4.1}", '{"ratio = [ 1:1 ] solution = [ KCl ]"}', 4.1, "BE-VASPDB", "Belgium", "Circa 100 m", "Western Europe", "Europe", "1970-1-1", "CC BY-NC 3.0"])

            # Orgc file has two distinct layer_ids sharing same (profile_id, 0, 15) interval
            with open(src / "wosis_india_orgc.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(obs_cols)
                w.writerow([1002, 5002, "IN-B", "Ap", 0, 15, "false", "{8.2}", '{"reaction = [ wet oxidation K2Cr2O7 ]"}', 8.2, "US-NCSS", "India", "Over 10 km", "Southern Asia", "Asia", "1990-??-??", "US Public Domain"])
                w.writerow([1002, 5003, "IN-B", "", 0, 15, "false", "{7.9}", '{"sample pretreatment = [ sieved over 2 mm sieve ]"}', 7.9, "US-NCSS", "India", "Over 10 km", "Southern Asia", "Asia", "1990-??-??", "US Public Domain"])

            manifest = run_wosis_cleaning(src, out)
            self.assertEqual(manifest["cleaned_counts"]["sites"], 2)
            self.assertEqual(manifest["cleaned_counts"]["profiles"], 2)
            self.assertEqual(manifest["cleaned_counts"]["phkc"], 1)
            self.assertEqual(manifest["dropped_counts"]["phkc"]["non_india"], 1)
            self.assertEqual(manifest["cleaned_counts"]["orgc"], 2)
            self.assertEqual(manifest["cleaned_counts"]["ml_horizons"], 3)

            with open(out / "wosis_india_ml_horizons.csv", "r", encoding="utf-8") as fh:
                ml_rows = {int(r["wosis_layer_id"]): r for r in csv.DictReader(fh)}

            # Missing nitrogen must remain empty string (SQL NULL), NEVER "0"
            self.assertEqual(ml_rows[5001]["nitrogen_g_kg"], "")
            self.assertEqual(ml_rows[5001]["has_nitrogen"], "False")
            self.assertEqual(ml_rows[5001]["ml_spatial_eligible"], "True")

            # Uncertain >10km profile must be flagged ineligible, both layers preserved
            self.assertEqual(ml_rows[5002]["is_location_uncertain"], "True")
            self.assertEqual(ml_rows[5002]["ml_spatial_eligible"], "False")
            self.assertEqual(ml_rows[5002]["soc_g_kg"], "8.2")
            self.assertEqual(ml_rows[5003]["soc_g_kg"], "7.9")

    def test_real_cleaned_manifest_exists_and_is_complete(self):
        data_dir = Path(__file__).resolve().parents[1] / "data" / "wosis_india"
        self.assertTrue((data_dir / "wosis_india_ml_horizons.csv").exists())
        self.assertTrue((data_dir / "wosis_india_observations_clean.csv").exists())
        self.assertEqual(len(PROPERTY_SPECS), 22)


if __name__ == "__main__":
    unittest.main()
