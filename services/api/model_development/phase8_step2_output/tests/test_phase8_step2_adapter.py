"""Comprehensive isolated tests for Phase 8 Step 2 (`agrifusion_feature_adapter`).

Compatible with BOTH Python 3.14 (`pytest`) and Python 3.11 (`unittest`).
Zero model training, zero predictions, zero external API calls, zero DB writes,
zero access to protected `test` / `confirmatory` datasets or target columns.

NOTE: Synthetic inputs used in unit tests below are explicitly for deterministic
contract/logic testing only — scientific parity evidence comes strictly from
real cached/fresh dev outputs verified inside `phase8_step2_output/logs/`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1]  # phase8_step2_output
MODEL_DEV_DIR = OUT_DIR.parent
REPO_ROOT = MODEL_DEV_DIR.parents[2]
PKG_DIR = REPO_ROOT / "agrifusion_feature_adapter"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agrifusion_feature_adapter.cache import AdapterCache, build_cache_key, make_privacy_safe_location_hash  # noqa: E402
from agrifusion_feature_adapter.contracts import (  # noqa: E402
    PROHIBITED_PREDICTOR_COLUMNS,
    SchemaValidationError,
    load_frozen_feature_contract,
    separate_metadata_and_predictors,
    validate_predictor_columns,
)
from agrifusion_feature_adapter.missing_modality import MissingnessCategory, classify_modality_status  # noqa: E402
from agrifusion_feature_adapter.ood_diagnostics import evaluate_ood_sample, fit_dev_train_envelope  # noqa: E402
from agrifusion_feature_adapter.preprocessing_adapter import FirewallViolationError, no_fit_no_predict_firewall  # noqa: E402
from agrifusion_feature_adapter.satellite_adapters import (  # noqa: E402
    compute_landsat_spectral_indices,
    compute_s1_from_linear_power,
    compute_s2_multispectral_indices,
    quarantine_landsat_lst,
    scale_landsat_sr_dn,
    scale_landsat_st_dn_to_c,
    scale_landsat_st_qa_dn_to_k,
)
from agrifusion_feature_adapter.sequence_builder import (  # noqa: E402
    SENSOR_CAPS,
    build_transformer_sequence_row,
    pack_sequences,
)
from agrifusion_feature_adapter.terrain_adapter import (  # noqa: E402
    TerrainSourceMismatchError,
    build_terrain_10_features,
    compute_merit_twi,
)
from agrifusion_feature_adapter.validators import (  # noqa: E402
    AvailabilityStatus,
    ReferenceDateMode,
    validate_reference_date,
)
from agrifusion_feature_adapter.weather_adapter import (  # noqa: E402
    build_weather_34_features,
    era5_gee_day_to_record,
)


def _load_strict_json(path: Path):
    def _reject(val: str):
        raise ValueError(f"Non-RFC-8259 constant {val!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


class TestPhase8Step2Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = load_frozen_feature_contract()
        cls.approved_126 = cls.contract["approved_predictors_126"]
        cls.static_44 = cls.contract["approved_static_44"]
        cls.sat_82 = cls.contract["approved_satellite_82"]
        cls.modality_map = {f["feature_name"]: f["modality"] for f in cls.contract["features"]}

    def test_01_frozen_contract_counts_and_order(self) -> None:
        self.assertEqual(len(self.approved_126), 126)
        self.assertEqual(len(self.static_44), 44)
        self.assertEqual(len(self.sat_82), 82)
        self.assertEqual(len(set(self.approved_126)), 126)
        self.assertEqual(
            self.contract["counts"]["by_modality"],
            {"sentinel1": 24, "sentinel2": 33, "landsat": 25, "weather": 34, "terrain": 10},
        )
        validate_predictor_columns(self.approved_126, self.approved_126, enforce_exact_order=True)
        validate_predictor_columns(self.static_44, self.static_44, enforce_exact_order=True)

    def test_02_schema_validation_rejects_bad_inputs(self) -> None:
        with self.assertRaises(SchemaValidationError):
            validate_predictor_columns(self.static_44[::-1], self.static_44, enforce_exact_order=True)
        with self.assertRaises(SchemaValidationError):
            validate_predictor_columns(self.static_44 + [self.static_44[0]], self.static_44)
        with self.assertRaises(SchemaValidationError):
            validate_predictor_columns(self.static_44 + ["unexpected_col"], self.static_44)
        for bad_col in ("ph_clean", "oc_pct_clean", "latitude", "sample_uid", "lab_vec_12_hash"):
            with self.assertRaises(SchemaValidationError):
                validate_predictor_columns(self.static_44[:-1] + [bad_col], self.static_44)
        preds, meta = separate_metadata_and_predictors({"sample_uid": "x", "latitude": 16.5, "ter_elevation_m": 100.0}, ["ter_elevation_m"])
        self.assertEqual(list(preds.keys()), ["ter_elevation_m"])
        self.assertIn("latitude", meta)

    def test_03_sentinel1_backscatter_and_invalid_handling(self) -> None:
        # Synthetic unit fixture: vv=0.1 (-10 dB), vh=0.01 (-20 dB)
        r = compute_s1_from_linear_power(0.1, 0.01, prev_vv_lin=0.05, prev_vh_lin=0.01)
        self.assertAlmostEqual(r["s1_vv_db_mean"], -10.0, places=4)
        self.assertAlmostEqual(r["s1_vh_db_mean"], -20.0, places=4)
        self.assertAlmostEqual(r["s1_vv_vh_ratio_linear"], 10.0, places=4)
        self.assertAlmostEqual(r["s1_rvi_mean"], 4.0 * 0.01 / 0.11, places=4)
        self.assertAlmostEqual(r["s1_delta_vh_db"], 0.0, places=4)
        self.assertIsNone(compute_s1_from_linear_power(-1.0, 0.01)["s1_vv_db_mean"])
        self.assertIsNone(compute_s1_from_linear_power(0.0, 0.01)["s1_vv_db_mean"])

    def test_04_sentinel2_reflectance_scaling_and_indices(self) -> None:
        # Synthetic unit fixture (already harmonized reflectance, NO extra offset)
        b = {"B2": 0.05, "B3": 0.08, "B4": 0.06, "B5": 0.12, "B6": 0.25, "B7": 0.30, "B8": 0.40, "B8A": 0.42, "B11": 0.20, "B12": 0.10}
        out = compute_s2_multispectral_indices(b)
        self.assertAlmostEqual(out["s2_ndvi"], (0.40 - 0.06) / (0.40 + 0.06), places=4)
        self.assertAlmostEqual(out["s2_ndmi"], (0.40 - 0.20) / (0.40 + 0.20), places=4)
        self.assertAlmostEqual(out["s2_ndre1"], (0.42 - 0.12) / (0.42 + 0.12), places=4)
        # Out-of-range SR rejected cleanly
        self.assertIsNone(compute_s2_multispectral_indices({"B2": -0.5, "B8": 2.5, "B4": 0.1})["s2_ndvi"])

    def test_05_landsat_scaling_and_thermal_quarantine(self) -> None:
        self.assertAlmostEqual(scale_landsat_sr_dn(10000), 0.075, places=6)
        self.assertAlmostEqual(scale_landsat_st_dn_to_c(45000), 45000 * 0.00341802 + 149.0 - 273.15, places=4)
        self.assertAlmostEqual(scale_landsat_st_qa_dn_to_k(250), 2.5, places=4)
        # Warm-season negative LST cloud leak MUST be quarantined
        q = quarantine_landsat_lst(-3.5, 32.0)
        self.assertIsNone(q["ls_lst_c_usable"])
        self.assertIn("quarantined", q["ls_lst_c_quality_flag"])
        # Normal warm LST preserved
        q_ok = quarantine_landsat_lst(31.2, 30.0)
        self.assertEqual(q_ok["ls_lst_c_usable"], 31.2)
        # Missing thermal does not fail optical
        opt_only = compute_landsat_spectral_indices({"blue": 0.04, "green": 0.07, "red": 0.05, "nir": 0.35, "swir1": 0.18, "swir2": 0.10, "lst_c": None, "st_qa_k": None})
        self.assertIsNotNone(opt_only["ls_ndvi_mean"])
        self.assertIsNone(opt_only["ls_lst_c_mean"])

    def test_06_weather_units_windows_and_cutoff(self) -> None:
        # Synthetic ERA5-Land daily row conversion
        rec = era5_gee_day_to_record({
            "d": "2024-05-01",
            "temperature_2m": 303.15,
            "temperature_2m_max": 310.15,
            "temperature_2m_min": 297.15,
            "dewpoint_temperature_2m": 293.15,
            "total_precipitation_sum": 0.005,
            "surface_solar_radiation_downwards_sum": 22_000_000.0,
            "surface_net_solar_radiation_sum": 17_000_000.0,
            "surface_net_thermal_radiation_sum": -5_000_000.0,
            "u_component_of_wind_10m": 3.0,
            "v_component_of_wind_10m": 4.0,
            "surface_pressure": 100500.0,
            "soil_temperature_level_1": 304.15,
            "volumetric_soil_water_layer_1": 0.25,
            "volumetric_soil_water_layer_2": 0.28,
            "volumetric_soil_water_layer_3": 0.31,
        })
        self.assertAlmostEqual(rec["temperature_2m_mean"], 30.0, places=3)
        self.assertAlmostEqual(rec["precipitation_sum"], 5.0, places=3)
        self.assertAlmostEqual(rec["shortwave_radiation_sum"], 22.0, places=3)
        self.assertAlmostEqual(rec["wind_speed_10m_max"], 18.0, places=3)
        self.assertGreater(rec["et0_fao_mm"], 0.0)

        # Future observations & forecasts MUST be excluded
        base_d = date(2024, 5, 10)
        rows = [{**rec, "date": (base_d - timedelta(days=k)).isoformat()} for k in range(95)]
        rows.append({**rec, "date": (base_d + timedelta(days=1)).isoformat(), "temperature_2m_mean": 99.0})
        rows.append({**rec, "date": base_d.isoformat(), "is_forecast": True, "temperature_2m_mean": 99.0})
        out = build_weather_34_features(rows, base_d, mode=ReferenceDateMode.LEGACY_RESEARCH)
        self.assertEqual(len(out["predictors"]), 34)
        self.assertAlmostEqual(out["predictors"]["wx_30d_temp_mean_c"], 30.0, places=3)
        self.assertGreaterEqual(out["metadata"]["wx_future_obs_excluded_count"], 2)

        # Operational lag check
        lag_res = validate_reference_date(date(2026, 12, 18), mode=ReferenceDateMode.OPERATIONAL_STRICT, today=date(2026, 12, 19))
        self.assertEqual(lag_res["status"], AvailabilityStatus.WEATHER_NOT_AVAILABLE.value)

    def test_07_terrain_merit_twi_and_d8_refusal(self) -> None:
        twi, fb = compute_merit_twi(0.081, 2.0)
        self.assertFalse(fb)
        self.assertIsNotNone(twi)
        twi_fb, fb2 = compute_merit_twi(None, 0.0)
        self.assertTrue(fb2)
        self.assertAlmostEqual(twi_fb, round(math.log((0.0081 * 1e6 / 90.0) / 0.005), 2), places=2)
        with self.assertRaises(TerrainSourceMismatchError):
            build_terrain_10_features({"elev": 100.0}, twi_source="local_d8_3km_proxy")

    def test_08_temporal_sequences_truncation_mask_and_future_block(self) -> None:
        # 40 S2 steps -> must truncate to most recent 32, oldest->newest
        ref_d = date(2024, 6, 1)
        s2_seq = [{"date": (ref_d - timedelta(days=39 - i)).isoformat(), "ndvi": 0.2 + i * 0.01, "ndmi": 0.1, "bsi": -0.1} for i in range(40)]
        ls_seq = [{"date": (ref_d - timedelta(days=5)).isoformat(), "lst_c": -12.0, "ndvi": 0.45}]
        seq_row = build_transformer_sequence_row(reference_date=ref_d.isoformat(), s1_seq_raw=[], s2_seq_raw=s2_seq, ls_seq_raw=ls_seq)
        packed = pack_sequences([seq_row], caps=SENSOR_CAPS, enforce_cutoff_check=True)
        self.assertEqual(int(packed.lengths_raw["s2"][0]), 40)
        self.assertEqual(int(packed.lengths_post_cap["s2"][0]), 32)
        self.assertEqual(int(packed.truncated_counts["s2"]), 1)
        # Oldest retained offset == 31, newest == 0
        self.assertAlmostEqual(float(packed.time_offsets["s2"][0, 0]), 31.0, places=4)
        self.assertAlmostEqual(float(packed.time_offsets["s2"][0, 31]), 0.0, places=4)
        # Self-contained Landsat thermal mask: lst_c=-12.0 masked invalid while NDVI retained
        self.assertEqual(packed.ls_qa_masked_items, 1)
        self.assertEqual(float(packed.channel_mask["ls"][0, 0, 0]), 0.0)
        self.assertEqual(float(packed.channel_mask["ls"][0, 0, 1]), 1.0)
        # Future observation MUST raise AssertionError
        with self.assertRaises(AssertionError):
            build_transformer_sequence_row(reference_date="2024-06-01", s1_seq_raw=[{"date": "2024-06-02", "vv_db": -10, "vh_db": -16, "rvi": 0.5}], s2_seq_raw=[], ls_seq_raw=[])

    def test_09_missing_modality_and_ood_and_firewall(self) -> None:
        mm = classify_modality_status(s1_count=0, s2_count=0, s2_raw_overpasses=6, ls_count=0, wx_days_90d=0, ter_available=False)
        self.assertFalse(mm["auto_fallback_performed"])
        cats = {f["category"] for f in mm["flags"]}
        self.assertIn(MissingnessCategory.VALID_SCIENTIFIC_MISSINGNESS.value, cats)
        self.assertIn(MissingnessCategory.UNSUPPORTED_MODEL_INPUT.value, cats)
        self.assertIn(MissingnessCategory.EXTRAPOLATION_RISK.value, cats)

        # Firewall blocks fit()
        from sklearn.preprocessing import StandardScaler
        with no_fit_no_predict_firewall():
            with self.assertRaises(FirewallViolationError):
                StandardScaler().fit(np.zeros((3, 2)))

        # OOD rejects non-train splits & never outputs calibrated confidence %
        bad_df = pd.DataFrame({"primary_split": ["test"], "ter_elevation_m": [100.0]})
        with self.assertRaises(ValueError):
            fit_dev_train_envelope(bad_df, ["ter_elevation_m"], {"ter_elevation_m": "terrain"})
        ok_df = pd.DataFrame({"primary_split": ["train", "train"], "ter_elevation_m": [100.0, 200.0]})
        env = fit_dev_train_envelope(ok_df, ["ter_elevation_m"], {"ter_elevation_m": "terrain"})
        ev = evaluate_ood_sample({"ter_elevation_m": 1500.0}, env)
        self.assertTrue(ev["is_ood_flagged"])
        self.assertIsNone(ev["calibrated_confidence_pct"])

    def test_10_cache_privacy_and_strict_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = AdapterCache(Path(td) / "t.sqlite")
            lh = make_privacy_safe_location_hash(16.512345, 80.648123)
            self.assertNotIn("16.5", lh)
            ck = build_cache_key(
                source_dataset_id="s", extraction_config_hash="c", reference_date="2024-05-01",
                spatial_sampling_spec="sp", processing_method="pm", location_hash=lh,
            )
            c.put("ns", ck, {"val": 1.25})
            self.assertEqual(c.get("ns", ck), {"val": 1.25})
            c.close()

        for jf in sorted(OUT_DIR.rglob("*.json")):
            if "cache_private" in jf.parts:
                continue
            _load_strict_json(jf)

    def test_11_verified_parity_outputs_and_no_private_leaks(self) -> None:
        ps = _load_strict_json(OUT_DIR / "logs" / "parity_summary.json")
        fs = _load_strict_json(OUT_DIR / "logs" / "fresh_extraction_summary.json")
        self.assertEqual(ps["level2_cached_status_counts"], {"CACHED_NUMERICAL_PARITY": 126})
        self.assertEqual(fs["fresh_status_counts_126"], {"FRESH_EXTRACTION_PARITY": 126})
        self.assertEqual(fs["cumulative_locations_verified"], 20)
        self.assertFalse(ps["targets_accessed"])
        self.assertFalse(ps["test_or_confirmatory_accessed"])
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_ADAPTER_TABULAR_126_PARITY.csv")), 126)
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_ADAPTER_STATIC_44_PARITY.csv")), 44)
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_ADAPTER_PREPROCESSING_PARITY.csv")), 8)
        self.assertEqual(len(pd.read_csv(OUT_DIR / "AGRIFUSION_ADAPTER_UPDATED_DEPLOYMENT_GATES.csv")), 15)

        # Privacy check across public MD/CSV/JSON files (exclude cache_private/)
        uid_re = re.compile(r"shc_slusi_gps:\S+")
        gps_re = re.compile(r"\b(?:[6-9]|[1-3]\d)\.\d{5,}\s*,\s*(?:[6-9]\d)\.\d{5,}\b")
        for p in sorted(OUT_DIR.rglob("*")):
            if not p.is_file() or "cache_private" in p.parts or p.suffix not in {".md", ".csv", ".json"}:
                continue
            txt = p.read_text(encoding="utf-8")
            self.assertIsNone(uid_re.search(txt), f"sample_uid leak in {p.name}")
            self.assertIsNone(gps_re.search(txt), f"raw GPS leak in {p.name}")

    def test_12_ast_safety_no_training_inference_redis_or_db_writes(self) -> None:
        forbidden_imports = {"redis", "celery", "sqlalchemy", "psycopg", "psycopg2", "fastapi", "xgboost", "torch"}
        forbidden_sql = re.compile(r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|ALTER\s+TABLE)\b", re.I)
        py_files = list(PKG_DIR.glob("*.py")) + sorted(MODEL_DEV_DIR.glob("phase8_step2_*.py"))
        for pf in py_files:
            src = pf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        root_pkg = a.name.split(".")[0]
                        if pf.name == "phase8_step2_tabular_prep_py311.py" and root_pkg == "xgboost":
                            continue  # Version query only (no XGBRegressor/predict/fit)
                        self.assertNotIn(root_pkg, forbidden_imports, f"Forbidden import {root_pkg} in {pf.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0]
                    if pf.name == "phase8_step2_tabular_prep_py311.py" and root_pkg == "xgboost":
                        continue
                    self.assertNotIn(root_pkg, forbidden_imports, f"Forbidden import {root_pkg} in {pf.name}")
            # SQL check ignores AdapterCache's isolated SQLite table creation/upsert
            if pf.name != "cache.py":
                self.assertIsNone(forbidden_sql.search(src), f"Forbidden SQL write in {pf.name}")

    def test_13_phase8_step1_checksums_still_intact(self) -> None:
        cs_path = MODEL_DEV_DIR / "phase8_step1_output" / "AGRIFUSION_PHASE_8_STEP_1_CHECKSUMS.json"
        cs = _load_strict_json(cs_path)
        for rel, exp in cs["files"].items():
            fp = cs_path.parent / rel
            self.assertTrue(fp.is_file(), f"Missing Step 1 artifact: {rel}")
            got = hashlib.sha256(fp.read_bytes()).hexdigest()
            self.assertEqual(got, exp, f"Step 1 checksum broken: {rel}")


if __name__ == "__main__":
    unittest.main()
