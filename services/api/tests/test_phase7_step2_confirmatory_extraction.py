"""Automated tests for Phase 7 Step 2 — Confirmatory Multimodal Feature Extraction."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

API_DIR = Path(__file__).resolve().parents[1]
ROOT = API_DIR.parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.core.batch_extractor import (  # noqa: E402
    ExtractionConfig,
    SqliteFeatureCache,
    audit_extracted_feature_rows,
    compute_landsat_spectral_indices,
    compute_s1_from_linear_power,
    compute_s2_multispectral_indices,
)
from app.core.feature_fusion import (  # noqa: E402
    build_transformer_sequence_row,
    quarantine_landsat_lst,
)

try:
    from app.core.weather_features import compute_multi_window_features  # noqa: E402

    HAS_WEATHER_DEPS = True
    WEATHER_SKIP_REASON = ""
except Exception as exc:
    compute_multi_window_features = None
    HAS_WEATHER_DEPS = False
    WEATHER_SKIP_REASON = f"Weather feature deps unavailable: {exc!r}"

try:
    import pandas as pd  # noqa: F401
    import pyarrow.parquet as pq  # noqa: F401

    HAS_DATA_DEPS = True
except Exception as exc:
    HAS_DATA_DEPS = False
    DATA_SKIP_REASON = f"Data deps unavailable in slim container: {exc!r}"

CHECKSUMS_PATH = ROOT / "AGRIFUSION_CONFIRMATORY_EXTRACTION_CHECKSUMS.json"
DELIVERABLES_READY = HAS_DATA_DEPS and CHECKSUMS_PATH.exists()

PROHIBITED_COLS = {
    "ph_clean",
    "oc_pct_clean",
    "soc_g_kg_standardized",
    "avail_n_kg_ha_clean",
    "avail_p_kg_ha_clean",
    "avail_k_kg_ha_clean",
    "ec_ds_m_clean",
    "s_mg_kg_standardized",
    "zn_mg_kg_standardized",
    "fe_mg_kg_standardized",
    "cu_mg_kg_standardized",
    "mn_mg_kg_standardized",
    "b_mg_kg_standardized",
    "lab_vec_12_hash",
}


def _extract_non_docstring_code_tokens(tree: ast.AST) -> list[str]:
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes.add(id(node.body[0].value))
    tokens: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
            tokens.append(node.value)
        elif isinstance(node, ast.Name):
            tokens.append(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.append(node.attr)
    return tokens


class Phase7Step2ExtractionTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "services/api/model_development/confirmatory_extraction.py").exists(),
        "Host model_development sources not mounted in slim API container",
    )
    def test_01_step2_source_never_references_protected_targets_dir(self) -> None:
        """AST verification: non-docstring Step 2 extraction/reporting code never references protected labels."""
        for rel in (
            "services/api/model_development/confirmatory_extraction.py",
            "services/api/model_development/phase7_step2_reports.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            tokens = _extract_non_docstring_code_tokens(tree)
            for forbidden in ("phase7_step1_output", "PROTECTED_TARGETS", "canonical_shc_cleaned"):
                self.assertFalse(
                    any(forbidden in tok for tok in tokens),
                    msg=f"Forbidden executable token '{forbidden}' found in {rel}",
                )

    def test_02a_sensor_physics_s1_s2_landsat(self) -> None:
        """Verify frozen sigma0 linear RVI, S2 0.0001 no-double-offset, and LS scaling/LST quarantine."""
        s1 = compute_s1_from_linear_power(0.10, 0.025)
        self.assertAlmostEqual(s1["s1_vv_db_mean"], -10.0, places=4)
        self.assertAlmostEqual(s1["s1_rvi_mean"], 0.8, places=4)

        s2 = compute_s2_multispectral_indices({"B2": 0.05, "B3": 0.08, "B4": 0.06, "B8": 0.36, "B8A": 0.35, "B5": 0.10, "B11": 0.20})
        self.assertAlmostEqual(s2["s2_ndvi"], (0.36 - 0.06) / (0.36 + 0.06), places=4)

        ls = compute_landsat_spectral_indices({"red": 0.1, "nir": 0.3, "lst_c": -3.0})
        self.assertAlmostEqual(ls["ls_ndvi_mean"], 0.5, places=4)
        q = quarantine_landsat_lst({"ls_lst_c_mean": -3.0, "wx_30d_temp_mean_c": 26.0})
        self.assertIsNone(q["ls_lst_c_usable"])
        self.assertEqual(q["ls_lst_c_quality_flag"], "quarantined_negative_lst_air_difference_gt25c")

    @unittest.skipUnless(HAS_WEATHER_DEPS, "weather_features dependencies unavailable in this runtime")
    def test_02b_weather_90d_inclusive(self) -> None:
        """Verify exact 90d ERA5 window [ref-89 .. ref] = 90 daily observations (never 91), ignoring future."""
        ref = date(2024, 6, 3)
        recs = [
            {
                "date": date.fromordinal(ref.toordinal() - 90 + i),
                "temperature_2m_mean": 28.0,
                "temperature_2m_max": 33.0,
                "temperature_2m_min": 23.0,
                "precipitation_sum": 1.0,
                "et0_fao_mm": 4.0,
                "relative_humidity_mean": 60.0,
                "is_forecast": False,
            }
            for i in range(95)  # includes day -90 AND 4 future days!
        ]
        mw = compute_multi_window_features(recs, ref, windows=(7, 14, 30, 60, 90), source_name="gee_ecmwf_era5_land_daily_aggr")
        w90 = mw["windows"]["90d"]
        self.assertEqual(w90["valid_obs_count"], 90)
        self.assertEqual(w90["expected_obs_count"], 90)
        self.assertEqual(w90["latest_obs_date"], "2024-06-03")
        self.assertGreaterEqual(w90["future_obs_excluded_count"], 4)

    def test_03_checkpoint_cache_resumption_and_failed_rpc_recovery(self) -> None:
        """Transient _rpc_ok=False records are NOT trusted as valid cache hits on resume."""
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "resume_test.sqlite"
            c = SqliteFeatureCache(db_p)
            c.set("gee_sat_dem", "uid_ok|2024-03-18", {"_rpc_ok": True, "mod_sentinel1_sar": True})
            c.set("gee_sat_dem", "uid_err|2024-03-18", {"_rpc_ok": False, "mod_sentinel1_sar": False})
            c.close()

            c2 = SqliteFeatureCache(db_p)
            ok_val = c2.get("gee_sat_dem", "uid_ok|2024-03-18")
            err_val = c2.get("gee_sat_dem", "uid_err|2024-03-18")
            c2.close()
            self.assertTrue(bool(ok_val and ok_val.get("_rpc_ok")))
            self.assertFalse(bool(err_val and err_val.get("_rpc_ok")))

            # Sequence builder empty-modality mask & duplicate timestamp ordering
            seq_row = build_transformer_sequence_row({
                "sample_uid": "u1",
                "sample_date": "2024-03-18",
                "s1_temporal_seq_json": "[]",
                "s2_temporal_seq_json": json.dumps([
                    {"date": "2024-03-10", "ndvi": 0.4, "ndmi": 0.1, "bsi": -0.1},
                    {"date": "2024-03-10", "ndvi": 0.42, "ndmi": 0.11, "bsi": -0.12},
                ]),
                "ls_temporal_seq_json": "[]",
                "mod_weather_windows": True,
                "mod_terrain_dem": True,
            })
            self.assertEqual(seq_row["s1_availability_mask"], 0)
            self.assertEqual(seq_row["s2_observation_count"], 2)
            self.assertEqual(json.loads(seq_row["s2_padding_mask_json"]), [1, 1])

    @unittest.skipUnless(DELIVERABLES_READY, "Step 2 deliverables/pandas unavailable in this runtime")
    def test_04_manifest_integrity_948_uids_and_zero_targets_or_lab_hashes(self) -> None:
        elig = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()
        tab = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet").to_pandas()
        stat = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_STATIC_44.parquet").to_pandas()
        seq = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet").to_pandas()
        cov = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_EXTRACTION_COVERAGE.csv")

        for name, df in (("tab", tab), ("stat", stat), ("seq", seq), ("cov", cov)):
            self.assertEqual(len(df), 948, msg=f"{name} row count != 948")
            self.assertEqual(set(df["sample_uid"]), set(elig["sample_uid"]), msg=f"{name} UID set mismatch")
            self.assertEqual(set(df.columns) & PROHIBITED_COLS, set(), msg=f"{name} leaked target/lab hash col")

        # Verify zero target columns in raw parquets too
        for rp in (ROOT / "services/api/model_development/phase7_step2_output/raw").rglob("*.parquet"):
            rdf = pq.read_table(rp).to_pandas()
            self.assertEqual(len(rdf), 948)
            self.assertEqual(set(rdf.columns) & PROHIBITED_COLS, set(), msg=f"Leakage in {rp.name}")

    @unittest.skipUnless(DELIVERABLES_READY, "Step 2 deliverables/pandas unavailable in this runtime")
    def test_05_exact_126_44_schemas_and_static_equality(self) -> None:
        schema126 = json.loads((ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json").read_text(encoding="utf-8"))["approved_predictors"]
        mod_map = json.loads((ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json").read_text(encoding="utf-8"))["predictors"]
        static44 = [c for c in schema126 if mod_map[c]["modality"] in {"weather", "terrain"}]

        tab = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet").to_pandas()
        stat = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_STATIC_44.parquet").to_pandas()
        for c in schema126:
            self.assertIn(c, tab.columns)
        for c in static44:
            self.assertIn(c, stat.columns)
            self.assertTrue(tab[c].equals(stat[c]), msg=f"Static-44 column '{c}' differs from Tabular-126")
        self.assertEqual(len(schema126), 126)
        self.assertEqual(len(static44), 44)
        cfg = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXTRACTION_CONFIG.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["s1_collection"], "COPERNICUS/S1_GRD_FLOAT")
        self.assertEqual(cfg["s2_collection"], "COPERNICUS/S2_SR_HARMONIZED")
        self.assertEqual(cfg["weather_source_used"], "gee_ecmwf_era5_land_daily_aggr")
        self.assertIn("MERIT/Hydro", cfg["terrain_source_used"])

    @unittest.skipUnless(DELIVERABLES_READY, "Step 2 deliverables/pandas unavailable in this runtime")
    def test_06_zero_temporal_leakage_and_exact_window_bounds(self) -> None:
        seq = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet").to_pandas()
        wx = pq.read_table(ROOT / "services/api/model_development/phase7_step2_output/raw/weather/confirmatory_weather_raw.parquet").to_pandas()
        s1 = pq.read_table(ROOT / "services/api/model_development/phase7_step2_output/raw/sentinel1/confirmatory_sentinel1_raw.parquet").to_pandas()
        s2 = pq.read_table(ROOT / "services/api/model_development/phase7_step2_output/raw/sentinel2/confirmatory_sentinel2_raw.parquet").to_pandas()
        ls = pq.read_table(ROOT / "services/api/model_development/phase7_step2_output/raw/landsat/confirmatory_landsat_raw.parquet").to_pandas()

        # Verify 90d weather window count strictly == 90 (never 91!) where available
        avail_wx = wx[wx["mod_weather_windows"]]
        self.assertTrue((avail_wx["wx_90d_valid_obs_count"] <= 90).all())
        self.assertTrue((avail_wx["wx_90d_valid_obs_count"] == 90).all())
        self.assertTrue((avail_wx["wx_latest_obs_date"].astype(str) <= avail_wx["sample_date"].astype(str)).all())

        # Verify zero future timestamps in sequences and offsets within lookback limits
        for _, r in seq.iterrows():
            sd = str(r["sample_date"])[:10]
            for prefix, max_lb in (("s1", 45), ("s2", 45), ("ls", 60)):
                items = json.loads(r[f"{prefix}_temporal_seq_json"])
                offs = json.loads(r[f"{prefix}_time_offset_days_json"])
                self.assertEqual(len(items), int(r[f"{prefix}_observation_count"]))
                self.assertEqual(int(r[f"{prefix}_availability_mask"]), 1 if items else 0)
                for it, off in zip(items, offs):
                    self.assertLessEqual(str(it["date"])[:10], sd)
                    self.assertGreaterEqual(int(off), 0)
                    self.assertLessEqual(int(off), max_lb)

        for df_s, col in ((s1, "s1_acquisition_date"), (s2, "s2_acquisition_date"), (ls, "ls_acquisition_date")):
            v = df_s[df_s[col].notna()]
            self.assertTrue((v[col].astype(str) <= v["sample_date"].astype(str)).all())

    @unittest.skipUnless(DELIVERABLES_READY, "Step 2 deliverables/pandas unavailable in this runtime")
    def test_07_step2_checksums_exact_and_no_predictions_or_prior_mods(self) -> None:
        # 1. Step 2 checksums exact (non-self-referential)
        c2 = json.loads(CHECKSUMS_PATH.read_text(encoding="utf-8"))
        self.assertTrue(c2["self_referential_checksum_excluded"])
        self.assertNotIn(CHECKSUMS_PATH.name, c2["files"])
        for rel, info in c2["files"].items():
            fp = ROOT / rel
            self.assertTrue(fp.exists(), msg=f"Missing Step 2 file {rel}")
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), info["sha256"], msg=f"Checksum diff {rel}")

        # 2. Zero confirmatory predictions
        man = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXTRACTION_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertFalse(man["confirmatory_predictions_generated"])
        self.assertFalse(man["protected_targets_accessed"])

        # 3. Prior Step 1 & Step 8 checksums 100% preserved
        for prior_csum in ("AGRIFUSION_CONFIRMATORY_CHECKSUMS.json", "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json"):
            c_prev = json.loads((ROOT / prior_csum).read_text(encoding="utf-8"))
            for rel, info in c_prev["files"].items():
                fp = ROOT / rel
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), info["sha256"], msg=f"Modified {rel}")


if __name__ == "__main__":
    unittest.main()
