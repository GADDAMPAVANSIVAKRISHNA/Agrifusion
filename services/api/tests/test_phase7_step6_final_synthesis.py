"""Phase 7 Step 6 — Comprehensive Verification Tests for Final Synthesis & Dashboard v2.

Container-safe: skips cleanly inside slim `openfarm-api` container when host ML/Streamlit deps are absent.
"""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

ROOT = Path(r"C:\OpenFarm\OpenFarm")
CONSOLIDATED_JSON = ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json"
CONSOLIDATED_CSV = ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv"
PROVENANCE_JSON = ROOT / "AGRIFUSION_DASHBOARD_DATA_PROVENANCE.json"
PDF_PATH = ROOT / "AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf"
APP_V2 = ROOT / "model_evaluation" / "app_v2.py"
APP_V1 = ROOT / "model_evaluation" / "app.py"
STEP6_OUT = ROOT / "services" / "api" / "model_development" / "phase7_step6_output"

try:
    import pandas as pd  # type: ignore
    HAS_PANDAS = True
except Exception:
    pd = None  # type: ignore
    HAS_PANDAS = False

try:
    from streamlit.testing.v1 import AppTest  # type: ignore
    HAS_STREAMLIT = True
except Exception:
    AppTest = None  # type: ignore
    HAS_STREAMLIT = False


class TestPhase7Step6StaticAndAST(unittest.TestCase):
    def test_01_ast_no_inference_or_training_imports(self) -> None:
        if not ROOT.exists():
            self.skipTest("Host project root unavailable in container")
        scripts = [
            ROOT / "services" / "api" / "model_development" / "phase7_step6_data_builder.py",
            ROOT / "services" / "api" / "model_development" / "phase7_step6_diagrams.py",
            ROOT / "services" / "api" / "model_development" / "phase7_step6_charts.py",
            ROOT / "services" / "api" / "model_development" / "phase7_step6_reports.py",
            APP_V2,
        ]
        forbidden = {"torch", "xgboost", "sklearn", "lightgbm", "catboost"}
        for sp in scripts:
            tree = ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"Forbidden import {top} in {sp.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"Forbidden import-from {top} in {sp.name}")

    def test_02_original_app_v1_and_launcher_preserved(self) -> None:
        if not ROOT.exists():
            self.skipTest("Host project root unavailable in container")
        self.assertTrue(APP_V1.exists())
        self.assertTrue(APP_V2.exists())
        self.assertTrue((ROOT / "start_model_performance_dashboard.ps1").exists())
        self.assertTrue((ROOT / "PHASE_7_STEP_5_VERIFICATION_ADDENDUM.md").exists())


class TestPhase7Step6DataAndReports(unittest.TestCase):
    @unittest.skipUnless(HAS_PANDAS and ROOT.exists(), "Requires host Python with pandas")
    def test_03_prior_checksum_gates_and_rfc8259_json(self) -> None:
        raw = CONSOLIDATED_JSON.read_text(encoding="utf-8")
        # Strict RFC-8259 parse rejecting NaN/Infinity
        def _reject_const(x: str) -> None:
            raise ValueError(f"Non-RFC8259 constant detected: {x}")
        d = json.loads(raw, parse_constant=_reject_const)
        self.assertEqual(len(d["prior_checksum_gates"]), 8)
        for k, v in d["prior_checksum_gates"].items():
            self.assertTrue(v["passed"], f"Checksum gate failed: {k}")
        self.assertEqual(d["governance"]["step4_prediction_count_primary"], 9480)
        self.assertEqual(d["governance"]["step4_prediction_count_all_scenarios"], 33180)
        self.assertAlmostEqual(
            d["governance"]["authoritative_ridge_retrospective_test_mae"],
            0.2617333881241847,
            places=15,
        )
        self.assertFalse(d["governance"]["temporal_sensitivity_p_values_adjusted"])
        self.assertEqual(d["governance"]["production_deployed_custom_models"], 0)
        self.assertEqual(d["inventory"]["total_saved_bundles"], 92)
        self.assertEqual(d["inventory"]["total_prediction_heads"], 98)

    @unittest.skipUnless(HAS_PANDAS and ROOT.exists(), "Requires host Python with pandas")
    def test_04_privacy_no_gps_or_sample_uids(self) -> None:
        low_json = CONSOLIDATED_JSON.read_text(encoding="utf-8").lower()
        for tok in ('"sample_uid"', '"latitude"', '"longitude"', '"gps_lat"', '"gps_lon"'):
            self.assertNotIn(tok, low_json, f"Private key {tok} leaked into consolidated JSON!")
        df = pd.read_csv(CONSOLIDATED_CSV)
        for bad_c in ("sample_uid", "lat", "lon", "latitude", "longitude", "gps_lat", "gps_lon"):
            self.assertNotIn(bad_c, [c.lower() for c in df.columns])

    @unittest.skipUnless(HAS_PANDAS and ROOT.exists(), "Requires host Python with pandas")
    def test_05_exact_ph_oc_point_estimates_and_negative_r2_unclipped(self) -> None:
        d = json.loads(CONSOLIDATED_JSON.read_text(encoding="utf-8"))
        prim = pd.DataFrame(d["confirmatory_primary_cohort_a"])
        expected_ph = {
            "S4_opt_xgboost_ph_clean": (0.543347, 0.678868, 0.601907),
            "S7_M05": (0.552206, 0.718849, 0.553637),
            "S6_D01_ph_clean": (0.561949, 0.724086, 0.547109),
            "S6_D05_moddrop15_ph_clean": (0.567045, 0.724027, 0.547182),
            "S7_M03": (0.618444, 0.795965, 0.452730),
        }
        expected_oc = {
            "S7_M05": (0.294027, 0.542173, 0.164203),
            "S6_D01_oc_pct_clean": (0.298750, 0.530255, 0.200545),
            "S7_M03": (0.302750, 0.524030, 0.219204),
            "S1_ridge_oc_pct_clean": (0.324984, 0.564542, 0.093814),
            "S5_A10_random_forest_oc_pct_clean": (0.330880, 0.562619, 0.099977),
        }
        for mid, (mae, rmse, r2) in expected_ph.items():
            r = prim[(prim["target_name"] == "ph_clean") & (prim["model_id"] == mid)].iloc[0]
            self.assertAlmostEqual(float(r["mae"]), mae, places=5)
            self.assertAlmostEqual(float(r["rmse"]), rmse, places=5)
            self.assertAlmostEqual(float(r["r2"]), r2, places=5)
        for mid, (mae, rmse, r2) in expected_oc.items():
            r = prim[(prim["target_name"] == "oc_pct_clean") & (prim["model_id"] == mid)].iloc[0]
            self.assertAlmostEqual(float(r["mae"]), mae, places=5)
            self.assertAlmostEqual(float(r["rmse"]), rmse, places=5)
            self.assertAlmostEqual(float(r["r2"]), r2, places=5)

        # Negative R² 95% CI lower bounds must remain unclipped for OC models
        boot = pd.DataFrame(d["bootstrap_ci_1000"])
        oc_r2 = boot[(boot["cohort_id"] == "Cohort_A") & (boot["target_name"] == "oc_pct_clean") & (boot["metric"] == "r2")]
        self.assertEqual(len(oc_r2), 5)
        self.assertTrue((oc_r2["ci_95_lower"] < 0.0).all())
        self.assertTrue((oc_r2["ci_95_upper"] > 0.0).all())

    @unittest.skipUnless(HAS_PANDAS and ROOT.exists(), "Requires host Python with pandas")
    def test_06_holm_decisions_and_no_fabricated_classification(self) -> None:
        d = json.loads(CONSOLIDATED_JSON.read_text(encoding="utf-8"))
        holm = pd.DataFrame(d["holm_adjusted_results"])
        ca = holm[holm["cohort_id"] == "Cohort_A"]
        pri = ca[ca["holm_family"] == "Primary_Pooled4"]
        sec = ca[ca["holm_family"] == "Secondary_Pooled4"]
        exp = ca[ca["holm_family"] == "Exploratory_Separate5"]
        self.assertEqual(len(pri), 4)
        self.assertEqual(int(pri["reject_null_alpha_0_05"].sum()), 0)
        self.assertEqual(len(sec), 4)
        self.assertEqual(int(sec["reject_null_alpha_0_05"].sum()), 0)
        self.assertEqual(len(exp), 5)
        self.assertEqual(int(exp["reject_null_alpha_0_05"].sum()), 1)
        e4 = exp[exp["comp_id"] == "E4"].iloc[0]
        self.assertAlmostEqual(float(e4["holm_adjusted_p"]), 0.012999, places=5)
        self.assertAlmostEqual(float(e4["holm_adjusted_p_bw_perm"]), 0.191981, places=5)

        cls_df = pd.DataFrame(d["classification_and_deferred_tasks"])
        self.assertTrue((cls_df["status"] == "Not Evaluated").all())
        for mcol in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"):
            if mcol in cls_df.columns:
                self.assertTrue(cls_df[mcol].isna().all())

        # Retro comparison Ridge MAE exact check
        comp98 = pd.DataFrame(d["retrospective_98_head_comparison"])
        ridge_val = float(comp98[comp98["model_id"] == "S1_ridge_oc_pct_clean"]["retrospective_test_mae"].iloc[0])
        self.assertAlmostEqual(ridge_val, 0.2617333881241847, places=15)

    @unittest.skipUnless(ROOT.exists(), "Host project root unavailable in container")
    def test_07_diagrams_charts_pdf_and_reports_exist(self) -> None:
        self.assertTrue(PDF_PATH.exists() and PDF_PATH.stat().st_size > 20_000)
        diags_png = list((STEP6_OUT / "diagrams").glob("*.png"))
        diags_svg = list((STEP6_OUT / "diagrams").glob("*.svg"))
        charts_png = list((STEP6_OUT / "charts").glob("*.png"))
        charts_svg = list((STEP6_OUT / "charts").glob("*.svg"))
        self.assertEqual(len(diags_png), 3)
        self.assertEqual(len(diags_svg), 3)
        self.assertEqual(len(charts_png), 8)
        self.assertEqual(len(charts_svg), 8)
        required_md = [
            "PHASE_7_STEP_6_FINAL_SYNTHESIS_REPORT.md",
            "PHASE_7_FINAL_COMPLETION_REPORT.md",
            "PHASE_7_STEP_5_VERIFICATION_ADDENDUM.md",
            "AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.md",
            "AGRIFUSION_FINAL_STATISTICAL_FINDINGS.md",
            "AGRIFUSION_FINAL_GEOGRAPHIC_ROBUSTNESS_REPORT.md",
            "AGRIFUSION_FINAL_MULTITASK_ARCHITECTURE_REPORT.md",
            "AGRIFUSION_FINAL_RESEARCH_LIMITATIONS.md",
            "AGRIFUSION_FINAL_RESEARCH_CONCLUSIONS.md",
            "AGRIFUSION_RESEARCH_PAPER_READY_RESULTS.md",
            "AGRIFUSION_GUIDE_DEMONSTRATION_SCRIPT.md",
            "AGRIFUSION_FINAL_VIVA_QUESTIONS_AND_ANSWERS.md",
            "AGRIFUSION_DASHBOARD_USER_GUIDE.md",
            "AGRIFUSION_DASHBOARD_INTEGRATION_REPORT.md",
            "AGRIFUSION_PHASE_8_DEPLOYMENT_READINESS_HANDOVER.md",
        ]
        for fn in required_md:
            p = ROOT / fn
            self.assertTrue(p.exists() and p.stat().st_size > 500, f"Missing or empty report: {fn}")

    @unittest.skipUnless(HAS_STREAMLIT and ROOT.exists(), "Requires host Python with streamlit")
    def test_08_streamlit_v2_apptest_all_pages_and_filters(self) -> None:
        at = AppTest.from_file(str(APP_V2), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"Overview exception: {at.exception}")
        self.assertGreaterEqual(len(at.sidebar.radio), 1)
        pages = list(at.sidebar.radio[0].options)
        self.assertEqual(len(pages), 9)

        for pg in pages:
            at.sidebar.radio[0].set_value(pg).run()
            self.assertFalse(at.exception, f"Exception on v2 page '{pg}': {at.exception}")

            if pg == "Overview":
                txt = " ".join(str(getattr(x, "value", "")) for x in [*at.info, *at.markdown]).lower()
                self.assertIn("permanently evaluated", txt)
                self.assertIn("948", txt)

            if pg == "Model Performance":
                # Test switching target to OC and weighting to equal_block_weighted
                sb = at.selectbox
                self.assertGreaterEqual(len(sb), 4)
                sb[1].set_value("oc_pct_clean").run()
                self.assertFalse(at.exception)

            if pg == "Research Documentation":
                # Ensure no private raw file names appear in download button labels
                btn_labels = " ".join(str(getattr(b, "label", "")).lower() for b in at.button)
                self.assertNotIn("raw laboratory", btn_labels)
                self.assertNotIn("residual parquet", btn_labels)


if __name__ == "__main__":
    unittest.main()
