"""Automated verification tests for Phase 7 Step 5 — Formal Statistical Significance Testing,
Spatial Uncertainty Quantification, Geographic Robustness & Residual Analysis."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parents[1]
ROOT = API_DIR.parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

try:
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq  # noqa: F401
    import pyproj  # noqa: F401
    import scipy  # noqa: F401

    HAS_STATS_DEPS = True
except Exception:
    HAS_STATS_DEPS = False

STEP5_CHECKSUMS = ROOT / "AGRIFUSION_CONFIRMATORY_STEP5_CHECKSUMS.json"
DELIVERABLES_READY = HAS_STATS_DEPS and STEP5_CHECKSUMS.exists()
STEP4_DIR = ROOT / "services/api/model_development/phase7_step4_output"
STEP5_DIR = ROOT / "services/api/model_development/phase7_step5_output"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPhase7Step5UnitAlgorithms(unittest.TestCase):
    """Environment-agnostic unit tests using synthetic fixtures (zero confirmatory re-inference)."""

    def test_step5_scripts_contain_no_model_inference_or_training(self) -> None:
        forbidden_imports = {"torch", "xgboost"}
        forbidden_calls = {"fit", "fit_transform", "partial_fit", "predict", "backward", "load_model"}
        for rel in [
            "services/api/model_development/confirmatory_step5_historical_audit.py",
            "services/api/model_development/confirmatory_step5_statistics.py",
            "services/api/model_development/phase7_step5_charts.py",
            "services/api/model_development/phase7_step5_reports.py",
        ]:
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], forbidden_imports, f"{rel} imports {a.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden_imports, f"{rel} imports from {node.module}")
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, forbidden_calls, f"{rel} invokes forbidden {node.func.attr}")

    def test_holm_bonferroni_dual_synthetic_and_bounds(self) -> None:
        if not HAS_STATS_DEPS:
            self.skipTest("stats dependencies unavailable")
        from model_development.confirmatory_step5_statistics import (
            holm_bonferroni_independent_check,
            holm_bonferroni_primary,
        )

        p_vals = [0.01, 0.04, 0.03, 0.20]
        adj_a, rej_a, thr_a = holm_bonferroni_primary(p_vals, alpha=0.05)
        adj_b = holm_bonferroni_independent_check(p_vals, alpha=0.05)
        # Expected sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08->max=0.09, 0.20*1=0.20
        exp = [0.04, 0.09, 0.09, 0.20]
        for a, b, e in zip(adj_a, adj_b, exp):
            self.assertAlmostEqual(a, e, delta=1e-12)
            self.assertAlmostEqual(b, e, delta=1e-12)
            self.assertTrue(0.0 <= a <= 1.0)
        self.assertEqual(rej_a, [True, False, False, False])
        self.assertAlmostEqual(thr_a[0], 0.05 / 4, delta=1e-12)

        with self.assertRaises(ValueError):
            holm_bonferroni_primary([-0.01, 0.5])
        with self.assertRaises(ValueError):
            holm_bonferroni_primary([1.2, 0.5])

    def test_synthetic_block_bootstrap_multiplicity_pairing_and_undefined_r2(self) -> None:
        if not HAS_STATS_DEPS:
            self.skipTest("stats dependencies unavailable")
        from model_development.confirmatory_step5_statistics import (
            _compute_metrics_from_idx,
            run_spatial_block_bootstrap,
        )

        # Synthetic 3-block dataset where block B0 has constant y_true
        rows = []
        for b_id, vals in [("B0", [5.0, 5.0]), ("B1", [6.0, 7.0]), ("B2", [8.0, 9.0])]:
            for j, v in enumerate(vals):
                for mid, off in [("M_A", 0.1), ("M_B", 0.3)]:
                    rows.append({
                        "sample_uid": f"{b_id}_{j}",
                        "spatial_block_50km_id": b_id,
                        "model_id": mid,
                        "target_name": "ph_clean",
                        "y_true": v,
                        "y_pred": v + off,
                        "residual_pred_minus_true": off,
                        "abs_error": abs(off),
                        "sq_error": off ** 2,
                    })
        df = pd.DataFrame(rows)
        heads = [("M_A", "ph_clean"), ("M_B", "ph_clean")]
        ci1, d1, bi1, hd1, _ = run_spatial_block_bootstrap("S1", df, heads, n_replicates=100, seed=42)
        ci2, d2, _, _, _ = run_spatial_block_bootstrap("S2", df, heads, n_replicates=100, seed=42)
        # Deterministic seed reproducibility + identical block draws across models
        self.assertTrue(np.array_equal(d1, d2))
        self.assertTrue(np.allclose(ci1["ci_95_lower"], ci2["ci_95_lower"], equal_nan=True))
        # Verify repeated multiplicity draw [0, 0, 0] produces undefined R2 (NaN)
        hd = hd1[("M_A", "ph_clean")]
        blk_maes = np.array([0.1, 0.1, 0.1])
        res_const = _compute_metrics_from_idx(hd["yt"], hd["yp"], hd["res"], hd["ae"], hd["se"], blk_maes, np.array([0, 0, 0]), bi1)
        self.assertTrue(math.isnan(res_const["r2"]))
        # Verify block multiplicity weight matters: [0, 0, 2] gives 4 rows from B0 + 2 from B2
        res_mult = _compute_metrics_from_idx(hd["yt"], hd["yp"], hd["res"], hd["ae"], hd["se"], blk_maes, np.array([0, 0, 2]), bi1)
        self.assertAlmostEqual(res_mult["mae"], 0.1, delta=1e-12)
        # Negative R2 allowed on awful predictions
        bad_yp = np.full_like(hd["yt"], 100.0)
        bad_err = bad_yp - hd["yt"]
        res_neg = _compute_metrics_from_idx(hd["yt"], bad_yp, bad_err, np.abs(bad_err), bad_err ** 2, blk_maes, np.array([0, 1, 2]), bi1)
        self.assertLess(res_neg["r2"], -100.0)

    def test_synthetic_moran_no_self_edges_and_positive_clustering(self) -> None:
        if not HAS_STATS_DEPS:
            self.skipTest("stats dependencies unavailable")
        from model_development.confirmatory_step5_statistics import compute_morans_i_exact

        coords = np.array([[i * 1000.0, 0.0] for i in range(20)])
        vals = np.array([-2.0] * 10 + [2.0] * 10)
        m = compute_morans_i_exact(coords, vals, "knn_sym_rowstd", k=4, n_perm=199, seed=42)
        self.assertGreater(m["moran_i"], 0.5)
        self.assertLess(m["perm_p_two_sided"], 0.05)
        self.assertEqual(m["n_isolated"], 0)
        self.assertEqual(m["dup_coord_pairs"], 0)


@unittest.skipUnless(DELIVERABLES_READY, "Host Phase 7 Step 5 deliverables unavailable")
class TestPhase7Step5DeliverablesAndIntegrity(unittest.TestCase):
    """Comprehensive verification across all Step 1-5 artifacts & checksums."""

    def test_all_prior_and_step5_checksums_exact(self) -> None:
        specs = [
            ("AGRIFUSION_CONFIRMATORY_CHECKSUMS.json", 26),
            ("AGRIFUSION_CONFIRMATORY_EXTRACTION_CHECKSUMS.json", 44),
            ("AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json", 56),
            ("AGRIFUSION_CONFIRMATORY_STEP4_CHECKSUMS.json", 66),
            ("AGRIFUSION_FINAL_MODEL_CHECKSUMS.json", 37),
            ("AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json", 28),
            ("AGRIFUSION_CONFIRMATORY_STEP5_CHECKSUMS.json", None),
        ]
        for rel, exp_n in specs:
            doc = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            files_map = doc["files"]
            if exp_n is not None:
                self.assertEqual(len(files_map), exp_n, f"Count mismatch in {rel}")
            for fp_rel, meta in files_map.items():
                fp = ROOT / fp_rel
                self.assertTrue(fp.exists(), f"Missing {fp_rel} in {rel}")
                self.assertEqual(_sha256_file(fp), meta["sha256"], f"Checksum drift: {fp_rel}")

    def test_strict_rfc8259_json_on_all_step5_jsons(self) -> None:
        json_paths = [
            ROOT / "AGRIFUSION_STATISTICAL_EXECUTION_MANIFEST.json",
            ROOT / "AGRIFUSION_CONFIRMATORY_STEP5_ARTIFACT_MANIFEST.json",
            ROOT / "AGRIFUSION_CONFIRMATORY_STEP5_CHECKSUMS.json",
            STEP5_DIR / "tables/step4_metric_reproduction_check.json",
            STEP5_DIR / "tables/step5_statistics_summary.json",
            STEP5_DIR / "tables/ridge_negative_predictions_audit.json",
        ]
        for jp in json_paths:
            txt = jp.read_text(encoding="utf-8")
            def _reject_const(x):
                raise ValueError(f"Non-RFC-8259 token {x} in {jp.name}")
            json.loads(txt, parse_constant=_reject_const)

    def test_historical_ridge_correction_and_reproduction(self) -> None:
        corr = pd.read_csv(ROOT / "AGRIFUSION_CORRECTED_HISTORICAL_COMPARISON.csv")
        r_row = corr[corr["head_id"] == "S1_ridge_oc_pct_clean"].iloc[0]
        self.assertAlmostEqual(float(r_row["retro_test_mae_1500"]), 0.2617333881241847, delta=1e-12)
        audit_md = (ROOT / "AGRIFUSION_HISTORICAL_METRIC_CORRECTION_AUDIT.md").read_text(encoding="utf-8")
        self.assertIn("0.2617333881241847", audit_md)
        self.assertIn("0.271733", audit_md)

        repro = json.loads((STEP5_DIR / "tables/step4_metric_reproduction_check.json").read_text(encoding="utf-8"))
        self.assertTrue(repro["passed"])
        self.assertLessEqual(float(repro["max_abs_diff"]), 1e-12)

    def test_bootstrap_paired_holm_integrity_and_direction(self) -> None:
        ci_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BOOTSTRAP_CONFIDENCE_INTERVALS.csv")
        paired_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PAIRED_COMPARISONS.csv")
        holm_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_HOLM_ADJUSTED_RESULTS.csv")

        ca_mae = ci_df[(ci_df["cohort_id"] == "Cohort_A") & (ci_df["metric"] == "mae")]
        self.assertEqual(len(ca_mae), 10)
        self.assertTrue((ca_mae["n_blocks"] == 59).all())
        self.assertTrue((ca_mae["n_observations"] == 948).all())
        self.assertTrue((ca_mae["n_replicates_requested"] == 1000).all())
        self.assertTrue((ca_mae["ci_95_lower"] <= ca_mae["point_estimate"]).all())
        self.assertTrue((ca_mae["point_estimate"] <= ca_mae["ci_95_upper"]).all())

        # Direction sign: delta_mae == mae_a - mae_b
        self.assertTrue(np.allclose(
            paired_df["observed_delta_mae_a_minus_b"],
            paired_df["mae_a"] - paired_df["mae_b"],
            atol=1e-12,
        ))
        # Valid p-value bounds across ALL tests
        for pcol in ["raw_p_block_signflip_perm", "raw_p_bw_signflip_perm", "raw_p_centered_boot_studentized"]:
            self.assertTrue(((paired_df[pcol] >= 0.0) & (paired_df[pcol] <= 1.0)).all(), f"Bad range in {pcol}")
        self.assertTrue(((holm_df["holm_adjusted_p"] >= 0.0) & (holm_df["holm_adjusted_p"] <= 1.0)).all())
        self.assertTrue((holm_df["holm_adjusted_p"] >= holm_df["raw_p_signflip"] - 1e-12).all())
        self.assertLessEqual(float(holm_df["holm_dual_check_diff"].max()), 1e-12)

    def test_dominant_blocks_geographic_cohorts_and_temporal_alignment(self) -> None:
        blk_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BLOCK_INFLUENCE.csv")
        agg = blk_df[(blk_df["analysis_type"] == "aggregate_exclusion") & (blk_df["model_id"] == "S4_opt_xgboost_ph_clean") & (blk_df["target_name"] == "ph_clean")]
        rem_row = agg[agg["scenario_id"] == "Excl_All_Top3_Rem475"].iloc[0]
        self.assertEqual(int(rem_row["n_samples"]), 475)
        self.assertEqual(int(rem_row["n_blocks"]), 54)
        self.assertEqual(int(rem_row["omitted_n"]), 471)
        lobo = blk_df[(blk_df["analysis_type"] == "lobo_single_block") & (blk_df["model_id"] == "S4_opt_xgboost_ph_clean") & (blk_df["target_name"] == "ph_clean")]
        self.assertEqual(len(lobo), 57)

        temp_df = pd.read_csv(STEP5_DIR / "tables/temporal_paired_sensitivity_stats.csv")
        s4_634 = temp_df[(temp_df["subset_id"] == "NoDay0Sat_Land_634") & (temp_df["model_id"] == "S4_opt_xgboost_ph_clean")].iloc[0]
        self.assertEqual(int(s4_634["n_samples"]), 634)
        self.assertTrue(bool(s4_634["all_predictors_strictly_pre_day0"]))
        s4_946 = temp_df[(temp_df["subset_id"] == "Cohort_C_946") & (temp_df["model_id"] == "S4_opt_xgboost_ph_clean") & (temp_df["scenario_alt"] == "strict_shifted90_wx_pre_day0_sat")].iloc[0]
        self.assertFalse(bool(s4_946["all_predictors_strictly_pre_day0"]))

    def test_morans_i_and_charts_no_pii(self) -> None:
        mor = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MORANS_I_RESULTS.csv")
        mc = mor[(mor["cohort_id"] == "Cohort_C") & (~mor["is_supplementary"])]
        self.assertEqual(len(mc), 20)  # 10 sample-level + 10 block-level
        self.assertTrue(((mc["perm_p_two_sided"] >= 0.0) & (mc["perm_p_two_sided"] <= 1.0)).all())

        svgs = sorted((STEP5_DIR / "charts").glob("*.svg"))
        pngs = sorted((STEP5_DIR / "charts").glob("*.png"))
        self.assertEqual(len(svgs), 20)
        self.assertEqual(len(pngs), 20)
        for svg in svgs:
            self.assertNotIn("shc_slusi_gps", svg.read_text(encoding="utf-8"))

    def test_original_92_bundles_and_dashboard_untouched(self) -> None:
        reg = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").read_text(encoding="utf-8"))
        self.assertEqual(int(reg["model_inventory"]["total_saved_bundles"]), 92)
        self.assertEqual(int(reg["model_inventory"]["total_prediction_heads"]), 98)
        rp = pd.read_parquet(STEP4_DIR / "private/confirmatory_evaluated_residuals_primary.parquet")
        self.assertEqual(len(rp), 9480)
        # model_evaluation untouched by Step 5
        step5_t = STEP5_CHECKSUMS.stat().st_mtime
        self.assertLessEqual((ROOT / "model_evaluation/results/model_comparison.csv").stat().st_mtime, step5_t)


if __name__ == "__main__":
    unittest.main()
