"""Automated verification tests for Phase 7 Step 4 — Frozen-Model Independent Geographical
Confirmatory Evaluation and Genuine Regression Performance Measurement."""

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

    HAS_DATA_DEPS = True
except Exception:
    HAS_DATA_DEPS = False

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    import joblib
    import xgboost  # noqa: F401

    HAS_TABULAR_DEPS = True
except Exception:
    HAS_TABULAR_DEPS = False

STEP4_CHECKSUMS = ROOT / "AGRIFUSION_CONFIRMATORY_STEP4_CHECKSUMS.json"
DELIVERABLES_READY = HAS_DATA_DEPS and STEP4_CHECKSUMS.exists()
STEP4_DIR = ROOT / "services/api/model_development/phase7_step4_output"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPhase7Step4UnitFormulas(unittest.TestCase):
    """Environment-agnostic unit tests that ALWAYS run (both host & API container)."""

    def test_stage_a_ast_never_references_protected_targets(self) -> None:
        """Stage A inference scripts must never reference protected target file or open protected labels."""
        for rel in [
            "services/api/model_development/confirmatory_predict_py311.py",
            "services/api/model_development/confirmatory_predict_stage_a.py",
            "services/api/model_development/confirmatory_weather_supplement.py",
            "services/api/model_development/confirmatory_sensitivity_prep_py311.py",
            "services/api/model_development/confirmatory_sensitivity_prep_py314.py",
        ]:
            src = (ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            doc_node = (
                tree.body[0].value
                if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)
                else None
            )
            blocklist_nodes: set[int] = set()
            for n in tree.body:
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FORBIDDEN_PATH_TOKENS" for t in n.targets):
                    for sub in ast.walk(n.value):
                        blocklist_nodes.add(id(sub))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node is doc_node or id(node) in blocklist_nodes:
                        continue
                    val = node.value.lower()
                    if "phase7_step1_output" in val or "agrifusion_confirmatory_protected_targets" in val:
                        self.fail(f"{rel} references protected target path string: {node.value}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    # Ensure no actual .backward() or optimizer instantiation exists in Stage A scripts
                    if node.func.attr in {"backward", "fit", "fit_transform", "partial_fit"}:
                        self.fail(f"{rel} invokes forbidden training/fitting method `{node.func.attr}`")

    def test_synthetic_regression_metrics_negative_and_undefined_r2(self) -> None:
        """Verify negative R2 is never clipped to zero and zero-variance / n<2 R2 is handled cleanly."""
        if not HAS_DATA_DEPS:
            self.skipTest("numpy/pandas unavailable in stripped container")
        from model_development.confirmatory_evaluate_stage_b import (
            compute_metrics_independent,
            compute_metrics_primary,
        )

        # Negative R2 case
        yt = np.array([1.0, 2.0, 3.0, 4.0])
        yp = np.array([5.0, 5.0, 5.0, 5.0])
        m1 = compute_metrics_primary(yt, yp)
        m2 = compute_metrics_independent(yt, yp)
        self.assertLess(m1["r2"], 0.0)
        self.assertAlmostEqual(m1["r2"], m2["r2"], delta=1e-12)
        self.assertAlmostEqual(m1["mae"], m2["mae"], delta=1e-12)

        # Constant target -> undefined R2 (NaN), no crash
        yt_const = np.array([6.5, 6.5, 6.5])
        yp_const = np.array([6.4, 6.5, 6.6])
        mc1 = compute_metrics_primary(yt_const, yp_const)
        mc2 = compute_metrics_independent(yt_const, yp_const)
        self.assertTrue(math.isnan(mc1["r2"]))
        self.assertTrue(math.isnan(mc2["r2"]))
        self.assertEqual(mc1["n_valid"], 3)

        # Signed bias sign convention: prediction minus true
        m_bias = compute_metrics_primary(np.array([1.0, 2.0]), np.array([2.0, 3.0]))
        self.assertAlmostEqual(m_bias["mean_bias_pred_minus_true"], 1.0, delta=1e-12)

        # Single sample -> n_valid=1, std=NaN, r2=NaN
        m_one = compute_metrics_primary(np.array([7.0]), np.array([7.2]))
        self.assertEqual(m_one["n_valid"], 1)
        self.assertTrue(math.isnan(m_one["r2"]))
        self.assertTrue(math.isnan(m_one["obs_std"]))


@unittest.skipUnless(DELIVERABLES_READY, "Host Phase 7 Step 4 deliverables unavailable")
class TestPhase7Step4DeliverablesAndIntegrity(unittest.TestCase):
    """Comprehensive verification on frozen Step 4 deliverables (zero confirmatory re-inference)."""

    def test_historical_and_step4_checksums_all_intact(self) -> None:
        manifest_counts = [
            ("AGRIFUSION_CONFIRMATORY_CHECKSUMS.json", 26),
            ("AGRIFUSION_CONFIRMATORY_EXTRACTION_CHECKSUMS.json", 44),
            ("AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json", 56),
            ("AGRIFUSION_FINAL_MODEL_CHECKSUMS.json", 37),
            ("AGRIFUSION_CONFIRMATORY_STEP4_CHECKSUMS.json", None),
        ]
        for rel, exp_n in manifest_counts:
            data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            files_map = data["files"]
            if exp_n is not None:
                self.assertEqual(len(files_map), exp_n, f"Count mismatch in {rel}")
            for fp_rel, meta in files_map.items():
                fp = ROOT / fp_rel
                self.assertTrue(fp.exists(), f"Missing file in {rel}: {fp_rel}")
                self.assertEqual(_sha256_file(fp), meta["sha256"], f"Checksum mismatch in {rel}: {fp_rel}")

    def test_selected_25_model_and_preprocessor_weights_unchanged(self) -> None:
        art_man = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
        entries = 0
        for bundle in art_man["artifacts"]:
            for fmeta in bundle["files"]:
                entries += 1
                fp = ROOT / fmeta["path"]
                self.assertTrue(fp.exists(), f"Missing selected artifact: {fmeta['path']}")
                self.assertEqual(_sha256_file(fp), fmeta["sha256"], f"Weight/preprocessor mutated: {fmeta['path']}")
        self.assertEqual(entries, 25)

    def test_strict_chronology_stage_a_before_stage_b(self) -> None:
        proto = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_PROTOCOL.json").read_text(encoding="utf-8"))
        pred_ck = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json").read_text(encoding="utf-8"))
        exec_man = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json").read_text(encoding="utf-8"))

        self.assertFalse(proto["protected_targets_accessed"])
        self.assertFalse(pred_ck["protected_targets_accessed"])
        self.assertTrue(exec_man["stage_a_prediction_complete"])
        self.assertTrue(exec_man["protected_targets_accessed"])
        self.assertEqual(exec_man["confirmatory_dataset_status"], "EVALUATED_ONCE_FROZEN_MODELS")

        self.assertLess(proto["frozen_at_utc"], pred_ck["prediction_freeze_completed_at_utc"])
        self.assertLess(pred_ck["prediction_freeze_completed_at_utc"], exec_man["first_protected_label_access_utc"])

        for fp_rel, meta in pred_ck["files"].items():
            self.assertEqual(_sha256_file(ROOT / fp_rel), meta["sha256"], f"Sealed prediction changed: {fp_rel}")

    def test_saved_predictions_counts_uniqueness_and_alignment(self) -> None:
        preds = pd.read_parquet(STEP4_DIR / "private/AGRIFUSION_CONFIRMATORY_PREDICTIONS.parquet")
        cohort = pd.read_parquet(ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet").sort_values("sample_uid").reset_index(drop=True)
        uids = cohort["sample_uid"].astype(str).tolist()

        # No label columns stored inside Stage A frozen prediction file
        self.assertEqual(len(set(preds.columns) & {"ph_clean", "oc_pct_clean", "y_true"}), 0)
        self.assertTrue(np.isfinite(preds["prediction"].to_numpy()).all())
        self.assertFalse(preds.duplicated(["input_scenario", "model_id", "target_name", "sample_uid"]).any())

        prim = preds[preds["input_scenario"] == "primary_inclusive"]
        self.assertEqual(prim["model_id"].nunique(), 8)
        self.assertEqual(prim[["model_id", "target_name"]].drop_duplicates().shape[0], 10)
        self.assertEqual(len(prim), 9480)
        self.assertEqual(len(preds), 33180)
        self.assertEqual(int(prim["physically_implausible_flag"].sum()), 2)  # Preserved unclipped

        for (_, _, _), grp in preds.groupby(["input_scenario", "model_id", "target_name"], sort=False):
            self.assertEqual(grp.sort_values("sample_uid")["sample_uid"].astype(str).tolist(), uids)

    def test_cohort_denominators_and_temporal_sensitivity(self) -> None:
        all_m = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_ALL_COHORT_METRICS.csv")
        prim = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PRIMARY_METRICS.csv")
        self.assertEqual(len(prim), 10)
        self.assertTrue((prim["n_samples"] == 948).all())
        self.assertTrue((prim["n_blocks"] == 59).all())

        cb = all_m[all_m["cohort_id"] == "Cohort_B"]
        cc = all_m[all_m["cohort_id"] == "Cohort_C"]
        ce = all_m[all_m["cohort_id"] == "Cohort_E_zero_imp_126_land"]
        inc = all_m[all_m["cohort_id"] == "Cohort_E_incomplete_mod_land"]
        nd0 = all_m[all_m["cohort_id"] == "Cohort_D_shifted90_NoDay0Sat_Land"]
        self.assertTrue((cb["n_samples"] == 919).all() and (cb["n_blocks"] == 56).all())
        self.assertTrue((cc["n_samples"] == 946).all() and (cc["n_blocks"] == 57).all())
        self.assertTrue((ce["n_samples"] == 873).all())
        self.assertTrue((inc["n_samples"] == 27).all())
        self.assertTrue((nd0["n_samples"] == 634).all())

        # Weather sensitivity parity & 90d vs 89d
        w90 = pd.read_parquet(STEP4_DIR / "sensitivity/confirmatory_wx_90d_shifted.parquet")
        w89 = pd.read_parquet(STEP4_DIR / "sensitivity/confirmatory_wx_89d_truncated.parquet")
        land_90 = w90[~w90["is_offshore_ocean_point"]]
        land_89 = w89[~w89["is_offshore_ocean_point"]]
        self.assertEqual(len(land_90), 946)
        self.assertEqual(int(land_90["wx_valid_obs_90d_or_89d"].min()), 90)
        self.assertEqual(int(land_89["wx_valid_obs_90d_or_89d"].min()), 89)
        self.assertTrue((land_90["wx_latest_obs_date_used"] < land_90["sample_date"]).all())
        self.assertFalse(all_m[all_m["cohort_id"] == "Cohort_D_shifted90_CohortC_Land"]["mae"].equals(
            all_m[all_m["cohort_id"] == "Cohort_D_truncated89_CohortC_Land"]["mae"]
        ))

    def test_independent_metric_recalculation_from_saved_residuals(self) -> None:
        from model_development.confirmatory_evaluate_stage_b import verify_and_assert_parity
        from model_development.metrics import regression_metrics

        resid = pd.read_parquet(STEP4_DIR / "private/confirmatory_evaluated_residuals_primary.parquet")
        prim = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PRIMARY_METRICS.csv")
        for _, r in prim.iterrows():
            sub = resid[(resid["model_id"] == r["model_id"]) & (resid["target_name"] == r["target_name"])]
            yt = sub["y_true"].to_numpy()
            yp = sub["y_pred"].to_numpy()
            recalc = verify_and_assert_parity(yt, yp, f"pytest/{r['model_id']}/{r['target_name']}")
            rm_core = regression_metrics(yt, yp)
            self.assertAlmostEqual(recalc["mae"], float(r["mae"]), delta=1e-12)
            self.assertAlmostEqual(recalc["rmse"], float(r["rmse"]), delta=1e-12)
            self.assertAlmostEqual(recalc["r2"], float(r["r2"]), delta=1e-12)
            self.assertAlmostEqual(recalc["mae"], rm_core["mae"], delta=1e-12)

    def test_charts_exist_and_contain_no_sample_uids_or_gps(self) -> None:
        svgs = sorted((STEP4_DIR / "charts").glob("*.svg"))
        pngs = sorted((STEP4_DIR / "charts").glob("*.png"))
        self.assertEqual(len(svgs), 18)
        self.assertEqual(len(pngs), 18)
        for svg in svgs:
            txt = svg.read_text(encoding="utf-8")
            self.assertNotIn("shc_slusi_gps", txt, f"PII/UID leak in SVG {svg.name}")

    def test_historical_model_evaluation_unchanged(self) -> None:
        eval_csv = ROOT / "model_evaluation/results/regression_metrics.csv"
        if eval_csv.exists():
            # Verify Step 4 did not touch model_evaluation results (timestamp older than Step 4)
            step4_ts = (ROOT / "AGRIFUSION_CONFIRMATORY_STEP4_CHECKSUMS.json").stat().st_mtime
            self.assertLessEqual(eval_csv.stat().st_mtime, step4_ts)

    @unittest.skipUnless(HAS_TORCH, "PyTorch unavailable in tabular-only Python 3.11 environment")
    def test_dev_sample0_torch_inverse_transform_parity_without_confirmatory_rerun(self) -> None:
        """Verify PyTorch single & multitask inverse transforms match Step 8 manifest on authorized dev Sample #0 ONLY."""
        from model_development.confirmatory_predict_stage_a import _load_frozen_model_and_prep
        from model_development.final_selection import _to_mt_bundle, _to_tensor_bundle, predict_bundle, predict_multitask_bundle
        from model_development.temporal_audit import load_dev_sequences_and_fused
        from model_development.temporal_dataset import SENSOR_CAPS, pack_sequences_from_df

        art_man = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
        ref_by_mid = {b["model_id"]: b["reload_verification"] for b in art_man["artifacts"]}
        dev_df = load_dev_sequences_and_fused()
        val_row0 = dev_df[(dev_df["primary_split"] == "validation") & (dev_df["sample_uid"] == "shc_slusi_gps:28_503_shc_2023-24.2934")].iloc[[0]].reset_index(drop=True)
        packed0 = pack_sequences_from_df(val_row0, caps=SENSOR_CAPS, enforce_cutoff_check=True)
        idx0 = np.array([0], dtype=np.int64)

        _, _, prep_s6, m_s6, _ = _load_frozen_model_and_prep(
            "S6_D01_oc_pct_clean", ROOT / "services/api/model_development/phase6_step6_output/models/D01_oc_pct_clean_s42", False
        )
        st0 = prep_s6.transform_static(val_row0, idx0)
        b0 = _to_tensor_bundle({}, st0, np.zeros(1, np.float32), ())
        with torch.inference_mode():
            p0 = float(predict_bundle(m_s6, b0, prep_s6, (), batch_size=1)[0])
        self.assertAlmostEqual(p0, float(ref_by_mid["S6_D01_oc_pct_clean"]["val0_reproduced_pred"]), delta=1e-6)

        _, _, prep_m3, m_m3, _ = _load_frozen_model_and_prep(
            "S7_M03", ROOT / "services/api/model_development/phase6_step7_output/models/M03_s42", True
        )
        st_m3 = prep_m3.base.transform_static(val_row0, idx0)
        seq_m3 = prep_m3.base.transform_sequences(packed0, idx0)
        b_m3 = _to_mt_bundle(seq_m3, st_m3, {k: np.zeros(1, np.float32) for k in ("y_ph_norm", "y_oc_norm", "mask_ph", "mask_oc")}, tuple(prep_m3.base.seq_sensors))
        with torch.inference_mode():
            p_ph, p_oc = predict_multitask_bundle(m_m3, b_m3, prep_m3, tuple(prep_m3.base.seq_sensors), batch_size=1)
        self.assertAlmostEqual(float(p_ph[0]), float(ref_by_mid["S7_M03"]["val0_reproduced_ph"]), delta=1e-6)
        self.assertAlmostEqual(float(p_oc[0]), float(ref_by_mid["S7_M03"]["val0_reproduced_oc"]), delta=1e-6)

    @unittest.skipUnless(HAS_TABULAR_DEPS, "Tabular ML packages unavailable in Py3.14 / API container")
    def test_dev_sample0_tabular_no_fit_parity_without_confirmatory_rerun(self) -> None:
        """Verify XGBoost/RF/Ridge predictions match Step 8 manifest on authorized dev Sample #0 ONLY."""
        from model_development.confirmatory_tabular_prep import _normalize_tabular_frame
        from model_development.hyperopt_search import load_train_and_validation_partitions, transform_with_xgb_preprocessor

        art_man = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
        ref_by_mid = {b["model_id"]: b["reload_verification"] for b in art_man["artifacts"]}
        _, dev_val_ph, _ = load_train_and_validation_partitions("ph_clean")
        row0 = dev_val_ph[dev_val_ph["sample_uid"] == "shc_slusi_gps:28_503_shc_2023-24.2934"].iloc[[0]]

        est = xgboost.XGBRegressor()
        est.load_model(str(ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_model.json"))
        prep = joblib.load(ROOT / "services/api/model_development/phase6_step4_output/ph_clean_xgboost_optimized_preprocessor.joblib")
        x0 = transform_with_xgb_preprocessor(prep, _normalize_tabular_frame(row0, list(prep["numeric_cols"]), list(prep["categorical_cols"])))
        self.assertAlmostEqual(float(est.predict(x0)[0]), float(ref_by_mid["S4_opt_xgboost_ph_clean"]["val0_reproduced_pred"]), delta=1e-6)


if __name__ == "__main__":
    unittest.main()
