"""Automated verification tests for Phase 7 Step 3 — Confirmatory Feature Compatibility,
Frozen Preprocessing, Temporal Integrity & Model Input Readiness Verification."""

from __future__ import annotations

import ast
import hashlib
import json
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
    import pyarrow.parquet as pq

    HAS_DATA_DEPS = True
except Exception:
    HAS_DATA_DEPS = False

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    import joblib
    import sklearn
    import xgboost  # noqa: F401
    from sklearn.impute import SimpleImputer

    HAS_TABULAR_DEPS = True
except Exception:
    HAS_TABULAR_DEPS = False

STEP3_CHECKSUMS = ROOT / "AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json"
DELIVERABLES_READY = HAS_DATA_DEPS and STEP3_CHECKSUMS.exists()

PROHIBITED_TARGET_COLS = {
    "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
    "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
    "ec_ds_m_clean", "s_mg_kg_standardized", "zn_mg_kg_standardized",
    "fe_mg_kg_standardized", "cu_mg_kg_standardized", "mn_mg_kg_standardized",
    "b_mg_kg_standardized", "lab_vec_12_hash",
}


def _non_docstring_tokens(tree: ast.AST) -> list[str]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            out.append(node.value)
        elif isinstance(node, ast.Name):
            out.append(node.id)
        elif isinstance(node, ast.Attribute):
            out.append(node.attr)
    return out


class Phase7Step3CompatibilityTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "services/api/model_development/confirmatory_compatibility.py").exists(),
        "Host model_development sources not mounted in slim API container",
    )
    def test_01_strict_target_isolation_ast_across_all_step3_code(self) -> None:
        """Executable AST tokens in all Step 3 modules never access protected targets or SHC cleaned tables."""
        for rel in (
            "services/api/model_development/confirmatory_compatibility.py",
            "services/api/model_development/confirmatory_tabular_prep.py",
            "services/api/model_development/phase7_step3_reports.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            toks = _non_docstring_tokens(tree)
            for forbidden in ("phase7_step1_output", "PROTECTED_TARGETS", "canonical_shc_cleaned"):
                self.assertFalse(any(forbidden in t for t in toks), msg=f"Forbidden '{forbidden}' in {rel}")

    @unittest.skipUnless(HAS_TORCH and (ROOT / "services/api/model_development/confirmatory_compatibility.py").exists(), "PyTorch / host sources unavailable")
    def test_02_torch_and_fit_firewall_blocks_training_and_forward_pass(self) -> None:
        from sklearn.impute import SimpleImputer
        from model_development.confirmatory_compatibility import confirmatory_torch_firewall
        from model_development.temporal_dataset import TemporalFoldPreprocessor

        imp = SimpleImputer(strategy="median")
        prep = TemporalFoldPreprocessor(("s1",), ["wx_7d_temp_mean_c"])
        lin = nn.Linear(4, 1)
        x = torch.zeros(2, 4)
        with confirmatory_torch_firewall():
            with self.assertRaises(RuntimeError):
                imp.fit([[1.0], [2.0]])
            with self.assertRaises(RuntimeError):
                prep.fit(None, None, None, None)  # type: ignore[arg-type]
            with self.assertRaises(RuntimeError):
                _ = lin(x)
            with self.assertRaises(RuntimeError):
                lin.forward(x)

    @unittest.skipUnless(HAS_TABULAR_DEPS and (ROOT / "services/api/model_development/confirmatory_tabular_prep.py").exists(), "XGBoost / Sklearn / host sources unavailable")
    def test_03_tabular_firewall_blocks_fit_and_predict(self) -> None:
        import xgboost as xgb
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from model_development.confirmatory_tabular_prep import confirmatory_no_fit_no_predict_guard

        scl = StandardScaler()
        pipe = Pipeline([("s", scl)])
        reg = xgb.XGBRegressor()
        with confirmatory_no_fit_no_predict_guard():
            with self.assertRaises(RuntimeError):
                scl.fit([[1.0], [2.0]])
            with self.assertRaises(RuntimeError):
                pipe.predict([[1.0]])
            with self.assertRaises(RuntimeError):
                reg.predict([[1.0]])

    @unittest.skipUnless(DELIVERABLES_READY, "Step 3 deliverables/data deps unavailable")
    def test_04_948_preservation_126_44_schema_order_and_zero_metadata_target_leakage(self) -> None:
        elig = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()
        tab = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
        stat = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_STATIC_44.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
        seq = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
        mat = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_INPUT_COMPATIBILITY_MATRIX.csv")
        schema126 = json.loads((ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json").read_text(encoding="utf-8"))["approved_predictors"]
        mod_map = json.loads((ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json").read_text(encoding="utf-8"))["predictors"]
        static44 = [c for c in schema126 if mod_map[c]["modality"] in {"weather", "terrain"}]

        self.assertEqual(len(tab), 948)
        self.assertEqual(set(tab["sample_uid"]), set(elig["sample_uid"]))
        self.assertTrue((tab["sample_uid"].to_numpy() == stat["sample_uid"].to_numpy()).all())
        self.assertTrue((tab["sample_uid"].to_numpy() == seq["sample_uid"].to_numpy()).all())
        self.assertEqual(set(tab.columns) & PROHIBITED_TARGET_COLS, set())
        self.assertEqual(set(stat.columns) & PROHIBITED_TARGET_COLS, set())
        self.assertEqual(set(seq.columns) & PROHIBITED_TARGET_COLS, set())

        # Exact 126 + 44 ordering and 25 metadata exclusions in matrix
        pred_rows = mat[mat["role"] == "approved_predictor"]
        meta_rows = mat[mat["role"] == "excluded_metadata"]
        self.assertEqual(pred_rows["column_name"].tolist(), schema126)
        self.assertEqual(pred_rows.loc[pred_rows["in_static_44"], "column_name"].tolist(), static44)
        self.assertEqual(len(meta_rows), 25)
        self.assertTrue(meta_rows["excluded_from_predictors"].all())

        # Exact equality static_44 == tabular_126
        for col in static44:
            if pd.api.types.is_numeric_dtype(tab[col]):
                a = pd.to_numeric(tab[col], errors="coerce").to_numpy()
                b = pd.to_numeric(stat[col], errors="coerce").to_numpy()
                self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)))
                if (~np.isnan(a)).any():
                    self.assertEqual(float(np.nanmax(np.abs(a - b))), 0.0)
            else:
                self.assertTrue(tab[col].equals(stat[col]))

    @unittest.skipUnless(DELIVERABLES_READY, "Step 3 deliverables/data deps unavailable")
    def test_05_temporal_trimming_channel_masks_and_prepared_tensors(self) -> None:
        m03_p = ROOT / "services/api/model_development/phase7_step3_output/prepared_inputs/confirmatory_S7_M03_inputs.npz"
        z = np.load(m03_p)
        self.assertEqual(z["static"].shape, (948, 48))
        self.assertTrue(np.isfinite(z["static"]).all())
        self.assertEqual(z["s1_x"].shape, (948, 5, 7))
        self.assertEqual(z["s2_x"].shape, (948, 32, 7))
        self.assertEqual(z["ls_x"].shape, (948, 24, 5))
        for k in ("s1_x", "s2_x", "ls_x", "s1_time_rel", "s2_time_rel", "ls_time_rel"):
            self.assertTrue(np.isfinite(z[k]).all(), msg=f"Non-finite in {k}")

        # Verify S2 trimming == 6/948 and LS channel masking (< -5.0 C) == 2 steps
        audit = json.loads((ROOT / "services/api/model_development/phase7_step3_output/manifests/step3_master_audit.json").read_text(encoding="utf-8"))
        m03_seq = audit["pytorch_audit"]["models"]["S7_M03"]["seq_trimming_stats"]
        self.assertEqual(m03_seq["s2"]["trimmed_sequences"], 6)
        self.assertEqual(m03_seq["ls"]["ls_thermal_lt_neg5c_masked"], 2)
        self.assertEqual(m03_seq["s1"]["raw_total_items"], 3302)
        self.assertEqual(m03_seq["s2"]["raw_total_items"], 8736)
        self.assertEqual(m03_seq["ls"]["raw_total_items"], 7961)

    @unittest.skipUnless(DELIVERABLES_READY, "Step 3 deliverables/data deps unavailable")
    def test_06_tabular_prepared_matrices_shapes_and_no_nans_in_imputed_models(self) -> None:
        xgb_z = np.load(ROOT / "services/api/model_development/phase7_step3_output/prepared_inputs/confirmatory_S4_opt_xgboost_ph_130.npz")
        rf_z = np.load(ROOT / "services/api/model_development/phase7_step3_output/prepared_inputs/confirmatory_S5_A10_rf_oc_48.npz")
        ridge_z = np.load(ROOT / "services/api/model_development/phase7_step3_output/prepared_inputs/confirmatory_S1_ridge_oc_208.npz")
        self.assertEqual(xgb_z["X"].shape, (948, 130))
        self.assertEqual(int(np.isnan(xgb_z["X"]).sum()), 976)
        self.assertEqual(rf_z["X"].shape, (948, 48))
        self.assertTrue(np.isfinite(rf_z["X"]).all())
        self.assertEqual(ridge_z["X"].shape, (948, 208))
        self.assertTrue(np.isfinite(ridge_z["X"]).all())

        # Canonical UID alignment across ALL prepared numpy bundles
        m03_z = np.load(ROOT / "services/api/model_development/phase7_step3_output/prepared_inputs/confirmatory_S7_M03_inputs.npz")
        for arr in (xgb_z["sample_uid"], rf_z["sample_uid"], ridge_z["sample_uid"]):
            self.assertTrue((arr == m03_z["sample_uid"]).all())

    @unittest.skipUnless(DELIVERABLES_READY, "Step 3 deliverables/data deps unavailable")
    def test_07_cohorts_offshore_flags_and_day0_sensitivity_consistency(self) -> None:
        coh = pq.read_table(ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet").to_pandas()
        elig_csv = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_ELIGIBILITY.csv")
        sens_seq = pq.read_table(ROOT / "services/api/model_development/phase7_step3_output/sensitivity/AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES_DAY0_EXCLUDED.parquet").to_pandas()

        self.assertEqual(len(coh), 948)
        self.assertEqual(set(coh.columns) & PROHIBITED_TARGET_COLS, set())
        self.assertEqual(int(coh["cohort_A_all_eligible"].sum()), 948)
        self.assertEqual(int(coh["cohort_C_geovalid_land"].sum()), 946)
        self.assertEqual(int(coh["cohort_B_complete_5mod"].sum()), 919)
        self.assertEqual(int(coh["cohort_D_seq_pre_day0_all5_avail"].sum()), 919)
        self.assertEqual(int(coh["is_offshore_ocean_point"].sum()), 2)
        off_uids = set(coh.loc[coh["is_offshore_ocean_point"], "sample_uid"])
        self.assertEqual(off_uids, {"shc_slusi_gps:28_750_shc_2023-24.2798", "shc_slusi_gps:33_730_shc_2023-24.438"})
        self.assertEqual(len(elig_csv), 8)
        self.assertTrue((elig_csv["technically_compatible_cohort_A"] == 948).all())
        self.assertTrue((elig_csv["incompatible_count"] == 0).all())
        self.assertTrue(elig_csv["dev_parity_passed"].all())

        # Verify zero Day-0 items remain in sensitivity parquet
        for _, r in sens_seq.iterrows():
            for col_o in ("s1_time_offset_days_json", "s2_time_offset_days_json", "ls_time_offset_days_json"):
                offs = json.loads(r[col_o])
                self.assertTrue(all(int(x) > 0 for x in offs))

    @unittest.skipUnless(DELIVERABLES_READY, "Step 3 deliverables/data deps unavailable")
    def test_08_all_step3_and_prior_checksums_exact_zero_predictions(self) -> None:
        cs3 = json.loads(STEP3_CHECKSUMS.read_text(encoding="utf-8"))
        self.assertTrue(cs3["self_referential_checksum_excluded"])
        self.assertNotIn(STEP3_CHECKSUMS.name, cs3["files"])
        for rel, info in cs3["files"].items():
            fp = ROOT / rel
            self.assertTrue(fp.exists(), msg=f"Missing Step 3 artifact: {rel}")
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), info["sha256"], msg=f"Checksum mismatch: {rel}")

        art_man = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_STEP3_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertFalse(art_man["protected_targets_accessed"])
        self.assertFalse(art_man["confirmatory_predictions_generated"])

        for prev in ("AGRIFUSION_CONFIRMATORY_EXTRACTION_CHECKSUMS.json", "AGRIFUSION_CONFIRMATORY_CHECKSUMS.json", "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json"):
            pd_json = json.loads((ROOT / prev).read_text(encoding="utf-8"))
            for rel, info in pd_json["files"].items():
                self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), info["sha256"], msg=f"Prior file modified: {rel}")


if __name__ == "__main__":
    unittest.main()
