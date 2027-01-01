"""Phase 6 Step 6: Comprehensive host-only PyTorch temporal model unit & contract tests.

Covers all 19 verification items (sequence schema, temporal cutoff, variable lengths,
padding & channel masks, empty-modality NaN guard, training-only normalization,
spatial block isolation, TCNN/Transformer/Hybrid forward & backward finiteness,
early-stopping isolation, serialization/reload parity, test-set lock, and manifest SHA-256).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SERVICES_API = Path(__file__).resolve().parents[1]
if str(SERVICES_API) not in sys.path:
    sys.path.insert(0, str(SERVICES_API))

try:
    import numpy as np
    import pandas as pd
    import torch
    from model_development.metrics import regression_metrics
    from model_development.temporal_audit import ROOT, SENSOR_SPECS, load_dev_sequences_and_fused
    from model_development.temporal_dataset import (
        APPROVED_TARGETS,
        EXPERIMENT_BY_ID,
        AgriFusionTemporalDataset,
        TemporalFoldPreprocessor,
        build_inner_spatial_split,
        get_static_columns_for_experiment,
        pack_sequences_from_df,
    )
    from model_development.temporal_models import (
        build_model_for_experiment,
        count_trainable_parameters,
    )
    from model_development.temporal_runner import _save_trained_bundle, _to_tensor_bundle, predict_bundle
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "Host-only PyTorch Step 6 temporal ML environment required")
class TestPhase6Step6Temporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev_df = load_dev_sequences_and_fused()

    def test_01_genuine_sequence_loading_excludes_locked_test(self) -> None:
        self.assertEqual(len(self.dev_df), 8500)
        splits = set(self.dev_df["primary_split"].unique())
        self.assertEqual(splits, {"train", "validation"})
        self.assertNotIn("test", splits)
        self.assertEqual(int(self.dev_df["spatial_image_patches_available"].sum()), 0)

    def test_02_channel_schema_and_dependency_allowlist(self) -> None:
        self.assertEqual(SENSOR_SPECS["s1"]["channels"], ["vv_db", "vh_db", "rvi"])
        self.assertEqual(SENSOR_SPECS["s2"]["channels"], ["ndvi", "ndmi", "bsi"])
        self.assertEqual(SENSOR_SPECS["ls"]["channels"], ["lst_c", "ndvi"])
        for sat_id in ("D03", "D04"):
            cols = get_static_columns_for_experiment(EXPERIMENT_BY_ID[sat_id])
            self.assertEqual(cols, [])
            self.assertFalse(EXPERIMENT_BY_ID[sat_id].uses_weather)
            self.assertFalse(EXPERIMENT_BY_ID[sat_id].uses_ls_lst_c_usable)
        d01_cols = get_static_columns_for_experiment(EXPERIMENT_BY_ID["D01"])
        d02_cols = get_static_columns_for_experiment(EXPERIMENT_BY_ID["D02"])
        self.assertEqual(len(d01_cols), 44)
        self.assertEqual(len(d02_cols), 126)

    def test_03_temporal_cutoff_enforcement_rejects_future_items(self) -> None:
        sample = self.dev_df.head(1).copy()
        sample.loc[sample.index[0], "s2_temporal_seq_json"] = json.dumps([
            {"date": "2099-01-01", "ndvi": 0.5, "ndmi": 0.1, "bsi": 0.0}
        ])
        sample.loc[sample.index[0], "s2_time_offset_days_json"] = json.dumps([-1])
        with self.assertRaises(AssertionError):
            pack_sequences_from_df(sample, enforce_cutoff_check=True)

    def test_04_variable_length_padding_and_chronological_sort(self) -> None:
        sub = self.dev_df.head(16).copy()
        packed = pack_sequences_from_df(sub)
        self.assertEqual(packed.values["s1"].shape[1], 5)
        self.assertEqual(packed.values["s2"].shape[1], 32)
        self.assertEqual(packed.values["ls"].shape[1], 24)
        for i in range(len(sub)):
            valid_idx = np.flatnonzero(packed.pad_mask["s2"][i])
            if len(valid_idx) >= 2:
                offs = packed.time_offsets["s2"][i, valid_idx]
                self.assertTrue(np.all(offs[:-1] >= offs[1:]), "Expected oldest->newest decreasing offset_days")

    def test_05_channel_mask_and_landsat_physical_lst_quarantine(self) -> None:
        sample = self.dev_df.head(1).copy()
        sample.loc[sample.index[0], "sample_date"] = "2024-06-01"
        sample.loc[sample.index[0], "ls_temporal_seq_json"] = json.dumps([
            {"date": "2024-05-20", "lst_c": -35.0, "ndvi": 0.42},
            {"date": "2024-05-28", "lst_c": 34.5, "ndvi": 0.51},
        ])
        sample.loc[sample.index[0], "ls_time_offset_days_json"] = json.dumps([12, 4])
        packed = pack_sequences_from_df(sample)
        self.assertEqual(packed.ls_qa_masked_items, 1)
        self.assertEqual(packed.channel_mask["ls"][0, 0, 0], 0.0)  # lst_c=-35 masked
        self.assertEqual(packed.channel_mask["ls"][0, 0, 1], 1.0)  # ndvi preserved
        self.assertEqual(packed.channel_mask["ls"][0, 1, 0], 1.0)  # lst_c=34.5 valid

    def test_06_training_only_normalization_ignores_eval_outliers(self) -> None:
        sub = self.dev_df.head(10).copy().reset_index(drop=True)
        # Inject extreme numeric outlier on row 9 (excluded from fit_idx)
        sub.loc[9, "wx_30d_temp_mean_c"] = 9999.0
        packed = pack_sequences_from_df(sub)
        prep = TemporalFoldPreprocessor(seq_sensors=("s1", "s2", "ls"), static_cols=["wx_30d_temp_mean_c"])
        fit_idx = np.arange(0, 8)
        eval_idx = np.array([8, 9])
        y = sub["ph_clean"].to_numpy(dtype=np.float64)
        prep.fit(sub, packed, fit_idx=fit_idx, y_values=y)
        self.assertLess(abs(prep.y_mean - float(y[fit_idx].mean())), 1e-5)
        x_eval = prep.transform_static(sub, eval_idx)
        self.assertGreater(x_eval[1, 0], 100.0)  # outlier was not part of scaler fit

    def test_07_spatial_inner_early_stopping_split_disjoint_blocks(self) -> None:
        tr = self.dev_df[self.dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
        for fold_id in range(5):
            fi, si, oi = build_inner_spatial_split(tr, fold_id=fold_id)
            self.assertGreater(len(fi), 3500)
            self.assertGreater(len(si), 1200)
            self.assertGreater(len(oi), 1200)
            b_fi = set(tr.iloc[fi]["spatial_block_50km_id"])
            b_si = set(tr.iloc[si]["spatial_block_50km_id"])
            b_oi = set(tr.iloc[oi]["spatial_block_50km_id"])
            self.assertEqual(len(b_fi & b_si), 0)
            self.assertEqual(len(b_fi & b_oi), 0)
            self.assertEqual(len(b_si & b_oi), 0)

    def test_08_all_architectures_forward_backward_and_all_missing_modality_nan_safe(self) -> None:
        sub = self.dev_df.head(8).copy().reset_index(drop=True)
        packed = pack_sequences_from_df(sub)
        idx = np.arange(8)
        y = sub["ph_clean"].to_numpy(dtype=np.float64)

        for eid in ("D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08"):
            exp = EXPERIMENT_BY_ID[eid]
            scols = get_static_columns_for_experiment(exp)
            prep = TemporalFoldPreprocessor(exp.seq_sensors, scols).fit(sub, packed, idx, y)
            s_seq = prep.transform_sequences(packed, idx)
            s_stat = prep.transform_static(sub, idx)

            # Force completely missing S1 & S2 on first 2 rows to test zero-NaN attention & pooling
            if "s1" in s_seq:
                s_seq["s1"]["x"][:2] = 0.0
                s_seq["s1"]["pad_mask"][:2] = False
                s_seq["s1"]["time_rel"][:2] = 0.0
                s_seq["s1"]["avail"][:2] = 0.0
            if "s2" in s_seq:
                s_seq["s2"]["x"][:2] = 0.0
                s_seq["s2"]["pad_mask"][:2] = False
                s_seq["s2"]["time_rel"][:2] = 0.0
                s_seq["s2"]["avail"][:2] = 0.0

            ds = AgriFusionTemporalDataset(s_seq, s_stat, prep.transform_target(y), y, exp.seq_sensors)
            self.assertEqual(len(ds), 8)
            bundle = _to_tensor_bundle(s_seq, s_stat, prep.transform_target(y), exp.seq_sensors)
            model = build_model_for_experiment(exp.arch_family, exp.seq_sensors, prep.static_out_dim)
            self.assertGreater(count_trainable_parameters(model), 100)
            model.train()
            out = model(bundle)
            self.assertEqual(out.shape, (8,))
            self.assertTrue(torch.isfinite(out).all(), f"Non-finite output on {eid}")
            loss = out.pow(2).mean()
            loss.backward()
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {eid}:{pname}")

    def test_09_save_reload_exact_parity_and_regression_metrics(self) -> None:
        m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.5, 2.5])
        self.assertAlmostEqual(m["mae"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(m["mean_bias_pred_minus_true"], 0.0, places=6)

        sub = self.dev_df.head(12).copy().reset_index(drop=True)
        packed = pack_sequences_from_df(sub)
        idx = np.arange(12)
        exp = EXPERIMENT_BY_ID["D07"]
        scols = get_static_columns_for_experiment(exp)
        y = sub["oc_pct_clean"].to_numpy(dtype=np.float64)
        prep = TemporalFoldPreprocessor(exp.seq_sensors, scols).fit(sub, packed, idx, y)
        s_seq = prep.transform_sequences(packed, idx)
        s_stat = prep.transform_static(sub, idx)
        bundle = _to_tensor_bundle(s_seq, s_stat, prep.transform_target(y), exp.seq_sensors)
        model = build_model_for_experiment(exp.arch_family, exp.seq_sensors, prep.static_out_dim)
        preds1 = predict_bundle(model, bundle, prep, exp.seq_sensors)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            _save_trained_bundle(tdir, model, prep, "D07", "oc_pct_clean", 42, 5, count_trainable_parameters(model))
            model2 = build_model_for_experiment(exp.arch_family, exp.seq_sensors, prep.static_out_dim)
            model2.load_state_dict(torch.load(tdir / "model_state.pt", map_location="cpu", weights_only=True))
            preds2 = predict_bundle(model2, bundle, prep, exp.seq_sensors)
            self.assertLess(float(np.max(np.abs(preds1 - preds2))), 1e-5)

    def test_10_step6_deliverables_and_test_lock_contract(self) -> None:
        ckpt_path = ROOT / "services/api/model_development/phase6_step6_output/step6_checkpoint.csv"
        manifest_path = ROOT / "AGRIFUSION_ADVANCED_MODEL_CHECKSUMS.json"
        if not ckpt_path.exists() or not manifest_path.exists():
            self.skipTest("Step 6 training/manifest not finalized yet")
        ckpt = pd.read_csv(ckpt_path)
        completed = ckpt[ckpt["status"] == "completed"]
        self.assertEqual(len(completed), 16)
        self.assertTrue((completed["reload_max_abs_diff"] <= 1e-4).all())
        # Verify locked test set untouched (no test prediction artifacts anywhere)
        test_preds = list((ROOT / "services/api/model_development/phase6_step6_output").rglob("*test*pred*.parquet"))
        self.assertEqual(len(test_preds), 0)
        # Verify all SHA-256 entries
        import hashlib
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
        for rel, info in mf.items():
            p = ROOT / rel
            self.assertTrue(p.exists(), f"Missing artifact {rel}")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), info["sha256"], f"SHA mismatch {rel}")


if __name__ == "__main__":
    unittest.main()
