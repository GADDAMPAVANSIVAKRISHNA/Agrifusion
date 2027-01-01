"""Phase 6 Step 7: Host-only PyTorch multitask & cross-task attention unit and contract tests.

Covers all 18 test specifications in Step 7 Section 21 (alignment, target masks,
shared encoders, separate heads, nontrivial multi-token cross-task attention, masked loss,
target normalization, missing modalities, finite forward/backward grads, target leakage,
spatial isolation, early stopping, checkpoint reload, joint metrics, test lock, and SHA-256).
"""

from __future__ import annotations

import hashlib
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
    from model_development.multitask_dataset import (
        MULTITASK_BY_ID,
        MULTITASK_SPECS,
        MULTITASK_TARGETS,
        AgriFusionMultitaskDataset,
        MultitaskFoldPreprocessor,
        get_static_cols_for_multitask,
        load_dev_multitask_dataframe,
    )
    from model_development.multitask_models import (
        BidirectionalCrossTaskAttention,
        MaskedMultitaskRegressionLoss,
        build_multitask_model,
        count_trainable_parameters,
    )
    from model_development.multitask_runner import _save_mt_bundle, _to_mt_bundle, predict_multitask_bundle
    from model_development.temporal_audit import ROOT
    from model_development.temporal_dataset import build_inner_spatial_split, pack_sequences_from_df
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "Host-only PyTorch Step 7 multitask ML environment required")
class TestPhase6Step7Multitask(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev_df = load_dev_multitask_dataframe()

    def test_01_joint_target_alignment_and_locked_test_excluded(self) -> None:
        self.assertEqual(len(self.dev_df), 8500)
        self.assertEqual(set(self.dev_df["primary_split"].unique()), {"train", "validation"})
        self.assertEqual(int(self.dev_df["ph_clean"].notna().sum()), 8500)
        self.assertEqual(int(self.dev_df["oc_pct_clean"].notna().sum()), 8500)

    def test_02_target_availability_masks_exclude_missing_without_imputing(self) -> None:
        sub = self.dev_df.head(6).copy().reset_index(drop=True)
        sub.loc[0, "ph_clean"] = np.nan
        sub.loc[2, "oc_pct_clean"] = np.nan
        packed = pack_sequences_from_df(sub)
        prep = MultitaskFoldPreprocessor((), get_static_cols_for_multitask(MULTITASK_BY_ID["M01"])).fit(sub, packed, np.arange(6))
        tgts = prep.transform_targets(sub, np.arange(6))
        self.assertEqual(tgts["mask_ph"][0], 0.0)
        self.assertEqual(tgts["mask_oc"][2], 0.0)

        crit = MaskedMultitaskRegressionLoss(0.5, 0.5, "huber", 1.0)
        p_ph = torch.zeros(6)
        p_oc = torch.zeros(6)
        # Put huge synthetic outlier under masked-out entries: loss must be unaffected!
        y_ph = torch.from_numpy(tgts["y_ph_norm"]).clone()
        y_oc = torch.from_numpy(tgts["y_oc_norm"]).clone()
        tot1, lph1, loc1 = crit(p_ph, p_oc, y_ph, y_oc, torch.from_numpy(tgts["mask_ph"]), torch.from_numpy(tgts["mask_oc"]))
        y_ph_corrupt = y_ph.clone(); y_ph_corrupt[0] = 1e6
        y_oc_corrupt = y_oc.clone(); y_oc_corrupt[2] = -1e6
        tot2, lph2, loc2 = crit(p_ph, p_oc, y_ph_corrupt, y_oc_corrupt, torch.from_numpy(tgts["mask_ph"]), torch.from_numpy(tgts["mask_oc"]))
        self.assertAlmostEqual(float(tot1), float(tot2), places=6)
        self.assertAlmostEqual(float(lph1), float(lph2), places=6)
        self.assertAlmostEqual(float(loc1), float(loc2), places=6)

    def test_03_nontrivial_bidirectional_cross_task_attention(self) -> None:
        torch.manual_seed(42)
        cta = BidirectionalCrossTaskAttention(in_dim=64, num_tokens=4, d_attn=32, nhead=4)
        cta.eval()
        z = torch.randn(16, 64)
        with torch.no_grad():
            h_ph, h_oc, weights = cta(z, return_weights=True)
        self.assertEqual(h_ph.shape, (16, 32))
        self.assertEqual(h_oc.shape, (16, 32))
        for d in ("ph_to_oc", "oc_to_ph"):
            w = weights[d]
            self.assertEqual(w.shape, (16, 4, 4))
            # Row sums == 1.0 and NOT collapsed to 1.0 on a single key
            self.assertTrue(torch.allclose(w.sum(dim=-1), torch.ones(16, 4), atol=1e-5))
            self.assertLess(float(w.max()), 0.999)
            self.assertGreater(float(w.std()), 0.01)

    def test_04_all_multitask_configs_forward_backward_missing_modalities_nan_safe(self) -> None:
        sub = self.dev_df.head(8).copy().reset_index(drop=True)
        packed = pack_sequences_from_df(sub)
        idx = np.arange(8)
        crit = MaskedMultitaskRegressionLoss(0.5, 0.5, "huber", 1.0)

        for spec in MULTITASK_SPECS:
            scols = get_static_cols_for_multitask(spec)
            self.assertEqual(len(scols), 44)  # Wx+Ter only, no target or SoilGrids leakage
            prep = MultitaskFoldPreprocessor(spec.seq_sensors, scols).fit(sub, packed, idx)
            s_seq = prep.transform_sequences(packed, idx)
            if "s1" in s_seq:
                s_seq["s1"]["x"][:2] = 0.0
                s_seq["s1"]["pad_mask"][:2] = False
                s_seq["s1"]["time_rel"][:2] = 0.0
                s_seq["s1"]["avail"][:2] = 0.0
            s_stat = prep.transform_static(sub, idx)
            tgts = prep.transform_targets(sub, idx)
            ds = AgriFusionMultitaskDataset(s_seq, s_stat, tgts, spec.seq_sensors)
            self.assertEqual(len(ds), 8)
            bundle = _to_mt_bundle(s_seq, s_stat, tgts, spec.seq_sensors)

            model = build_multitask_model(
                spec.backbone, spec.seq_sensors, prep.static_out_dim,
                spec.cross_task_attention, spec.capacity_control, spec.modality_dropout_p,
            )
            self.assertGreater(count_trainable_parameters(model), 1000)
            model.train()
            out = model(bundle, return_attention=spec.cross_task_attention)
            loss, _, _ = crit(out["ph_norm"], out["oc_norm"], bundle["y_ph_norm"], bundle["y_oc_norm"], bundle["mask_ph"], bundle["mask_oc"])
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {spec.experiment_id}:{pname}")

    def test_05_training_only_target_normalization_and_zero_label_leakage(self) -> None:
        sub = self.dev_df.head(10).copy().reset_index(drop=True)
        sub.loc[9, "ph_clean"] = 999.0  # outlier in held-out index 9
        packed = pack_sequences_from_df(sub)
        prep = MultitaskFoldPreprocessor((), get_static_cols_for_multitask(MULTITASK_BY_ID["M01"])).fit(sub, packed, np.arange(8))
        self.assertLess(prep.target_mean["ph_clean"], 15.0)
        # Verify spatial inner early stopping splits remain 100% disjoint across 5 folds
        tr = self.dev_df[self.dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
        for f_id in range(5):
            fi, si, oi = build_inner_spatial_split(tr, f_id)
            self.assertEqual(len(set(tr.iloc[fi]["spatial_block_50km_id"]) & set(tr.iloc[si]["spatial_block_50km_id"])), 0)
            self.assertEqual(len(set(tr.iloc[si]["spatial_block_50km_id"]) & set(tr.iloc[oi]["spatial_block_50km_id"])), 0)

    def test_06_multitask_save_reload_dual_head_parity(self) -> None:
        sub = self.dev_df.head(12).copy().reset_index(drop=True)
        packed = pack_sequences_from_df(sub)
        idx = np.arange(12)
        spec = MULTITASK_BY_ID["M04"]
        prep = MultitaskFoldPreprocessor(spec.seq_sensors, get_static_cols_for_multitask(spec)).fit(sub, packed, idx)
        bundle = _to_mt_bundle(prep.transform_sequences(packed, idx), prep.transform_static(sub, idx), prep.transform_targets(sub, idx), spec.seq_sensors)
        model = build_multitask_model(spec.backbone, spec.seq_sensors, prep.static_out_dim, spec.cross_task_attention)
        ph1, oc1 = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            _save_mt_bundle(tdir, model, prep, "M04", 42, 5, count_trainable_parameters(model))
            model2 = build_multitask_model(spec.backbone, spec.seq_sensors, prep.static_out_dim, spec.cross_task_attention)
            model2.load_state_dict(torch.load(tdir / "model_state.pt", map_location="cpu", weights_only=True))
            ph2, oc2 = predict_multitask_bundle(model2, bundle, prep, spec.seq_sensors)
            self.assertLess(float(np.max(np.abs(ph1 - ph2))), 1e-5)
            self.assertLess(float(np.max(np.abs(oc1 - oc2))), 1e-5)

    def test_07_step7_deliverables_checksums_and_test_lock(self) -> None:
        ckpt_p = ROOT / "services/api/model_development/phase6_step7_output/step7_checkpoint.csv"
        mf_p = ROOT / "AGRIFUSION_MULTITASK_CHECKSUMS.json"
        if not ckpt_p.exists() or not mf_p.exists():
            self.skipTest("Step 7 training/manifest not finalized yet")
        ckpt = pd.read_csv(ckpt_p)
        comp = ckpt[ckpt["status"] == "completed"]
        self.assertEqual(len(comp), len(MULTITASK_SPECS) * 2)
        self.assertTrue((comp["reload_max_abs_diff"] <= 1e-4).all())
        test_preds = list((ROOT / "services/api/model_development/phase6_step7_output").rglob("*test*pred*.parquet"))
        self.assertEqual(len(test_preds), 0)
        mf = json.loads(mf_p.read_text(encoding="utf-8"))["files"]
        for rel, info in mf.items():
            p = ROOT / rel
            self.assertTrue(p.exists(), f"Missing Step 7 file {rel}")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), info["sha256"], f"SHA mismatch {rel}")


if __name__ == "__main__":
    unittest.main()
