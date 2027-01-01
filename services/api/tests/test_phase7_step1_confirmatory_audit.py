"""Phase 7 Step 1: Confirmatory dataset eligibility, spatial isolation, leakage & integrity tests."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = API_ROOT.parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

try:
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from scipy.spatial import cKDTree

    _HAS_TABULAR = True
    _ERR = ""
except Exception as exc:  # pragma: no cover - slim API container path
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]
    cKDTree = None  # type: ignore[assignment]
    _HAS_TABULAR = False
    _ERR = repr(exc)

_HAS_OUTPUTS = (REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").exists()

TARGET_COLS_PROHIBITED = {
    "ph",
    "oc_pct",
    "ph_clean",
    "oc_pct_clean",
    "soc_g_kg_standardized",
    "n_kg_ha",
    "p_kg_ha",
    "k_kg_ha",
    "ec_ds_m",
    "avail_n_kg_ha_clean",
    "avail_p_kg_ha_clean",
    "avail_k_kg_ha_clean",
    "ec_ds_m_clean",
}


@unittest.skipUnless(_HAS_OUTPUTS and _HAS_TABULAR, f"Phase 7 Step 1 outputs/deps unavailable: {_ERR}")
class Phase7Step1ConfirmatoryAuditTests(unittest.TestCase):
    def test_01_zero_sample_location_and_block_leakage_vs_research_10k(self) -> None:
        master = pq.read_table(
            REPO_ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
        ).to_pandas()
        test_preds = pq.read_table(REPO_ROOT / "model_evaluation/results/test_predictions.parquet", columns=["sample_uid"]).to_pandas()
        elig = pq.read_table(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()

        self.assertGreater(len(elig), 500)
        self.assertEqual(len(set(elig["sample_uid"]) & set(master["sample_uid"])), 0)
        self.assertEqual(len(set(elig["sample_uid"]) & set(test_preds["sample_uid"])), 0)
        res_slusi = {u.split(":", 1)[1] if ":" in u else u for u in master["sample_uid"].astype(str)}
        self.assertEqual(len(set(elig["slusi_id"].astype(str)) & res_slusi), 0)
        self.assertEqual(len(set(elig["location_group_id"]) & set(master["location_group_id"])), 0)
        self.assertEqual(len(set(elig["spatial_block_50km_id"]) & set(master["spatial_block_50km_id"])), 0)
        self.assertEqual(len(set(elig["spatial_block_25km_id"]) & set(master["spatial_block_25km_id"])), 0)
        self.assertFalse(bool(elig["era5_cell_overlap"].any()))
        self.assertEqual(elig["location_group_id"].nunique(), len(elig))
        self.assertEqual(elig["sample_uid"].nunique(), len(elig))

    def test_02_spatial_distance_buffer_ge_10km_reproduced_independently(self) -> None:
        master = pq.read_table(
            REPO_ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
        ).to_pandas()
        elig = pq.read_table(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()

        def _xyz(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
            la, lo = np.radians(lats), np.radians(lons)
            return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

        tree = cKDTree(_xyz(master["latitude"].to_numpy(), master["longitude"].to_numpy()))
        chord, _ = tree.query(_xyz(elig["latitude"].to_numpy(), elig["longitude"].to_numpy()), k=1)
        dists = 2.0 * 6371.0088 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        self.assertGreaterEqual(float(dists.min()), 10.0)
        self.assertLess(float(np.max(np.abs(dists - elig["nn_geodesic_km"].to_numpy()))), 0.01)

    def test_03_coordinate_consistency_duplicate_and_clone_guards(self) -> None:
        elig = pq.read_table(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()
        self.assertTrue(bool(elig["coord_valid"].all()))
        self.assertFalse(bool((elig["coord_precision_tier"] == "coarse_le_2dec_ge_1km").any()))
        self.assertTrue(bool(((elig["latitude"] >= 6.0) & (elig["latitude"] <= 38.0)).all()))
        self.assertTrue(bool(((elig["longitude"] >= 68.0) & (elig["longitude"] <= 98.0)).all()))
        self.assertTrue(bool((elig["dist_to_district_km"] <= 250.0).all()))
        self.assertFalse(bool((elig["dup_class"] == "same_site_date_conflicting_lab").any()))

        # Unique 12-nutrient lab vector per (state, district, sample_date)
        assay_keys = list(zip(elig["state_name"], elig["district_name"], elig["sample_date"], elig["lab_vec_12_hash"]))
        self.assertEqual(len(set(assay_keys)), len(elig))

    def test_04_temporal_cutoff_exact_day_and_cycle_integrity(self) -> None:
        elig = pq.read_table(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()
        self.assertTrue(bool((elig["sampling_date_precision"] == "exact_day").all()))
        self.assertTrue(bool(elig["source_cycle"].isin({"2023-24", "2024-25"}).all()))
        dates = pd.to_datetime(elig["sample_date"], format="%Y-%m-%d", errors="raise")
        self.assertGreaterEqual(dates.min(), pd.Timestamp("2017-07-01"))
        self.assertLessEqual(dates.max(), pd.Timestamp.utcnow().tz_localize(None))

    def test_05_strict_target_feature_separation_and_protected_targets_intact(self) -> None:
        cand = pq.read_table(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_CANDIDATE_MANIFEST.parquet").to_pandas()
        elig = pq.read_table(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()
        prot = pq.read_table(
            REPO_ROOT / "services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet"
        ).to_pandas()

        self.assertEqual(len(set(cand.columns) & TARGET_COLS_PROHIBITED), 0)
        self.assertEqual(len(set(elig.columns) & TARGET_COLS_PROHIBITED), 0)
        self.assertEqual(len(prot), len(elig))
        self.assertListEqual(list(prot["candidate_id"]), list(elig["candidate_id"]))
        self.assertListEqual(list(prot["sample_uid"]), list(elig["sample_uid"]))
        self.assertTrue(bool(prot["ph_clean"].notna().all()))
        self.assertTrue(bool(prot["oc_pct_clean"].notna().all()))
        self.assertTrue(bool(((prot["ph_clean"] >= 2.5) & (prot["ph_clean"] <= 11.5)).all()))
        self.assertTrue(bool(((prot["oc_pct_clean"] > 0.0) & (prot["oc_pct_clean"] <= 15.0)).all()))

    def test_06_frozen_model_registry_and_no_confirmatory_predictions_or_retraining(self) -> None:
        conf_reg = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json").read_text(encoding="utf-8"))
        step8_reg = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").read_text(encoding="utf-8"))
        self.assertFalse(conf_reg["confirmatory_evaluation_policy"]["confirmatory_predictions_generated_in_step1"])
        self.assertTrue(conf_reg["confirmatory_evaluation_policy"]["zero_retraining_or_tuning"])
        self.assertEqual(conf_reg["phase6_inventory_verified"]["total_saved_bundles"], 92)
        self.assertEqual(conf_reg["phase6_inventory_verified"]["total_prediction_heads"], 98)
        self.assertEqual(len(conf_reg["frozen_models"]), 8)

        # Verify all 8 frozen weights & preprocessors match Phase 6 Step 8 exact SHA-256s
        step8_ids = [v["model_id"] for v in step8_reg["selections"].values()]
        conf_ids = [m["model_id"] for m in conf_reg["frozen_models"]]
        self.assertEqual(conf_ids, step8_ids)
        for m in conf_reg["frozen_models"]:
            art_p = REPO_ROOT / m["artifact_path"]
            art_file = art_p if art_p.is_file() else (art_p / "model_state.pt")
            self.assertEqual(hashlib.sha256(art_file.read_bytes()).hexdigest(), m["artifact_sha256"])
            if m["preprocessor_path"]:
                self.assertEqual(
                    hashlib.sha256((REPO_ROOT / m["preprocessor_path"]).read_bytes()).hexdigest(),
                    m["preprocessor_sha256"],
                )

        # Ensure zero confirmatory predictions/metrics exist inside Steps 1-3 outputs,
        # and only allow Step 4 evaluation artifacts once formal Step 4 protocol & Stage A freeze exist.
        dev_root = REPO_ROOT / "services/api/model_development"
        step1_3_bad = [
            p
            for sub in ("phase7_step1_output", "phase7_step2_output", "phase7_step3_output")
            for p in (dev_root / sub).rglob("*")
            if p.is_file() and "confirmatory" in p.name.lower() and ("prediction" in p.name.lower() or "metric" in p.name.lower())
        ]
        self.assertEqual(step1_3_bad, [])
        step4_preds = [
            p
            for p in (dev_root / "phase7_step4_output").rglob("*")
            if p.is_file() and "confirmatory" in p.name.lower() and ("prediction" in p.name.lower() or "metric" in p.name.lower())
        ]
        if step4_preds:
            proto = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_PROTOCOL.json").read_text(encoding="utf-8"))
            pred_ck = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json").read_text(encoding="utf-8"))
            self.assertFalse(proto["protected_targets_accessed"])
            self.assertFalse(pred_ck["protected_targets_accessed"])
            self.assertLess(proto["frozen_at_utc"], pred_ck["prediction_freeze_completed_at_utc"])

    def test_07_step8_preservation_and_step1_checksums_exact(self) -> None:
        # Phase 6 Step 8 checksums 100% preserved
        p6_cs = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json").read_text(encoding="utf-8"))
        for rel, info in p6_cs["files"].items():
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Phase 6 Step 8 artifact missing: {rel}")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), info["sha256"])

        # Phase 7 Step 1 checksums 100% verified and non-self-referential
        p7_cs = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_CHECKSUMS.json").read_text(encoding="utf-8"))
        self.assertTrue(p7_cs["self_referential_checksum_excluded"])
        self.assertNotIn("AGRIFUSION_CONFIRMATORY_CHECKSUMS.json", p7_cs["files"])
        self.assertEqual(p7_cs["file_count"], len(p7_cs["files"]))
        for rel, info in p7_cs["files"].items():
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Phase 7 Step 1 deliverable missing: {rel}")
            data = p.read_bytes()
            self.assertEqual(len(data), info["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), info["sha256"])

    def test_08_exclusion_and_coverage_csvs_reconcile_cleanly(self) -> None:
        excl = pd.read_csv(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_EXCLUSION_SUMMARY.csv")
        geo = pd.read_csv(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_GEOGRAPHIC_COVERAGE.csv")
        elig = pq.read_table(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").to_pandas()
        self.assertEqual(int(excl.iloc[-1]["remaining_rows"]), len(elig))
        self.assertEqual(int(geo["final_eligible_sites"].sum()), len(elig))
        self.assertEqual(int((geo["final_eligible_sites"] > 0).sum()), elig["state_name"].nunique())
        # Reproducible sorted deterministic ordering
        self.assertTrue(bool(elig["candidate_id"].is_monotonic_increasing))
