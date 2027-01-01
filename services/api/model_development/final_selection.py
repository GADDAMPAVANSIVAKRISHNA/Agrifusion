"""Phase 6 Step 8: Final Model Selection, Scientific Integrity, Registry & Charts.

Formal model selection uses ONLY development evidence (`train` 5-fold spatial CV and
`validation` n=1,500) without optimization or tuning on `test`. Retrospective held-out
results from `model_evaluation/results/` are joined separately for transparency and
explicitly flagged as exposed prior to final selection (not fresh independent confirmation).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
for p in (str(ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_development.multitask_dataset import MULTITASK_BY_ID, MultitaskFoldPreprocessor  # noqa: E402
from model_development.multitask_models import build_multitask_model  # noqa: E402
from model_development.multitask_runner import _to_mt_bundle, predict_multitask_bundle  # noqa: E402
from model_development.temporal_analysis import STEP6_DIR, _save_fig  # noqa: E402
from model_development.temporal_audit import ROOT as AUDIT_ROOT  # noqa: E402
from model_development.temporal_dataset import EXPERIMENT_BY_ID, TemporalFoldPreprocessor, pack_sequences_from_df  # noqa: E402
from model_development.temporal_models import build_model_for_experiment  # noqa: E402
from model_development.temporal_runner import _to_tensor_bundle, predict_bundle  # noqa: E402

STEP1_METRICS = ROOT / "AGRIFUSION_BASELINE_METRICS.csv"
STEP1_CV = ROOT / "AGRIFUSION_BASELINE_CV_RESULTS.csv"
STEP2_METRICS = ROOT / "AGRIFUSION_RANDOM_FOREST_METRICS.csv"
STEP2_CV = ROOT / "AGRIFUSION_RANDOM_FOREST_CV_RESULTS.csv"
STEP3_METRICS = ROOT / "AGRIFUSION_XGBOOST_METRICS.csv"
STEP3_CV = ROOT / "AGRIFUSION_XGBOOST_CV_RESULTS.csv"
STEP4_METRICS = ROOT / "AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv"
STEP5_METRICS = ROOT / "AGRIFUSION_ABLATION_METRICS.csv"
STEP6_METRICS = ROOT / "AGRIFUSION_ADVANCED_MODEL_METRICS.csv"
STEP7_METRICS = ROOT / "AGRIFUSION_MULTITASK_METRICS.csv"
STEP7_DIR = ROOT / "services/api/model_development/phase6_step7_output"
STEP8_DIR = ROOT / "services/api/model_development/phase6_step8_output"
RETROSPECTIVE_TEST_CSV = ROOT / "model_evaluation/results/regression_results.csv"

PYTHON311_EXE = Path(r"C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return int(path.stat().st_size)
    if path.is_dir():
        return int(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()))
    return 0


def verify_torch_candidates_on_validation() -> dict[str, Any]:
    """Verify exact PyTorch reload parity on validation (`n=1,500`) without touching `test`."""
    from model_development.multitask_dataset import load_dev_multitask_dataframe

    dev_df = load_dev_multitask_dataframe()
    val_df = dev_df.loc[dev_df["primary_split"] == "validation"].copy().reset_index(drop=True)
    val_packed = pack_sequences_from_df(val_df)
    idx_all = np.arange(len(val_df), dtype=np.int64)
    idx_one = np.array([0], dtype=np.int64)
    results: dict[str, Any] = {}

    single_specs = [
        ("S6_D01_ph_clean", STEP6_DIR / "models/D01_ph_clean_s42", STEP6_DIR / "val_predictions/D01_ph_clean_s42_val.parquet", "ph_clean"),
        ("S6_D01_oc_pct_clean", STEP6_DIR / "models/D01_oc_pct_clean_s42", STEP6_DIR / "val_predictions/D01_oc_pct_clean_s42_val.parquet", "oc_pct_clean"),
        ("S6_D05_ph_clean", STEP6_DIR / "models/D05_ph_clean_s42", STEP6_DIR / "val_predictions/D05_ph_clean_s42_val.parquet", "ph_clean"),
        ("S6_D05_oc_pct_clean", STEP6_DIR / "models/D05_oc_pct_clean_s42", STEP6_DIR / "val_predictions/D05_oc_pct_clean_s42_val.parquet", "oc_pct_clean"),
        ("S6_D05_moddrop15_ph_clean", STEP6_DIR / "models/D05_ph_clean_moddrop15_s42", None, "ph_clean"),
        ("S6_D05_moddrop15_oc_pct_clean", STEP6_DIR / "models/D05_oc_pct_clean_moddrop15_s42", None, "oc_pct_clean"),
    ]
    for model_id, m_dir, vp_path, target in single_specs:
        meta = json.loads((m_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
        exp = EXPERIMENT_BY_ID[meta["experiment_id"]]
        pm = meta["preprocessor"]
        prep = TemporalFoldPreprocessor(tuple(pm["seq_sensors"]), list(pm["static_cols"]))
        prep.y_mean, prep.y_std = float(pm["y_mean"]), float(pm["y_std"])
        prep.static_out_dim = int(pm["static_out_dim"])
        prep.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in pm["seq_mean"].items()}
        prep.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in pm["seq_std"].items()}
        st_p = m_dir / "static_transformer.joblib"
        if st_p.exists():
            prep.static_transformer = joblib.load(st_p)
        model = build_model_for_experiment(exp.arch_family, exp.seq_sensors, prep.static_out_dim)
        model.load_state_dict(torch.load(m_dir / "model_state.pt", map_location="cpu", weights_only=True))
        model.eval()
        bundle = _to_tensor_bundle(prep.transform_sequences(val_packed, idx_all), prep.transform_static(val_df, idx_all), np.zeros(len(val_df), dtype=np.float32), exp.seq_sensors)
        preds = np.asarray(predict_bundle(model, bundle, prep, exp.seq_sensors), dtype=np.float64)
        b_one = _to_tensor_bundle(prep.transform_sequences(val_packed, idx_one), prep.transform_static(val_df, idx_one), np.zeros(1, dtype=np.float32), exp.seq_sensors)
        one_pred = float(predict_bundle(model, b_one, prep, exp.seq_sensors)[0])
        if vp_path is not None and vp_path.exists():
            saved_df = pq.read_table(vp_path).to_pandas()
            col = "y_pred" if "y_pred" in saved_df.columns else "predicted_value"
            max_diff = float(np.max(np.abs(preds - saved_df[col].to_numpy(dtype=np.float64))))
        else:
            # Verify two consecutive fresh reloads agree identically
            model2 = build_model_for_experiment(exp.arch_family, exp.seq_sensors, prep.static_out_dim)
            model2.load_state_dict(torch.load(m_dir / "model_state.pt", map_location="cpu", weights_only=True))
            model2.eval()
            preds2 = np.asarray(predict_bundle(model2, bundle, prep, exp.seq_sensors), dtype=np.float64)
            max_diff = float(np.max(np.abs(preds - preds2)))
        results[model_id] = {
            "target": target,
            "validation_rows_verified": int(len(preds)),
            "param_count": int(meta["param_count"]),
            "reload_max_abs_diff": max_diff,
            "val0_sample_uid": str(val_df.iloc[0]["sample_uid"]),
            "val0_reproduced_pred": one_pred,
            "val0_measured_true": float(val_df.iloc[0][target]),
            "passed": bool(max_diff <= 1e-4 and np.all(np.isfinite(preds))),
        }

    for eid in ("M01", "M02", "M03", "M03_cap", "M04", "M05"):
        m_dir = STEP7_DIR / "models" / f"{eid}_s42"
        spec = MULTITASK_BY_ID[eid]
        meta = json.loads((m_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
        bm = meta["preprocessor"]["base"]
        prep = MultitaskFoldPreprocessor(tuple(bm["seq_sensors"]), list(bm["static_cols"]))
        prep.target_mean = {k: float(v) for k, v in meta["preprocessor"]["target_mean"].items()}
        prep.target_std = {k: float(v) for k, v in meta["preprocessor"]["target_std"].items()}
        prep.base.y_mean, prep.base.y_std = float(bm["y_mean"]), float(bm["y_std"])
        prep.base.static_out_dim = int(bm["static_out_dim"])
        prep.base.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_mean"].items()}
        prep.base.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_std"].items()}
        st_p = m_dir / "static_transformer.joblib"
        if st_p.exists():
            prep.base.static_transformer = joblib.load(st_p)
        model = build_multitask_model(spec.backbone, spec.seq_sensors, prep.base.static_out_dim, spec.cross_task_attention, spec.capacity_control, spec.modality_dropout_p)
        model.load_state_dict(torch.load(m_dir / "model_state.pt", map_location="cpu", weights_only=True))
        model.eval()
        dummy = {"y_ph_norm": np.zeros(len(val_df), dtype=np.float32), "y_oc_norm": np.zeros(len(val_df), dtype=np.float32), "mask_ph": np.ones(len(val_df), dtype=np.float32), "mask_oc": np.ones(len(val_df), dtype=np.float32)}
        bundle = _to_mt_bundle(prep.transform_sequences(val_packed, idx_all), prep.transform_static(val_df, idx_all), dummy, spec.seq_sensors)
        p_ph, p_oc = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors)
        dummy1 = {"y_ph_norm": np.zeros(1, dtype=np.float32), "y_oc_norm": np.zeros(1, dtype=np.float32), "mask_ph": np.ones(1, dtype=np.float32), "mask_oc": np.ones(1, dtype=np.float32)}
        b1 = _to_mt_bundle(prep.transform_sequences(val_packed, idx_one), prep.transform_static(val_df, idx_one), dummy1, spec.seq_sensors)
        one_ph, one_oc = predict_multitask_bundle(model, b1, prep, spec.seq_sensors)
        ph_saved = pq.read_table(STEP7_DIR / "val_predictions" / f"{eid}_ph_clean_s42_val.parquet").to_pandas()["y_pred"].to_numpy(dtype=np.float64)
        oc_saved = pq.read_table(STEP7_DIR / "val_predictions" / f"{eid}_oc_pct_clean_s42_val.parquet").to_pandas()["y_pred"].to_numpy(dtype=np.float64)
        diff_ph = float(np.max(np.abs(p_ph - ph_saved)))
        diff_oc = float(np.max(np.abs(p_oc - oc_saved)))
        results[f"S7_{eid}"] = {
            "target": "ph_clean,oc_pct_clean",
            "validation_rows_verified": int(len(val_df)),
            "param_count": int(meta["param_count"]),
            "reload_max_abs_diff_ph": diff_ph,
            "reload_max_abs_diff_oc": diff_oc,
            "val0_sample_uid": str(val_df.iloc[0]["sample_uid"]),
            "val0_reproduced_ph": float(one_ph[0]),
            "val0_reproduced_oc": float(one_oc[0]),
            "passed": bool(diff_ph <= 1e-4 and diff_oc <= 1e-4),
        }

    return results


def build_unified_comparison_table() -> pd.DataFrame:
    """Assemble all 98 trained heads across Steps 1-7 with dev CV, Val, Moran's I, stability, stress & retrospective test."""
    retro_df = pd.read_csv(RETROSPECTIVE_TEST_CSV)

    # Load CV + Val development lookups keyed by (model_id, target)
    dev: dict[tuple[str, str], dict[str, Any]] = {}

    s1_m = pd.read_csv(STEP1_METRICS)
    s1_cv = pd.read_csv(STEP1_CV)
    s1_cv_sum = s1_cv[s1_cv["split"] == "spatial_cv_out_of_fold"]
    for _, r in s1_m.iterrows():
        key = (f"S1_{r['algorithm']}_{r['target']}", str(r["target"]))
        c = s1_cv_sum[(s1_cv_sum["target"] == r["target"]) & (s1_cv_sum["algorithm"] == r["algorithm"])]
        dev[key] = {
            "cv_mae": float(c.iloc[0]["cv_mae_mean"]) if len(c) else None,
            "cv_mae_std": float(c.iloc[0]["mae_std"]) if len(c) else None,
            "cv_rmse": float(c.iloc[0]["cv_rmse_mean"]) if len(c) else None,
            "cv_r2": float(c.iloc[0]["cv_r2_mean"]) if len(c) else None,
            "val_mae": float(r["mae"]),
            "val_rmse": float(r["rmse"]),
            "val_r2": float(r["r2"]),
            "val_bias": float(r["mean_bias_pred_minus_true"]),
            "val_median_ae": float(r["median_absolute_error"]),
            "train_seconds": float(r["training_seconds"]),
        }

    s2_m = pd.read_csv(STEP2_METRICS)
    s2_cv = pd.read_csv(STEP2_CV)
    s2_cv_sum = s2_cv[s2_cv["split"] == "spatial_cv_out_of_fold"]
    for _, r in s2_m.iterrows():
        key = (f"S2_rf_{r['target']}", str(r["target"]))
        c = s2_cv_sum[s2_cv_sum["target"] == r["target"]]
        dev[key] = {
            "cv_mae": float(c.iloc[0]["cv_mae_mean"]) if len(c) else None,
            "cv_mae_std": float(c.iloc[0]["cv_mae_std"]) if len(c) else None,
            "cv_rmse": float(c.iloc[0]["cv_rmse_mean"]) if len(c) else None,
            "cv_r2": float(c.iloc[0]["cv_r2_mean"]) if len(c) else None,
            "val_mae": float(r["mae"]),
            "val_rmse": float(r["rmse"]),
            "val_r2": float(r["r2"]),
            "val_bias": float(r["mean_bias_pred_minus_true"]),
            "val_median_ae": float(r["median_absolute_error"]),
            "train_seconds": float(r["training_seconds"]),
        }

    s3_m = pd.read_csv(STEP3_METRICS)
    s3_cv = pd.read_csv(STEP3_CV)
    s3_cv_sum = s3_cv[s3_cv["split"] == "spatial_cv_out_of_fold"]
    for _, r in s3_m.iterrows():
        key = (f"S3_xgb_{r['target']}", str(r["target"]))
        c = s3_cv_sum[s3_cv_sum["target"] == r["target"]]
        dev[key] = {
            "cv_mae": float(c.iloc[0]["cv_mae_mean"]) if len(c) else None,
            "cv_mae_std": float(c.iloc[0]["cv_mae_std"]) if len(c) else None,
            "cv_rmse": float(c.iloc[0]["cv_rmse_mean"]) if len(c) else None,
            "cv_r2": float(c.iloc[0]["cv_r2_mean"]) if len(c) else None,
            "val_mae": float(r["mae"]),
            "val_rmse": float(r["rmse"]),
            "val_r2": float(r["r2"]),
            "val_bias": float(r["mean_bias_pred_minus_true"]),
            "val_median_ae": float(r["median_absolute_error"]),
            "train_seconds": float(r["training_seconds"]),
        }

    for _, r in pd.read_csv(STEP4_METRICS).iterrows():
        algo = str(r["algorithm"]).replace("optimized_", "")
        key = (f"S4_opt_{algo}_{r['target']}", str(r["target"]))
        dev[key] = {
            "cv_mae": float(r["tuning_cv_mean_mae"]),
            "cv_mae_std": float(r["tuning_cv_fold_mae_std"]),
            "cv_rmse": float(r["tuning_cv_mean_rmse"]),
            "cv_r2": float(r["tuning_cv_mean_r2"]),
            "val_mae": float(r["mae"]),
            "val_rmse": float(r["rmse"]),
            "val_r2": float(r["r2"]),
            "val_bias": float(r["mean_bias_pred_minus_true"]),
            "val_median_ae": float(r["median_absolute_error"]),
            "train_seconds": float(r["training_seconds"]),
        }

    for _, r in pd.read_csv(STEP5_METRICS).iterrows():
        key = (f"S5_{r['experiment_id']}_{r['algorithm']}_{r['target']}", str(r["target"]))
        dev[key] = {
            "cv_mae": float(r["cv_mean_mae"]),
            "cv_mae_std": float(r["cv_fold_mae_std"]),
            "cv_rmse": float(r["cv_mean_rmse"]),
            "cv_r2": float(r["cv_mean_r2"]),
            "val_mae": float(r["val_mae"]),
            "val_rmse": float(r["val_rmse"]),
            "val_r2": float(r["val_r2"]),
            "val_bias": float(r["val_mean_bias"]),
            "val_median_ae": float(r["val_median_ae"]),
            "train_seconds": float(r["train_seconds"]) + float(r["cv_seconds"]),
        }

    for _, r in pd.read_csv(STEP6_METRICS).iterrows():
        key = (f"S6_{r['experiment_id']}_{r['target']}", str(r["target"]))
        dev[key] = {
            "cv_mae": float(r["cv_mean_mae"]),
            "cv_mae_std": float(r["cv_fold_mae_std"]),
            "cv_rmse": float(r["cv_mean_rmse"]),
            "cv_r2": float(r["cv_mean_r2"]),
            "val_mae": float(r["val_mae"]),
            "val_rmse": float(r["val_rmse"]),
            "val_r2": float(r["val_r2"]),
            "val_bias": float(r["val_mean_bias"]),
            "val_median_ae": float(r["val_median_ae"]),
            "train_seconds": float(r["train_seconds"]) + float(r["cv_seconds"]),
        }

    s6_mod_p = STEP6_DIR / "modality_dropout_summary.csv"
    if s6_mod_p.exists():
        for _, r in pd.read_csv(s6_mod_p).iterrows():
            key = (f"S6_D05_moddrop15_{r['target']}", str(r["target"]))
            dev[key] = {
                "cv_mae": None,
                "cv_mae_std": None,
                "cv_rmse": None,
                "cv_r2": None,
                "val_mae": float(r["val_mae"]),
                "val_rmse": float(r["val_rmse"]),
                "val_r2": float(r["val_r2"]),
                "val_bias": None,
                "val_median_ae": None,
                "train_seconds": None,
            }

    for _, r in pd.read_csv(STEP7_METRICS).iterrows():
        key = (f"S7_{r['experiment_id']}", str(r["target"]))
        dev[key] = {
            "cv_mae": float(r["cv_mean_mae"]),
            "cv_mae_std": float(r["cv_fold_mae_std"]),
            "cv_rmse": float(r["cv_mean_rmse"]),
            "cv_r2": float(r["cv_mean_r2"]),
            "val_mae": float(r["val_mae"]),
            "val_rmse": float(r["val_rmse"]),
            "val_r2": float(r["val_r2"]),
            "val_bias": float(r["val_mean_bias"]),
            "val_median_ae": float(r["val_median_ae"]),
            "train_seconds": float(r["train_seconds"]) + float(r["cv_seconds"]),
        }

    # Moran's I lookup
    moran_map: dict[tuple[str, str], float] = {}
    for p in (STEP6_DIR / "spatial_moran_i.csv", STEP7_DIR / "spatial_moran_i.csv"):
        if p.exists():
            for _, r in pd.read_csv(p).iterrows():
                mid = str(r["model_id"])
                tgt = str(r["target"])
                if mid in ("D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08"):
                    moran_map[(f"S6_{mid}_{tgt}", tgt)] = float(r["moran_i"])
                elif mid.startswith("M0"):
                    moran_map[(f"S7_{mid}", tgt)] = float(r["moran_i"])
                elif mid == "XGB_A11":
                    moran_map[(f"S4_opt_xgboost_{tgt}", tgt)] = float(r["moran_i"])
                elif mid == "RF_A10":
                    moran_map[(f"S5_A10_random_forest_{tgt}", tgt)] = float(r["moran_i"])

    # Stress-test lookup (mask_all_satellites & mask_weather)
    stress_map: dict[tuple[str, str], dict[str, float]] = {}
    for sp, prefix in ((STEP6_DIR / "missing_modality_stress_results.csv", "S6"), (STEP7_DIR / "missing_modality_stress_results.csv", "S7")):
        if sp.exists():
            sdf = pd.read_csv(sp)
            id_col = "model_variant" if "model_variant" in sdf.columns else "experiment_id"
            for _, r in sdf.iterrows():
                raw_id = str(r[id_col])
                tgt = str(r["target"])
                mid = f"S6_{raw_id}_{tgt}" if prefix == "S6" else f"S7_{raw_id}"
                d = stress_map.setdefault((mid, tgt), {})
                if r["scenario"] == "mask_all_satellites":
                    d["all_sat_outage_pct"] = float(r["pct_degradation"])
                elif r["scenario"] == "mask_weather":
                    d["weather_outage_pct"] = float(r["pct_degradation"])

    # Seed stability std lookup
    seed_std_map: dict[tuple[str, str], float] = {}
    for p, pref in ((STEP6_DIR / "seed_stability_results.csv", "S6"), (STEP7_DIR / "seed_stability_results.csv", "S7")):
        if p.exists():
            ss = pd.read_csv(p)
            for (eid, tgt), grp in ss.groupby(["experiment_id", "target"]):
                mid = f"S6_{eid}_{tgt}" if pref == "S6" else f"S7_{eid}"
                seed_std_map[(mid, str(tgt))] = float(grp["val_mae"].std(ddof=1))

    def _compat_class(mid: str, mod_scope: str) -> str:
        low = mod_scope.lower()
        if "a04" in mid.lower() or "a10" in mid.lower() or mid.startswith("S6_D01") or mid.startswith("S7_M01") or mid.startswith("S7_M02"):
            return "Requires feature alignment (archive weather_features + MERIT TWI; zero satellite blockers)"
        return "Not ready for deployment (requires GEE sigma0 SAR, 45d/60d sequence store, archive weather & MERIT TWI adapters)"

    rows: list[dict[str, Any]] = []
    for _, r in retro_df.iterrows():
        mid = str(r["model_id"])
        tgt = str(r["target"])
        d = dev.get((mid, tgt), {})
        st = stress_map.get((mid, tgt), {})
        rows.append({
            "model_id": mid,
            "head_id": str(r["head_id"]),
            "phase_step": str(r["phase_step"]),
            "experiment_id": str(r["experiment_id"]),
            "display_name": str(r["display_name"]),
            "model_family": str(r["model_family"]),
            "target": tgt,
            "modality_scope": str(r["modality_scope"]),
            "predictor_count": int(r["predictor_count"]),
            "param_count": None if pd.isna(r.get("param_count")) else int(r["param_count"]),
            "artifact_bytes": int(r["artifact_bytes"]),
            "artifact_mb": float(r["artifact_mb"]),
            "dev_cv_mae": d.get("cv_mae"),
            "dev_cv_mae_std": d.get("cv_mae_std"),
            "dev_cv_rmse": d.get("cv_rmse"),
            "dev_cv_r2": d.get("cv_r2"),
            "dev_val_mae": d.get("val_mae"),
            "dev_val_rmse": d.get("val_rmse"),
            "dev_val_r2": d.get("val_r2"),
            "dev_val_bias": d.get("val_bias"),
            "dev_val_median_ae": d.get("val_median_ae"),
            "dev_train_plus_cv_seconds": d.get("train_seconds"),
            "dev_val_moran_i": moran_map.get((mid, tgt)),
            "dev_seed_std_mae": seed_std_map.get((mid, tgt)),
            "dev_all_sat_outage_deg_pct": st.get("all_sat_outage_pct"),
            "dev_weather_outage_deg_pct": st.get("weather_outage_pct"),
            "retrospective_test_mae": float(r["mae"]),
            "retrospective_test_rmse": float(r["rmse"]),
            "retrospective_test_r2": float(r["r2"]),
            "retrospective_test_bias": float(r["mean_bias_pred_minus_true"]),
            "retrospective_test_median_ae": float(r["median_ae"]),
            "retrospective_test_exposed_date": "2026-12-17",
            "inference_ms_per_sample": float(r["inference_ms_per_sample"]),
            "compatibility_status": _compat_class(mid, str(r["modality_scope"])),
        })

    comp_df = pd.DataFrame(rows)
    comp_df["dev_val_rank_by_mae"] = (
        comp_df.groupby("target")["dev_val_mae"].rank(method="min", ascending=True)
    )
    comp_df = comp_df.sort_values(["target", "dev_val_rank_by_mae", "model_id"]).reset_index(drop=True)
    comp_df.to_csv(ROOT / "AGRIFUSION_FINAL_MODEL_COMPARISON.csv", index=False)
    return comp_df


def build_final_registry_and_artifacts(
    comp_df: pd.DataFrame,
    tab_verify: dict[str, Any],
    torch_verify: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Select final models strictly on development evidence and verify artifact SHA-256 checksums."""
    from model_evaluation.model_loader import discover_trained_models

    entries = {e.model_id: e for e in discover_trained_models()}

    def _row(mid: str, tgt: str) -> dict[str, Any]:
        sub = comp_df[(comp_df["model_id"] == mid) & (comp_df["target"] == tgt)]
        if len(sub) == 0:
            raise KeyError(f"Missing row in unified table for {mid} / {tgt}")
        return sub.iloc[0].to_dict()

    # Formal Development-Evidence Selections (ZERO test leakage in selection decision)
    selections_spec = [
        (
            "recommended_soil_ph_model",
            "Recommended Soil pH Model",
            "S4_opt_xgboost_ph_clean",
            "ph_clean",
            "Lowest development validation MAE (0.51865 pH units), RMSE (0.67840), highest validation R² (0.4368), lowest Moran's I spatial residual autocorrelation (0.1833), and fast 0.015 ms/sample CPU execution across 126 multimodal covariates. Paired SAR-free variant S5_A12_xgboost_ph_clean (0.51932) removes Sentinel-1 sigma0 blockers at +0.00067 pH cost.",
            "Not ready for deployment",
        ),
        (
            "recommended_soil_oc_model",
            "Recommended Soil Organic Carbon Model (Research DL)",
            "S6_D01_oc_pct_clean",
            "oc_pct_clean",
            "Best balanced development MAE (0.24355 pp), strong RMSE (0.39137) and R² (0.1893) using only 44 static weather+terrain predictors (5,441 params, 37 KB) while avoiding M02's severe downward bias (-0.06500 pp) and lower R² (0.1791). RF A10 (0.25606 MAE, +0.00301 bias) is retained as unbiased tail-calibration companion.",
            "Requires feature alignment",
        ),
        (
            "recommended_unbiased_oc_tree",
            "Recommended Unbiased Tree Calibration Companion (Soil OC & Zero-Satellite pH)",
            "S5_A10_random_forest_oc_pct_clean",
            "oc_pct_clean",
            "Strongest traditional tree OC model (Dev Val MAE=0.25606, RMSE=0.39538, R²=0.1725) with near-zero signed mean bias (+0.00301 pp), using only 44 weather+terrain predictors with zero satellite sensor dependency (companion RF A10 pH=0.52032).",
            "Requires feature alignment",
        ),
        (
            "recommended_unified_multitask_model",
            "Recommended Unified Multitask Research Model",
            "S7_M03",
            "ph_clean,oc_pct_clean",
            "Only Step 7 multitask configuration demonstrating positive transfer on both targets (pH +1.15% at 0.53467, OC +0.08% at 0.24449), best balanced SD-normalized Dev MAE, strong R² (0.3980 pH, 0.1859 OC), and cleaner simplicity (54,405 params) without cross-task attention degradation (M04=-4.56% pH).",
            "Not ready for deployment",
        ),
        (
            "recommended_lightweight_baseline_ph",
            "Recommended Ultra-Lightweight Static Model (Soil pH)",
            "S6_D01_ph_clean",
            "ph_clean",
            "Ultra-compact 5,441-parameter (37 KB) static weather+terrain MLP requiring zero satellite imagery/sequences (Dev Val MAE=0.54552, R²=0.3611; near-zero bias=-0.03329); linear baseline Ridge S1_ridge_ph_clean (20 KB, MAE=0.58168) retained for pure linear interpretability.",
            "Requires feature alignment",
        ),
        (
            "recommended_linear_interpretable_oc",
            "Recommended Linear Interpretable Baseline (Soil OC)",
            "S1_ridge_oc_pct_clean",
            "oc_pct_clean",
            "Deterministic closed-form L2 linear baseline (20 KB, Dev Val MAE=0.27413, R²=0.1122) providing transparent feature-weight auditability.",
            "Not ready for deployment",
        ),
        (
            "recommended_missing_modality_fallback_multitask",
            "Recommended Missing-Modality Fallback Multitask Model",
            "S7_M05",
            "ph_clean,oc_pct_clean",
            "Trained with controlled p=0.15 satellite modality dropout: limits complete all-satellite outage degradation to +1.58% (pH) and +0.36% (OC) vs +5.23%/+6.72% in M04, and cuts Landsat outage pH degradation from +19.34% (M04) to +1.03%.",
            "Not ready for deployment",
        ),
        (
            "recommended_missing_modality_fallback_single",
            "Recommended Missing-Modality Fallback Single-Target Model (pH)",
            "S6_D05_moddrop15_ph_clean",
            "ph_clean",
            "Single-target D05 Temporal CNN with p=0.15 modality dropout: preserves clean Dev Val MAE (0.54052, R²=0.3893) while reducing all-satellite outage pH degradation from +9.11% (D05) to +5.46%.",
            "Not ready for deployment",
        ),
    ]

    selections_out: dict[str, Any] = {}
    registry_checksums: dict[str, dict[str, Any]] = {}
    artifact_entries: list[dict[str, Any]] = []
    seen_artifact_paths: set[str] = set()

    def _add_path_hash(p_str: str, category: str) -> list[dict[str, Any]]:
        p = Path(p_str)
        hashed = []
        files = [p] if p.is_file() else sorted([f for f in p.rglob("*") if f.is_file()])
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            info = {"sha256": _sha256(f), "bytes": int(f.stat().st_size), "category": category}
            registry_checksums[rel] = info
            hashed.append({"path": rel, **info})
        return hashed

    for role_key, role_label, mid, tgt_str, rationale, deploy_status in selections_spec:
        entry = entries[mid]
        main_tgt = tgt_str.split(",")[0]
        r_main = _row(mid, main_tgt)
        verify_rec = tab_verify.get(mid) or torch_verify.get(mid, {})

        files_info = _add_path_hash(entry.artifact_path, f"selected_model_{role_key}")
        if entry.preprocessor_path:
            files_info.extend(_add_path_hash(entry.preprocessor_path, f"selected_preprocessor_{role_key}"))

        sec_metrics = {}
        if "," in tgt_str:
            for t in tgt_str.split(","):
                rt = _row(mid, t)
                sec_metrics[t] = {
                    "dev_cv_mae": rt["dev_cv_mae"],
                    "dev_val_mae": rt["dev_val_mae"],
                    "dev_val_rmse": rt["dev_val_rmse"],
                    "dev_val_r2": rt["dev_val_r2"],
                    "dev_val_bias": rt["dev_val_bias"],
                    "retrospective_test_mae": rt["retrospective_test_mae"],
                    "retrospective_test_rmse": rt["retrospective_test_rmse"],
                    "retrospective_test_r2": rt["retrospective_test_r2"],
                    "retrospective_test_bias": rt["retrospective_test_bias"],
                }

        selections_out[role_key] = {
            "role_label": role_label,
            "model_id": mid,
            "target": tgt_str,
            "phase_step": entry.phase_step,
            "model_family": entry.model_family,
            "runtime_env": entry.runtime_env,
            "modality_scope": entry.modality_scope,
            "artifact_path": Path(entry.artifact_path).relative_to(ROOT).as_posix(),
            "preprocessor_path": Path(entry.preprocessor_path).relative_to(ROOT).as_posix() if entry.preprocessor_path else None,
            "artifact_bytes": int(r_main["artifact_bytes"]),
            "param_count": r_main["param_count"],
            "dev_val_mae": r_main["dev_val_mae"],
            "dev_val_rmse": r_main["dev_val_rmse"],
            "dev_val_r2": r_main["dev_val_r2"],
            "dev_val_bias": r_main["dev_val_bias"],
            "dev_cv_mae": r_main["dev_cv_mae"],
            "retrospective_test_mae": r_main["retrospective_test_mae"],
            "retrospective_test_r2": r_main["retrospective_test_r2"],
            "secondary_target_metrics": sec_metrics,
            "selection_basis": "Development evidence ONLY (spatial CV n=7,000 + external validation n=1,500)",
            "selection_rationale": rationale,
            "deployment_readiness": deploy_status,
            "reproducibility_verified": bool(verify_rec.get("passed", False)),
            "reproduced_val0_check": verify_rec,
        }

        if entry.artifact_path not in seen_artifact_paths:
            seen_artifact_paths.add(entry.artifact_path)
            artifact_entries.append({
                "model_id": mid,
                "role_key": role_key,
                "targets": list(entry.targets),
                "runtime_env": entry.runtime_env,
                "files": files_info,
                "reload_verification": verify_rec,
            })

    registry = {
        "schema_version": "6.8.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture",
        "phase_completed": "Phase 6 Step 8",
        "dataset_version": "v1.0.0 (10,000 unique SHC multimodal samples)",
        "split_manifest": "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet",
        "predictor_schema": "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json",
        "seed_primary": 42,
        "test_set_exposure_status": {
            "exposed": True,
            "exposure_date": "2026-12-17",
            "exposure_context": "model_evaluation Streamlit integration retrospective evaluation (n=1,500, zero retraining)",
            "used_for_step8_selection": False,
            "confirmatory_phase7_required": True,
        },
        "model_inventory": {
            "total_saved_bundles": 92,
            "single_target_bundles": 86,
            "dual_head_multitask_bundles": 6,
            "total_prediction_heads": 98,
            "ph_clean_heads": int((comp_df["target"] == "ph_clean").sum()),
            "oc_pct_clean_heads": int((comp_df["target"] == "oc_pct_clean").sum()),
            "production_deployed_models": 0,
        },
        "selections": selections_out,
    }

    manifest = {
        "manifest_version": "6.8.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_selected_bundles": len(artifact_entries),
        "artifacts": artifact_entries,
    }

    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj

    registry = _sanitize_json(registry)
    manifest = _sanitize_json(manifest)
    (ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").write_text(
        json.dumps(registry, indent=2, allow_nan=False), encoding="utf-8"
    )
    (ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    return registry, manifest, registry_checksums


def generate_step8_charts(comp_df: pd.DataFrame) -> list[str]:
    """Generate final research summary charts under phase6_step8_output/charts/."""
    charts_dir = STEP8_DIR / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []

    reps = {
        "ph_clean": [
            ("S1_mean_ph_clean", "Mean Baseline"),
            ("S1_ridge_ph_clean", "Ridge (Step 1)"),
            ("S2_rf_ph_clean", "RF Untuned (Step 2)"),
            ("S3_xgb_ph_clean", "XGB Untuned (Step 3)"),
            ("S4_opt_random_forest_ph_clean", "RF Opt A11 (Step 4)"),
            ("S4_opt_xgboost_ph_clean", "XGB Opt A11 (Step 4)*"),
            ("S5_A12_xgboost_ph_clean", "XGB A12 Opt-WxTer"),
            ("S5_A10_random_forest_ph_clean", "RF A10 Wx+Ter"),
            ("S6_D01_ph_clean", "D01 Static MLP"),
            ("S6_D05_ph_clean", "D05 Temporal CNN"),
            ("S6_D06_ph_clean", "D06 Transformer"),
            ("S6_D07_ph_clean", "D07 Hybrid"),
            ("S7_M01", "M01 Static MT"),
            ("S7_M03", "M03 Shared TCNN MT*"),
            ("S7_M03_cap", "M03_cap Param Ctrl"),
            ("S7_M04", "M04 Cross-Attn"),
            ("S7_M05", "M05 ModDrop Fallback*"),
        ],
        "oc_pct_clean": [
            ("S1_mean_oc_pct_clean", "Mean Baseline"),
            ("S1_median_oc_pct_clean", "Median Baseline"),
            ("S1_ridge_oc_pct_clean", "Ridge (Step 1)"),
            ("S2_rf_oc_pct_clean", "RF Untuned (Step 2)"),
            ("S3_xgb_oc_pct_clean", "XGB Untuned (Step 3)"),
            ("S4_opt_random_forest_oc_pct_clean", "RF Opt A11"),
            ("S4_opt_xgboost_oc_pct_clean", "XGB Opt A11"),
            ("S5_A10_random_forest_oc_pct_clean", "RF A10 Wx+Ter*"),
            ("S6_D01_oc_pct_clean", "D01 Static MLP*"),
            ("S6_D05_oc_pct_clean", "D05 Temporal CNN"),
            ("S6_D06_oc_pct_clean", "D06 Transformer"),
            ("S7_M01", "M01 Static MT"),
            ("S7_M02", "M02 Static CrossAttn"),
            ("S7_M03", "M03 Shared TCNN MT*"),
            ("S7_M03_cap", "M03_cap Param Ctrl"),
            ("S7_M04", "M04 Cross-Attn"),
            ("S7_M05", "M05 ModDrop Fallback*"),
        ],
    }

    # Chart 1: Cross-Generation Trajectory (Val MAE vs Retrospective Test MAE)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, tgt, ttl in zip(axes, ("ph_clean", "oc_pct_clean"), ("Soil pH (pH units)", "Soil Organic Carbon (%)")):
        items = reps[tgt]
        sub_rows = []
        for mid, lbl in items:
            m = comp_df[(comp_df["model_id"] == mid) & (comp_df["target"] == tgt)]
            if len(m):
                r = m.iloc[0]
                sub_rows.append({"label": lbl, "val": float(r["dev_val_mae"]), "test": float(r["retrospective_test_mae"])})
        sdf = pd.DataFrame(sub_rows)
        y = np.arange(len(sdf))
        h = 0.36
        ax.barh(y - h / 2, sdf["val"], height=h, color="#1976D2", label="Dev Validation (n=1,500)")
        ax.barh(y + h / 2, sdf["test"], height=h, color="#2E7D32", alpha=0.85, label="Retrospective Test (n=1,500)")
        ax.set_yticks(y)
        ax.set_yticklabels(sdf["label"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("MAE (Lower = Better)")
        ax.set_title(f"{ttl}\n(* Step 8 Selected Final / Companion Role)")
        ax.legend(fontsize=8)
    fig.suptitle("AgriFusion Phase 6 Step 8 — Complete Progression Across Baselines, Trees, DL & Multitask", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig01_step8_full_progression_mae", charts_dir)
    saved.append("fig01_step8_full_progression_mae")

    # Chart 2: Organic Carbon Bias vs MAE Trade-off (Why M02 was NOT selected over D01/M01/RF A10)
    oc_sub = comp_df[comp_df["target"] == "oc_pct_clean"].dropna(subset=["dev_val_mae", "dev_val_bias", "dev_val_r2"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fam_cols = {"baseline": "#64748B", "random_forest": "#15803D", "xgboost": "#0284C7", "pytorch_single": "#7C3AED", "pytorch_multitask": "#D97706"}
    for fam, grp in oc_sub.groupby("model_family"):
        axes[0].scatter(grp["dev_val_bias"], grp["dev_val_mae"], label=fam, color=fam_cols.get(fam, "#333"), s=55, alpha=0.8)
        axes[1].scatter(grp["dev_val_r2"], grp["dev_val_mae"], label=fam, color=fam_cols.get(fam, "#333"), s=55, alpha=0.8)
    for mid, txt in [("S7_M02", "M02"), ("S6_D01_oc_pct_clean", "D01*"), ("S7_M01", "M01"), ("S7_M03", "M03*"), ("S5_A10_random_forest_oc_pct_clean", "RF A10*")]:
        m = oc_sub[oc_sub["model_id"] == mid]
        if len(m):
            r = m.iloc[0]
            axes[0].annotate(txt, (r["dev_val_bias"], r["dev_val_mae"]), xytext=(4, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
            axes[1].annotate(txt, (r["dev_val_r2"], r["dev_val_mae"]), xytext=(4, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    axes[0].axvline(0.0, color="#DC2626", ls="--", lw=1.1)
    axes[0].set_xlabel("Validation Mean Signed Bias (Pred - True, %)")
    axes[0].set_ylabel("Validation MAE (%)")
    axes[0].set_title("OC Bias vs MAE: Huber Shift vs Calibration")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Validation R²")
    axes[1].set_ylabel("Validation MAE (%)")
    axes[1].set_title("OC Variance Explained (R²) vs MAE")
    fig.suptitle("Phase 6 Step 8 — Organic Carbon Bias–Variance Trade-Off Across 49 Trained Models", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig02_step8_oc_bias_vs_r2_tradeoff", charts_dir)
    saved.append("fig02_step8_oc_bias_vs_r2_tradeoff")

    return saved


def finalize_step8_checksums(registry_checksums: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Write deterministic non-self-referential SHA-256 checksums for all Step 8 artifacts & reports."""
    final_files: dict[str, dict[str, Any]] = dict(registry_checksums)

    step8_deliverables = [
        "AGRIFUSION_FINAL_MODEL_REGISTRY.json",
        "AGRIFUSION_FINAL_MODEL_COMPARISON.csv",
        "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json",
        "PHASE_6_STEP_8_FINAL_MODEL_SELECTION_REPORT.md",
        "AGRIFUSION_FINAL_MODEL_SELECTION_CRITERIA.md",
        "AGRIFUSION_FINAL_RESEARCH_FINDINGS.md",
        "AGRIFUSION_FINAL_REPRODUCIBILITY_GUIDE.md",
        "AGRIFUSION_TEST_SET_EXPOSURE_AUDIT.md",
        "AGRIFUSION_FINAL_INFERENCE_COMPATIBILITY_MATRIX.md",
        "AGRIFUSION_MODEL_DEPLOYMENT_READINESS_REPORT.md",
        "AGRIFUSION_SCIENTIFIC_LIMITATIONS_REPORT.md",
        "AGRIFUSION_GUIDE_DEMONSTRATION_REPORT.md",
        "PHASE_6_STEP_8_PROGRESS_HANDOVER.md",
    ]
    for fn in step8_deliverables:
        p = ROOT / fn
        if p.exists():
            final_files[fn] = {"sha256": _sha256(p), "bytes": int(p.stat().st_size), "category": "step8_deliverable"}

    charts_dir = STEP8_DIR / "charts"
    if charts_dir.exists():
        for f in sorted(charts_dir.glob("*")):
            if f.is_file():
                rel = f.relative_to(ROOT).as_posix()
                final_files[rel] = {"sha256": _sha256(f), "bytes": int(f.stat().st_size), "category": "step8_chart"}

    csum_doc = {
        "schema_version": "6.8.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "self_referential_checksum_excluded": True,
        "file_count": len(final_files),
        "files": final_files,
    }
    (ROOT / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json").write_text(json.dumps(csum_doc, indent=2), encoding="utf-8")
    return csum_doc


def run_step8_selection_pipeline() -> dict[str, Any]:
    STEP8_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Run Python 3.11 tabular reproducibility check via subprocess
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT};{API_DIR}"
    proc = subprocess.run(
        [str(PYTHON311_EXE), str(API_DIR / "model_development/final_selection_tabular_check.py")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Tabular verification failed:\n{proc.stdout}\n{proc.stderr}")
    tab_verify = json.loads((STEP8_DIR / "tabular_reproducibility_check.json").read_text(encoding="utf-8"))

    # 2. Run Python 3.14 PyTorch verification
    torch_verify = verify_torch_candidates_on_validation()
    (STEP8_DIR / "torch_reproducibility_check.json").write_text(json.dumps(torch_verify, indent=2), encoding="utf-8")

    # 3. Build unified 98-head comparison CSV & Formal Registry
    comp_df = build_unified_comparison_table()
    registry, manifest, reg_csums = build_final_registry_and_artifacts(comp_df, tab_verify, torch_verify)
    charts = generate_step8_charts(comp_df)

    # 4. Generate Step 8 reports cleanly from computed registry + comparison DataFrame
    from model_development.step8_reports import write_all_step8_reports

    written_reports = write_all_step8_reports(comp_df, registry, manifest, tab_verify, torch_verify)

    # 5. Compute SHA-256 checksums LAST so zero post-checksum edits occur
    csum_doc = finalize_step8_checksums(reg_csums)
    return {
        "total_comparison_rows": int(len(comp_df)),
        "selected_roles": list(registry["selections"].keys()),
        "charts": charts,
        "reports": written_reports,
        "checksum_file_count": int(csum_doc["file_count"]),
    }


if __name__ == "__main__":
    print(json.dumps(run_step8_selection_pipeline(), indent=2))
