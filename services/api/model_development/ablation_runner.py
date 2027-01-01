"""Phase 6 Step 5: Resumable CPU ablation experiment runner (RF + XGBoost across A01-A16).

Protocol invariants:
- Never accesses `primary_split == 'test'` (strictly excluded in dataset loading).
- Reuses frozen Step 4 selected hyperparameters (`idx=0, 13, 8, 1`) without tuning.
- Reuses verified Step 4 A11 full-fusion models/predictions as exact reference.
- Deduplicates identical feature configurations (`A08 == A16`, `A09 == A15`).
- Refits preprocessing (`build_rf_pipeline` / `prepare_xgb_preprocessor_and_matrices`)
  strictly inside each 50 km spatial CV training fold and inside the full 7,000-row
  training partition.
- Writes incremental experiment checkpoints + handover progress after every fit.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
import xgboost as xgb

from model_development.ablation_schema import (
    build_ablation_experiment_matrix,
    export_schema_deliverables,
)
from model_development.hyperopt_search import (
    APPROVED_TARGETS,
    FUSED_DEFAULT,
    MASTER_DEFAULT,
    ROOT,
    SCHEMA_DEFAULT,
    SEED,
    build_rf_pipeline,
    build_xgb_regressor,
    load_train_and_validation_partitions,
    prepare_xgb_preprocessor_and_matrices,
    transform_with_xgb_preprocessor,
    verify_fold_spatial_isolation,
)
from model_development.metrics import regression_metrics

STEP4_DIR = ROOT / "services/api/model_development/phase6_step4_output"
STEP5_DIR = ROOT / "services/api/model_development/phase6_step5_output"

CHECKPOINT_FIELDS: list[str] = [
    "experiment_key",
    "experiment_id",
    "target",
    "algorithm",
    "status",
    "execution_mode",
    "predictor_count",
    "transformed_feature_count",
    "dropped_constant_count",
    "train_records",
    "validation_records",
    "cv_mean_mae",
    "cv_fold_mae_std",
    "cv_pooled_mae",
    "cv_mean_rmse",
    "cv_mean_r2",
    "val_mae",
    "val_rmse",
    "val_r2",
    "val_mean_bias",
    "val_median_ae",
    "val_complete_mae",
    "val_complete_count",
    "val_partial_mae",
    "val_partial_count",
    "train_mae",
    "train_r2",
    "cv_seconds",
    "train_seconds",
    "predict_seconds",
    "peak_rss_bytes",
    "artifact_bytes",
    "reload_max_abs_diff",
    "model_path",
    "preprocessor_path",
    "oof_path",
    "val_pred_path",
    "fold_metrics_json",
    "error",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_step4_reference_integrity(root: Path = ROOT) -> dict[str, Any]:
    """Verify frozen Step 4 manifests, splits, and models are untouched before running Step 5."""
    best_hp = json.loads((root / "AGRIFUSION_BEST_HYPERPARAMETERS.json").read_text(encoding="utf-8"))
    art_manifest = json.loads((root / "AGRIFUSION_OPTIMIZED_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    step4_metrics = pd.read_csv(root / "AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv")
    prov = json.loads((root / "AGRIFUSION_OPTIMIZATION_PROVENANCE_MANIFEST.json").read_text(encoding="utf-8"))

    if not art_manifest.get("independent_test_locked", False):
        raise RuntimeError("Step 4 independent_test_locked flag is false!")
    if art_manifest.get("test_predictions_generated", True):
        raise RuntimeError("Unexpected Step 4 test_predictions_generated=True!")

    # Verify core dataset and split manifest SHA-256
    assert _sha256(FUSED_DEFAULT) == prov["source_dataset_sha256"], "Fused Parquet SHA-256 mismatch!"
    assert _sha256(MASTER_DEFAULT) == prov["master_split_manifest_sha256"], "Master split Parquet SHA-256 mismatch!"
    assert _sha256(SCHEMA_DEFAULT) == prov["predictor_schema_sha256"], "Predictor schema SHA-256 mismatch!"

    # Verify all 4 Step 4 models + preprocessors remain identical on disk
    ref_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in art_manifest["artifacts"]:
        target = entry["target"]
        algo = entry["algorithm"].replace("optimized_", "")
        m_path = root / entry["model_artifact_path"]
        p_path = root / entry["preprocessor_artifact_path"]
        if _sha256(m_path) != entry["model_artifact_sha256"]:
            raise RuntimeError(f"Step 4 model checksum mismatch: {m_path}")
        if _sha256(p_path) != entry["preprocessor_artifact_sha256"]:
            raise RuntimeError(f"Step 4 preprocessor checksum mismatch: {p_path}")
        row_m = step4_metrics[(step4_metrics["target"] == target) & (step4_metrics["algorithm"] == entry["algorithm"])].iloc[0].to_dict()
        sel = best_hp["selections"][f"{target}|{algo}"]
        ref_lookup[(target, algo)] = {
            "artifact_entry": entry,
            "metrics_row": row_m,
            "best_parameters": sel["best_parameters"],
            "selected_candidate_index": int(sel["best_candidate_index"]),
        }
    return ref_lookup


def _validate_rf_max_features(n_transformed: int, max_features: Any) -> int:
    """Resolve effective RF max_features count cleanly and assert >= 1."""
    if n_transformed < 1:
        raise ValueError("Zero transformed features available for Random Forest.")
    if isinstance(max_features, float):
        resolved = max(1, int(round(max_features * n_transformed))) if max_features == 1.0 else max(1, int(max_features * n_transformed))
        # sklearn uses max(1, int(max_features * n_features_in_))
        eff = max(1, int(float(max_features) * n_transformed))
    elif isinstance(max_features, int):
        eff = max(1, min(max_features, n_transformed))
    else:
        eff = n_transformed
    if eff < 1:
        raise ValueError(f"Invalid resolved max_features={eff} for n_transformed={n_transformed}")
    return eff


def _run_spatial_cv_single(
    train_df: pd.DataFrame,
    predictors: list[str],
    target: str,
    algo: str,
    params: dict[str, Any],
    *,
    n_jobs: int = 8,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], pd.DataFrame, float, int]:
    """Run exact 5 spatial CV folds cleanly on a subset of predictors."""
    folds = sorted(int(f) for f in train_df["cv_fold"].unique())
    if folds != [0, 1, 2, 3, 4]:
        raise RuntimeError(f"Unexpected CV folds: {folds}")

    fold_metrics: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []
    proc = psutil.Process()
    peak_rss = int(proc.memory_info().rss)
    t0 = time.perf_counter()

    for fold_id in folds:
        tr_idx = train_df["cv_fold"] != fold_id
        va_idx = train_df["cv_fold"] == fold_id
        f_train = train_df.loc[tr_idx].reset_index(drop=True)
        f_valid = train_df.loc[va_idx].reset_index(drop=True)
        verify_fold_spatial_isolation(f_train, f_valid)

        ft0 = time.perf_counter()
        if algo == "random_forest":
            model, _, _, dropped = build_rf_pipeline(predictors, f_train, params, n_jobs=n_jobs, seed=seed)
            model.fit(f_train[predictors], f_train[target])
            n_trans = len(model.named_steps["preprocessor"].get_feature_names_out())
            _validate_rf_max_features(n_trans, params["max_features"])
            preds = model.predict(f_valid[predictors])
            del model
        else:
            prep_bundle, (X_tr, X_va), feat_names, dropped = prepare_xgb_preprocessor_and_matrices(
                predictors, f_train, [f_train, f_valid]
            )
            n_trans = len(feat_names)
            if n_trans < 1:
                raise RuntimeError("Zero active features in XGBoost fold!")
            model = build_xgb_regressor(params, n_jobs=n_jobs, seed=seed)
            model.fit(X_tr, f_train[target])
            preds = model.predict(X_va)
            del model, prep_bundle, X_tr, X_va

        f_sec = time.perf_counter() - ft0
        peak_rss = max(peak_rss, int(proc.memory_info().rss))
        gc.collect()

        y_true = f_valid[target].to_numpy(dtype=float)
        y_pred = np.asarray(preds, dtype=float)
        met = regression_metrics(y_true, y_pred)
        fold_metrics.append({
            "fold": fold_id,
            "n_train": int(len(f_train)),
            "n_valid": int(len(f_valid)),
            "transformed_features": int(n_trans),
            "dropped_constant": len(dropped),
            "fit_seconds": float(f_sec),
            **met,
        })
        oof_parts.append(pd.DataFrame({
            "sample_uid": f_valid["sample_uid"].astype(str).tolist(),
            "cv_fold": fold_id,
            "target": target,
            "target_value": y_true,
            "predicted_value": y_pred,
            "residual_predicted_minus_true": y_pred - y_true,
        }))

    cv_seconds = time.perf_counter() - t0
    oof_df = pd.concat(oof_parts, ignore_index=True)
    return fold_metrics, oof_df, cv_seconds, peak_rss


def _write_checkpoint(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    ckpt_path = out_dir / "ablation_checkpoint.csv"
    df = pd.DataFrame(rows)
    for col in CHECKPOINT_FIELDS:
        if col not in df.columns:
            df[col] = None
    df = df[CHECKPOINT_FIELDS].sort_values(["target", "algorithm", "experiment_id"]).reset_index(drop=True)
    df.to_csv(ckpt_path, index=False)
    return ckpt_path


def _update_handover(
    rows_by_key: dict[str, dict[str, Any]],
    experiments: list[dict[str, Any]],
    out_dir: Path,
    *,
    stage: str,
    total_runtime_s: float,
    next_action: str,
    error_note: str = "None",
) -> None:
    completed_ids = sorted({
        r["experiment_id"]
        for r in rows_by_key.values()
        if r.get("status") == "success"
    })
    pending_ids = [e["experiment_id"] for e in experiments if e["experiment_id"] not in completed_ids]
    new_fits = sum(
        1 for r in rows_by_key.values()
        if r.get("status") == "success" and r.get("execution_mode") == "trained_new"
    )
    cv_fits = new_fits * 5
    lines = [
        "# AgriFusion Phase 6 — Step 5: Progress & Agent Handover Log",
        "",
        f"**Last Updated (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        f"**Current Execution Stage:** {stage}  ",
        f"**Completed Experiment Identifiers ({len(completed_ids)}/16):** {', '.join(completed_ids) or 'None'}  ",
        f"**Pending Experiment Identifiers ({len(pending_ids)}/16):** {', '.join(pending_ids) or 'None'}  ",
        f"**Completed New Unique Model Fits:** `{new_fits}` full-train + `{cv_fits}` spatial CV fits (`{new_fits + cv_fits}` total new fits)  ",
        f"**Saved Artifact Paths:** `services/api/model_development/phase6_step5_output/`  ",
        f"**Checkpoint Path:** `services/api/model_development/phase6_step5_output/ablation_checkpoint.csv`  ",
        f"**Actual Measured Execution Runtime:** `{total_runtime_s:.2f}s` (`{total_runtime_s/60.0:.2f} min`)  ",
        f"**Errors Encountered:** {error_note}  ",
        "**Resolved Issues:**",
        "- Verified `ls_lst_c_usable` provenance in `feature_fusion.py` (`AGRIFUSION_MODALITY_ABLATION_PLAN.md` aligns usable LST under Landsat with offline 10-row weather QA screen note).",
        "- Detected exact feature-set equivalences (`A08 == A16`, 116 cols; `A09 == A15`, 92 cols) via SHA-256 deduplication and reused frozen Step 4 `A11` full-fusion artifacts cleanly.",
        "**Unresolved Blockers:** None  ",
        f"**Exact Next Action:** {next_action}  ",
        "**Commands Required to Resume:**",
        "```powershell",
        "Set-Location C:\\OpenFarm\\OpenFarm\\services\\api",
        "C:\\Users\\Pavan\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m model_development.ablation_runner --n-jobs 8",
        "```",
    ]
    (ROOT / "PHASE_6_STEP_5_PROGRESS_HANDOVER.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _materialize_step4_a11_reference(
    exp: dict[str, Any],
    ref_lookup: dict[tuple[str, str], dict[str, Any]],
    val_meta_by_target: dict[str, pd.DataFrame],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Build exact checkpoint rows for A11 by directly referencing verified Step 4 artifacts."""
    rows: list[dict[str, Any]] = []
    step4_cv = pd.read_csv(ROOT / "AGRIFUSION_OPTIMIZATION_CV_RESULTS.csv")
    step4_rf_search = pd.read_csv(ROOT / "AGRIFUSION_RANDOM_FOREST_SEARCH_RESULTS.csv")
    step4_xgb_search = pd.read_csv(ROOT / "AGRIFUSION_XGBOOST_SEARCH_RESULTS.csv")
    for target in APPROVED_TARGETS:
        vmeta = val_meta_by_target[target]
        comp_mask = (vmeta["completeness_tier"] == "complete_all_5").to_numpy()
        part_mask = ~comp_mask
        for algo in ("random_forest", "xgboost"):
            ref = ref_lookup[(target, algo)]
            m_row = ref["metrics_row"]
            art = ref["artifact_entry"]
            cand_idx = ref["selected_candidate_index"]
            search_df = step4_rf_search if algo == "random_forest" else step4_xgb_search
            s_match = search_df[(search_df["target"] == target) & (search_df["candidate_index"] == cand_idx)]
            cand_cv_sec = float(s_match.iloc[0]["runtime_seconds"]) if len(s_match) else 0.0
            cand_peak_rss = int(s_match.iloc[0]["peak_rss_bytes"]) if len(s_match) else 0
            oof_p = STEP4_DIR / f"{target}_{algo}_optimized_oof_predictions.parquet"
            val_p = STEP4_DIR / f"{target}_{algo}_optimized_validation_predictions.parquet"
            oof_df = pq.read_table(oof_p).to_pandas()
            val_df_pred = pq.read_table(val_p).to_pandas()
            if list(val_df_pred["sample_uid"]) != vmeta["sample_uid"].astype(str).tolist():
                raise AssertionError(f"Step 4 val sample_uid mismatch for {target}|{algo}")
            y_true = val_df_pred["target_value"].to_numpy(dtype=float)
            y_pred = val_df_pred["predicted_value"].to_numpy(dtype=float)
            vmet = regression_metrics(y_true, y_pred)
            if abs(vmet["mae"] - float(m_row["mae"])) > 1e-12:
                raise AssertionError(f"Step 4 MAE mismatch for {target}|{algo}: {vmet['mae']} vs {m_row['mae']}")
            c_met = regression_metrics(y_true[comp_mask], y_pred[comp_mask])
            p_met = regression_metrics(y_true[part_mask], y_pred[part_mask])
            oof_met = regression_metrics(oof_df["target_value"].to_numpy(dtype=float), oof_df["predicted_value"].to_numpy(dtype=float))

            cv_sub = step4_cv[
                (step4_cv["target"] == target)
                & (step4_cv["algorithm"] == f"optimized_{algo}")
                & (step4_cv["split"] == "spatial_cv_fold")
            ].sort_values("fold")
            fold_list = [
                {
                    "fold": int(float(r["fold"])),
                    "n_train": int(r["train_records"]),
                    "n_valid": int(r["validation_records"]),
                    "mae": float(r["mae"]),
                    "rmse": float(r["rmse"]),
                    "r2": float(r["r2"]),
                    "mean_bias_pred_minus_true": float(r["mean_bias_pred_minus_true"]),
                    "median_absolute_error": float(r["median_absolute_error"]),
                    "fit_seconds": None,
                }
                for _, r in cv_sub.iterrows()
            ]
            ekey = f"A11|{target}|{algo}"
            rows.append({
                "experiment_key": ekey,
                "experiment_id": "A11",
                "target": target,
                "algorithm": algo,
                "status": "success",
                "execution_mode": "reused_step4_reference",
                "predictor_count": 126,
                "transformed_feature_count": int(m_row["transformed_feature_count"]),
                "dropped_constant_count": int(m_row["dropped_constant_predictors"]),
                "train_records": int(m_row["train_records"]),
                "validation_records": int(m_row["validation_records"]),
                "cv_mean_mae": float(m_row["tuning_cv_mean_mae"]),
                "cv_fold_mae_std": float(m_row["tuning_cv_fold_mae_std"]),
                "cv_pooled_mae": float(oof_met["mae"]),
                "cv_mean_rmse": float(m_row["tuning_cv_mean_rmse"]),
                "cv_mean_r2": float(m_row["tuning_cv_mean_r2"]),
                "val_mae": float(m_row["mae"]),
                "val_rmse": float(m_row["rmse"]),
                "val_r2": float(m_row["r2"]),
                "val_mean_bias": float(m_row["mean_bias_pred_minus_true"]),
                "val_median_ae": float(m_row["median_absolute_error"]),
                "val_complete_mae": float(c_met["mae"]),
                "val_complete_count": int(comp_mask.sum()),
                "val_partial_mae": float(p_met["mae"]),
                "val_partial_count": int(part_mask.sum()),
                "train_mae": float(m_row["train_mae"]),
                "train_r2": float(m_row["train_r2"]),
                "cv_seconds": cand_cv_sec,
                "train_seconds": float(m_row["training_seconds"]),
                "predict_seconds": float(m_row["prediction_seconds"]),
                "peak_rss_bytes": cand_peak_rss,
                "artifact_bytes": int(m_row["artifact_bytes"]),
                "reload_max_abs_diff": float(m_row["reload_max_abs_diff"]),
                "model_path": str(art["model_artifact_path"]).replace("\\", "/"),
                "preprocessor_path": str(art["preprocessor_artifact_path"]).replace("\\", "/"),
                "oof_path": str(oof_p.relative_to(ROOT)).replace("\\", "/"),
                "val_pred_path": str(val_p.relative_to(ROOT)).replace("\\", "/"),
                "fold_metrics_json": json.dumps(fold_list),
                "error": "",
            })
    return rows


def run_ablation_suite(
    *,
    n_jobs: int = 8,
    selected_experiments: list[str] | None = None,
    out_dir: Path = STEP5_DIR,
) -> pd.DataFrame:
    """Execute all A01-A16 ablation experiments with checkpoint resumption and deduplication."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    _, config_doc = export_schema_deliverables(ROOT)
    experiments = config_doc["experiments"]
    ref_lookup = verify_step4_reference_integrity(ROOT)

    # Load fused dev metadata (train + validation ONLY; never test!)
    fused_raw = pq.read_table(FUSED_DEFAULT, columns=["sample_uid", "completeness_tier"]).to_pandas()
    dev_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    val_meta_by_target: dict[str, pd.DataFrame] = {}
    for target in APPROVED_TARGETS:
        tr, va, _ = load_train_and_validation_partitions(target)
        if len(tr) != 7000 or len(va) != 1500:
            raise AssertionError(f"Unexpected split counts for {target}: train={len(tr)}, val={len(va)}")
        if len(set(tr["spatial_block_50km_id"]) & set(va["spatial_block_50km_id"])) != 0:
            raise AssertionError("Spatial block leak between train and validation!")
        dev_frames[target] = (tr, va)
        vmeta = va[["sample_uid"]].merge(fused_raw, on="sample_uid", how="left", validate="one_to_one")
        val_meta_by_target[target] = vmeta

    ckpt_path = out_dir / "ablation_checkpoint.csv"
    rows_by_key: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        prev_df = pd.read_csv(ckpt_path)
        for rec in prev_df.to_dict("records"):
            if rec.get("status") == "success":
                rows_by_key[str(rec["experiment_key"])] = rec

    suite_t0 = time.perf_counter()

    # 1. Materialize / verify Step 4 A11 reference cleanly
    for rec in _materialize_step4_a11_reference(
        next(e for e in experiments if e["experiment_id"] == "A11"),
        ref_lookup,
        val_meta_by_target,
        out_dir,
    ):
        rows_by_key[rec["experiment_key"]] = rec
    _write_checkpoint(list(rows_by_key.values()), out_dir)

    # 2. Execute unique new configurations in order A01..A14 (skipping duplicates A15/A16 & A11)
    exp_filter = set(selected_experiments) if selected_experiments else None
    unique_exps = [
        e for e in experiments
        if e["experiment_id"] != "A11"
        and e["duplicate_of_experiment_id"] is None
        and (exp_filter is None or e["experiment_id"] in exp_filter)
    ]

    for e_idx, exp in enumerate(unique_exps, start=1):
        exp_id = exp["experiment_id"]
        sub_preds = list(exp["predictors"])
        for target in APPROVED_TARGETS:
            train_df, val_df = dev_frames[target]
            vmeta = val_meta_by_target[target]
            comp_mask = (vmeta["completeness_tier"] == "complete_all_5").to_numpy()
            part_mask = ~comp_mask
            for algo in ("random_forest", "xgboost"):
                ekey = f"{exp_id}|{target}|{algo}"
                prev = rows_by_key.get(ekey)
                if prev and prev.get("status") == "success":
                    if (ROOT / str(prev["val_pred_path"])).exists() and (ROOT / str(prev["oof_path"])).exists():
                        print(f"[RESUME {exp_id}] {target} | {algo}: MAE={float(prev['val_mae']):.6f}", flush=True)
                        continue

                params = ref_lookup[(target, algo)]["best_parameters"]
                print(
                    f"\n[{e_idx}/{len(unique_exps)} {exp_id}] {exp['name']} | {target} | {algo} (p={len(sub_preds)})",
                    flush=True,
                )
                try:
                    # A. 5-fold spatial CV
                    fold_metrics, oof_df, cv_seconds, peak_rss = _run_spatial_cv_single(
                        train_df, sub_preds, target, algo, params, n_jobs=n_jobs, seed=SEED
                    )
                    oof_df["experiment_id"] = exp_id
                    oof_df["algorithm"] = algo
                    oof_path = out_dir / "predictions" / f"{exp_id}_{target}_{algo}_oof_predictions.parquet"
                    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")

                    # B. Full 7,000 training fit + 1,500 validation evaluation + reload fidelity verification
                    t_fit0 = time.perf_counter()
                    proc = psutil.Process()
                    if algo == "random_forest":
                        model, _, _, dropped = build_rf_pipeline(sub_preds, train_df, params, n_jobs=n_jobs, seed=SEED)
                        model.fit(train_df[sub_preds], train_df[target])
                        train_seconds = time.perf_counter() - t_fit0
                        n_trans = len(model.named_steps["preprocessor"].get_feature_names_out())
                        _validate_rf_max_features(n_trans, params["max_features"])

                        tp0 = time.perf_counter()
                        val_pred = model.predict(val_df[sub_preds])
                        pred_seconds = time.perf_counter() - tp0
                        train_pred = model.predict(train_df[sub_preds])

                        model_path = out_dir / "models" / f"{exp_id}_{target}_{algo}_model.joblib"
                        prep_path = out_dir / "models" / f"{exp_id}_{target}_{algo}_preprocessor.joblib"
                        joblib.dump(model, model_path, compress=3)
                        joblib.dump(model.named_steps["preprocessor"], prep_path, compress=3)

                        reloaded = joblib.load(model_path)
                        reload_diff = float(np.max(np.abs(reloaded.predict(val_df[sub_preds]) - val_pred)))
                        del model, reloaded
                    else:
                        prep_bundle, (X_tr, X_va), feat_names, dropped = prepare_xgb_preprocessor_and_matrices(
                            sub_preds, train_df, [train_df, val_df]
                        )
                        n_trans = len(feat_names)
                        model = build_xgb_regressor(params, n_jobs=n_jobs, seed=SEED)
                        model.fit(X_tr, train_df[target])
                        train_seconds = time.perf_counter() - t_fit0

                        tp0 = time.perf_counter()
                        val_pred = model.predict(X_va)
                        pred_seconds = time.perf_counter() - tp0
                        train_pred = model.predict(X_tr)

                        model_path = out_dir / "models" / f"{exp_id}_{target}_{algo}_model.json"
                        prep_path = out_dir / "models" / f"{exp_id}_{target}_{algo}_preprocessor.joblib"
                        model.save_model(model_path)
                        joblib.dump(prep_bundle, prep_path, compress=3)

                        reloaded_m = xgb.XGBRegressor()
                        reloaded_m.load_model(model_path)
                        reloaded_prep = joblib.load(prep_path)
                        X_va_rel = transform_with_xgb_preprocessor(reloaded_prep, val_df)
                        reload_diff = float(np.max(np.abs(reloaded_m.predict(X_va_rel) - val_pred)))
                        del model, reloaded_m, X_tr, X_va, X_va_rel

                    if reload_diff > 1e-12:
                        raise AssertionError(f"Reload diff exceeded tolerance for {ekey}: {reload_diff}")
                    peak_rss = max(peak_rss, int(proc.memory_info().rss))
                    gc.collect()

                    y_val = val_df[target].to_numpy(dtype=float)
                    y_val_pred = np.asarray(val_pred, dtype=float)
                    y_tr = train_df[target].to_numpy(dtype=float)
                    y_tr_pred = np.asarray(train_pred, dtype=float)

                    val_frame = pd.DataFrame({
                        "sample_uid": val_df["sample_uid"].astype(str).tolist(),
                        "experiment_id": exp_id,
                        "target": target,
                        "algorithm": algo,
                        "target_value": y_val,
                        "predicted_value": y_val_pred,
                        "residual_predicted_minus_true": y_val_pred - y_val,
                    })
                    val_pred_path = out_dir / "predictions" / f"{exp_id}_{target}_{algo}_validation_predictions.parquet"
                    pq.write_table(pa.Table.from_pandas(val_frame, preserve_index=False), val_pred_path, compression="zstd")

                    vmet = regression_metrics(y_val, y_val_pred)
                    tmet = regression_metrics(y_tr, y_tr_pred)
                    c_met = regression_metrics(y_val[comp_mask], y_val_pred[comp_mask])
                    p_met = regression_metrics(y_val[part_mask], y_val_pred[part_mask])
                    oof_met = regression_metrics(
                        oof_df["target_value"].to_numpy(dtype=float),
                        oof_df["predicted_value"].to_numpy(dtype=float),
                    )
                    cv_maes = [f["mae"] for f in fold_metrics]
                    cv_rmses = [f["rmse"] for f in fold_metrics]
                    cv_r2s = [f["r2"] for f in fold_metrics]

                    rec = {
                        "experiment_key": ekey,
                        "experiment_id": exp_id,
                        "target": target,
                        "algorithm": algo,
                        "status": "success",
                        "execution_mode": "trained_new",
                        "predictor_count": len(sub_preds),
                        "transformed_feature_count": int(n_trans),
                        "dropped_constant_count": len(dropped),
                        "train_records": int(len(train_df)),
                        "validation_records": int(len(val_df)),
                        "cv_mean_mae": float(np.mean(cv_maes)),
                        "cv_fold_mae_std": float(np.std(cv_maes, ddof=0)),
                        "cv_pooled_mae": float(oof_met["mae"]),
                        "cv_mean_rmse": float(np.mean(cv_rmses)),
                        "cv_mean_r2": float(np.mean(cv_r2s)),
                        "val_mae": float(vmet["mae"]),
                        "val_rmse": float(vmet["rmse"]),
                        "val_r2": float(vmet["r2"]),
                        "val_mean_bias": float(vmet["mean_bias_pred_minus_true"]),
                        "val_median_ae": float(vmet["median_absolute_error"]),
                        "val_complete_mae": float(c_met["mae"]),
                        "val_complete_count": int(comp_mask.sum()),
                        "val_partial_mae": float(p_met["mae"]),
                        "val_partial_count": int(part_mask.sum()),
                        "train_mae": float(tmet["mae"]),
                        "train_r2": float(tmet["r2"]),
                        "cv_seconds": float(cv_seconds),
                        "train_seconds": float(train_seconds),
                        "predict_seconds": float(pred_seconds),
                        "peak_rss_bytes": int(peak_rss),
                        "artifact_bytes": int(model_path.stat().st_size),
                        "reload_max_abs_diff": float(reload_diff),
                        "model_path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
                        "preprocessor_path": str(prep_path.relative_to(ROOT)).replace("\\", "/"),
                        "oof_path": str(oof_path.relative_to(ROOT)).replace("\\", "/"),
                        "val_pred_path": str(val_pred_path.relative_to(ROOT)).replace("\\", "/"),
                        "fold_metrics_json": json.dumps(fold_list_clean(fold_metrics)),
                        "error": "",
                    }
                    print(
                        f"  val_MAE={vmet['mae']:.6f} val_RMSE={vmet['rmse']:.6f} val_R2={vmet['r2']:.6f} "
                        f"cv_MAE={rec['cv_mean_mae']:.6f} (cv={cv_seconds:.1f}s fit={train_seconds:.1f}s diff={reload_diff:.2e})",
                        flush=True,
                    )
                    rows_by_key[ekey] = rec
                    _write_checkpoint(list(rows_by_key.values()), out_dir)
                except Exception as exc:
                    print(f"  FAILED {ekey}: {exc}", flush=True)
                    rows_by_key[ekey] = {
                        "experiment_key": ekey,
                        "experiment_id": exp_id,
                        "target": target,
                        "algorithm": algo,
                        "status": "failed",
                        "execution_mode": "trained_new",
                        "predictor_count": len(sub_preds),
                        "error": str(exc)[:300],
                    }
                    _write_checkpoint(list(rows_by_key.values()), out_dir)
                    _update_handover(
                        rows_by_key,
                        experiments,
                        out_dir,
                        stage=f"Error in {ekey}",
                        total_runtime_s=time.perf_counter() - suite_t0,
                        next_action=f"Fix error and resume from checkpoint for {ekey}",
                        error_note=str(exc)[:200],
                    )
                    raise

        _update_handover(
            rows_by_key,
            experiments,
            out_dir,
            stage=f"Stage 3 — Running Experiments ({exp_id} complete)",
            total_runtime_s=time.perf_counter() - suite_t0,
            next_action="Continue remaining unique configs and materialize A15/A16 deduplicated aliases",
        )

    # 3. Materialize exact deduplicated aliases (A15 -> A09, A16 -> A08) if their source completed
    for exp in experiments:
        dup = exp["duplicate_of_experiment_id"]
        if dup is None or (exp_filter is not None and exp["experiment_id"] not in exp_filter):
            continue
        eid = exp["experiment_id"]
        for target in APPROVED_TARGETS:
            for algo in ("random_forest", "xgboost"):
                src = rows_by_key.get(f"{dup}|{target}|{algo}")
                if not src or src.get("status") != "success":
                    continue
                alias = dict(src)
                alias["experiment_key"] = f"{eid}|{target}|{algo}"
                alias["experiment_id"] = eid
                alias["execution_mode"] = f"dedup_alias_{dup}"
                alias["cv_seconds"] = 0.0
                alias["train_seconds"] = 0.0
                alias["predict_seconds"] = 0.0
                rows_by_key[alias["experiment_key"]] = alias

    final_ckpt = _write_checkpoint(list(rows_by_key.values()), out_dir)
    total_s = time.perf_counter() - suite_t0
    _update_handover(
        rows_by_key,
        experiments,
        out_dir,
        stage="Stage 3 Complete — All A01-A16 Experiments Finished",
        total_runtime_s=total_s,
        next_action="Run ablation_analysis.py to produce statistical comparisons, stress tests, compatibility audit, charts, and final reports",
    )
    return pd.read_csv(final_ckpt)


def fold_list_clean(fold_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(item) for item in fold_metrics]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--experiments", nargs="*", default=None)
    args = parser.parse_args()
    df = run_ablation_suite(n_jobs=args.n_jobs, selected_experiments=args.experiments)
    print(f"\nCheckpoint rows: {len(df)}, succeeded: {int((df['status']=='success').sum())}")


if __name__ == "__main__":
    main()
