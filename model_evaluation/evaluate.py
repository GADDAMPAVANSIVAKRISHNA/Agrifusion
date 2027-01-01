"""Unified AgriFusion model evaluation pipeline on untouched held-out test split.

Evaluates:
1. Steps 1-5 sklearn/xgboost bundles via isolated Python 3.11.9 subprocess (`evaluate_tabular.py`).
2. Steps 6-7 PyTorch single-target and multitask bundles natively in Python 3.14.5 (`torch`).
3. Saves unified CSV/JSON/Parquet deliverables and honest 'Not Evaluated' reports
   for Crop Disease Detection, N/P/K/EC, and FTW segmentation without ground-truth test labels.

Zero retraining, zero fine-tuning, zero synthetic predictions.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_DIR = PROJECT_ROOT / "services" / "api"
for p in (str(PROJECT_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_evaluation.classification_metrics import unavailable_classification_result  # noqa: E402
from model_evaluation.config import (  # noqa: E402
    MODEL_DEV_DIR,
    RESULTS_DIR,
    STEP6_OUT,
    STEP7_OUT,
    TARGET_CLINICAL_TOLERANCE,
    TARGET_LABELS,
    TARGET_UNITS,
    UNAVAILABLE_TASKS,
    resolve_python311,
)
from model_evaluation.dataset_loader import (  # noqa: E402
    load_evaluated_datasets,
    load_test_with_sequences,
)
from model_evaluation.model_loader import (  # noqa: E402
    ModelEntry,
    build_inventory_summary,
    discover_trained_models,
    load_pytorch_multitask_bundle,
    load_pytorch_single_bundle,
)
from model_evaluation.regression_metrics import (  # noqa: E402
    compute_regression_metrics,
    compute_residual_summary,
    compute_subgroup_breakdown,
)


def _artifact_dir_bytes(path: Path) -> int:
    if path.is_file():
        return int(path.stat().st_size)
    if path.is_dir():
        return int(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()))
    return 0


def _collect_dev_metrics_lookup() -> dict[tuple[str, str], dict[str, Any]]:
    """Gather stored spatial-CV and validation metrics from Phase 6 CSV outputs."""
    lookup: dict[tuple[str, str], dict[str, Any]] = {}

    def _safe_float(val: Any) -> float | None:
        try:
            f = float(val)
            return f if np.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    # Step 1 baselines
    p1 = PROJECT_ROOT / "AGRIFUSION_BASELINE_METRICS.csv"
    if p1.exists():
        df = pd.read_csv(p1)
        for _, r in df.iterrows():
            lookup[(f"S1_{r['algorithm']}_{r['target']}", str(r["target"]))] = {
                "cv_mae": None,
                "cv_r2": None,
                "val_mae": _safe_float(r.get("mae")),
                "val_rmse": _safe_float(r.get("rmse")),
                "val_r2": _safe_float(r.get("r2")),
                "train_seconds": _safe_float(r.get("training_seconds")),
            }

    # Step 2 untuned RF
    p2 = PROJECT_ROOT / "AGRIFUSION_RANDOM_FOREST_METRICS.csv"
    if p2.exists():
        df = pd.read_csv(p2)
        for _, r in df.iterrows():
            lookup[(f"S2_rf_{r['target']}", str(r["target"]))] = {
                "cv_mae": None,
                "cv_r2": None,
                "val_mae": _safe_float(r.get("mae")),
                "val_rmse": _safe_float(r.get("rmse")),
                "val_r2": _safe_float(r.get("r2")),
                "train_seconds": _safe_float(r.get("training_seconds")),
            }

    # Step 3 untuned XGB
    p3 = PROJECT_ROOT / "AGRIFUSION_XGBOOST_METRICS.csv"
    if p3.exists():
        df = pd.read_csv(p3)
        for _, r in df.iterrows():
            lookup[(f"S3_xgb_{r['target']}", str(r["target"]))] = {
                "cv_mae": None,
                "cv_r2": None,
                "val_mae": _safe_float(r.get("mae")),
                "val_rmse": _safe_float(r.get("rmse")),
                "val_r2": _safe_float(r.get("r2")),
                "train_seconds": _safe_float(r.get("training_seconds")),
            }

    # Step 4 tuned RF/XGB
    p4 = PROJECT_ROOT / "AGRIFUSION_OPTIMIZED_MODEL_METRICS.csv"
    if p4.exists():
        df = pd.read_csv(p4)
        for _, r in df.iterrows():
            algo = str(r["algorithm"]).replace("optimized_", "")
            lookup[(f"S4_opt_{algo}_{r['target']}", str(r["target"]))] = {
                "cv_mae": _safe_float(r.get("tuning_cv_mean_mae")),
                "cv_r2": _safe_float(r.get("tuning_cv_mean_r2")),
                "val_mae": _safe_float(r.get("mae")),
                "val_rmse": _safe_float(r.get("rmse")),
                "val_r2": _safe_float(r.get("r2")),
                "train_seconds": _safe_float(r.get("training_seconds")),
            }

    # Step 5 ablation RF/XGB
    p5 = PROJECT_ROOT / "AGRIFUSION_ABLATION_METRICS.csv"
    if p5.exists():
        df = pd.read_csv(p5)
        for _, r in df.iterrows():
            lookup[(f"S5_{r['experiment_id']}_{r['algorithm']}_{r['target']}", str(r["target"]))] = {
                "cv_mae": _safe_float(r.get("cv_mean_mae")),
                "cv_r2": _safe_float(r.get("cv_mean_r2")),
                "val_mae": _safe_float(r.get("val_mae")),
                "val_rmse": _safe_float(r.get("val_rmse")),
                "val_r2": _safe_float(r.get("val_r2")),
                "train_seconds": _safe_float(r.get("train_seconds")),
            }

    # Step 6 deep learning
    p6 = PROJECT_ROOT / "AGRIFUSION_ADVANCED_MODEL_METRICS.csv"
    if p6.exists():
        df = pd.read_csv(p6)
        for _, r in df.iterrows():
            lookup[(f"S6_{r['experiment_id']}_{r['target']}", str(r["target"]))] = {
                "cv_mae": _safe_float(r.get("cv_mean_mae")),
                "cv_r2": _safe_float(r.get("cv_mean_r2")),
                "val_mae": _safe_float(r.get("val_mae")),
                "val_rmse": _safe_float(r.get("val_rmse")),
                "val_r2": _safe_float(r.get("val_r2")),
                "train_seconds": _safe_float(r.get("train_seconds")),
            }

    # Step 7 multitask checkpoint
    p7 = STEP7_OUT / "step7_checkpoint.csv"
    if p7.exists():
        df = pd.read_csv(p7)
        for _, r in df.iterrows():
            lookup[(f"S7_{r['experiment_id']}", str(r["target"]))] = {
                "cv_mae": _safe_float(r.get("cv_mean_mae")),
                "cv_r2": _safe_float(r.get("cv_mean_r2")),
                "val_mae": _safe_float(r.get("val_mae")),
                "val_rmse": _safe_float(r.get("val_rmse")),
                "val_r2": _safe_float(r.get("val_r2")),
                "train_seconds": _safe_float(r.get("train_seconds")),
            }

    return lookup


def _collect_training_histories() -> dict[str, Any]:
    """Read real epoch-by-epoch training/inner-stop curves saved during Steps 6 and 7."""
    histories: dict[str, Any] = {}
    for label, folder in (("step6", STEP6_OUT / "fold_histories"), ("step7", STEP7_OUT / "fold_histories")):
        if not folder.exists():
            continue
        for fp in sorted(folder.glob("*.json")):
            if "fold0" in fp.name or "fullfit" in fp.name:
                try:
                    histories[f"{label}/{fp.stem}"] = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
    return histories


def run_tabular_subprocess() -> dict[str, Any]:
    """Execute Python 3.11.9 evaluation of Steps 1-5 models cleanly."""
    py311 = resolve_python311()
    if not py311:
        raise RuntimeError(
            "Python 3.11.9 interpreter required for Steps 1-5 sklearn/xgboost bundles was not found."
        )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT};{API_DIR}"
    proc = subprocess.run(
        [py311, "-m", "model_evaluation.evaluate_tabular", "--mode", "evaluate"],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Tabular evaluator failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return json.loads((RESULTS_DIR / "tabular_test_results.json").read_text(encoding="utf-8"))


def evaluate_pytorch_models() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Evaluate all saved Step 6 & Step 7 PyTorch models on held-out test split."""
    import torch
    from model_development.multitask_runner import _to_mt_bundle, predict_multitask_bundle
    from model_development.temporal_runner import _to_tensor_bundle, predict_bundle

    torch.set_num_threads(4)
    test_df, test_packed = load_test_with_sequences()
    n_test = len(test_df)
    idx_all = np.arange(n_test, dtype=np.int64)
    entries = discover_trained_models()

    records: list[dict[str, Any]] = []
    subgroups: list[dict[str, Any]] = []
    preds_map: dict[str, np.ndarray] = {}

    # Step 6 single-target PyTorch models
    for entry in [e for e in entries if e.model_family == "pytorch_single"]:
        mdir = Path(entry.artifact_path)
        model, prep, exp, meta = load_pytorch_single_bundle(mdir)
        target = entry.targets[0]
        y_true = test_df[target].to_numpy(dtype=np.float64)

        seq_t = prep.transform_sequences(test_packed, idx_all)
        st_t = prep.transform_static(test_df, idx_all)
        y_dummy = np.zeros(n_test, dtype=np.float32)
        bundle = _to_tensor_bundle(seq_t, st_t, y_dummy, exp.seq_sensors)

        t0 = time.perf_counter()
        y_pred = np.asarray(predict_bundle(model, bundle, prep, exp.seq_sensors), dtype=np.float64)
        inf_ms = (time.perf_counter() - t0) * 1000.0

        tol = TARGET_CLINICAL_TOLERANCE.get(target)
        met = compute_regression_metrics(y_true, y_pred, tolerance=tol)
        res_sum = compute_residual_summary(y_true, y_pred)
        art_bytes = _artifact_dir_bytes(mdir)

        records.append({
            "model_id": entry.model_id,
            "phase_step": entry.phase_step,
            "experiment_id": entry.experiment_id,
            "display_name": entry.display_name,
            "model_family": entry.model_family,
            "runtime_env": entry.runtime_env,
            "target": target,
            "modality_scope": entry.modality_scope,
            "predictor_count": int(meta.get("preprocessor", {}).get("static_out_dim", 0)),
            "param_count": int(meta.get("param_count", 0)),
            "artifact_bytes": art_bytes,
            "artifact_mb": round(art_bytes / (1024 * 1024), 4),
            "inference_total_ms": round(inf_ms, 3),
            "inference_ms_per_sample": round(inf_ms / max(n_test, 1), 5),
            "residual_summary": res_sum,
            **met,
        })
        preds_map[entry.model_id] = y_pred
        for grp_col in ("modality_completeness", "region_group"):
            for sg in compute_subgroup_breakdown(test_df, y_true, y_pred, group_col=grp_col, tolerance=tol):
                sg["model_id"] = entry.model_id
                sg["target"] = target
                subgroups.append(sg)

        print(
            f"[TORCH] {entry.model_id:34s} | test_n={met['n_samples']} "
            f"R2={met['r2']:.4f} MAE={met['mae']:.4f} RMSE={met['rmse']:.4f} "
            f"({inf_ms:.1f} ms)",
            flush=True,
        )

    # Step 7 joint multitask models (each produces both pH & OC predictions)
    for entry in [e for e in entries if e.model_family == "pytorch_multitask"]:
        mdir = Path(entry.artifact_path)
        model, prep, spec, meta = load_pytorch_multitask_bundle(mdir)

        seq_t = prep.transform_sequences(test_packed, idx_all)
        st_t = prep.transform_static(test_df, idx_all)
        dummy_tgts = {
            "y_ph_norm": np.zeros(n_test, dtype=np.float32),
            "y_oc_norm": np.zeros(n_test, dtype=np.float32),
            "mask_ph": np.ones(n_test, dtype=np.float32),
            "mask_oc": np.ones(n_test, dtype=np.float32),
        }
        bundle = _to_mt_bundle(seq_t, st_t, dummy_tgts, spec.seq_sensors)

        t0 = time.perf_counter()
        pred_ph, pred_oc = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        art_bytes = _artifact_dir_bytes(mdir)

        for target, yp_raw in (("ph_clean", pred_ph), ("oc_pct_clean", pred_oc)):
            y_true = test_df[target].to_numpy(dtype=np.float64)
            yp = np.asarray(yp_raw, dtype=np.float64)
            tol = TARGET_CLINICAL_TOLERANCE.get(target)
            met = compute_regression_metrics(y_true, yp, tolerance=tol)
            res_sum = compute_residual_summary(y_true, yp)
            head_key = f"{entry.model_id}__{target}"

            records.append({
                "model_id": entry.model_id,
                "head_id": head_key,
                "phase_step": entry.phase_step,
                "experiment_id": entry.experiment_id,
                "display_name": entry.display_name,
                "model_family": entry.model_family,
                "runtime_env": entry.runtime_env,
                "target": target,
                "modality_scope": entry.modality_scope,
                "predictor_count": int(prep.base.static_out_dim),
                "param_count": int(meta.get("param_count", 0)),
                "artifact_bytes": art_bytes,
                "artifact_mb": round(art_bytes / (1024 * 1024), 4),
                "inference_total_ms": round(inf_ms, 3),
                "inference_ms_per_sample": round(inf_ms / max(n_test, 1), 5),
                "residual_summary": res_sum,
                **met,
            })
            preds_map[head_key] = yp
            for grp_col in ("modality_completeness", "region_group"):
                for sg in compute_subgroup_breakdown(test_df, y_true, yp, group_col=grp_col, tolerance=tol):
                    sg["model_id"] = entry.model_id
                    sg["target"] = target
                    subgroups.append(sg)

            print(
                f"[MT-DL] {head_key:34s} | test_n={met['n_samples']} "
                f"R2={met['r2']:.4f} MAE={met['mae']:.4f} RMSE={met['rmse']:.4f} "
                f"({inf_ms:.1f} ms)",
                flush=True,
            )

    return records, subgroups, preds_map


def run_full_evaluation(*, skip_tabular_if_cached: bool = False) -> dict[str, Any]:
    """Run complete held-out test evaluation across all available AgriFusion models."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset_bundle = load_evaluated_datasets()
    inventory = build_inventory_summary()
    dev_lookup = _collect_dev_metrics_lookup()
    histories = _collect_training_histories()

    tab_json_path = RESULTS_DIR / "tabular_test_results.json"
    if skip_tabular_if_cached and tab_json_path.exists():
        tab_payload = json.loads(tab_json_path.read_text(encoding="utf-8"))
    else:
        tab_payload = run_tabular_subprocess()

    torch_records, torch_subgroups, torch_preds = evaluate_pytorch_models()

    all_records = list(tab_payload["records"]) + torch_records
    all_subgroups = list(tab_payload["subgroups"]) + torch_subgroups

    # Attach dev CV / validation metrics side-by-side + head IDs + human target labels
    for r in all_records:
        r.setdefault("head_id", r["model_id"])
        r["target_label"] = TARGET_LABELS.get(r["target"], r["target"])
        r["target_unit"] = TARGET_UNITS.get(r["target"], "")
        dev = dev_lookup.get((r["model_id"], r["target"]), {})
        r["cv_mae"] = dev.get("cv_mae")
        r["cv_r2"] = dev.get("cv_r2")
        r["val_mae"] = dev.get("val_mae")
        r["val_rmse"] = dev.get("val_rmse")
        r["val_r2"] = dev.get("val_r2")
        r["train_seconds"] = dev.get("train_seconds")

    # Merge test predictions parquet (tabular + PyTorch)
    tab_pred_df = pd.read_parquet(RESULTS_DIR / "tabular_test_predictions.parquet")
    for k, arr in torch_preds.items():
        tab_pred_df[k] = arr
    merged_preds_path = RESULTS_DIR / "test_predictions.parquet"
    tab_pred_df.to_parquet(merged_preds_path, index=False)

    # Sort & rank per target by held-out test MAE ascending
    reg_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "residual_summary"} for r in all_records]
    )
    reg_df["test_rank_by_mae"] = (
        reg_df.groupby("target")["mae"].rank(method="min", ascending=True).astype(int)
    )
    reg_df = reg_df.sort_values(["target", "test_rank_by_mae", "rmse"]).reset_index(drop=True)
    reg_df.to_csv(RESULTS_DIR / "regression_results.csv", index=False)
    reg_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    pd.DataFrame(all_subgroups).to_csv(RESULTS_DIR / "subgroup_metrics.csv", index=False)

    # Honest classification status (zero synthetic disease metrics)
    crop_disease_entry = unavailable_classification_result(
        task_name="Crop Disease Detection (Classification)",
        reason=UNAVAILABLE_TASKS[0]["reason"],
        dataset_summary={
            "verified_field_disease_labels": 0,
            "approved_satellite_disease_dataset": False,
            "notes": "See AGRIFUSION_CROP_DISEASE_DATASET_ASSESSMENT.md",
        },
    )
    cls_rows = [
        {
            "task_name": item["task_name"],
            "task_type": item["task_type"],
            "status": item["status"],
            "trained_models": item["trained_models"],
            "test_samples_available": item["test_samples_available"],
            "accuracy": None,
            "precision_macro": None,
            "recall_macro": None,
            "f1_macro": None,
            "roc_auc": None,
            "reason": item["reason"],
            "recommended_next_step": item["recommended_next_step"],
        }
        for item in UNAVAILABLE_TASKS
    ]
    pd.DataFrame(cls_rows).to_csv(RESULTS_DIR / "classification_results.csv", index=False)

    # Identify best held-out model per target
    best_by_target: dict[str, dict[str, Any]] = {}
    for target in ("ph_clean", "oc_pct_clean"):
        sub = reg_df[reg_df["target"] == target].sort_values("mae")
        if len(sub):
            top = sub.iloc[0].to_dict()
            best_by_target[target] = top

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": {
            "split_evaluated": "test (untouched held-out spatial partition)",
            "retraining_performed": False,
            "test_records": int(len(dataset_bundle.test_df)),
            "spatial_isolation_passed": bool(dataset_bundle.audit_report["passed"]),
            "duplicate_sample_uids": int(dataset_bundle.audit_report["duplicate_sample_uids"]),
            "spatial_block_overlaps": dataset_bundle.audit_report["spatial_block_overlaps"],
        },
        "dataset_audit": dataset_bundle.audit_report,
        "inventory": {
            "trained_model_bundles": inventory["trained_model_bundles"],
            "trained_prediction_heads": inventory["trained_prediction_heads"],
            "by_phase_step": inventory["by_phase_step"],
        },
        "best_held_out_models": best_by_target,
        "classification_and_unavailable_tasks": UNAVAILABLE_TASKS,
        "crop_disease_status": crop_disease_entry,
        "regression_records": all_records,
    }
    (RESULTS_DIR / "evaluation_results.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "training_histories.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full AgriFusion held-out model evaluation.")
    parser.add_argument("--skip-tabular-if-cached", action="store_true")
    args = parser.parse_args()
    summary = run_full_evaluation(skip_tabular_if_cached=args.skip_tabular_if_cached)
    print("\n=== HELD-OUT TEST EVALUATION COMPLETE ===")
    print(
        f"Evaluated {summary['inventory']['trained_model_bundles']} bundles / "
        f"{summary['inventory']['trained_prediction_heads']} prediction heads "
        f"on n={summary['evaluation_protocol']['test_records']} untouched test samples."
    )
    for tgt, row in summary["best_held_out_models"].items():
        print(
            f"Best {tgt}: {row['model_id']} ({row['display_name']}) | "
            f"MAE={row['mae']:.5f}, RMSE={row['rmse']:.5f}, R2={row['r2']:.5f}"
        )


if __name__ == "__main__":
    main()
