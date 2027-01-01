"""Phase 6 Step 6: Controlled, resumable spatial-CV & dev trainer for D01-D08.

Reuses locked `train` (7,000) and `validation` (1,500) partitions ONLY; never reads `test`.
Uses spatially disjoint inner early stopping (`cv_fold == (fold+1)%5`) so outer fold
evaluation and external validation NEVER influence stopping or checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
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
import torch
import torch.nn as nn

from model_development.metrics import regression_metrics
from model_development.temporal_audit import ROOT, SENSOR_SPECS, load_dev_sequences_and_fused
from model_development.temporal_dataset import (
    APPROVED_TARGETS,
    EXPERIMENT_BY_ID,
    EXPERIMENT_SPECS,
    PackedSequenceTensors,
    TemporalFoldPreprocessor,
    build_inner_spatial_split,
    get_static_columns_for_experiment,
    pack_sequences_from_df,
)
from model_development.temporal_models import (
    DEFAULT_MODEL_HPARAMS,
    DEFAULT_TRAINING_HPARAMS,
    build_model_for_experiment,
    count_trainable_parameters,
)

STEP6_OUTPUT_DEFAULT = ROOT / "services/api/model_development/phase6_step6_output"
HANDOVER_PATH = ROOT / "PHASE_6_STEP_6_PROGRESS_HANDOVER.md"


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_tensor_bundle(
    seq_dict: dict[str, dict[str, np.ndarray]],
    static_x: np.ndarray,
    y_norm: np.ndarray,
    seq_sensors: tuple[str, ...],
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "static": torch.from_numpy(np.ascontiguousarray(static_x, dtype=np.float32)),
        "y_norm": torch.from_numpy(np.ascontiguousarray(y_norm, dtype=np.float32)),
    }
    for s in seq_sensors:
        bundle[f"{s}_x"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["x"], dtype=np.float32))
        bundle[f"{s}_pad_mask"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["pad_mask"], dtype=bool))
        bundle[f"{s}_time_rel"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["time_rel"], dtype=np.float32))
        bundle[f"{s}_avail"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["avail"], dtype=np.float32))
    return bundle


def _slice_bundle(bundle: dict[str, Any], idx: torch.Tensor, seq_sensors: tuple[str, ...]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {"static": bundle["static"][idx]}
    for s in seq_sensors:
        pm = bundle[f"{s}_pad_mask"][idx]
        max_len = int(pm.sum(dim=1).max().item()) if pm.numel() > 0 else 1
        t_trim = max(1, min(pm.size(1), max_len))
        out[f"{s}_x"] = bundle[f"{s}_x"][idx, :t_trim]
        out[f"{s}_pad_mask"] = pm[:, :t_trim]
        out[f"{s}_time_rel"] = bundle[f"{s}_time_rel"][idx, :t_trim]
        out[f"{s}_avail"] = bundle[f"{s}_avail"][idx]
    return out


@torch.no_grad()
def predict_bundle(
    model: nn.Module,
    bundle: dict[str, Any],
    prep: TemporalFoldPreprocessor,
    seq_sensors: tuple[str, ...],
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    n = int(bundle["static"].shape[0])
    preds_norm: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        idx = torch.arange(start, end, dtype=torch.long)
        sub = _slice_bundle(bundle, idx, seq_sensors)
        out = model(sub).detach().cpu().numpy()
        preds_norm.append(out)
    arr_norm = np.concatenate(preds_norm, axis=0) if preds_norm else np.zeros((0,), dtype=np.float32)
    return prep.inverse_target(arr_norm)


def train_single_torch_fit(
    exp_id: str,
    target: str,
    train_df: pd.DataFrame,
    packed: PackedSequenceTensors,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    stop_idx: np.ndarray | None,
    seed: int,
    max_epochs: int = 60,
    fixed_epochs: int | None = None,
    patience: int = 10,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    grad_clip: float = 1.0,
    huber_delta: float = 1.0,
    modality_dropout_p: float = 0.0,
) -> dict[str, Any]:
    """Fit one single-target neural model using training-only preprocessing."""
    exp = EXPERIMENT_BY_ID[exp_id]
    static_cols = get_static_columns_for_experiment(exp)
    y_all = train_df[target].to_numpy(dtype=np.float64)

    set_reproducible_seed(seed)
    prep = TemporalFoldPreprocessor(seq_sensors=exp.seq_sensors, static_cols=static_cols)
    prep.fit(train_df, packed, fit_idx=fit_idx, y_values=y_all)

    fit_seq = prep.transform_sequences(packed, fit_idx)
    fit_static = prep.transform_static(train_df, fit_idx)
    fit_ynorm = prep.transform_target(y_all[fit_idx])
    fit_bundle = _to_tensor_bundle(fit_seq, fit_static, fit_ynorm, exp.seq_sensors)

    stop_bundle = None
    y_stop_raw = None
    if stop_idx is not None and len(stop_idx) > 0:
        stop_seq = prep.transform_sequences(packed, stop_idx)
        stop_static = prep.transform_static(train_df, stop_idx)
        stop_ynorm = prep.transform_target(y_all[stop_idx])
        stop_bundle = _to_tensor_bundle(stop_seq, stop_static, stop_ynorm, exp.seq_sensors)
        y_stop_raw = y_all[stop_idx]

    eval_seq = prep.transform_sequences(packed, eval_idx)
    eval_static = prep.transform_static(train_df, eval_idx)
    eval_ynorm = prep.transform_target(y_all[eval_idx])
    eval_bundle = _to_tensor_bundle(eval_seq, eval_static, eval_ynorm, exp.seq_sensors)

    model = build_model_for_experiment(
        arch_family=exp.arch_family,
        seq_sensors=exp.seq_sensors,
        static_dim=prep.static_out_dim,
        model_hparams=DEFAULT_MODEL_HPARAMS,
        modality_dropout_p=modality_dropout_p,
    )
    param_count = count_trainable_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    criterion = nn.HuberLoss(delta=huber_delta)

    n_fit = len(fit_idx)
    best_stop_mae = float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    history: list[dict[str, float]] = []
    target_epochs = int(fixed_epochs) if fixed_epochs is not None else int(max_epochs)
    grad_norms: list[float] = []

    t0 = time.perf_counter()
    for epoch in range(1, target_epochs + 1):
        model.train()
        perm = torch.randperm(n_fit)
        batch_losses: list[float] = []
        ep_grad_max = 0.0

        for start in range(0, n_fit, batch_size):
            b_idx = perm[start : start + batch_size]
            batch = _slice_bundle(fit_bundle, b_idx, exp.seq_sensors)
            target_b = fit_bundle["y_norm"][b_idx]

            optimizer.zero_grad(set_to_none=True)
            pred_norm = model(batch)
            loss = criterion(pred_norm, target_b)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {exp_id} {target} epoch {epoch}")
            loss.backward()
            total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip))
            ep_grad_max = max(ep_grad_max, total_norm)
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        grad_norms.append(ep_grad_max)
        train_loss_mean = float(np.mean(batch_losses))
        rec: dict[str, float] = {
            "epoch": float(epoch),
            "train_huber_loss": train_loss_mean,
            "max_grad_norm": ep_grad_max,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }

        if stop_bundle is not None and y_stop_raw is not None:
            model.eval()
            with torch.no_grad():
                pred_stop_raw = predict_bundle(model, stop_bundle, prep, exp.seq_sensors)
                pred_stop_norm = torch.from_numpy(prep.transform_target(pred_stop_raw))
                stop_huber = float(criterion(pred_stop_norm, stop_bundle["y_norm"]).cpu())
                stop_mae = float(np.mean(np.abs(pred_stop_raw - y_stop_raw)))
            rec["inner_stop_huber_loss"] = stop_huber
            rec["inner_stop_mae"] = stop_mae
            scheduler.step(stop_mae)

            if stop_mae < best_stop_mae - 1e-5:
                best_stop_mae = stop_mae
                best_epoch = epoch
                best_state = copy.deepcopy({k: v.detach().clone() for k, v in model.state_dict().items()})
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if fixed_epochs is None and epochs_no_improve >= patience:
                    history.append(rec)
                    break
        else:
            scheduler.step(train_loss_mean)
            best_epoch = epoch

        history.append(rec)

    train_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    t_pred0 = time.perf_counter()
    eval_preds = predict_bundle(model, eval_bundle, prep, exp.seq_sensors)
    fit_preds = predict_bundle(model, fit_bundle, prep, exp.seq_sensors)
    predict_seconds = time.perf_counter() - t_pred0

    return {
        "model": model,
        "prep": prep,
        "param_count": param_count,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_inner_stop_mae": None if stop_bundle is None else best_stop_mae,
        "train_seconds": float(train_seconds),
        "predict_seconds": float(predict_seconds),
        "max_grad_norm_overall": float(max(grad_norms)) if grad_norms else 0.0,
        "history": history,
        "eval_preds": eval_preds,
        "fit_preds": fit_preds,
        "peak_rss_bytes": int(psutil.Process().memory_info().rss),
    }


def _save_trained_bundle(
    out_dir: Path,
    model: nn.Module,
    prep: TemporalFoldPreprocessor,
    exp_id: str,
    target: str,
    seed: int,
    best_epoch: int,
    param_count: int,
) -> tuple[int, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model_state.pt"
    torch.save(model.state_dict(), ckpt_path)
    meta_path = out_dir / "preprocessor_meta.json"
    meta_payload = {
        "experiment_id": exp_id,
        "target": target,
        "seed": seed,
        "best_epoch": best_epoch,
        "param_count": param_count,
        "preprocessor": prep.to_state_dict(),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    if prep.static_transformer is not None:
        joblib.dump(prep.static_transformer, out_dir / "static_transformer.joblib")
    total_bytes = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file())
    return int(total_bytes), ckpt_path


def _reload_and_verify(
    model_dir: Path,
    exp_id: str,
    val_df: pd.DataFrame,
    val_packed: PackedSequenceTensors,
    saved_val_preds: np.ndarray,
) -> float:
    exp = EXPERIMENT_BY_ID[exp_id]
    meta = json.loads((model_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
    p_meta = meta["preprocessor"]
    prep = TemporalFoldPreprocessor(seq_sensors=tuple(p_meta["seq_sensors"]), static_cols=list(p_meta["static_cols"]))
    prep.y_mean = float(p_meta["y_mean"])
    prep.y_std = float(p_meta["y_std"])
    prep.static_out_dim = int(p_meta["static_out_dim"])
    prep.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in p_meta["seq_mean"].items()}
    prep.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in p_meta["seq_std"].items()}
    st_path = model_dir / "static_transformer.joblib"
    if st_path.exists():
        prep.static_transformer = joblib.load(st_path)

    model = build_model_for_experiment(
        arch_family=exp.arch_family,
        seq_sensors=exp.seq_sensors,
        static_dim=prep.static_out_dim,
        model_hparams=DEFAULT_MODEL_HPARAMS,
    )
    state = torch.load(model_dir / "model_state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    idx = np.arange(len(val_df), dtype=np.int64)
    val_seq = prep.transform_sequences(val_packed, idx)
    val_static = prep.transform_static(val_df, idx)
    val_bundle = _to_tensor_bundle(val_seq, val_static, np.zeros(len(val_df), dtype=np.float32), exp.seq_sensors)
    reloaded_preds = predict_bundle(model, val_bundle, prep, exp.seq_sensors)
    max_diff = float(np.max(np.abs(reloaded_preds - saved_val_preds)))
    assert max_diff <= 1e-4, f"Reload discrepancy {max_diff} exceeds float32 tolerance for {exp_id}"
    return max_diff


def run_benchmark(threads: int = 8, epochs: int = 8, batch_size: int = 128) -> None:
    torch.set_num_threads(threads)
    dev_df = load_dev_sequences_and_fused()
    train_df = dev_df.loc[dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
    packed = pack_sequences_from_df(train_df)
    fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=0)
    print(f"Benchmarking threads={threads}, batch_size={batch_size}, epochs={epochs}, fit={len(fit_idx)}, stop={len(stop_idx)}, outer={len(outer_idx)}, ls_qa_masked={packed.ls_qa_masked_items}")
    for exp_id in ("D01", "D07"):
        res = train_single_torch_fit(
            exp_id=exp_id,
            target="ph_clean",
            train_df=train_df,
            packed=packed,
            fit_idx=fit_idx,
            eval_idx=outer_idx,
            stop_idx=stop_idx,
            seed=42,
            max_epochs=epochs,
            fixed_epochs=epochs,
            batch_size=batch_size,
        )
        m = regression_metrics(train_df.iloc[outer_idx]["ph_clean"].to_numpy(), res["eval_preds"])
        print(
            f"  {exp_id} params={res['param_count']} sec={res['train_seconds']:.2f} "
            f"sec/ep={res['train_seconds']/epochs:.3f} rss_MB={res['peak_rss_bytes']/1e6:.1f} "
            f"fold0_mae_ep{epochs}={m['mae']:.4f}"
        )


def _update_handover(
    stage: str,
    completed_combos: list[str],
    pending_combos: list[str],
    total_runtime: float,
    output_dir: Path,
    notes: str = "",
) -> None:
    content = f"""# AgriFusion Phase 6 — Step 6: Progress & Agent Handover Log

**Last Updated (UTC):** {datetime.now(timezone.utc).isoformat()}  
**Current Execution Stage:** {stage}  
**Completed Target-Architecture Combinations ({len(completed_combos)}/16):** {', '.join(completed_combos) if completed_combos else 'None'}  
**Pending Target-Architecture Combinations ({len(pending_combos)}/16):** {', '.join(pending_combos) if pending_combos else 'None'}  
**Checkpoint Path:** `{(output_dir / 'step6_checkpoint.csv').relative_to(ROOT).as_posix()}`  
**Saved Artifact Paths:** `{output_dir.relative_to(ROOT).as_posix()}/`  
**Actual Measured Execution Runtime:** `{total_runtime:.2f}s` ({total_runtime/60.0:.2f} min)  
**Notes / Latest Status:** {notes or 'Running smoothly on CPU without leakage.'}  
**Commands Required to Resume:**
```powershell
Set-Location C:\\OpenFarm\\OpenFarm
$env:PYTHONPATH = 'C:\\OpenFarm\\OpenFarm\\services\\api'
C:\\Users\\Pavan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe -m model_development.temporal_runner --mode run-all --threads 4
```
"""
    HANDOVER_PATH.write_text(content, encoding="utf-8")


def run_all_experiments(
    output_dir: Path = STEP6_OUTPUT_DEFAULT,
    threads: int = 4,
    max_epochs: int = 80,
    patience: int = 12,
    seed: int = 42,
) -> None:
    torch.set_num_threads(threads)
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("models", "oof_predictions", "val_predictions", "fold_histories", "cv_results"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    dev_df = load_dev_sequences_and_fused()
    train_df = dev_df.loc[dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df.loc[dev_df["primary_split"] == "validation"].copy().reset_index(drop=True)

    train_packed = pack_sequences_from_df(train_df)
    val_packed = pack_sequences_from_df(val_df)
    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    combined_packed = pack_sequences_from_df(combined_df)
    n_train = len(train_df)
    all_train_idx = np.arange(n_train, dtype=np.int64)
    all_val_idx = np.arange(n_train, len(combined_df), dtype=np.int64)

    complete_mask_val = (
        (val_df["s1_availability_mask"] == 1)
        & (val_df["s2_availability_mask"] == 1)
        & (val_df["ls_availability_mask"] == 1)
    ).to_numpy()

    ckpt_path = output_dir / "step6_checkpoint.csv"
    existing_rows: list[dict[str, Any]] = []
    done_keys: set[str] = set()
    if ckpt_path.exists():
        old_df = pd.read_csv(ckpt_path)
        existing_rows = old_df.to_dict(orient="records")
        done_keys = set(old_df.loc[old_df["status"] == "completed", "run_key"].astype(str))

    priority_order = ("D01", "D02", "D05", "D07", "D03", "D06", "D04", "D08")
    all_combos = [(exp_id, t) for exp_id in priority_order for t in ("ph_clean", "oc_pct_clean")]
    completed_list = [f"{e}_{t}" for e, t in all_combos if f"{e}|{t}|{seed}" in done_keys]
    t_session0 = time.perf_counter()

    for exp_id, target in all_combos:
        run_key = f"{exp_id}|{target}|{seed}"
        if run_key in done_keys:
            continue

        exp = EXPERIMENT_BY_ID[exp_id]
        unit = APPROVED_TARGETS[target]
        y_train_all = train_df[target].to_numpy(dtype=np.float64)
        y_val_all = val_df[target].to_numpy(dtype=np.float64)

        oof_preds = np.full(n_train, np.nan, dtype=np.float64)
        fold_rows: list[dict[str, Any]] = []
        best_epochs_folds: list[int] = []
        t_cv0 = time.perf_counter()
        param_count = 0
        static_out_dim = 0

        for fold_id in range(5):
            fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=fold_id)
            res = train_single_torch_fit(
                exp_id=exp_id,
                target=target,
                train_df=train_df,
                packed=train_packed,
                fit_idx=fit_idx,
                eval_idx=outer_idx,
                stop_idx=stop_idx,
                seed=seed + fold_id,
                max_epochs=max_epochs,
                patience=patience,
                lr=float(DEFAULT_TRAINING_HPARAMS["lr"]),
                weight_decay=float(DEFAULT_TRAINING_HPARAMS["weight_decay"]),
                batch_size=int(DEFAULT_TRAINING_HPARAMS["batch_size"]),
            )
            param_count = res["param_count"]
            static_out_dim = res["prep"].static_out_dim
            best_epochs_folds.append(int(res["best_epoch"]))
            oof_preds[outer_idx] = res["eval_preds"]

            fm = regression_metrics(y_train_all[outer_idx], res["eval_preds"])
            fold_rows.append({
                "experiment_id": exp_id,
                "target": target,
                "seed": seed,
                "fold": fold_id,
                "n_fit": int(len(fit_idx)),
                "n_inner_stop": int(len(stop_idx)),
                "n_fold_eval": int(len(outer_idx)),
                "best_epoch": int(res["best_epoch"]),
                "epochs_run": int(res["epochs_run"]),
                "best_inner_stop_mae": float(res["best_inner_stop_mae"]),
                "fold_mae": fm["mae"],
                "fold_rmse": fm["rmse"],
                "fold_r2": fm["r2"],
                "fold_bias": fm["mean_bias_pred_minus_true"],
                "train_seconds": res["train_seconds"],
                "max_grad_norm": res["max_grad_norm_overall"],
            })
            (output_dir / "fold_histories" / f"{exp_id}_{target}_s{seed}_fold{fold_id}.json").write_text(
                json.dumps(res["history"], indent=2), encoding="utf-8"
            )
            del res
            gc.collect()

        cv_seconds = time.perf_counter() - t_cv0
        pd.DataFrame(fold_rows).to_csv(output_dir / "cv_results" / f"{exp_id}_{target}_s{seed}_cv.csv", index=False)

        # Pooled OOF metrics
        assert not np.isnan(oof_preds).any(), f"Missing OOF predictions for {run_key}"
        oof_m = regression_metrics(y_train_all, oof_preds)
        oof_df = pd.DataFrame({
            "sample_uid": train_df["sample_uid"],
            "cv_fold": train_df["cv_fold"].astype(int),
            "spatial_block_50km_id": train_df["spatial_block_50km_id"],
            "y_true": y_train_all,
            "y_pred_oof": oof_preds,
            "residual": oof_preds - y_train_all,
        })
        pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), output_dir / "oof_predictions" / f"{exp_id}_{target}_s{seed}_oof.parquet")

        # Final dev fit on all 7,000 train rows using training-only median best_epoch from 5 spatial folds
        dev_epochs = max(8, int(round(float(np.median(best_epochs_folds)))))
        dev_res = train_single_torch_fit(
            exp_id=exp_id,
            target=target,
            train_df=combined_df,
            packed=combined_packed,
            fit_idx=all_train_idx,
            eval_idx=all_val_idx,
            stop_idx=None,
            seed=seed,
            max_epochs=dev_epochs,
            fixed_epochs=dev_epochs,
            lr=float(DEFAULT_TRAINING_HPARAMS["lr"]),
            weight_decay=float(DEFAULT_TRAINING_HPARAMS["weight_decay"]),
            batch_size=int(DEFAULT_TRAINING_HPARAMS["batch_size"]),
        )
        val_preds = dev_res["eval_preds"]
        train_fit_m = regression_metrics(y_train_all, dev_res["fit_preds"])
        val_m = regression_metrics(y_val_all, val_preds)
        val_comp_m = regression_metrics(y_val_all[complete_mask_val], val_preds[complete_mask_val])
        val_part_m = regression_metrics(y_val_all[~complete_mask_val], val_preds[~complete_mask_val])

        val_out = pd.DataFrame({
            "sample_uid": val_df["sample_uid"],
            "spatial_block_50km_id": val_df["spatial_block_50km_id"],
            "complete_all3_sat": complete_mask_val,
            "y_true": y_val_all,
            "y_pred": val_preds,
            "residual": val_preds - y_val_all,
        })
        pq.write_table(pa.Table.from_pandas(val_out, preserve_index=False), output_dir / "val_predictions" / f"{exp_id}_{target}_s{seed}_val.parquet")

        model_dir = output_dir / "models" / f"{exp_id}_{target}_s{seed}"
        artifact_bytes, _ = _save_trained_bundle(
            model_dir,
            dev_res["model"],
            dev_res["prep"],
            exp_id=exp_id,
            target=target,
            seed=seed,
            best_epoch=dev_epochs,
            param_count=param_count,
        )
        (output_dir / "fold_histories" / f"{exp_id}_{target}_s{seed}_fullfit.json").write_text(
            json.dumps(dev_res["history"], indent=2), encoding="utf-8"
        )
        reload_diff = _reload_and_verify(model_dir, exp_id, val_df, val_packed, val_preds)

        row_summary = {
            "run_key": run_key,
            "status": "completed",
            "experiment_id": exp_id,
            "experiment_name": exp.name,
            "arch_family": exp.arch_family,
            "target": target,
            "unit": unit,
            "seed": seed,
            "seq_sensors": ",".join(exp.seq_sensors) if exp.seq_sensors else "none",
            "static_modalities": ",".join(exp.static_modalities) if exp.static_modalities else "none",
            "uses_weather": exp.uses_weather,
            "uses_ls_lst_c_usable": exp.uses_ls_lst_c_usable,
            "raw_static_cols": len(get_static_columns_for_experiment(exp)),
            "transformed_static_dim": static_out_dim,
            "param_count": param_count,
            "train_records": int(len(train_df)),
            "validation_records": int(len(val_df)),
            "val_mae": val_m["mae"],
            "val_rmse": val_m["rmse"],
            "val_r2": val_m["r2"],
            "val_mean_bias": val_m["mean_bias_pred_minus_true"],
            "val_median_ae": val_m["median_absolute_error"],
            "val_complete_mae": val_comp_m["mae"],
            "val_complete_count": int(complete_mask_val.sum()),
            "val_partial_mae": val_part_m["mae"],
            "val_partial_count": int((~complete_mask_val).sum()),
            "cv_mean_mae": float(np.mean([r["fold_mae"] for r in fold_rows])),
            "cv_fold_mae_std": float(np.std([r["fold_mae"] for r in fold_rows], ddof=1)),
            "cv_pooled_mae": oof_m["mae"],
            "cv_mean_rmse": float(np.mean([r["fold_rmse"] for r in fold_rows])),
            "cv_mean_r2": float(np.mean([r["fold_r2"] for r in fold_rows])),
            "train_mae": train_fit_m["mae"],
            "train_r2": train_fit_m["r2"],
            "cv_median_best_epoch": dev_epochs,
            "cv_seconds": float(cv_seconds),
            "train_seconds": float(dev_res["train_seconds"]),
            "predict_seconds": float(dev_res["predict_seconds"]),
            "artifact_bytes": artifact_bytes,
            "peak_rss_bytes": int(dev_res["peak_rss_bytes"]),
            "reload_max_abs_diff": reload_diff,
        }
        existing_rows = [r for r in existing_rows if str(r.get("run_key")) != run_key] + [row_summary]
        pd.DataFrame(existing_rows).to_csv(ckpt_path, index=False)

        completed_list.append(f"{exp_id}_{target}")
        pending_list = [f"{e}_{t}" for e, t in all_combos if f"{e}_{t}" not in completed_list]
        elapsed = time.perf_counter() - t_session0
        print(
            f"[DONE] {exp_id} {target}: val_mae={val_m['mae']:.5f} val_rmse={val_m['rmse']:.5f} "
            f"val_r2={val_m['r2']:.4f} cv_mae={row_summary['cv_mean_mae']:.5f} ep={dev_epochs} "
            f"params={param_count} time={cv_seconds+dev_res['train_seconds']:.1f}s reload_diff={reload_diff:.2e}"
        )
        _update_handover(
            stage="Stage 3 Active — Spatial CV & Dev Training",
            completed_combos=completed_list,
            pending_combos=pending_list,
            total_runtime=elapsed,
            output_dir=output_dir,
            notes=f"Latest completed: {exp_id} {target} (val_mae={val_m['mae']:.5f}, R2={val_m['r2']:.4f}).",
        )
        del dev_res
        gc.collect()


def run_seed_and_robustness_extras(
    output_dir: Path = STEP6_OUTPUT_DEFAULT,
    threads: int = 4,
    max_epochs: int = 80,
    patience: int = 12,
    strongest_arch_by_target: dict[str, str] | None = None,
) -> None:
    """Run 2 extra seeds on strongest advanced model + modality-dropout & missing-modality stress tests."""
    torch.set_num_threads(threads)
    dev_df = load_dev_sequences_and_fused()
    train_df = dev_df.loc[dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df.loc[dev_df["primary_split"] == "validation"].copy().reset_index(drop=True)
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    train_packed = pack_sequences_from_df(train_df)
    val_packed = pack_sequences_from_df(val_df)
    combined_packed = pack_sequences_from_df(combined_df)
    n_train = len(train_df)
    all_train_idx = np.arange(n_train, dtype=np.int64)
    all_val_idx = np.arange(n_train, len(combined_df), dtype=np.int64)

    ckpt_df = pd.read_csv(output_dir / "step6_checkpoint.csv")
    if strongest_arch_by_target is None:
        # Select strongest temporal+static architecture (D05..D08) per target by validation MAE
        strongest_arch_by_target = {}
        for tgt in ("ph_clean", "oc_pct_clean"):
            sub = ckpt_df[(ckpt_df["target"] == tgt) & (ckpt_df["experiment_id"].isin(["D05", "D06", "D07", "D08"]))]
            best_row = sub.sort_values("val_mae").iloc[0]
            strongest_arch_by_target[tgt] = str(best_row["experiment_id"])

    # 1. Two extra seeds (101, 202) on strongest temporal architecture per target
    seed_rows: list[dict[str, Any]] = []
    for tgt, exp_id in strongest_arch_by_target.items():
        base_row = ckpt_df[(ckpt_df["target"] == tgt) & (ckpt_df["experiment_id"] == exp_id) & (ckpt_df["seed"] == 42)].iloc[0]
        seed_rows.append({
            "target": tgt,
            "experiment_id": exp_id,
            "seed": 42,
            "val_mae": float(base_row["val_mae"]),
            "val_rmse": float(base_row["val_rmse"]),
            "val_r2": float(base_row["val_r2"]),
            "cv_mean_mae": float(base_row["cv_mean_mae"]),
            "dev_epochs": int(base_row["cv_median_best_epoch"]),
            "train_seconds": float(base_row["train_seconds"]),
        })
        for extra_seed in (101, 202):
            best_ep_folds: list[int] = []
            fold_maes: list[float] = []
            for fold_id in range(5):
                fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=fold_id)
                f_res = train_single_torch_fit(
                    exp_id=exp_id,
                    target=tgt,
                    train_df=train_df,
                    packed=train_packed,
                    fit_idx=fit_idx,
                    eval_idx=outer_idx,
                    stop_idx=stop_idx,
                    seed=extra_seed + fold_id,
                    max_epochs=max_epochs,
                    patience=patience,
                )
                best_ep_folds.append(int(f_res["best_epoch"]))
                fm = regression_metrics(train_df.iloc[outer_idx][tgt].to_numpy(), f_res["eval_preds"])
                fold_maes.append(fm["mae"])
            dev_ep = max(8, int(round(float(np.median(best_ep_folds)))))
            d_res = train_single_torch_fit(
                exp_id=exp_id,
                target=tgt,
                train_df=combined_df,
                packed=combined_packed,
                fit_idx=all_train_idx,
                eval_idx=all_val_idx,
                stop_idx=None,
                seed=extra_seed,
                max_epochs=dev_ep,
                fixed_epochs=dev_ep,
            )
            vm = regression_metrics(val_df[tgt].to_numpy(), d_res["eval_preds"])
            seed_rows.append({
                "target": tgt,
                "experiment_id": exp_id,
                "seed": extra_seed,
                "val_mae": vm["mae"],
                "val_rmse": vm["rmse"],
                "val_r2": vm["r2"],
                "cv_mean_mae": float(np.mean(fold_maes)),
                "dev_epochs": dev_ep,
                "train_seconds": d_res["train_seconds"],
            })
            print(f"[SEED] {exp_id} {tgt} seed={extra_seed}: val_mae={vm['mae']:.5f} val_r2={vm['r2']:.4f}")

    # 2. Controlled training-time modality dropout (p=0.15) on D07 seed=42
    dropout_rows: list[dict[str, Any]] = []
    for tgt in ("ph_clean", "oc_pct_clean"):
        exp_id = strongest_arch_by_target[tgt]
        best_ep_folds = []
        for fold_id in range(5):
            fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=fold_id)
            f_res = train_single_torch_fit(
                exp_id=exp_id,
                target=tgt,
                train_df=train_df,
                packed=train_packed,
                fit_idx=fit_idx,
                eval_idx=outer_idx,
                stop_idx=stop_idx,
                seed=42 + fold_id,
                max_epochs=max_epochs,
                patience=patience,
                modality_dropout_p=0.15,
            )
            best_ep_folds.append(int(f_res["best_epoch"]))
        dev_ep = max(8, int(round(float(np.median(best_ep_folds)))))
        drop_res = train_single_torch_fit(
            exp_id=exp_id,
            target=tgt,
            train_df=combined_df,
            packed=combined_packed,
            fit_idx=all_train_idx,
            eval_idx=all_val_idx,
            stop_idx=None,
            seed=42,
            max_epochs=dev_ep,
            fixed_epochs=dev_ep,
            modality_dropout_p=0.15,
        )
        m_dir = output_dir / "models" / f"{exp_id}_{tgt}_moddrop15_s42"
        _save_trained_bundle(m_dir, drop_res["model"], drop_res["prep"], exp_id, tgt, 42, dev_ep, drop_res["param_count"])
        vm = regression_metrics(val_df[tgt].to_numpy(), drop_res["eval_preds"])
        dropout_rows.append({"target": tgt, "experiment_id": exp_id, "modality_dropout_p": 0.15, "val_mae": vm["mae"], "val_rmse": vm["rmse"], "val_r2": vm["r2"], "dev_epochs": dev_ep})
        print(f"[MODDROP-0.15] {exp_id} {tgt}: val_mae={vm['mae']:.5f} val_r2={vm['r2']:.4f}")

    # 3. Missing-modality stress tests on complete 1,446 validation rows
    complete_mask = (
        (val_df["s1_availability_mask"] == 1)
        & (val_df["s2_availability_mask"] == 1)
        & (val_df["ls_availability_mask"] == 1)
    ).to_numpy()
    complete_val_idx = np.flatnonzero(complete_mask)
    stress_scenarios = [
        ("baseline_complete", ()),
        ("mask_s1", ("sentinel1",)),
        ("mask_s2", ("sentinel2",)),
        ("mask_ls", ("landsat",)),
        ("mask_optical_s2_ls", ("sentinel2", "landsat")),
        ("mask_all_satellites", ("sentinel1", "sentinel2", "landsat")),
        ("mask_weather", ("weather",)),
        ("mask_terrain", ("terrain",)),
    ]
    mod_map = json.loads((ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json").read_text(encoding="utf-8"))["predictors"]
    stress_rows: list[dict[str, Any]] = []

    for tgt in ("ph_clean", "oc_pct_clean"):
        for tag, model_subdir in [
            (strongest_arch_by_target[tgt], f"{strongest_arch_by_target[tgt]}_{tgt}_s42"),
            (f"{strongest_arch_by_target[tgt]}_moddrop15", f"{strongest_arch_by_target[tgt]}_{tgt}_moddrop15_s42"),
            ("D08", f"D08_{tgt}_s42"),
        ]:
            exp_id = tag.split("_")[0]
            exp = EXPERIMENT_BY_ID[exp_id]
            m_dir = output_dir / "models" / model_subdir
            meta = json.loads((m_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
            p_meta = meta["preprocessor"]
            prep = TemporalFoldPreprocessor(seq_sensors=tuple(p_meta["seq_sensors"]), static_cols=list(p_meta["static_cols"]))
            prep.y_mean = float(p_meta["y_mean"])
            prep.y_std = float(p_meta["y_std"])
            prep.static_out_dim = int(p_meta["static_out_dim"])
            prep.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in p_meta["seq_mean"].items()}
            prep.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in p_meta["seq_std"].items()}
            if (m_dir / "static_transformer.joblib").exists():
                prep.static_transformer = joblib.load(m_dir / "static_transformer.joblib")
            model = build_model_for_experiment(exp.arch_family, exp.seq_sensors, prep.static_out_dim, DEFAULT_MODEL_HPARAMS)
            model.load_state_dict(torch.load(m_dir / "model_state.pt", map_location="cpu", weights_only=True))

            y_sub = val_df.iloc[complete_val_idx][tgt].to_numpy(dtype=np.float64)
            base_mae = None
            for scen_name, masked_mods in stress_scenarios:
                mod_df = val_df.copy()
                # Mask static columns belonging to masked_mods as NaN before transform
                for col in prep.static_cols:
                    if mod_map[col]["modality"] in masked_mods:
                        mod_df.loc[mod_df.index[complete_val_idx], col] = np.nan

                seq_dict = prep.transform_sequences(val_packed, complete_val_idx)
                sensor_alias = {"sentinel1": "s1", "sentinel2": "s2", "landsat": "ls"}
                for mm in masked_mods:
                    if mm in sensor_alias:
                        sn = sensor_alias[mm]
                        if sn in seq_dict:
                            seq_dict[sn]["x"][:] = 0.0
                            seq_dict[sn]["pad_mask"][:] = False
                            seq_dict[sn]["time_rel"][:] = 0.0
                            seq_dict[sn]["avail"][:] = 0.0

                static_x = prep.transform_static(mod_df, complete_val_idx)
                bundle = _to_tensor_bundle(seq_dict, static_x, np.zeros(len(complete_val_idx), dtype=np.float32), exp.seq_sensors)
                preds = predict_bundle(model, bundle, prep, exp.seq_sensors)
                sm = regression_metrics(y_sub, preds)
                if base_mae is None:
                    base_mae = sm["mae"]
                stress_rows.append({
                    "target": tgt,
                    "model_variant": tag,
                    "scenario": scen_name,
                    "masked_modalities": ",".join(masked_mods) if masked_mods else "none",
                    "n_samples": int(len(complete_val_idx)),
                    "mae": sm["mae"],
                    "rmse": sm["rmse"],
                    "r2": sm["r2"],
                    "delta_mae": sm["mae"] - base_mae,
                    "pct_degradation": ((sm["mae"] - base_mae) / base_mae) * 100.0 if base_mae else 0.0,
                })

    pd.DataFrame(seed_rows).to_csv(output_dir / "seed_stability_results.csv", index=False)
    pd.DataFrame(dropout_rows).to_csv(output_dir / "modality_dropout_summary.csv", index=False)
    pd.DataFrame(stress_rows).to_csv(output_dir / "missing_modality_stress_results.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Step 6 Temporal Deep Learning Runner")
    parser.add_argument("--mode", choices=["benchmark", "run-all", "run-extras"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark(threads=args.threads, epochs=8)
    elif args.mode == "run-all":
        run_all_experiments(threads=args.threads, max_epochs=args.max_epochs, patience=args.patience, seed=args.seed)
    elif args.mode == "run-extras":
        run_seed_and_robustness_extras(threads=args.threads, max_epochs=args.max_epochs, patience=args.patience)


if __name__ == "__main__":
    main()
