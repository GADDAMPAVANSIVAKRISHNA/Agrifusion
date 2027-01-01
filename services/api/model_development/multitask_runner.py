"""Phase 6 Step 7: Controlled, resumable spatial-CV & dev trainer for M01-M05 (+M03_cap).

Jointly predicts (`ph_clean`, `oc_pct_clean`) using approved inputs (`train=7,000`, `val=1,500`).
Strictly preserves the locked `test` set (`1,500`) and all 86 previous Step 1-6 models.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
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
from model_development.multitask_dataset import (
    MULTITASK_BY_ID,
    MULTITASK_SPECS,
    MULTITASK_TARGETS,
    MultitaskFoldPreprocessor,
    get_static_cols_for_multitask,
    load_dev_multitask_dataframe,
)
from model_development.multitask_models import (
    DEFAULT_MULTITASK_MODEL_CONFIG,
    DEFAULT_MULTITASK_TRAINING_CONFIG,
    MaskedMultitaskRegressionLoss,
    MultitaskSoilRegressor,
    build_multitask_model,
    count_trainable_parameters,
)
from model_development.temporal_audit import ROOT
from model_development.temporal_dataset import (
    MODALITY_MAPPING_DEFAULT,
    PackedSequenceTensors,
    build_inner_spatial_split,
    pack_sequences_from_df,
)
from model_development.temporal_runner import _slice_bundle

STEP7_OUTPUT_DEFAULT = ROOT / "services/api/model_development/phase6_step7_output"
STEP6_METRICS_CSV = ROOT / "AGRIFUSION_ADVANCED_MODEL_METRICS.csv"
HANDOVER_PATH = ROOT / "PHASE_6_STEP_7_PROGRESS_HANDOVER.md"


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_mt_bundle(
    seq_dict: dict[str, dict[str, np.ndarray]],
    static_x: np.ndarray,
    tgt_dict: dict[str, np.ndarray],
    seq_sensors: tuple[str, ...],
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "static": torch.from_numpy(np.ascontiguousarray(static_x, dtype=np.float32)),
        "y_ph_norm": torch.from_numpy(np.ascontiguousarray(tgt_dict["y_ph_norm"], dtype=np.float32)),
        "y_oc_norm": torch.from_numpy(np.ascontiguousarray(tgt_dict["y_oc_norm"], dtype=np.float32)),
        "mask_ph": torch.from_numpy(np.ascontiguousarray(tgt_dict["mask_ph"], dtype=np.float32)),
        "mask_oc": torch.from_numpy(np.ascontiguousarray(tgt_dict["mask_oc"], dtype=np.float32)),
    }
    for s in seq_sensors:
        bundle[f"{s}_x"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["x"], dtype=np.float32))
        bundle[f"{s}_pad_mask"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["pad_mask"], dtype=bool))
        bundle[f"{s}_time_rel"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["time_rel"], dtype=np.float32))
        bundle[f"{s}_avail"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["avail"], dtype=np.float32))
    return bundle


@torch.no_grad()
def predict_multitask_bundle(
    model: MultitaskSoilRegressor,
    bundle: dict[str, Any],
    prep: MultitaskFoldPreprocessor,
    seq_sensors: tuple[str, ...],
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = int(bundle["static"].shape[0])
    ph_norms: list[np.ndarray] = []
    oc_norms: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        idx = torch.arange(start, end, dtype=torch.long)
        sub = _slice_bundle(bundle, idx, seq_sensors)
        out = model(sub, return_attention=False)
        ph_norms.append(out["ph_norm"].detach().cpu().numpy())
        oc_norms.append(out["oc_norm"].detach().cpu().numpy())
    arr_ph = np.concatenate(ph_norms, axis=0) if ph_norms else np.zeros((0,), dtype=np.float32)
    arr_oc = np.concatenate(oc_norms, axis=0) if oc_norms else np.zeros((0,), dtype=np.float32)
    return prep.inverse_target(arr_ph, "ph_clean"), prep.inverse_target(arr_oc, "oc_pct_clean")


def _module_grad_norm(mod: nn.Module) -> float:
    sq = 0.0
    for p in mod.parameters():
        if p.grad is not None:
            g = p.grad.detach()
            sq += float(torch.sum(g * g).cpu())
    return float(np.sqrt(sq))


def train_single_multitask_fit(
    exp_id: str,
    df: pd.DataFrame,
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
    loss_type: str = "huber",
    huber_delta: float = 1.0,
    weight_ph: float = 0.5,
    weight_oc: float = 0.5,
) -> dict[str, Any]:
    """Fit one joint pH+OC multitask model using training-fold-only preprocessing."""
    spec = MULTITASK_BY_ID[exp_id]
    static_cols = get_static_cols_for_multitask(spec)
    set_reproducible_seed(seed)

    prep = MultitaskFoldPreprocessor(seq_sensors=spec.seq_sensors, static_cols=static_cols)
    prep.fit(df, packed, fit_idx=fit_idx)

    fit_bundle = _to_mt_bundle(
        prep.transform_sequences(packed, fit_idx),
        prep.transform_static(df, fit_idx),
        prep.transform_targets(df, fit_idx),
        spec.seq_sensors,
    )
    eval_tgts = prep.transform_targets(df, eval_idx)
    eval_bundle = _to_mt_bundle(
        prep.transform_sequences(packed, eval_idx),
        prep.transform_static(df, eval_idx),
        eval_tgts,
        spec.seq_sensors,
    )
    stop_bundle = None
    stop_tgts = None
    if stop_idx is not None and len(stop_idx) > 0:
        stop_tgts = prep.transform_targets(df, stop_idx)
        stop_bundle = _to_mt_bundle(
            prep.transform_sequences(packed, stop_idx),
            prep.transform_static(df, stop_idx),
            stop_tgts,
            spec.seq_sensors,
        )

    model = build_multitask_model(
        backbone=spec.backbone,
        seq_sensors=spec.seq_sensors,
        static_dim=prep.static_out_dim,
        cross_task_attention=spec.cross_task_attention,
        capacity_control=spec.capacity_control,
        modality_dropout_p=spec.modality_dropout_p,
    )
    param_count = count_trainable_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    criterion = MaskedMultitaskRegressionLoss(
        weight_ph=weight_ph,
        weight_oc=weight_oc,
        loss_type=loss_type,
        huber_delta=huber_delta,
    )

    n_fit = len(fit_idx)
    best_score = float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    history: list[dict[str, float]] = []
    target_epochs = int(fixed_epochs) if fixed_epochs is not None else int(max_epochs)
    grad_max_overall = 0.0

    t0 = time.perf_counter()
    for epoch in range(1, target_epochs + 1):
        model.train()
        perm = torch.randperm(n_fit)
        b_tot, b_ph, b_oc = [], [], []
        g_tot_ep, g_sh_ep, g_ph_ep, g_oc_ep = 0.0, 0.0, 0.0, 0.0

        for start in range(0, n_fit, batch_size):
            b_idx = perm[start : start + batch_size]
            batch = _slice_bundle(fit_bundle, b_idx, spec.seq_sensors)
            out = model(batch, return_attention=False)
            loss, l_ph, l_oc = criterion(
                out["ph_norm"],
                out["oc_norm"],
                fit_bundle["y_ph_norm"][b_idx],
                fit_bundle["y_oc_norm"][b_idx],
                fit_bundle["mask_ph"][b_idx],
                fit_bundle["mask_oc"][b_idx],
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite multitask loss in {exp_id} epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            g_tot = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip))
            g_tot_ep = max(g_tot_ep, g_tot)
            g_sh_ep = max(g_sh_ep, _module_grad_norm(model.shared_fusion))
            g_ph_ep = max(g_ph_ep, _module_grad_norm(model.head_ph))
            g_oc_ep = max(g_oc_ep, _module_grad_norm(model.head_oc))
            optimizer.step()

            b_tot.append(float(loss.detach().cpu()))
            b_ph.append(float(l_ph.detach().cpu()))
            b_oc.append(float(l_oc.detach().cpu()))

        grad_max_overall = max(grad_max_overall, g_tot_ep)
        rec: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss_total": float(np.mean(b_tot)),
            "train_loss_ph": float(np.mean(b_ph)),
            "train_loss_oc": float(np.mean(b_oc)),
            "max_grad_norm_total": g_tot_ep,
            "max_grad_norm_shared": g_sh_ep,
            "max_grad_norm_ph_head": g_ph_ep,
            "max_grad_norm_oc_head": g_oc_ep,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }

        if stop_bundle is not None and stop_tgts is not None:
            pred_s_ph, pred_s_oc = predict_multitask_bundle(model, stop_bundle, prep, spec.seq_sensors)
            m_s_ph = stop_tgts["mask_ph"] > 0.5
            m_s_oc = stop_tgts["mask_oc"] > 0.5
            s_ph_mae = float(np.mean(np.abs(pred_s_ph[m_s_ph] - stop_tgts["y_ph_raw"][m_s_ph])))
            s_oc_mae = float(np.mean(np.abs(pred_s_oc[m_s_oc] - stop_tgts["y_oc_raw"][m_s_oc])))
            # Unified training-SD normalized inner stopping score (balanced across scales)
            s_norm_mae = 0.5 * (s_ph_mae / prep.target_std["ph_clean"] + s_oc_mae / prep.target_std["oc_pct_clean"])
            rec["inner_stop_ph_mae"] = s_ph_mae
            rec["inner_stop_oc_mae"] = s_oc_mae
            rec["inner_stop_norm_mae"] = s_norm_mae
            scheduler.step(s_norm_mae)

            if s_norm_mae < best_score - 1e-5:
                best_score = s_norm_mae
                best_epoch = epoch
                best_state = copy.deepcopy({k: v.detach().clone() for k, v in model.state_dict().items()})
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if fixed_epochs is None and epochs_no_improve >= patience:
                    history.append(rec)
                    break
        else:
            scheduler.step(rec["train_loss_total"])
            best_epoch = epoch

        history.append(rec)

    train_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    t_pred0 = time.perf_counter()
    eval_ph, eval_oc = predict_multitask_bundle(model, eval_bundle, prep, spec.seq_sensors)
    fit_ph, fit_oc = predict_multitask_bundle(model, fit_bundle, prep, spec.seq_sensors)
    predict_seconds = time.perf_counter() - t_pred0

    return {
        "model": model,
        "prep": prep,
        "param_count": param_count,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_inner_stop_norm_mae": None if stop_bundle is None else best_score,
        "train_seconds": float(train_seconds),
        "predict_seconds": float(predict_seconds),
        "max_grad_norm_overall": float(grad_max_overall),
        "history": history,
        "eval_preds": {"ph_clean": eval_ph, "oc_pct_clean": eval_oc},
        "fit_preds": {"ph_clean": fit_ph, "oc_pct_clean": fit_oc},
        "peak_rss_bytes": int(psutil.Process().memory_info().rss),
    }


def _save_mt_bundle(
    out_dir: Path,
    model: MultitaskSoilRegressor,
    prep: MultitaskFoldPreprocessor,
    exp_id: str,
    seed: int,
    best_epoch: int,
    param_count: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model_state.pt")
    meta = {
        "experiment_id": exp_id,
        "targets": list(MULTITASK_TARGETS),
        "seed": seed,
        "best_epoch": best_epoch,
        "param_count": param_count,
        "preprocessor": prep.to_state_dict(),
    }
    (out_dir / "preprocessor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if prep.base.static_transformer is not None:
        joblib.dump(prep.base.static_transformer, out_dir / "static_transformer.joblib")
    return int(sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()))


def _reload_mt_and_verify(
    model_dir: Path,
    exp_id: str,
    val_df: pd.DataFrame,
    val_packed: PackedSequenceTensors,
    saved_ph: np.ndarray,
    saved_oc: np.ndarray,
) -> dict[str, float]:
    spec = MULTITASK_BY_ID[exp_id]
    meta = json.loads((model_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
    b_meta = meta["preprocessor"]["base"]
    prep = MultitaskFoldPreprocessor(seq_sensors=tuple(b_meta["seq_sensors"]), static_cols=list(b_meta["static_cols"]))
    prep.target_mean = {k: float(v) for k, v in meta["preprocessor"]["target_mean"].items()}
    prep.target_std = {k: float(v) for k, v in meta["preprocessor"]["target_std"].items()}
    prep.base.y_mean = float(b_meta["y_mean"])
    prep.base.y_std = float(b_meta["y_std"])
    prep.base.static_out_dim = int(b_meta["static_out_dim"])
    prep.base.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in b_meta["seq_mean"].items()}
    prep.base.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in b_meta["seq_std"].items()}
    st_p = model_dir / "static_transformer.joblib"
    if st_p.exists():
        prep.base.static_transformer = joblib.load(st_p)

    model = build_multitask_model(
        backbone=spec.backbone,
        seq_sensors=spec.seq_sensors,
        static_dim=prep.static_out_dim,
        cross_task_attention=spec.cross_task_attention,
        capacity_control=spec.capacity_control,
        modality_dropout_p=spec.modality_dropout_p,
    )
    model.load_state_dict(torch.load(model_dir / "model_state.pt", map_location="cpu", weights_only=True))

    idx = np.arange(len(val_df), dtype=np.int64)
    bundle = _to_mt_bundle(
        prep.transform_sequences(val_packed, idx),
        prep.transform_static(val_df, idx),
        prep.transform_targets(val_df, idx),
        spec.seq_sensors,
    )
    rel_ph, rel_oc = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors)
    diff_ph = float(np.max(np.abs(rel_ph - saved_ph)))
    diff_oc = float(np.max(np.abs(rel_oc - saved_oc)))
    assert diff_ph <= 1e-4 and diff_oc <= 1e-4, f"Reload diff exceeded tolerance: ph={diff_ph}, oc={diff_oc}"
    return {"ph_clean": diff_ph, "oc_pct_clean": diff_oc}


def run_benchmark(threads: int = 4, epochs: int = 6) -> None:
    torch.set_num_threads(threads)
    dev_df = load_dev_multitask_dataframe()
    train_df = dev_df.loc[dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
    packed = pack_sequences_from_df(train_df)
    fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=0)
    print(f"Benchmarking threads={threads}, epochs={epochs}, fit={len(fit_idx)}, stop={len(stop_idx)}, outer={len(outer_idx)}")
    for exp_id in ("M01", "M02", "M03", "M03_cap", "M04"):
        res = train_single_multitask_fit(
            exp_id=exp_id,
            df=train_df,
            packed=packed,
            fit_idx=fit_idx,
            eval_idx=outer_idx,
            stop_idx=stop_idx,
            seed=42,
            max_epochs=epochs,
            fixed_epochs=epochs,
        )
        mph = regression_metrics(train_df.iloc[outer_idx]["ph_clean"].to_numpy(), res["eval_preds"]["ph_clean"])
        moc = regression_metrics(train_df.iloc[outer_idx]["oc_pct_clean"].to_numpy(), res["eval_preds"]["oc_pct_clean"])
        print(
            f"  {exp_id:7s} params={res['param_count']:6d} sec={res['train_seconds']:5.2f} "
            f"({res['train_seconds']/epochs:.2f}s/ep) rss_MB={res['peak_rss_bytes']/1e6:.1f} "
            f"f0_ph_mae={mph['mae']:.4f} f0_oc_mae={moc['mae']:.4f}"
        )


def _update_handover(
    stage: str,
    completed_exps: list[str],
    pending_exps: list[str],
    total_runtime: float,
    output_dir: Path,
    notes: str = "",
) -> None:
    content = f"""# AgriFusion Phase 6 — Step 7: Progress & Agent Handover Log

**Last Updated (UTC):** {datetime.now(timezone.utc).isoformat()}  
**Current Execution Stage:** {stage}  
**Completed Multitask Experiments ({len(completed_exps)}/{len(MULTITASK_SPECS)}):** {', '.join(completed_exps) if completed_exps else 'None'}  
**Pending Multitask Experiments ({len(pending_exps)}/{len(MULTITASK_SPECS)}):** {', '.join(pending_exps) if pending_exps else 'None'}  
**Checkpoint Path:** `{(output_dir / 'step7_checkpoint.csv').relative_to(ROOT).as_posix()}`  
**Saved Artifact Paths:** `{output_dir.relative_to(ROOT).as_posix()}/`  
**Actual Measured Execution Runtime:** `{total_runtime:.2f}s` ({total_runtime/60.0:.2f} min)  
**Notes / Latest Status:** {notes or 'Running cleanly on CPU with disjoint inner early stopping.'}  
**Commands Required to Resume:**
```powershell
Set-Location C:\\OpenFarm\\OpenFarm
$env:PYTHONPATH = 'C:\\OpenFarm\\OpenFarm\\services\\api'
C:\\Users\\Pavan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe -m model_development.multitask_runner --mode run-all --threads 4
```
"""
    HANDOVER_PATH.write_text(content, encoding="utf-8")


def run_all_multitask(
    output_dir: Path = STEP7_OUTPUT_DEFAULT,
    threads: int = 4,
    max_epochs: int = 60,
    patience: int = 10,
    seed: int = 42,
) -> None:
    torch.set_num_threads(threads)
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("models", "oof_predictions", "val_predictions", "fold_histories", "cv_results"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    dev_df = load_dev_multitask_dataframe()
    train_df = dev_df.loc[dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df.loc[dev_df["primary_split"] == "validation"].copy().reset_index(drop=True)
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    train_packed = pack_sequences_from_df(train_df)
    val_packed = pack_sequences_from_df(val_df)
    combined_packed = pack_sequences_from_df(combined_df)
    n_train = len(train_df)
    all_train_idx = np.arange(n_train, dtype=np.int64)
    all_val_idx = np.arange(n_train, len(combined_df), dtype=np.int64)

    complete_mask_val = (
        (val_df["s1_availability_mask"] == 1)
        & (val_df["s2_availability_mask"] == 1)
        & (val_df["ls_availability_mask"] == 1)
    ).to_numpy()

    step6_df = pd.read_csv(STEP6_METRICS_CSV)
    st_ref = {}
    for eid_s6 in ("D01", "D05"):
        for tgt in MULTITASK_TARGETS:
            st_ref[(eid_s6, tgt)] = float(step6_df[(step6_df["experiment_id"] == eid_s6) & (step6_df["target"] == tgt)].iloc[0]["val_mae"])

    ckpt_path = output_dir / "step7_checkpoint.csv"
    existing_rows: list[dict[str, Any]] = []
    done_exp_ids: set[str] = set()
    if ckpt_path.exists():
        old = pd.read_csv(ckpt_path)
        existing_rows = old.to_dict(orient="records")
        for eid, grp in old[old["status"] == "completed"].groupby("experiment_id"):
            if set(grp["target"].astype(str)) == set(MULTITASK_TARGETS):
                done_exp_ids.add(str(eid))

    all_eids = [e.experiment_id for e in MULTITASK_SPECS]
    completed_eids = [e for e in all_eids if e in done_exp_ids]
    t_sess0 = time.perf_counter()

    for spec in MULTITASK_SPECS:
        eid = spec.experiment_id
        if eid in done_exp_ids:
            continue

        oof_preds = {t: np.full(n_train, np.nan, dtype=np.float64) for t in MULTITASK_TARGETS}
        fold_rows: list[dict[str, Any]] = []
        best_epochs_folds: list[int] = []
        t_cv0 = time.perf_counter()
        param_count = 0
        static_out_dim = 0

        for fold_id in range(5):
            fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=fold_id)
            res = train_single_multitask_fit(
                exp_id=eid,
                df=train_df,
                packed=train_packed,
                fit_idx=fit_idx,
                eval_idx=outer_idx,
                stop_idx=stop_idx,
                seed=seed + fold_id,
                max_epochs=max_epochs,
                patience=patience,
            )
            param_count = res["param_count"]
            static_out_dim = res["prep"].static_out_dim
            best_epochs_folds.append(int(res["best_epoch"]))
            for tgt in MULTITASK_TARGETS:
                oof_preds[tgt][outer_idx] = res["eval_preds"][tgt]
                y_o = train_df.iloc[outer_idx][tgt].to_numpy(dtype=np.float64)
                m_o = np.isfinite(y_o)
                fm = regression_metrics(y_o[m_o], res["eval_preds"][tgt][m_o])
                fold_rows.append({
                    "experiment_id": eid,
                    "target": tgt,
                    "seed": seed,
                    "fold": fold_id,
                    "n_fit": int(len(fit_idx)),
                    "n_inner_stop": int(len(stop_idx)),
                    "n_fold_eval": int(m_o.sum()),
                    "best_epoch": int(res["best_epoch"]),
                    "epochs_run": int(res["epochs_run"]),
                    "best_inner_stop_norm_mae": float(res["best_inner_stop_norm_mae"]),
                    "fold_mae": fm["mae"],
                    "fold_rmse": fm["rmse"],
                    "fold_r2": fm["r2"],
                    "fold_bias": fm["mean_bias_pred_minus_true"],
                    "train_seconds": res["train_seconds"],
                    "max_grad_norm": res["max_grad_norm_overall"],
                })
            (output_dir / "fold_histories" / f"{eid}_s{seed}_fold{fold_id}.json").write_text(
                json.dumps(res["history"], indent=2), encoding="utf-8"
            )
            del res
            gc.collect()

        cv_seconds = time.perf_counter() - t_cv0
        pd.DataFrame(fold_rows).to_csv(output_dir / "cv_results" / f"{eid}_s{seed}_cv.csv", index=False)

        dev_epochs = max(8, int(round(float(np.median(best_epochs_folds)))))
        dev_res = train_single_multitask_fit(
            exp_id=eid,
            df=combined_df,
            packed=combined_packed,
            fit_idx=all_train_idx,
            eval_idx=all_val_idx,
            stop_idx=None,
            seed=seed,
            max_epochs=dev_epochs,
            fixed_epochs=dev_epochs,
        )
        m_dir = output_dir / "models" / f"{eid}_s{seed}"
        artifact_bytes = _save_mt_bundle(m_dir, dev_res["model"], dev_res["prep"], eid, seed, dev_epochs, param_count)
        (output_dir / "fold_histories" / f"{eid}_s{seed}_fullfit.json").write_text(
            json.dumps(dev_res["history"], indent=2), encoding="utf-8"
        )
        reload_diffs = _reload_mt_and_verify(
            m_dir, eid, val_df, val_packed, dev_res["eval_preds"]["ph_clean"], dev_res["eval_preds"]["oc_pct_clean"]
        )

        # Save per-target OOF + Validation predictions & summary rows
        new_rows_for_eid: list[dict[str, Any]] = []
        matched_single = "D01" if spec.backbone == "static_wx_ter" else ("D05_moddrop15" if spec.modality_dropout_p > 0 else "D05")
        for tgt in MULTITASK_TARGETS:
            y_tr = train_df[tgt].to_numpy(dtype=np.float64)
            y_va = val_df[tgt].to_numpy(dtype=np.float64)
            p_oof = oof_preds[tgt]
            p_val = dev_res["eval_preds"][tgt]
            p_fit = dev_res["fit_preds"][tgt]

            pq.write_table(
                pa.Table.from_pandas(
                    pd.DataFrame({
                        "sample_uid": train_df["sample_uid"],
                        "cv_fold": train_df["cv_fold"].astype(int),
                        "spatial_block_50km_id": train_df["spatial_block_50km_id"],
                        "y_true": y_tr,
                        "y_pred_oof": p_oof,
                        "residual": p_oof - y_tr,
                    }),
                    preserve_index=False,
                ),
                output_dir / "oof_predictions" / f"{eid}_{tgt}_s{seed}_oof.parquet",
            )
            pq.write_table(
                pa.Table.from_pandas(
                    pd.DataFrame({
                        "sample_uid": val_df["sample_uid"],
                        "spatial_block_50km_id": val_df["spatial_block_50km_id"],
                        "complete_all3_sat": complete_mask_val,
                        "y_true": y_va,
                        "y_pred": p_val,
                        "residual": p_val - y_va,
                    }),
                    preserve_index=False,
                ),
                output_dir / "val_predictions" / f"{eid}_{tgt}_s{seed}_val.parquet",
            )

            vm = regression_metrics(y_va, p_val)
            vcm = regression_metrics(y_va[complete_mask_val], p_val[complete_mask_val])
            vpm = regression_metrics(y_va[~complete_mask_val], p_val[~complete_mask_val])
            tm = regression_metrics(y_tr, p_fit)
            oof_m = regression_metrics(y_tr, p_oof)
            f_tgt = [r for r in fold_rows if r["target"] == tgt]
            ref_base_mae = st_ref[("D01" if spec.backbone == "static_wx_ter" else "D05", tgt)]
            transfer_pct = ((ref_base_mae - vm["mae"]) / ref_base_mae) * 100.0

            new_rows_for_eid.append({
                "run_key": f"{eid}|{tgt}|{seed}",
                "status": "completed",
                "experiment_id": eid,
                "experiment_name": spec.name,
                "backbone": spec.backbone,
                "cross_task_attention": spec.cross_task_attention,
                "capacity_control": spec.capacity_control,
                "modality_dropout_p": spec.modality_dropout_p,
                "target": tgt,
                "unit": "pH units" if tgt == "ph_clean" else "percentage points",
                "seed": seed,
                "param_count": param_count,
                "static_out_dim": static_out_dim,
                "train_records": int(np.isfinite(y_tr).sum()),
                "validation_records": int(np.isfinite(y_va).sum()),
                "val_mae": vm["mae"],
                "val_rmse": vm["rmse"],
                "val_r2": vm["r2"],
                "val_mean_bias": vm["mean_bias_pred_minus_true"],
                "val_median_ae": vm["median_absolute_error"],
                "val_complete_mae": vcm["mae"],
                "val_partial_mae": vpm["mae"],
                "cv_mean_mae": float(np.mean([r["fold_mae"] for r in f_tgt])),
                "cv_fold_mae_std": float(np.std([r["fold_mae"] for r in f_tgt], ddof=1)),
                "cv_pooled_mae": oof_m["mae"],
                "cv_mean_rmse": float(np.mean([r["fold_rmse"] for r in f_tgt])),
                "cv_mean_r2": float(np.mean([r["fold_r2"] for r in f_tgt])),
                "train_mae": tm["mae"],
                "train_r2": tm["r2"],
                "matched_single_ref": matched_single,
                "transfer_pct_vs_single": transfer_pct,
                "cv_median_best_epoch": dev_epochs,
                "cv_seconds": float(cv_seconds),
                "train_seconds": float(dev_res["train_seconds"]),
                "predict_seconds": float(dev_res["predict_seconds"]),
                "artifact_bytes": artifact_bytes,
                "peak_rss_bytes": int(dev_res["peak_rss_bytes"]),
                "reload_max_abs_diff": reload_diffs[tgt],
            })

        existing_rows = [r for r in existing_rows if str(r.get("experiment_id")) != eid] + new_rows_for_eid
        pd.DataFrame(existing_rows).to_csv(ckpt_path, index=False)

        completed_eids.append(eid)
        pending_eids = [e for e in all_eids if e not in completed_eids]
        ph_r = next(r for r in new_rows_for_eid if r["target"] == "ph_clean")
        oc_r = next(r for r in new_rows_for_eid if r["target"] == "oc_pct_clean")
        elapsed = time.perf_counter() - t_sess0
        print(
            f"[DONE] {eid} (params={param_count}, ep={dev_epochs}, t={cv_seconds+dev_res['train_seconds']:.1f}s): "
            f"pH MAE={ph_r['val_mae']:.5f} (R2={ph_r['val_r2']:.4f}, xfer={ph_r['transfer_pct_vs_single']:+.2f}%) | "
            f"OC MAE={oc_r['val_mae']:.5f} (R2={oc_r['val_r2']:.4f}, bias={oc_r['val_mean_bias']:+.4f}, xfer={oc_r['transfer_pct_vs_single']:+.2f}%)"
        )
        _update_handover(
            stage="Stage 3 Active — Spatial CV & Dev Multitask Training",
            completed_exps=completed_eids,
            pending_exps=pending_eids,
            total_runtime=elapsed,
            output_dir=output_dir,
            notes=f"Latest {eid}: pH Val MAE={ph_r['val_mae']:.5f}, OC Val MAE={oc_r['val_mae']:.5f}.",
        )
        del dev_res
        gc.collect()


def run_extras(
    output_dir: Path = STEP7_OUTPUT_DEFAULT,
    threads: int = 4,
    max_epochs: int = 60,
    patience: int = 10,
) -> None:
    """Run predefined extra seeds (101, 202), missing-modality stress tests, attention audit, & secondary CV MSE diagnostic."""
    torch.set_num_threads(threads)
    dev_df = load_dev_multitask_dataframe()
    train_df = dev_df.loc[dev_df["primary_split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df.loc[dev_df["primary_split"] == "validation"].copy().reset_index(drop=True)
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    train_packed = pack_sequences_from_df(train_df)
    val_packed = pack_sequences_from_df(val_df)
    combined_packed = pack_sequences_from_df(combined_df)
    n_train = len(train_df)
    all_train_idx = np.arange(n_train, dtype=np.int64)
    all_val_idx = np.arange(n_train, len(combined_df), dtype=np.int64)

    ckpt_df = pd.read_csv(output_dir / "step7_checkpoint.csv")
    # Pick strongest temporal joint model (M03, M03_cap, M04, M05) by mean training-SD-normalized val MAE
    temporal_eids = ["M03", "M03_cap", "M04", "M05"]
    best_score = float("inf")
    strongest_eid = "M04"
    ph_sd = float(train_df["ph_clean"].std())
    oc_sd = float(train_df["oc_pct_clean"].std())
    for eid in temporal_eids:
        sub = ckpt_df[ckpt_df["experiment_id"] == eid]
        if len(sub) < 2:
            continue
        p_mae = float(sub[sub["target"] == "ph_clean"].iloc[0]["val_mae"])
        o_mae = float(sub[sub["target"] == "oc_pct_clean"].iloc[0]["val_mae"])
        sc = 0.5 * (p_mae / ph_sd + o_mae / oc_sd)
        if sc < best_score:
            best_score = sc
            strongest_eid = eid

    # 1. Predefined extra seeds (101, 202) on strongest temporal joint config (plus M04 if strongest != M04)
    seed_rows: list[dict[str, Any]] = []
    seed_eids = [strongest_eid] if strongest_eid == "M04" else [strongest_eid, "M04"]
    for eid in seed_eids:
        for _, base_r in ckpt_df[(ckpt_df["experiment_id"] == eid) & (ckpt_df["seed"] == 42)].iterrows():
            seed_rows.append({
                "experiment_id": eid,
                "target": str(base_r["target"]),
                "seed": 42,
                "val_mae": float(base_r["val_mae"]),
                "val_rmse": float(base_r["val_rmse"]),
                "val_r2": float(base_r["val_r2"]),
                "val_mean_bias": float(base_r["val_mean_bias"]),
                "cv_mean_mae": float(base_r["cv_mean_mae"]),
                "dev_epochs": int(base_r["cv_median_best_epoch"]),
            })
        for extra_seed in (101, 202):
            best_eps: list[int] = []
            fold_maes = {t: [] for t in MULTITASK_TARGETS}
            for fold_id in range(5):
                fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=fold_id)
                f_res = train_single_multitask_fit(
                    exp_id=eid, df=train_df, packed=train_packed,
                    fit_idx=fit_idx, eval_idx=outer_idx, stop_idx=stop_idx,
                    seed=extra_seed + fold_id, max_epochs=max_epochs, patience=patience,
                )
                best_eps.append(int(f_res["best_epoch"]))
                for tgt in MULTITASK_TARGETS:
                    fm = regression_metrics(train_df.iloc[outer_idx][tgt].to_numpy(), f_res["eval_preds"][tgt])
                    fold_maes[tgt].append(fm["mae"])
            dev_ep = max(8, int(round(float(np.median(best_eps)))))
            d_res = train_single_multitask_fit(
                exp_id=eid, df=combined_df, packed=combined_packed,
                fit_idx=all_train_idx, eval_idx=all_val_idx, stop_idx=None,
                seed=extra_seed, max_epochs=dev_ep, fixed_epochs=dev_ep,
            )
            for tgt in MULTITASK_TARGETS:
                vm = regression_metrics(val_df[tgt].to_numpy(), d_res["eval_preds"][tgt])
                seed_rows.append({
                    "experiment_id": eid,
                    "target": tgt,
                    "seed": extra_seed,
                    "val_mae": vm["mae"],
                    "val_rmse": vm["rmse"],
                    "val_r2": vm["r2"],
                    "val_mean_bias": vm["mean_bias_pred_minus_true"],
                    "cv_mean_mae": float(np.mean(fold_maes[tgt])),
                    "dev_epochs": dev_ep,
                })
            print(f"[SEED] {eid} seed={extra_seed}: completed")

    # 2. Missing-modality stress tests & attention diagnostics on M03, M04, M05
    complete_mask = (
        (val_df["s1_availability_mask"] == 1)
        & (val_df["s2_availability_mask"] == 1)
        & (val_df["ls_availability_mask"] == 1)
    ).to_numpy()
    complete_idx = np.flatnonzero(complete_mask)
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
    mod_map = json.loads(MODALITY_MAPPING_DEFAULT.read_text(encoding="utf-8"))["predictors"]
    stress_rows: list[dict[str, Any]] = []
    attn_audit_rows: list[dict[str, Any]] = []

    for eid in ("M02", "M03", "M04", "M05"):
        spec = MULTITASK_BY_ID[eid]
        m_dir = output_dir / "models" / f"{eid}_s42"
        meta = json.loads((m_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
        b_meta = meta["preprocessor"]["base"]
        prep = MultitaskFoldPreprocessor(tuple(b_meta["seq_sensors"]), list(b_meta["static_cols"]))
        prep.target_mean = {k: float(v) for k, v in meta["preprocessor"]["target_mean"].items()}
        prep.target_std = {k: float(v) for k, v in meta["preprocessor"]["target_std"].items()}
        prep.base.y_mean = float(b_meta["y_mean"])
        prep.base.y_std = float(b_meta["y_std"])
        prep.base.static_out_dim = int(b_meta["static_out_dim"])
        prep.base.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in b_meta["seq_mean"].items()}
        prep.base.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in b_meta["seq_std"].items()}
        if (m_dir / "static_transformer.joblib").exists():
            prep.base.static_transformer = joblib.load(m_dir / "static_transformer.joblib")
        model = build_multitask_model(
            spec.backbone, spec.seq_sensors, prep.static_out_dim,
            spec.cross_task_attention, spec.capacity_control, spec.modality_dropout_p,
        )
        model.load_state_dict(torch.load(m_dir / "model_state.pt", map_location="cpu", weights_only=True))
        model.eval()

        # Attention weight non-triviality audit on complete validation subset
        if spec.cross_task_attention:
            b_full = _to_mt_bundle(
                prep.transform_sequences(val_packed, complete_idx),
                prep.transform_static(val_df, complete_idx),
                prep.transform_targets(val_df, complete_idx),
                spec.seq_sensors,
            )
            with torch.no_grad():
                out_w = model(b_full, return_attention=True)["attn_weights"]
            for direction in ("ph_to_oc", "oc_to_ph"):
                w = out_w[direction].detach().cpu().numpy()  # (N, 4, 4)
                ent = -np.sum(w * np.log(np.clip(w, 1e-9, 1.0)), axis=-1)
                attn_audit_rows.append({
                    "experiment_id": eid,
                    "direction": direction,
                    "n_samples": int(w.shape[0]),
                    "num_tokens": int(w.shape[-1]),
                    "mean_max_weight": float(np.mean(np.max(w, axis=-1))),
                    "max_weight_overall": float(np.max(w)),
                    "mean_entropy": float(np.mean(ent)),
                    "uniform_log_k": float(np.log(w.shape[-1])),
                    "inter_sample_std": float(np.mean(np.std(w, axis=0))),
                })

        if eid in ("M03", "M04", "M05"):
            base_mae = {}
            for scen_name, masked_mods in stress_scenarios:
                mod_df = val_df.copy()
                for col in prep.base.static_cols:
                    if mod_map[col]["modality"] in masked_mods:
                        mod_df.loc[mod_df.index[complete_idx], col] = np.nan
                seq_dict = prep.transform_sequences(val_packed, complete_idx)
                s_alias = {"sentinel1": "s1", "sentinel2": "s2", "landsat": "ls"}
                for mm in masked_mods:
                    if mm in s_alias and s_alias[mm] in seq_dict:
                        sn = s_alias[mm]
                        seq_dict[sn]["x"][:] = 0.0
                        seq_dict[sn]["pad_mask"][:] = False
                        seq_dict[sn]["time_rel"][:] = 0.0
                        seq_dict[sn]["avail"][:] = 0.0
                bundle = _to_mt_bundle(seq_dict, prep.transform_static(mod_df, complete_idx), prep.transform_targets(mod_df, complete_idx), spec.seq_sensors)
                p_ph, p_oc = predict_multitask_bundle(model, bundle, prep, spec.seq_sensors)
                for tgt, preds in [("ph_clean", p_ph), ("oc_pct_clean", p_oc)]:
                    sm = regression_metrics(val_df.iloc[complete_idx][tgt].to_numpy(), preds)
                    if tgt not in base_mae:
                        base_mae[tgt] = sm["mae"]
                    stress_rows.append({
                        "experiment_id": eid,
                        "target": tgt,
                        "scenario": scen_name,
                        "masked_modalities": ",".join(masked_mods) if masked_mods else "none",
                        "n_samples": int(len(complete_idx)),
                        "mae": sm["mae"],
                        "rmse": sm["rmse"],
                        "r2": sm["r2"],
                        "delta_mae": sm["mae"] - base_mae[tgt],
                        "pct_degradation": ((sm["mae"] - base_mae[tgt]) / base_mae[tgt]) * 100.0 if base_mae[tgt] else 0.0,
                    })

    # 3. Secondary CV-only Loss Diagnostic on M04 (Huber vs MSE on Fold 0-4 spatial CV ONLY) to study negative OC bias
    loss_diag_rows: list[dict[str, Any]] = []
    for ltype in ("huber", "mse"):
        fold_stats = {t: [] for t in MULTITASK_TARGETS}
        for fold_id in range(5):
            fit_idx, stop_idx, outer_idx = build_inner_spatial_split(train_df, fold_id=fold_id)
            r_diag = train_single_multitask_fit(
                exp_id="M04", df=train_df, packed=train_packed,
                fit_idx=fit_idx, eval_idx=outer_idx, stop_idx=stop_idx,
                seed=42 + fold_id, max_epochs=max_epochs, patience=patience, loss_type=ltype,
            )
            for tgt in MULTITASK_TARGETS:
                fm = regression_metrics(train_df.iloc[outer_idx][tgt].to_numpy(), r_diag["eval_preds"][tgt])
                fold_stats[tgt].append(fm)
        for tgt in MULTITASK_TARGETS:
            loss_diag_rows.append({
                "experiment_id": "M04",
                "loss_type": ltype,
                "scope": "train_spatial_cv_only",
                "target": tgt,
                "cv_mean_mae": float(np.mean([m["mae"] for m in fold_stats[tgt]])),
                "cv_mean_rmse": float(np.mean([m["rmse"] for m in fold_stats[tgt]])),
                "cv_mean_r2": float(np.mean([m["r2"] for m in fold_stats[tgt]])),
                "cv_mean_bias": float(np.mean([m["mean_bias_pred_minus_true"] for m in fold_stats[tgt]])),
            })

    pd.DataFrame(seed_rows).to_csv(output_dir / "seed_stability_results.csv", index=False)
    pd.DataFrame(stress_rows).to_csv(output_dir / "missing_modality_stress_results.csv", index=False)
    pd.DataFrame(attn_audit_rows).to_csv(output_dir / "cross_task_attention_audit.csv", index=False)
    pd.DataFrame(loss_diag_rows).to_csv(output_dir / "loss_type_cv_diagnostic.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Step 7 Multitask Runner")
    parser.add_argument("--mode", choices=["benchmark", "run-all", "run-extras"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark(threads=args.threads, epochs=6)
    elif args.mode == "run-all":
        run_all_multitask(threads=args.threads, max_epochs=args.max_epochs, patience=args.patience, seed=args.seed)
    elif args.mode == "run-extras":
        run_extras(threads=args.threads, max_epochs=args.max_epochs, patience=args.patience)


if __name__ == "__main__":
    main()
