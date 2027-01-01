"""Model-family execution backends: PyTorch (in-process Py3.14) & Tabular (Py3.11 subprocess router)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from . import DEFAULT_PY311_EXE
from .registry import REPO_ROOT
from .security import ArtifactSecurityError, validate_model_bundle

API_DIR = REPO_ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))


def _buffer_snapshot_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, buf in sorted(model.named_buffers()):
        h.update(name.encode("utf-8"))
        h.update(buf.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_pytorch_handle(registry: dict[str, Any], model_id: str, *, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Securely load a verified PyTorch model bundle onto CPU in strict inference/eval mode."""
    from model_development.multitask_dataset import MULTITASK_BY_ID, MultitaskFoldPreprocessor
    from model_development.multitask_models import build_multitask_model
    from model_development.temporal_dataset import EXPERIMENT_BY_ID, TemporalFoldPreprocessor
    from model_development.temporal_models import build_model_for_experiment, count_trainable_parameters

    val = validate_model_bundle(registry, model_id, repo_root=repo_root, allowed_runtime_id="python314_torch")
    entry = val["entry"]
    vp = val["verified_paths"]
    is_mt = len(entry["targets"]) > 1

    meta = json.loads(Path(vp["preprocessor"]).read_text(encoding="utf-8"))
    st_tf = joblib.load(vp["static_transformer"])

    if is_mt:
        bm = meta["preprocessor"]["base"]
        prep = MultitaskFoldPreprocessor(tuple(bm["seq_sensors"]), list(bm["static_cols"]))
        prep.target_mean = {k: float(v) for k, v in meta["preprocessor"]["target_mean"].items()}
        prep.target_std = {k: float(v) for k, v in meta["preprocessor"]["target_std"].items()}
        prep.base.y_mean, prep.base.y_std = float(bm["y_mean"]), float(bm["y_std"])
        prep.base.static_out_dim = int(bm["static_out_dim"])
        prep.base.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_mean"].items()}
        prep.base.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in bm["seq_std"].items()}
        prep.base.static_transformer = st_tf
        spec = MULTITASK_BY_ID[meta["experiment_id"]]
        model = build_multitask_model(
            spec.backbone,
            spec.seq_sensors,
            prep.base.static_out_dim,
            spec.cross_task_attention,
            spec.capacity_control,
            spec.modality_dropout_p,
        )
        seq_sensors = tuple(spec.seq_sensors)
    else:
        pm = meta["preprocessor"]
        prep = TemporalFoldPreprocessor(tuple(pm["seq_sensors"]), list(pm["static_cols"]))
        prep.y_mean, prep.y_std = float(pm["y_mean"]), float(pm["y_std"])
        prep.static_out_dim = int(pm["static_out_dim"])
        prep.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in pm["seq_mean"].items()}
        prep.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in pm["seq_std"].items()}
        prep.static_transformer = st_tf
        spec = EXPERIMENT_BY_ID[meta["experiment_id"]]
        model = build_model_for_experiment(
            spec.arch_family,
            spec.seq_sensors,
            prep.static_out_dim,
            modality_dropout_p=(0.15 if "moddrop15" in model_id else 0.0),
        )
        seq_sensors = tuple(spec.seq_sensors)

    # Strictly weights_only=True on CPU + strict state_dict matching
    state = torch.load(vp["artifact"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert not model.training
    assert not any(m.training for m in model.modules())
    assert all(not p.requires_grad for p in model.parameters())
    pcount = int(count_trainable_parameters(model))
    # All params have requires_grad=False now, so verify total element count against metadata
    total_params = int(sum(p.numel() for p in model.parameters()))
    if total_params != int(meta["param_count"]):
        raise ArtifactSecurityError(f"Param count mismatch for {model_id}: {total_params} != {meta['param_count']}")

    return {
        "entry": entry,
        "model": model,
        "prep": prep,
        "is_multitask": is_mt,
        "seq_sensors": seq_sensors,
        "param_count": total_params,
        "bn_buffer_sha256_init": _buffer_snapshot_sha256(model),
        "weights_only_load": True,
    }


def run_pytorch_inference(
    handle: dict[str, Any],
    static_x: np.ndarray,
    seq_dict: dict[str, dict[str, np.ndarray]] | None = None,
    *,
    batch_size: int = 64,
    n_threads: int = 1,
) -> dict[str, Any]:
    """Run deterministic CPU PyTorch inference with `inference_mode()` & dropout disabled."""
    from model_development.temporal_runner import _slice_bundle

    model = handle["model"]
    prep = handle["prep"]
    is_mt = handle["is_multitask"]
    seq_sensors: tuple[str, ...] = handle["seq_sensors"]
    assert not model.training

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, int(n_threads)))
    try:
        bundle: dict[str, torch.Tensor] = {
            "static": torch.from_numpy(np.ascontiguousarray(static_x, dtype=np.float32)),
        }
        for s in seq_sensors:
            assert seq_dict is not None and s in seq_dict
            bundle[f"{s}_x"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["x"], dtype=np.float32))
            bundle[f"{s}_pad_mask"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["pad_mask"], dtype=bool))
            bundle[f"{s}_time_rel"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["time_rel"], dtype=np.float32))
            bundle[f"{s}_avail"] = torch.from_numpy(np.ascontiguousarray(seq_dict[s]["avail"], dtype=np.float32))

        n = int(static_x.shape[0])
        t0 = time.perf_counter()
        with torch.inference_mode():
            if is_mt:
                ph_parts, oc_parts = [], []
                for start in range(0, n, max(1, batch_size)):
                    end = min(n, start + max(1, batch_size))
                    idx = torch.arange(start, end, dtype=torch.long)
                    sub = _slice_bundle(bundle, idx, seq_sensors)
                    out = model(sub, return_attention=False)
                    ph_parts.append(out["ph_norm"].detach().cpu().numpy())
                    oc_parts.append(out["oc_norm"].detach().cpu().numpy())
                ph_norm = np.concatenate(ph_parts, axis=0) if ph_parts else np.zeros((0,), dtype=np.float32)
                oc_norm = np.concatenate(oc_parts, axis=0) if oc_parts else np.zeros((0,), dtype=np.float32)
                preds = {
                    "ph_clean": np.asarray(prep.inverse_target(ph_norm, "ph_clean"), dtype=np.float64),
                    "oc_pct_clean": np.asarray(prep.inverse_target(oc_norm, "oc_pct_clean"), dtype=np.float64),
                }
            else:
                tgt = handle["entry"]["targets"][0]
                parts = []
                for start in range(0, n, max(1, batch_size)):
                    end = min(n, start + max(1, batch_size))
                    idx = torch.arange(start, end, dtype=torch.long)
                    sub = _slice_bundle(bundle, idx, seq_sensors)
                    out = model(sub)
                    if isinstance(out, dict):
                        out = next(iter(out.values()))
                    parts.append(out.detach().cpu().numpy())
                arr_norm = np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float32)
                preds = {
                    tgt: np.asarray(arr_norm * prep.y_std + prep.y_mean, dtype=np.float64),
                }
        infer_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        torch.set_num_threads(prev_threads)

    buf_after = _buffer_snapshot_sha256(model)
    assert buf_after == handle["bn_buffer_sha256_init"], "Model buffers mutated during inference!"
    return {"predictions": preds, "infer_ms": round(infer_ms, 3), "buffers_immutable": True}


def run_tabular_subprocess(
    model_id: str,
    df_features: pd.DataFrame,
    *,
    batch_size: int = 64,
    n_repeats: int = 1,
    n_threads: int = 1,
    py311_exe: str = DEFAULT_PY311_EXE,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Dispatch frozen tabular inference to isolated Python 3.11.9 subprocess (Option B)."""
    worker_script = Path(__file__).resolve().parent / "tabular_worker_py311.py"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        in_pq = td_p / "input.parquet"
        req_j = td_p / "req.json"
        out_j = td_p / "out.json"
        df_features.to_parquet(in_pq, index=False)
        req_j.write_text(
            json.dumps({
                "model_id": model_id,
                "input_parquet": str(in_pq),
                "batch_size": batch_size,
                "n_repeats": n_repeats,
                "n_threads": n_threads,
            }),
            encoding="utf-8",
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [py311_exe, str(worker_script), "--request", str(req_j), "--output", str(out_j)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"Py3.11 tabular worker failed ({proc.returncode}): {proc.stderr[:400]}")
        res = json.loads(out_j.read_text(encoding="utf-8"))
        res["subprocess_wall_ms"] = round(wall_ms, 3)
        return res
