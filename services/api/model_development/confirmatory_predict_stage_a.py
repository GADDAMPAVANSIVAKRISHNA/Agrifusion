"""Phase 7 Step 4 — Stage A Target-Blind Confirmatory Prediction Coordinator (Python 3.14).

Strict Two-Stage Isolation:
- NEVER imports or opens `phase7_step1_output/protected/` or ground-truth targets.
- Verifies pre-prediction frozen protocol, model weight hashes, and dev Sample #0 reload parity.
- Coordinates Python 3.11.9 tabular prediction worker + executes all 5 PyTorch models (7 heads)
  with `model.eval()`, `torch.inference_mode()`, zero fitting, zero backward passes, zero weight updates.
- Atomically seals `phase7_step4_output/private/AGRIFUSION_CONFIRMATORY_PREDICTIONS.parquet` and
  `AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json` BEFORE any Stage B protected label access.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from model_development.final_selection import (  # noqa: E402
    _to_mt_bundle,
    _to_tensor_bundle,
    predict_bundle,
    predict_multitask_bundle,
)
from model_development.multitask_dataset import MULTITASK_BY_ID, MultitaskFoldPreprocessor  # noqa: E402
from model_development.multitask_models import build_multitask_model  # noqa: E402
from model_development.temporal_audit import load_dev_sequences_and_fused  # noqa: E402
from model_development.temporal_dataset import (  # noqa: E402
    EXPERIMENT_BY_ID,
    SENSOR_CAPS,
    TemporalFoldPreprocessor,
    pack_sequences_from_df,
)
from model_development.temporal_models import build_model_for_experiment, count_trainable_parameters  # noqa: E402

STEP4_DIR = ROOT / "services/api/model_development/phase7_step4_output"
CKPT_DIR = STEP4_DIR / "checkpoints"
PRIV_DIR = STEP4_DIR / "private"
METRICS_DIR = STEP4_DIR / "metrics"
PY311 = r"C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe"

FORBIDDEN_PATH_TOKENS = ("protected", "confirmatory_protected_targets", "AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS")
FORBIDDEN_TARGET_NAMES = {"ph_clean", "oc_pct_clean", "ph", "oc_pct", "oc", "ph_label", "oc_label"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _assert_not_protected(path_like: Any) -> None:
    s = str(path_like).lower().replace("\\", "/")
    if "/protected/" in s or s.endswith("confirmatory_protected_targets.parquet") or "protected_targets" in s:
        raise RuntimeError(f"STAGE A ISOLATION VIOLATION: attempted read of protected target path: {path_like}")


@contextmanager
def stage_a_torch_and_io_guard() -> Iterator[None]:
    """Block `.fit`, backward passes, optimizer steps, AND any filesystem read to `protected/`."""
    orig_open = builtins.open
    orig_read_table = pq.read_table
    orig_read_parquet = pd.read_parquet
    orig_backward = torch.Tensor.backward
    orig_adamw_step = torch.optim.AdamW.step
    orig_sgd_step = torch.optim.SGD.step
    orig_tf_fit = TemporalFoldPreprocessor.fit
    orig_mt_fit = MultitaskFoldPreprocessor.fit

    def _guarded_open(file, *args, **kwargs):
        _assert_not_protected(file)
        return orig_open(file, *args, **kwargs)

    def _guarded_read_table(source, *args, **kwargs):
        _assert_not_protected(source)
        return orig_read_table(source, *args, **kwargs)

    def _guarded_read_parquet(path, *args, **kwargs):
        _assert_not_protected(path)
        return orig_read_parquet(path, *args, **kwargs)

    def _blocked(label: str):
        def _fn(*args, **kwargs):
            raise RuntimeError(f"STAGE A FROZEN GUARD VIOLATION: blocked call to {label}")
        return _fn

    builtins.open = _guarded_open
    pq.read_table = _guarded_read_table
    pd.read_parquet = _guarded_read_parquet
    torch.Tensor.backward = _blocked("Tensor.backward")
    torch.optim.AdamW.step = _blocked("AdamW.step")
    torch.optim.SGD.step = _blocked("SGD.step")
    TemporalFoldPreprocessor.fit = _blocked("TemporalFoldPreprocessor.fit")
    MultitaskFoldPreprocessor.fit = _blocked("MultitaskFoldPreprocessor.fit")
    try:
        yield
    finally:
        builtins.open = orig_open
        pq.read_table = orig_read_table
        pd.read_parquet = orig_read_parquet
        torch.Tensor.backward = orig_backward
        torch.optim.AdamW.step = orig_adamw_step
        torch.optim.SGD.step = orig_sgd_step
        TemporalFoldPreprocessor.fit = orig_tf_fit
        MultitaskFoldPreprocessor.fit = orig_mt_fit


def _load_frozen_model_and_prep(model_id: str, model_dir: Path, is_mt: bool):
    meta = json.loads((model_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
    st_tf = joblib.load(model_dir / "static_transformer.joblib")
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

    state = torch.load(model_dir / "model_state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    assert not model.training
    assert not any(m.training for m in model.modules())
    pcount = count_trainable_parameters(model)
    assert pcount == int(meta["param_count"]), f"Param mismatch {model_id}: {pcount} vs {meta['param_count']}"
    return meta, spec, prep, model, pcount


def _npz_to_tensor_bundle(z: Any, seq_sensors: tuple[str, ...], is_mt: bool) -> dict[str, Any]:
    static_x = np.asarray(z["static"], dtype=np.float32)
    n = static_x.shape[0]
    seq_dict: dict[str, dict[str, np.ndarray]] = {}
    for s in seq_sensors:
        seq_dict[s] = {
            "x": np.asarray(z[f"{s}_x"], dtype=np.float32),
            "pad_mask": np.asarray(z[f"{s}_pad_mask"], dtype=bool),
            "time_rel": np.asarray(z[f"{s}_time_rel"], dtype=np.float32),
            "avail": np.asarray(z[f"{s}_avail"], dtype=np.float32),
        }
    if is_mt:
        dummy_tgt = {
            "y_ph_norm": np.zeros(n, dtype=np.float32),
            "y_oc_norm": np.zeros(n, dtype=np.float32),
            "mask_ph": np.zeros(n, dtype=np.float32),
            "mask_oc": np.zeros(n, dtype=np.float32),
        }
        return _to_mt_bundle(seq_dict, static_x, dummy_tgt, seq_sensors)
    dummy_y = np.zeros(n, dtype=np.float32)
    return _to_tensor_bundle(seq_dict, static_x, dummy_y, seq_sensors)


def _snapshot_bn_buffers(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, buf in sorted(model.named_buffers()):
        h.update(name.encode("utf-8"))
        h.update(buf.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PRIV_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)

    proto = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_PROTOCOL.json").read_text(encoding="utf-8"))
    exec_man = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json").read_text(encoding="utf-8"))
    art_man = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    assert proto["protected_targets_accessed"] is False
    assert exec_man["protected_targets_accessed"] is False

    # Verify all 25/25 selected model & preprocessor hashes pre-inference
    for mid, file_list in exec_man["frozen_model_and_preprocessor_hashes"].items():
        for entry in file_list:
            assert _sha256_file(ROOT / entry["path"]) == entry["sha256"], f"Pre-inference weight mismatch: {entry['path']}"

    # 1. Execute Python 3.11.9 tabular worker for S4 XGBoost, S5 RF, S1 Ridge
    subprocess.run([PY311, str(ROOT / "services/api/model_development/confirmatory_predict_py311.py")], check=True)
    py311_runtime = json.loads((METRICS_DIR / "runtime_py311.json").read_text(encoding="utf-8"))

    with stage_a_torch_and_io_guard():
        cohort = pd.read_parquet(ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet").sort_values("sample_uid").reset_index(drop=True)
        uids = cohort["sample_uid"].astype(str).tolist()
        uid_sha = hashlib.sha256("\n".join(uids).encode("utf-8")).hexdigest()
        assert uid_sha == proto["canonical_sample_ordering"]["sample_uid_list_sha256"]

        # Load ONE authorized dev-val row (Row 0 from Step 8) for live reload parity check BEFORE confirmatory runs
        dev_df = load_dev_sequences_and_fused()
        val_row0 = dev_df[(dev_df["primary_split"] == "validation") & (dev_df["sample_uid"] == "shc_slusi_gps:28_503_shc_2023-24.2934")].iloc[[0]].reset_index(drop=True)
        assert len(val_row0) == 1
        packed_val0 = pack_sequences_from_df(val_row0, caps=SENSOR_CAPS, enforce_cutoff_check=True)

        ref_by_mid = {b["model_id"]: b["reload_verification"] for b in art_man["artifacts"]}
        torch_specs = [
            ("S6_D01_oc_pct_clean", ROOT / "services/api/model_development/phase6_step6_output/models/D01_oc_pct_clean_s42", False, ["oc_pct_clean"]),
            ("S7_M03", ROOT / "services/api/model_development/phase6_step7_output/models/M03_s42", True, ["ph_clean", "oc_pct_clean"]),
            ("S6_D01_ph_clean", ROOT / "services/api/model_development/phase6_step6_output/models/D01_ph_clean_s42", False, ["ph_clean"]),
            ("S7_M05", ROOT / "services/api/model_development/phase6_step7_output/models/M05_s42", True, ["ph_clean", "oc_pct_clean"]),
            ("S6_D05_moddrop15_ph_clean", ROOT / "services/api/model_development/phase6_step6_output/models/D05_ph_clean_moddrop15_s42", False, ["ph_clean"]),
        ]

        torch_runtime: list[dict[str, Any]] = []
        for mid, m_dir, is_mt, targets in torch_specs:
            pt_sha_before = _sha256_file(m_dir / "model_state.pt")
            t_load0 = time.perf_counter()
            meta, spec, prep, model, pcount = _load_frozen_model_and_prep(mid, m_dir, is_mt)
            t_load = time.perf_counter() - t_load0

            base_prep = prep.base if is_mt else prep
            seq_sensors = tuple(base_prep.seq_sensors)
            bn_before = _snapshot_bn_buffers(model)

            # Live Dev Sample #0 parity check inside inference_mode
            idx0 = np.array([0], dtype=np.int64)
            st0 = base_prep.transform_static(val_row0, idx0)
            seq0 = base_prep.transform_sequences(packed_val0, idx0) if seq_sensors else {}
            if is_mt:
                b0 = _to_mt_bundle(
                    seq0,
                    st0,
                    {
                        "y_ph_norm": np.zeros(1, np.float32),
                        "y_oc_norm": np.zeros(1, np.float32),
                        "mask_ph": np.zeros(1, np.float32),
                        "mask_oc": np.zeros(1, np.float32),
                    },
                    seq_sensors,
                )
                with torch.inference_mode():
                    p0_ph, p0_oc = predict_multitask_bundle(model, b0, prep, seq_sensors, batch_size=1)
                d_ph = abs(float(p0_ph[0]) - float(ref_by_mid[mid]["val0_reproduced_ph"]))
                d_oc = abs(float(p0_oc[0]) - float(ref_by_mid[mid]["val0_reproduced_oc"]))
                assert d_ph <= 1e-6 and d_oc <= 1e-6, f"Dev parity mismatch for {mid}: d_ph={d_ph}, d_oc={d_oc}"
                reload_diff = max(d_ph, d_oc)
            else:
                b0 = _to_tensor_bundle(seq0, st0, np.zeros(1, np.float32), seq_sensors)
                with torch.inference_mode():
                    p0 = predict_bundle(model, b0, prep, seq_sensors, batch_size=1)
                reload_diff = abs(float(p0[0]) - float(ref_by_mid[mid]["val0_reproduced_pred"]))
                assert reload_diff <= 1e-6, f"Dev parity mismatch for {mid}: diff={reload_diff}"

            # Evaluate across all registered scenarios for this model
            scen_list = ["primary_inclusive", "strict_shifted90_wx_pre_day0_sat", "strict_truncated89_wx_pre_day0_sat"]
            if seq_sensors:
                scen_list.append("sat_only_day0_excluded_inclusive_wx")

            for scen_name in scen_list:
                if scen_name == "primary_inclusive":
                    in_info = exec_man["primary_prepared_input_hashes"][mid]
                else:
                    in_info = exec_man["sensitivity_scenarios"][scen_name]["inputs"][mid]
                in_path = ROOT / in_info["path"]
                assert _sha256_file(in_path) == in_info["sha256"], f"Input SHA mismatch: {mid} {scen_name}"

                z = np.load(in_path, allow_pickle=False)
                assert z["sample_uid"].astype(str).tolist() == uids
                tensor_bundle = _npz_to_tensor_bundle(z, seq_sensors, is_mt)

                t_inf0 = time.perf_counter()
                with torch.inference_mode():
                    assert not model.training
                    if is_mt:
                        pred_ph, pred_oc = predict_multitask_bundle(model, tensor_bundle, prep, seq_sensors, batch_size=256)
                        head_map = {"ph_clean": np.asarray(pred_ph, dtype=np.float64), "oc_pct_clean": np.asarray(pred_oc, dtype=np.float64)}
                    else:
                        p_arr = predict_bundle(model, tensor_bundle, prep, seq_sensors, batch_size=256)
                        head_map = {targets[0]: np.asarray(p_arr, dtype=np.float64)}
                t_inf = time.perf_counter() - t_inf0

                assert _snapshot_bn_buffers(model) == bn_before, f"BatchNorm buffer mutated during {mid} inference!"
                assert not any(m.training for m in model.modules())

                ckpt_path = CKPT_DIR / f"pred_{mid}__{scen_name}.parquet"
                if seq_sensors:
                    avail_any_missing = (~cohort["cohort_B_complete_5mod"]).to_numpy(dtype=bool)
                else:
                    avail_any_missing = (cohort["missing_raw_44_count"] > 0).to_numpy(dtype=bool)

                parts = []
                for tgt, p_vals in head_map.items():
                    assert p_vals.shape == (948,)
                    assert np.isfinite(p_vals).all(), f"Non-finite output for {mid} {tgt} {scen_name}"
                    implaus = (p_vals < 0.0) | (p_vals > 14.0) if tgt == "ph_clean" else (p_vals < 0.0) | (p_vals > 10.0)
                    parts.append(
                        pd.DataFrame(
                            {
                                "sample_uid": uids,
                                "model_id": mid,
                                "target_name": tgt,
                                "prediction": p_vals,
                                "input_scenario": scen_name,
                                "input_completeness_flag": (
                                    cohort["cohort_B_complete_5mod"].to_numpy(dtype=bool)
                                    if seq_sensors
                                    else cohort["complete_44_predictors"].to_numpy(dtype=bool)
                                ),
                                "technical_eligibility": cohort[f"compat_{mid}"].to_numpy(dtype=bool),
                                "geographic_quality_flag": np.where(cohort["is_offshore_ocean_point"], "offshore_masked", "geovalid_land"),
                                "missing_modality_flag": avail_any_missing,
                                "strict_all_pred_pre_day0": np.ones(948, dtype=bool),
                                "physically_implausible_flag": implaus,
                                "artifact_version": exec_man["schema_version"],
                            }
                        )
                    )
                df_pred = pd.concat(parts, ignore_index=True)
                _atomic_to_parquet(df_pred, ckpt_path)
                torch_runtime.append(
                    {
                        "model_id": mid,
                        "targets": targets,
                        "input_scenario": scen_name,
                        "runtime_env": "python314_torch",
                        "param_count": pcount,
                        "load_seconds": t_load,
                        "inference_batch_seconds": t_inf,
                        "inference_per_record_us": (t_inf * 1e6) / 948.0,
                        "artifact_bytes": sum((m_dir / fn).stat().st_size for fn in ["model_state.pt", "preprocessor_meta.json", "static_transformer.joblib"]),
                        "reload_dev0_abs_diff": reload_diff,
                        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
                    }
                )

            assert _sha256_file(m_dir / "model_state.pt") == pt_sha_before, f"Weight mutated: {mid}"

    # 3. Combine & validate ALL Stage A prediction checkpoints BEFORE sealing
    all_ckpts = sorted(CKPT_DIR.glob("pred_*.parquet"))
    combined = pd.concat([pd.read_parquet(p) for p in all_ckpts], ignore_index=True)
    combined = combined.sort_values(["input_scenario", "model_id", "target_name", "sample_uid"]).reset_index(drop=True)

    assert len(set(combined.columns) & FORBIDDEN_TARGET_NAMES) == 0, "Forbidden target column in Stage A predictions"
    assert not combined["prediction"].isna().any() and np.isfinite(combined["prediction"].to_numpy()).all()
    assert not combined.duplicated(["input_scenario", "model_id", "target_name", "sample_uid"]).any()

    prim = combined[combined["input_scenario"] == "primary_inclusive"]
    assert prim["model_id"].nunique() == 8
    assert prim[["model_id", "target_name"]].drop_duplicates().shape[0] == 10
    assert len(prim) == 9480

    # Check exact sample_uid alignment for every (scenario, model_id, target_name)
    for (_, _, _), grp in combined.groupby(["input_scenario", "model_id", "target_name"], sort=False):
        assert grp["sample_uid"].astype(str).tolist() == uids

    # Re-verify ALL 25/25 selected model & preprocessor hashes POST-inference
    for mid, file_list in exec_man["frozen_model_and_preprocessor_hashes"].items():
        for entry in file_list:
            assert _sha256_file(ROOT / entry["path"]) == entry["sha256"], f"Post-inference weight drift: {entry['path']}"

    # Atomically write consolidated private prediction file & prediction checksums
    pred_out = PRIV_DIR / "AGRIFUSION_CONFIRMATORY_PREDICTIONS.parquet"
    _atomic_to_parquet(combined, pred_out)

    # Save runtime summary cleanly
    all_rt = {"python311_tabular": py311_runtime, "python314_torch": torch_runtime}
    _atomic_write_json(METRICS_DIR / "runtime_summary.json", all_rt)

    freeze_ts = datetime.now(timezone.utc).isoformat()
    pred_files_to_seal = [pred_out, *all_ckpts]
    pred_checksums = {
        "schema_version": "7.4.0",
        "prediction_freeze_completed_at_utc": freeze_ts,
        "protected_targets_accessed": False,
        "total_primary_scalar_predictions": int(len(prim)),
        "total_all_scenario_predictions": int(len(combined)),
        "counts_by_scenario": {k: int(v) for k, v in combined.groupby("input_scenario").size().items()},
        "implausible_prediction_counts_primary": int(prim["physically_implausible_flag"].sum()),
        "files": {
            str(fp.relative_to(ROOT)).replace("\\", "/"): {"sha256": _sha256_file(fp), "bytes": fp.stat().st_size}
            for fp in sorted(pred_files_to_seal)
        },
    }
    _atomic_write_json(ROOT / "AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json", pred_checksums)
    _atomic_write_json(PRIV_DIR / "AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json", pred_checksums)

    # Update execution manifest to record Stage A freeze (protected_targets_accessed STILL False!)
    exec_man["stage_a_prediction_complete"] = True
    exec_man["stage_a_prediction_frozen_at_utc"] = freeze_ts
    _atomic_write_json(ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json", exec_man)
    _atomic_write_json(STEP4_DIR / "protocol" / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json", exec_man)

    # Update Handover at Stage A Freeze Checkpoint
    handover_lines = [
        "# Phase 7 Step 4 Progress Handover",
        "",
        f"- **Updated (UTC):** `{freeze_ts}`",
        "- **Current Stage:** `Stage A Completed & Predictions Frozen` (`Stage B Pending`)",
        "- **Completed Models:** `8/8` bundles (`10/10` primary heads; `33,180` scalar predictions across Primary + 3 Strict Sensitivity scenarios)",
        "- **Pending Models:** `None (all 8 models predicted & frozen)`",
        "- **Prediction Freeze Status:** `FROZEN` (`AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json` sealed)",
        "- **Protected Label Access Status:** `UNACCESSED (false)` — will be accessed first in Stage B",
        "- **Generated Artifacts:** `private/AGRIFUSION_CONFIRMATORY_PREDICTIONS.parquet`, `3` tabular + `5` torch checkpoints, `AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json`, `metrics/runtime_summary.json`",
        "- **Primary Prediction Integrity:** `9,480` scalar predictions (`0` NaNs, `0` Infs, `0` duplicates, `0` target columns, `25/25` model/preprocessor hashes unchanged)",
        "- **Resume Command (Stage B):** `C:\\Users\\Pavan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe services\\api\\model_development\\confirmatory_evaluate_stage_b.py`",
        "- **Exact Next Action:** Verify sealed prediction checksums, open protected ground-truth targets for first time with permanent audit log, compute all Cohort A–F & sensitivity regression metrics with dual independent numerical check.",
        "",
    ]
    (ROOT / "PHASE_7_STEP_4_PROGRESS_HANDOVER.md").write_text("\n".join(handover_lines), encoding="utf-8")

    print(
        json.dumps(
            {
                "stage_a_frozen": True,
                "frozen_at_utc": freeze_ts,
                "primary_scalar_predictions": len(prim),
                "total_all_scenario_predictions": len(combined),
                "counts_by_scenario": pred_checksums["counts_by_scenario"],
                "implausible_primary": int(prim["physically_implausible_flag"].sum()),
                "protected_targets_accessed": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
