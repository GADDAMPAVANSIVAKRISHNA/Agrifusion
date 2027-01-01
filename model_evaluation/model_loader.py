"""Model inventory discovery and weight/preprocessor loaders for AgriFusion evaluation.

Catalogs every trained regression model across Phase 6 Steps 1-7 (without retraining),
records inference-only pretrained models (FTW boundary segmentation), and documents
untrained/unavailable tasks (Crop Disease classification, N/P/K/EC).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from model_evaluation.config import (
    MODEL_DEV_DIR,
    PROJECT_ROOT,
    STEP1_OUT,
    STEP2_OUT,
    STEP3_OUT,
    STEP4_OUT,
    STEP5_OUT,
    STEP6_OUT,
    STEP7_OUT,
    UNAVAILABLE_TASKS,
)


@dataclass(frozen=True)
class ModelEntry:
    """Metadata descriptor for one saved trained model bundle."""

    model_id: str
    phase_step: str
    experiment_id: str
    display_name: str
    model_family: str          # baseline | random_forest | xgboost | pytorch_single | pytorch_multitask
    runtime_env: str           # python311_tabular | python314_torch
    targets: tuple[str, ...]   # ("ph_clean",), ("oc_pct_clean",), or ("ph_clean", "oc_pct_clean")
    artifact_path: str
    preprocessor_path: str | None
    modality_scope: str
    is_dedup_alias: bool = False
    alias_of: str | None = None


def discover_trained_models() -> list[ModelEntry]:
    """Scan existing Phase 6 output directories and return all genuinely saved model entries."""
    entries: list[ModelEntry] = []

    # Step 1: Baselines (Mean, Median, Linear, Ridge) -> 8 models
    step1_labels = {
        "mean": "Mean Baseline",
        "median": "Median Baseline",
        "linear": "Linear Regression",
        "ridge": "Ridge Regression (alpha=1.0)",
    }
    for target in ("ph_clean", "oc_pct_clean"):
        for algo, label in step1_labels.items():
            p = STEP1_OUT / f"{target}_{algo}_model.joblib"
            if p.exists():
                entries.append(
                    ModelEntry(
                        model_id=f"S1_{algo}_{target}",
                        phase_step="Step 1 (Baseline)",
                        experiment_id=f"S1_{algo}",
                        display_name=label,
                        model_family="baseline",
                        runtime_env="python311_tabular",
                        targets=(target,),
                        artifact_path=str(p),
                        preprocessor_path=None,
                        modality_scope="All 126 predictors (S1+S2+LS+Wx+Ter)",
                    )
                )

    # Step 2: Untuned Random Forest -> 2 models
    for target in ("ph_clean", "oc_pct_clean"):
        p = STEP2_OUT / f"{target}_random_forest_model.joblib"
        if p.exists():
            entries.append(
                ModelEntry(
                    model_id=f"S2_rf_{target}",
                    phase_step="Step 2 (Untuned RF)",
                    experiment_id="S2_rf",
                    display_name="Random Forest (Default Untuned)",
                    model_family="random_forest",
                    runtime_env="python311_tabular",
                    targets=(target,),
                    artifact_path=str(p),
                    preprocessor_path=None,
                    modality_scope="All 126 predictors (S1+S2+LS+Wx+Ter)",
                )
            )

    # Step 3: Untuned XGBoost -> 2 models
    for target in ("ph_clean", "oc_pct_clean"):
        p = STEP3_OUT / f"{target}_xgboost_model.json"
        if p.exists():
            entries.append(
                ModelEntry(
                    model_id=f"S3_xgb_{target}",
                    phase_step="Step 3 (Untuned XGB)",
                    experiment_id="S3_xgb",
                    display_name="XGBoost (Default Untuned)",
                    model_family="xgboost",
                    runtime_env="python311_tabular",
                    targets=(target,),
                    artifact_path=str(p),
                    preprocessor_path=None,
                    modality_scope="All 126 predictors (S1+S2+LS+Wx+Ter)",
                )
            )

    # Step 4: Tuned Optimized RF & Optimized XGBoost -> 4 models
    for target in ("ph_clean", "oc_pct_clean"):
        for algo, ext, fam, label in (
            ("random_forest", "joblib", "random_forest", "Optimized Random Forest (Full A11)"),
            ("xgboost", "json", "xgboost", "Optimized XGBoost (Full A11)"),
        ):
            mp = STEP4_OUT / f"{target}_{algo}_optimized_model.{ext}"
            pp = STEP4_OUT / f"{target}_{algo}_optimized_preprocessor.joblib"
            if mp.exists():
                entries.append(
                    ModelEntry(
                        model_id=f"S4_opt_{algo}_{target}",
                        phase_step="Step 4 (Optimized)",
                        experiment_id=f"A11_{algo}",
                        display_name=label,
                        model_family=fam,
                        runtime_env="python311_tabular",
                        targets=(target,),
                        artifact_path=str(mp),
                        preprocessor_path=str(pp) if pp.exists() else None,
                        modality_scope="Full Multimodal (126 predictors)",
                    )
                )

    # Step 5: Modality Ablation RF & XGBoost (A01-A14 unique saved artifacts; A11 reused from Step 4)
    exp_cfg_path = PROJECT_ROOT / "AGRIFUSION_ABLATION_EXPERIMENT_CONFIG.json"
    exp_names: dict[str, str] = {}
    exp_mods: dict[str, str] = {}
    if exp_cfg_path.exists():
        cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
        for item in cfg.get("experiments", []):
            eid = item["experiment_id"]
            exp_names[eid] = item.get("name", eid)
            exp_mods[eid] = item.get("modalities_label", ", ".join(item.get("included_modalities", [])))

    step5_models_dir = STEP5_OUT / "models"
    if step5_models_dir.exists():
        for mp in sorted(step5_models_dir.glob("*_model.*")):
            stem = mp.name
            # Filename pattern: {exp_id}_{target}_{algo}_model.{ext}
            exp_id = stem.split("_", 1)[0]
            if "_ph_clean_" in stem:
                target = "ph_clean"
                rest = stem.split("_ph_clean_", 1)[1]
            elif "_oc_pct_clean_" in stem:
                target = "oc_pct_clean"
                rest = stem.split("_oc_pct_clean_", 1)[1]
            else:
                continue

            if rest.startswith("random_forest_model."):
                algo = "random_forest"
                fam = "random_forest"
                pp = step5_models_dir / f"{exp_id}_{target}_random_forest_preprocessor.joblib"
            elif rest.startswith("xgboost_model."):
                algo = "xgboost"
                fam = "xgboost"
                pp = step5_models_dir / f"{exp_id}_{target}_xgboost_preprocessor.joblib"
            else:
                continue

            short_algo = "RF" if algo == "random_forest" else "XGB"
            entries.append(
                ModelEntry(
                    model_id=f"S5_{exp_id}_{algo}_{target}",
                    phase_step="Step 5 (Ablation)",
                    experiment_id=exp_id,
                    display_name=f"{exp_id} {exp_names.get(exp_id, exp_id)} ({short_algo})",
                    model_family=fam,
                    runtime_env="python311_tabular",
                    targets=(target,),
                    artifact_path=str(mp),
                    preprocessor_path=str(pp) if pp.exists() else None,
                    modality_scope=exp_mods.get(exp_id, exp_id),
                )
            )

    # Step 6: Deep Learning Single-Target Temporal & Static PyTorch Models (D01-D08 + D05_moddrop15)
    step6_models_dir = STEP6_OUT / "models"
    if step6_models_dir.exists():
        spec_labels = {
            "D01": "Static Wx+Ter MLP",
            "D02": "Full Approved Tabular MLP",
            "D03": "Satellite Sequence-Only 1D Temporal CNN",
            "D04": "Satellite Sequence-Only Temporal Transformer",
            "D05": "Temporal CNN (S1+S2+LS) + Wx+Ter Fusion",
            "D06": "Temporal Transformer (S1+S2+LS) + Wx+Ter Fusion",
            "D07": "Hybrid CNN-Transformer + Wx+Ter Fusion",
            "D08": "Temporal CNN (S1+S2+LS) + Full 126 Static Fusion",
            "D05_moddrop15": "Temporal CNN + Wx+Ter + Modality Dropout (p=0.15)",
        }
        spec_mods = {
            "D01": "Weather + Terrain (44 static)",
            "D02": "All 126 static predictors",
            "D03": "Sequences only (S1+S2+LS)",
            "D04": "Sequences only (S1+S2+LS)",
            "D05": "S1+S2+LS sequences + Wx+Ter static",
            "D06": "S1+S2+LS sequences + Wx+Ter static",
            "D07": "S1+S2+LS sequences + Wx+Ter static",
            "D08": "S1+S2+LS sequences + all 126 static",
            "D05_moddrop15": "S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout)",
        }
        for mdir in sorted(step6_models_dir.iterdir()):
            if not mdir.is_dir() or not (mdir / "model_state.pt").exists():
                continue
            name = mdir.name
            if "_ph_clean_" in name:
                exp_id, suffix = name.split("_ph_clean_", 1)
                target = "ph_clean"
            elif "_oc_pct_clean_" in name:
                exp_id, suffix = name.split("_oc_pct_clean_", 1)
                target = "oc_pct_clean"
            else:
                continue
            is_drop = "moddrop15" in suffix
            key_id = f"{exp_id}_moddrop15" if is_drop else exp_id
            entries.append(
                ModelEntry(
                    model_id=f"S6_{key_id}_{target}",
                    phase_step="Step 6 (Temporal DL)",
                    experiment_id=key_id,
                    display_name=f"{key_id}: {spec_labels.get(key_id, key_id)}",
                    model_family="pytorch_single",
                    runtime_env="python314_torch",
                    targets=(target,),
                    artifact_path=str(mdir),
                    preprocessor_path=str(mdir / "preprocessor_meta.json"),
                    modality_scope=spec_mods.get(key_id, "Multimodal Temporal"),
                )
            )

    # Step 7: Multitask & Cross-Task Attention Joint Models (M01-M05, M03_cap) -> 6 dual-head bundles
    step7_models_dir = STEP7_OUT / "models"
    if step7_models_dir.exists():
        mt_labels = {
            "M01": "Static Wx+Ter Shared Multitask MLP",
            "M02": "Static Wx+Ter Multitask Cross-Task Attention",
            "M03": "D05 Temporal CNN Shared Multitask",
            "M03_cap": "D05 Temporal CNN Shared Multitask (Param-Matched)",
            "M04": "D05 Temporal CNN Multitask Cross-Task Attention",
            "M05": "D05 Temporal CNN Cross-Task Attn + Modality Dropout",
        }
        mt_mods = {
            "M01": "Weather + Terrain (44 static)",
            "M02": "Weather + Terrain (44 static)",
            "M03": "S1+S2+LS sequences + Wx+Ter static",
            "M03_cap": "S1+S2+LS sequences + Wx+Ter static",
            "M04": "S1+S2+LS sequences + Wx+Ter static",
            "M05": "S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout)",
        }
        for mdir in sorted(step7_models_dir.iterdir()):
            if not mdir.is_dir() or not (mdir / "model_state.pt").exists():
                continue
            eid = mdir.name.rsplit("_s", 1)[0]
            entries.append(
                ModelEntry(
                    model_id=f"S7_{eid}",
                    phase_step="Step 7 (Multitask DL)",
                    experiment_id=eid,
                    display_name=f"{eid}: {mt_labels.get(eid, eid)}",
                    model_family="pytorch_multitask",
                    runtime_env="python314_torch",
                    targets=("ph_clean", "oc_pct_clean"),
                    artifact_path=str(mdir),
                    preprocessor_path=str(mdir / "preprocessor_meta.json"),
                    modality_scope=mt_mods.get(eid, "Multitask Multimodal"),
                )
            )

    return entries


def load_pytorch_single_bundle(model_dir: Path) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Reload a saved Step 6 single-target PyTorch model and TemporalFoldPreprocessor."""
    import joblib
    import torch
    from model_development.temporal_dataset import EXPERIMENT_BY_ID, TemporalFoldPreprocessor
    from model_development.temporal_models import build_model_for_experiment

    meta = json.loads((model_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
    exp_id = str(meta["experiment_id"])
    p_meta = meta["preprocessor"]
    exp = EXPERIMENT_BY_ID[exp_id]

    prep = TemporalFoldPreprocessor(seq_sensors=tuple(p_meta["seq_sensors"]), static_cols=list(p_meta["static_cols"]))
    prep.y_mean = float(p_meta["y_mean"])
    prep.y_std = float(p_meta["y_std"])
    prep.static_out_dim = int(p_meta["static_out_dim"])

    import numpy as np
    prep.seq_mean = {k: np.asarray(v, dtype=np.float32) for k, v in p_meta["seq_mean"].items()}
    prep.seq_std = {k: np.asarray(v, dtype=np.float32) for k, v in p_meta["seq_std"].items()}

    st_p = model_dir / "static_transformer.joblib"
    if st_p.exists():
        prep.static_transformer = joblib.load(st_p)

    model = build_model_for_experiment(
        arch_family=exp.arch_family,
        seq_sensors=exp.seq_sensors,
        static_dim=prep.static_out_dim,
    )
    model.load_state_dict(torch.load(model_dir / "model_state.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, prep, exp, meta


def load_pytorch_multitask_bundle(model_dir: Path) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Reload a saved Step 7 multitask PyTorch model and MultitaskFoldPreprocessor."""
    import joblib
    import numpy as np
    import torch
    from model_development.multitask_dataset import MULTITASK_BY_ID, MultitaskFoldPreprocessor
    from model_development.multitask_models import build_multitask_model

    meta = json.loads((model_dir / "preprocessor_meta.json").read_text(encoding="utf-8"))
    eid = str(meta["experiment_id"])
    spec = MULTITASK_BY_ID[eid]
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
    model.eval()
    return model, prep, spec, meta


def build_inventory_summary() -> dict[str, Any]:
    """Summarize all trained and unavailable models across AgriFusion."""
    entries = discover_trained_models()
    by_step: dict[str, int] = {}
    head_count = 0
    for e in entries:
        by_step[e.phase_step] = by_step.get(e.phase_step, 0) + 1
        head_count += len(e.targets)

    return {
        "trained_model_bundles": len(entries),
        "trained_prediction_heads": head_count,
        "by_phase_step": by_step,
        "unavailable_tasks": UNAVAILABLE_TASKS,
        "entries": [asdict(e) for e in entries],
    }
