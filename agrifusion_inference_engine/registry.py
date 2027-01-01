"""Authoritative machine-readable registry for the 8 selected model bundles / 10 heads (Stage 4A)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import ENGINE_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_MANIFEST_PATH = REPO_ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json"
MODEL_REGISTRY_PATH = REPO_ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json"
MODEL_CHECKSUMS_PATH = REPO_ROOT / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json"
FEATURE_CONTRACT_PATH = (
    REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output" / "AGRIFUSION_FROZEN_FEATURE_CONTRACT_V1.json"
)

# Approved engineering tiers (priorities ONLY — preserves Phase 6 Step 8 formal selection)
ENGINEERING_TIERS: dict[str, str] = {
    "S4_opt_xgboost_ph_clean": "tier_1_primary",
    "S6_D01_oc_pct_clean": "tier_1_primary",
    "S6_D01_ph_clean": "tier_1_primary",
    "S7_M03": "tier_2_advanced_multimodal",
    "S7_M05": "tier_2_advanced_multimodal",
    "S6_D05_moddrop15_ph_clean": "tier_2_advanced_multimodal",
    "S5_A10_random_forest_oc_pct_clean": "tier_3_research_comparison_only",
    "S1_ridge_oc_pct_clean": "tier_3_research_comparison_only",
}

EXPECTED_MODEL_IDS: tuple[str, ...] = tuple(ENGINEERING_TIERS.keys())

TARGET_UNITS: dict[str, str] = {
    "ph_clean": "pH units (method ratio unspecified in SHC source)",
    "oc_pct_clean": "% OC (organic carbon percentage points; NOT carbon stock t/ha)",
}

MODEL_PHYSICAL_LIMITS: dict[str, tuple[float, float]] = {
    "ph_clean": (0.0, 14.0),
    "oc_pct_clean": (0.0, 30.0),  # Negative OC strictly implausible/suppressed; >30% extreme peat warning
}


def build_inference_model_registry(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Assemble authoritative machine-readable registry & note duplicate manifest references."""
    art_man = json.loads((repo_root / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    mod_reg = json.loads((repo_root / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").read_text(encoding="utf-8"))
    csums = json.loads((repo_root / "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json").read_text(encoding="utf-8"))
    f_ctr = json.loads(FEATURE_CONTRACT_PATH.read_text(encoding="utf-8"))

    approved_126: list[str] = f_ctr["approved_predictors_126"]
    static_44: list[str] = f_ctr["approved_static_44"]
    sel_by_id = {v["model_id"]: v for v in mod_reg["selections"].values()}

    models: list[dict[str, Any]] = []
    duplicate_manifest_refs: list[dict[str, str]] = []
    total_heads = 0

    for art in art_man["artifacts"]:
        mid = str(art["model_id"])
        if mid not in ENGINEERING_TIERS:
            continue
        sel = sel_by_id[mid]
        targets = list(art["targets"])
        total_heads += len(targets)
        runtime_env = str(art["runtime_env"])
        is_mt = len(targets) > 1
        is_seq = mid in {"S7_M03", "S7_M05", "S6_D05_moddrop15_ph_clean"}
        uses_126 = mid in {"S4_opt_xgboost_ph_clean", "S1_ridge_oc_pct_clean"}

        # Deduplicate file entries while transparently recording duplicates
        seen_paths: set[str] = set()
        unique_files: list[dict[str, Any]] = []
        for fobj in art["files"]:
            fp = fobj["path"].replace("\\", "/")
            if fp in seen_paths:
                duplicate_manifest_refs.append({"model_id": mid, "duplicate_path": fp, "category": fobj.get("category", "")})
                continue
            seen_paths.add(fp)
            unique_files.append({
                "path": fp,
                "sha256": fobj["sha256"],
                "bytes": int(fobj["bytes"]),
                "category": fobj.get("category", ""),
            })

        # Ensure standalone static_transformer.joblib exists for PyTorch bundles
        primary_path = str(sel["artifact_path"]).replace("\\", "/")
        if runtime_env == "python314_torch":
            weight_path = f"{primary_path}/model_state.pt"
            prep_path = f"{primary_path}/preprocessor_meta.json"
            static_joblib_path = f"{primary_path}/static_transformer.joblib"
            loader_kind = "pytorch_state_dict_weights_only"
            weight_sha = next((x["sha256"] for x in unique_files if x["path"] == weight_path), None)
            prep_sha = next((x["sha256"] for x in unique_files if x["path"] == prep_path), None)
            static_sha = next((x["sha256"] for x in unique_files if x["path"] == static_joblib_path), None)
            meta_obj = json.loads((repo_root / prep_path).read_text(encoding="utf-8"))
            p_raw = meta_obj["preprocessor"]["base"] if is_mt else meta_obj["preprocessor"]
            static_out_dim = int(p_raw["static_out_dim"])
            inv_tf = (
                {t: {"formula": "pred_norm * std + mean", "mean": float(meta_obj["preprocessor"]["target_mean"][t]), "std": float(meta_obj["preprocessor"]["target_std"][t])} for t in targets}
                if is_mt else
                {targets[0]: {"formula": "pred_norm * std + mean", "mean": float(p_raw["y_mean"]), "std": float(p_raw["y_std"])}}
            )
            transformed_dim = static_out_dim
            seq_dims = {"s1": [5, 7], "s2": [32, 7], "ls": [24, 5]} if is_seq else {}
        else:
            weight_path = primary_path
            prep_path = str(sel.get("preprocessor_path") or primary_path).replace("\\", "/")
            static_joblib_path = None
            static_sha = None
            loader_kind = "xgboost_native_json" if mid == "S4_opt_xgboost_ph_clean" else "sklearn_joblib_trusted_local"
            weight_sha = next((x["sha256"] for x in unique_files if x["path"] == weight_path), None)
            prep_sha = next((x["sha256"] for x in unique_files if x["path"] == prep_path), weight_sha)
            inv_tf = {targets[0]: {"formula": "identity (trained in native target units)", "mean": 0.0, "std": 1.0}}
            transformed_dim = 130 if mid == "S4_opt_xgboost_ph_clean" else (48 if mid == "S5_A10_random_forest_oc_pct_clean" else 208)
            seq_dims = {}

        limitation = (
            "Research-only linear baseline; produced 2 unclipped negative OC predictions under |z|>5 OOD extrapolation in Phase 7."
            if mid == "S1_ridge_oc_pct_clean"
            else (
                "Experimental OC target (modest R2; high-OC underprediction); % OC only, NOT carbon stock t/ha; no calibrated prediction intervals."
                if "oc_pct_clean" in targets else
                "Point-trained (20-30 m buffer); point-to-polygon field validation & calibrated conformal intervals still pending."
            )
        )

        models.append({
            "model_id": mid,
            "role_label": sel.get("role_label"),
            "engineering_tier": ENGINEERING_TIERS[mid],
            "model_family": sel.get("model_family"),
            "architecture": (
                "XGBRegressor (native NaN)" if mid == "S4_opt_xgboost_ph_clean"
                else ("RandomForestRegressor" if mid == "S5_A10_random_forest_oc_pct_clean"
                else ("Ridge (L2 linear)" if mid == "S1_ridge_oc_pct_clean"
                else ("Multitask Temporal CNN (M03)" if mid == "S7_M03"
                else ("Multitask Temporal CNN + Cross-Task Attention + ModDrop 0.15 (M05)" if mid == "S7_M05"
                else ("Temporal CNN + ModDrop 0.15 (D05)" if mid == "S6_D05_moddrop15_ph_clean"
                else "Static Weather+Terrain MLP (D01)")))))
            ),
            "loader_kind": loader_kind,
            "deserialization_security_note": (
                "Safe native XGBoost JSON." if loader_kind == "xgboost_native_json"
                else ("PyTorch weights_only=True + strict state_dict; companion static_transformer.joblib uses trusted SHA-256-verified pickle." if runtime_env == "python314_torch"
                else "Legacy joblib/pickle deserialization — isolated least-privilege trusted local artifact ONLY (SHA-256 verified before load).")
            ),
            "artifact_path": weight_path,
            "artifact_sha256": weight_sha,
            "preprocessor_path": prep_path,
            "preprocessor_sha256": prep_sha,
            "static_transformer_path": static_joblib_path,
            "static_transformer_sha256": static_sha,
            "bundle_files": unique_files,
            "feature_contract_version": f_ctr["contract_version"],
            "required_feature_count": 126 if uses_126 else 44,
            "required_feature_names": approved_126 if uses_126 else static_44,
            "exact_feature_order_required": True,
            "transformed_static_dim": transformed_dim,
            "required_temporal_sequences": list(seq_dims.keys()),
            "temporal_tensor_dims_per_sample": seq_dims,
            "input_dtype": "float64" if mid == "S1_ridge_oc_pct_clean" else "float32",
            "missing_modality_behavior": (
                "Native XGBoost NaN branch" if mid == "S4_opt_xgboost_ph_clean"
                else ("Learned missing-modality embedding + p=0.15 dropout training" if "moddrop" in mid or mid == "S7_M05"
                else "Train-fold median imputation + binary missingness indicator (+ learned missing embedding for M03)")
            ),
            "normalization": "Frozen preprocessor transform-only (NO fit/fit_transform/partial_fit)",
            "targets": targets,
            "target_units": {t: TARGET_UNITS[t] for t in targets},
            "inverse_transformation": inv_tf,
            "expected_output_shape": {"batch_size_N": [len(targets)] if len(targets) == 1 else "dict{ph_clean:(N,), oc_pct_clean:(N,)}"},
            "param_count": int(sel["param_count"]) if sel.get("param_count") is not None else None,
            "runtime_id": runtime_env,
            "research_only": mid in {"S1_ridge_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean"},
            "production_approved": False,
            "deployment_eligibility": "BLOCKED_PENDING_GATES_7_10_11_12_13_14_15",
            "scientific_limitations": limitation,
        })

    assert len(models) == 8, f"Expected 8 model bundles, got {len(models)}"
    assert total_heads == 10, f"Expected 10 prediction heads, got {total_heads}"
    return {
        "registry_version": "8.4.0-v1",
        "engine_version": ENGINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preserves_phase6_step8_formal_selection": True,
        "model_bundle_count": len(models),
        "prediction_head_count": total_heads,
        "duplicate_manifest_references_noted": duplicate_manifest_refs,
        "models": models,
    }


def get_model_entry(registry: dict[str, Any], model_id: str) -> dict[str, Any]:
    for m in registry["models"]:
        if m["model_id"] == model_id:
            return m
    raise KeyError(f"Unregistered or unapproved model_id: {model_id!r}")
