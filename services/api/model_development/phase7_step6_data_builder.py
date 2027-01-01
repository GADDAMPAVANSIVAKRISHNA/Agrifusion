"""Phase 7 Step 6 — Consolidated Scientific Evaluation Data Package Builder.

Strictly read-only over all Phase 6 and Phase 7 Steps 1–5 verified aggregate artifacts.
- ZERO model training or inference (never imports torch/xgboost/sklearn).
- ZERO access to private GPS coordinates, sample_uid values, raw laboratory records, or private row-level parquets.
- Strict RFC-8259 JSON serialization (`allow_nan=False`).
- Verifies all 8 historical checksum suites and authoritative Ridge retrospective test MAE before emitting outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(r"C:\OpenFarm\OpenFarm")
OUT_DIR = ROOT / "services" / "api" / "model_development" / "phase7_step6_output"
DATA_DIR = OUT_DIR / "data"

AUTHORITATIVE_RIDGE_RETRO_MAE = 0.2617333881241847

PROHIBITED_KEYS_LOWER = {
    "sample_uid",
    "lat",
    "lon",
    "latitude",
    "longitude",
    "gps_lat",
    "gps_lon",
    "coord_lat",
    "coord_lon",
    "val0_sample_uid",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json_obj(obj: Any) -> Any:
    """Recursively convert NaN/Infinity/numpy scalars to strict RFC-8259 JSON values."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item"):  # numpy scalar
        return clean_json_obj(obj.item())
    if isinstance(obj, dict):
        return {str(k): clean_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json_obj(v) for v in obj]
    return str(obj)


def write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = clean_json_obj(payload)
    text = json.dumps(cleaned, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def df_to_clean_records(df: pd.DataFrame, drop_cols: set[str] | None = None) -> list[dict[str, Any]]:
    drop = (drop_cols or set()) | PROHIBITED_KEYS_LOWER
    keep = [c for c in df.columns if c.lower() not in drop]
    records: list[dict[str, Any]] = []
    for row in df[keep].to_dict(orient="records"):
        records.append({k: clean_json_obj(v) for k, v in row.items()})
    return records


def verify_all_prior_checksums() -> dict[str, dict[str, Any]]:
    """Verify all 8 sealed checksum suites before building Step 6 outputs."""
    manifest_specs = [
        ("phase7_step1", "AGRIFUSION_CONFIRMATORY_CHECKSUMS.json"),
        ("phase7_step2", "AGRIFUSION_CONFIRMATORY_EXTRACTION_CHECKSUMS.json"),
        ("phase7_step3", "AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json"),
        ("phase7_step4", "AGRIFUSION_CONFIRMATORY_STEP4_CHECKSUMS.json"),
        ("phase7_step5", "AGRIFUSION_CONFIRMATORY_STEP5_CHECKSUMS.json"),
        ("phase6_step8", "AGRIFUSION_FINAL_MODEL_CHECKSUMS.json"),
        ("phase7_step4_predictions", "AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json"),
    ]
    results: dict[str, dict[str, Any]] = {}
    for key, rel in manifest_specs:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required checksum manifest: {rel}")
        data = json.loads(p.read_text(encoding="utf-8"))
        files = data.get("files", data.get("checksums", {}))
        items = list(files.items()) if isinstance(files, dict) else [(x["path"], x) for x in files]
        ok = bad = miss = 0
        failures: list[str] = []
        for f_rel, meta in items:
            exp = meta["sha256"] if isinstance(meta, dict) else meta
            fp = ROOT / f_rel
            if not fp.exists():
                miss += 1
                failures.append(f"MISSING:{f_rel}")
            elif sha256_file(fp) != exp:
                bad += 1
                failures.append(f"MISMATCH:{f_rel}")
            else:
                ok += 1
        if bad or miss:
            raise RuntimeError(f"Checksum gate failed for {key} ({rel}): {failures[:10]}")
        results[key] = {
            "manifest_path": rel,
            "verified": ok,
            "total": len(items),
            "bad": bad,
            "missing": miss,
            "passed": True,
        }

    # 8th suite: nested 25 selected model & preprocessor hashes in execution manifest
    ex_rel = "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json"
    ex_data = json.loads((ROOT / ex_rel).read_text(encoding="utf-8"))
    ok = bad = miss = total = 0
    failures = []
    for mid, lst in ex_data["frozen_model_and_preprocessor_hashes"].items():
        for item in lst:
            total += 1
            fp = ROOT / item["path"]
            if not fp.exists():
                miss += 1
                failures.append(f"MISSING:{mid}:{item['path']}")
            elif sha256_file(fp) != item["sha256"]:
                bad += 1
                failures.append(f"MISMATCH:{mid}:{item['path']}")
            else:
                ok += 1
    if bad or miss:
        raise RuntimeError(f"Checksum gate failed for selected_models_preprocessors: {failures[:10]}")
    results["selected_models_and_preprocessors"] = {
        "manifest_path": ex_rel,
        "verified": ok,
        "total": total,
        "bad": bad,
        "missing": miss,
        "passed": True,
    }
    return results


def parse_state_tables_from_geo_report(geo_md_path: Path) -> list[dict[str, Any]]:
    """Extract aggregate state-level descriptive metrics (zero GPS/sample IDs) from Step 5 report."""
    text = geo_md_path.read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    current_target: str | None = None
    current_model: str | None = None
    for line in text.splitlines():
        if line.startswith("### Soil pH (`S4_opt_xgboost_ph_clean`"):
            current_target, current_model = "ph_clean", "S4_opt_xgboost_ph_clean"
            continue
        if line.startswith("### Organic Carbon (`S7_M05`"):
            current_target, current_model = "oc_pct_clean", "S7_M05"
            continue
        if line.startswith("## ") and not line.startswith("### "):
            current_target, current_model = None, None
            continue
        if current_target and line.startswith("| ") and not line.startswith("| state_name") and not line.startswith("| ---"):
            parts = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(parts) == 7:
                state_name, n_valid, n_blocks, mae, rmse, r2, bias = parts
                rows.append({
                    "target_name": current_target,
                    "model_id": current_model,
                    "state_name": state_name,
                    "n_valid": int(n_valid),
                    "n_blocks": int(n_blocks),
                    "mae": float(mae),
                    "rmse": float(rmse),
                    "r2": None if r2.upper() in ("N/A", "NAN", "") else float(r2),
                    "mean_bias_pred_minus_true": float(bias),
                    "small_state_caution": int(n_valid) < 20 or int(n_blocks) < 2,
                })
    # Cross-check totals match 948 per target
    for tgt in ("ph_clean", "oc_pct_clean"):
        t_rows = [r for r in rows if r["target_name"] == tgt]
        s_n = sum(r["n_valid"] for r in t_rows)
        if s_n != 948 or len(t_rows) != 20:
            raise RuntimeError(f"State table parse check failed for {tgt}: rows={len(t_rows)}, sum_n={s_n}")
    return rows


def build_consolidated_package() -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    checksum_gates = verify_all_prior_checksums()

    source_files = [
        "AGRIFUSION_FINAL_MODEL_REGISTRY.json",
        "AGRIFUSION_FINAL_MODEL_COMPARISON.csv",
        "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json",
        "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json",
        "AGRIFUSION_CONFIRMATORY_PRIMARY_METRICS.csv",
        "AGRIFUSION_CONFIRMATORY_ALL_COHORT_METRICS.csv",
        "AGRIFUSION_CONFIRMATORY_MULTITASK_RESULTS.csv",
        "AGRIFUSION_CORRECTED_HISTORICAL_COMPARISON.csv",
        "AGRIFUSION_CONFIRMATORY_BOOTSTRAP_CONFIDENCE_INTERVALS.csv",
        "AGRIFUSION_CONFIRMATORY_PAIRED_COMPARISONS.csv",
        "AGRIFUSION_CONFIRMATORY_HOLM_ADJUSTED_RESULTS.csv",
        "AGRIFUSION_CONFIRMATORY_MORANS_I_RESULTS.csv",
        "AGRIFUSION_CONFIRMATORY_BLOCK_INFLUENCE.csv",
        "AGRIFUSION_CONFIRMATORY_GEOGRAPHIC_ROBUSTNESS_REPORT.md",
        "AGRIFUSION_STATISTICAL_EXECUTION_MANIFEST.json",
        "services/api/model_development/phase7_step5_output/tables/step4_metric_reproduction_check.json",
        "services/api/model_development/phase7_step5_output/tables/ridge_negative_predictions_audit.json",
        "services/api/model_development/phase7_step5_output/tables/soil_category_bootstrap_subgroups.csv",
        "services/api/model_development/phase7_step5_output/tables/high_oc_context_stratification.csv",
        "services/api/model_development/phase7_step5_output/tables/distribution_shift_and_environment_strata.csv",
        "services/api/model_development/phase7_step5_output/tables/temporal_paired_sensitivity_stats.csv",
        "services/api/model_development/phase7_step5_output/sensitivity/bootstrap_5000_sensitivity.csv",
        "model_evaluation/results/evaluation_results.json",
        "model_evaluation/results/classification_results.csv",
    ]
    provenance_sources = []
    for rel in source_files:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Required source artifact missing: {rel}")
        provenance_sources.append({
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "contains_private_row_data": False,
        })

    # Load verified source tables
    reg8 = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").read_text(encoding="utf-8"))
    comp98 = pd.read_csv(ROOT / "AGRIFUSION_FINAL_MODEL_COMPARISON.csv")
    corr_hist = pd.read_csv(ROOT / "AGRIFUSION_CORRECTED_HISTORICAL_COMPARISON.csv")
    primary_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PRIMARY_METRICS.csv")
    all_cohort_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_ALL_COHORT_METRICS.csv")
    mt_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MULTITASK_RESULTS.csv")
    boot_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BOOTSTRAP_CONFIDENCE_INTERVALS.csv")
    boot5k_df = pd.read_csv(ROOT / "services/api/model_development/phase7_step5_output/sensitivity/bootstrap_5000_sensitivity.csv")
    paired_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PAIRED_COMPARISONS.csv")
    holm_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_HOLM_ADJUSTED_RESULTS.csv")
    moran_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MORANS_I_RESULTS.csv")
    block_df = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BLOCK_INFLUENCE.csv")
    soil_cat_df = pd.read_csv(ROOT / "services/api/model_development/phase7_step5_output/tables/soil_category_bootstrap_subgroups.csv")
    high_oc_df = pd.read_csv(ROOT / "services/api/model_development/phase7_step5_output/tables/high_oc_context_stratification.csv")
    shift_df = pd.read_csv(ROOT / "services/api/model_development/phase7_step5_output/tables/distribution_shift_and_environment_strata.csv")
    temp_df = pd.read_csv(ROOT / "services/api/model_development/phase7_step5_output/tables/temporal_paired_sensitivity_stats.csv")
    cls_df = pd.read_csv(ROOT / "model_evaluation/results/classification_results.csv")
    eval_meta = json.loads((ROOT / "model_evaluation/results/evaluation_results.json").read_text(encoding="utf-8"))
    ex_man = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json").read_text(encoding="utf-8"))
    repro_chk = json.loads((ROOT / "services/api/model_development/phase7_step5_output/tables/step4_metric_reproduction_check.json").read_text(encoding="utf-8"))
    ridge_neg = json.loads((ROOT / "services/api/model_development/phase7_step5_output/tables/ridge_negative_predictions_audit.json").read_text(encoding="utf-8"))
    state_rows = parse_state_tables_from_geo_report(ROOT / "AGRIFUSION_CONFIRMATORY_GEOGRAPHIC_ROBUSTNESS_REPORT.md")

    # Authoritative Ridge check across ALL tables
    ridge_98 = float(comp98.loc[comp98["model_id"] == "S1_ridge_oc_pct_clean", "retrospective_test_mae"].iloc[0])
    ridge_corr = float(corr_hist.loc[corr_hist["model_id"] == "S1_ridge_oc_pct_clean", "retro_test_mae_1500"].iloc[0])
    if abs(ridge_98 - AUTHORITATIVE_RIDGE_RETRO_MAE) > 1e-15 or abs(ridge_corr - AUTHORITATIVE_RIDGE_RETRO_MAE) > 1e-15:
        raise RuntimeError(f"Ridge MAE mismatch: comp98={ridge_98}, corr={ridge_corr}")

    # Verify Step 5 temporal p-values lack multiple-comparison adjustment
    temporal_has_holm = any(
        any(tok in c.lower() for tok in ("holm", "adjust", "fdr", "bonf"))
        for c in temp_df.columns
    )
    temp_df["p_value_status"] = (
        "Holm-adjusted" if temporal_has_holm else "Nominal / Unadjusted Exploratory (No Multiple-Comparison Adjustment)"
    )

    # Extract sanitized model metadata from Step 8 registry (exclude val0_sample_uid!)
    selections_sanitized: dict[str, dict[str, Any]] = {}
    for role_key, info in reg8["selections"].items():
        repro_sub = {k: v for k, v in info.get("reproduced_val0_check", {}).items() if "sample_uid" not in k.lower()}
        selections_sanitized[role_key] = {
            k: clean_json_obj(v)
            for k, v in info.items()
            if k != "reproduced_val0_check"
        }
        selections_sanitized[role_key]["reproduced_val0_check_sanitized"] = clean_json_obj(repro_sub)

    # Build runtime & architecture metadata from mt_df + comp98 + reg8
    meta_by_head = comp98.set_index("head_id").to_dict(orient="index")
    mt_cohort_a = mt_df[mt_df["cohort_id"] == "Cohort_A"].copy()
    rt_lookup = {}
    for _, r in mt_cohort_a.iterrows():
        rt_lookup[r["model_id"]] = {
            "param_count_ckpt": clean_json_obj(r["param_count_ckpt"]),
            "artifact_bytes": clean_json_obj(r["artifact_bytes"]),
            "load_seconds": clean_json_obj(r["load_seconds"]),
            "inference_batch_seconds": clean_json_obj(r["inference_batch_seconds"]),
            "inference_batch_ms": round(float(r["inference_batch_seconds"]) * 1000.0, 2),
            "inference_per_record_us": clean_json_obj(r["inference_per_record_us"]),
            "runtime_env": str(r["runtime_env"]),
        }

    multitask_architecture_metadata = {
        "M03": {
            "model_id": "S7_M03",
            "architecture_name": "Shared 1D Temporal CNN Multitask Regressor (No Cross-Task Attention)",
            "implemented_class": "MultitaskSoilRegressor (services/api/model_development/multitask_models.py)",
            "sequence_inputs": {
                "s1": {"channels": ["vv_db", "vh_db", "rvi"], "lookback_days": 45, "encoded_dim_per_step": 7},
                "s2": {"channels": ["ndvi", "ndmi", "bsi"], "lookback_days": 45, "encoded_dim_per_step": 7},
                "ls": {"channels": ["lst_c", "ndvi"], "lookback_days": 60, "encoded_dim_per_step": 5},
            },
            "static_input_raw_features": 44,
            "static_input_with_missing_indicators": 48,
            "encoder_type": "1D MaskedTemporalConvBlock (2 layers, kernel_size=3, d_model=32) + ContinuousTimeEncoding (4 freqs) + MaskAwarePooling",
            "shared_fusion_dim": 64,
            "task_tower_dim": 32,
            "cross_task_attention": False,
            "modality_dropout_p": 0.0,
            "output_heads": ["ph_clean", "oc_pct_clean"],
            "trainable_parameters": 54405,
            "artifact_bytes": 268841,
            "artifact_kb": round(268841 / 1024.0, 1),
            "recorded_confirmatory_batch_ms_n948": rt_lookup["S7_M03"]["inference_batch_ms"],
            "recorded_confirmatory_per_record_us": rt_lookup["S7_M03"]["inference_per_record_us"],
            "recorded_runtime_env": "python314_torch (CPU)",
            "speed_caveat": "Single-run local CPU timing over n=948 samples; does NOT establish universal inference speed superiority.",
            "is_2d_image_cnn": False,
        },
        "M05": {
            "model_id": "S7_M05",
            "architecture_name": "Shared 1D Temporal CNN + Bidirectional Cross-Task Attention + Modality Dropout (p=0.15)",
            "implemented_class": "MultitaskSoilRegressor + BidirectionalCrossTaskAttention (services/api/model_development/multitask_models.py)",
            "sequence_inputs": {
                "s1": {"channels": ["vv_db", "vh_db", "rvi"], "lookback_days": 45, "encoded_dim_per_step": 7},
                "s2": {"channels": ["ndvi", "ndmi", "bsi"], "lookback_days": 45, "encoded_dim_per_step": 7},
                "ls": {"channels": ["lst_c", "ndvi"], "lookback_days": 60, "encoded_dim_per_step": 5},
            },
            "static_input_raw_features": 44,
            "static_input_with_missing_indicators": 48,
            "encoder_type": "1D MaskedTemporalConvBlock (2 layers, kernel_size=3, d_model=32) + ContinuousTimeEncoding (4 freqs) + MaskAwarePooling",
            "shared_fusion_dim": 64,
            "cross_task_attention": True,
            "cross_task_attention_config": {"num_tokens_per_task": 4, "d_attn": 32, "num_heads": 4, "dropout": 0.10},
            "task_tower_input_dim": 96,
            "task_tower_dim": 32,
            "modality_dropout_p": 0.15,
            "output_heads": ["ph_clean", "oc_pct_clean"],
            "trainable_parameters": 88709,
            "artifact_bytes": 415261,
            "artifact_kb": round(415261 / 1024.0, 1),
            "extra_params_vs_m03": 34304,
            "extra_capacity_pct_vs_m03": round((88709 - 54405) / 54405 * 100.0, 2),
            "recorded_confirmatory_batch_ms_n948": rt_lookup["S7_M05"]["inference_batch_ms"],
            "recorded_confirmatory_per_record_us": rt_lookup["S7_M05"]["inference_per_record_us"],
            "recorded_runtime_env": "python314_torch (CPU)",
            "attribution_caveat": "M05 bundles bidirectional cross-task attention + p=0.15 modality dropout + 34,304 extra parameters (+63.05%); differences vs M03 CANNOT be attributed solely to cross-task attention.",
            "speed_caveat": "Single-run local CPU timing over n=948 samples; does NOT establish universal inference speed superiority.",
            "is_2d_image_cnn": False,
        },
    }

    # Build consolidated metrics CSV uniting ALL evaluation stages clearly tagged (no mixing!)
    consolidated_rows: list[dict[str, Any]] = []

    # 1) All 98 heads: dev_cv, dev_val, retrospective_test_exposed_2026_12_17
    for _, r in comp98.iterrows():
        common = {
            "model_id": str(r["model_id"]),
            "head_id": str(r["head_id"]),
            "target_name": str(r["target"]),
            "target_unit": "pH units" if r["target"] == "ph_clean" else "% (percentage points)",
            "model_family": str(r["model_family"]),
            "phase_step": str(r["phase_step"]),
            "modality_scope": str(r["modality_scope"]),
            "predictor_count": clean_json_obj(r["predictor_count"]),
            "param_count": clean_json_obj(r["param_count"]),
            "artifact_bytes": clean_json_obj(r["artifact_bytes"]),
            "artifact_mb": clean_json_obj(r["artifact_mb"]),
            "inference_ms_per_sample_retro": clean_json_obj(r["inference_ms_per_sample"]),
            "is_confirmatory_selected": bool(r["model_id"] in {x["model_id"] for x in selections_sanitized.values()}),
        }
        # Dev CV stage
        consolidated_rows.append({
            **common,
            "evaluation_stage": "development_spatial_cv",
            "cohort_id": "Train_7000_5fold_CV",
            "n_samples": 7000,
            "n_blocks": None,
            "weighting": "cv_fold_mean",
            "mae": clean_json_obj(r["dev_cv_mae"]),
            "mse": None,
            "rmse": clean_json_obj(r["dev_cv_rmse"]),
            "r2": clean_json_obj(r["dev_cv_r2"]),
            "mean_bias_pred_minus_true": None,
            "median_ae": None,
            "p90_ae": None,
            "p95_ae": None,
            "pred_obs_std_ratio": None,
            "mae_ci95_lo": None,
            "mae_ci95_hi": None,
            "rmse_ci95_lo": None,
            "rmse_ci95_hi": None,
            "r2_ci95_lo": None,
            "r2_ci95_hi": None,
            "bias_ci95_lo": None,
            "bias_ci95_hi": None,
            "data_governance_note": "Development only (5-fold spatial CV, EPSG:7755 50 km blocks)",
        })
        # Dev Validation stage
        consolidated_rows.append({
            **common,
            "evaluation_stage": "development_validation",
            "cohort_id": "Val_1500",
            "n_samples": 1500,
            "n_blocks": 227,
            "weighting": "sample_weighted",
            "mae": clean_json_obj(r["dev_val_mae"]),
            "mse": None,
            "rmse": clean_json_obj(r["dev_val_rmse"]),
            "r2": clean_json_obj(r["dev_val_r2"]),
            "mean_bias_pred_minus_true": clean_json_obj(r["dev_val_bias"]),
            "median_ae": clean_json_obj(r["dev_val_median_ae"]),
            "p90_ae": None,
            "p95_ae": None,
            "pred_obs_std_ratio": None,
            "mae_ci95_lo": None,
            "mae_ci95_hi": None,
            "rmse_ci95_lo": None,
            "rmse_ci95_hi": None,
            "r2_ci95_lo": None,
            "r2_ci95_hi": None,
            "bias_ci95_lo": None,
            "bias_ci95_hi": None,
            "data_governance_note": "Development only (used for Phase 6 Step 8 model selection)",
        })
        # Retrospective test stage (EXPOSED 2026-12-17)
        consolidated_rows.append({
            **common,
            "evaluation_stage": "retrospective_test_exposed_2026_12_17",
            "cohort_id": "Retro_Test_1500",
            "n_samples": 1500,
            "n_blocks": 233,
            "weighting": "sample_weighted",
            "mae": clean_json_obj(r["retrospective_test_mae"]),
            "mse": None,
            "rmse": clean_json_obj(r["retrospective_test_rmse"]),
            "r2": clean_json_obj(r["retrospective_test_r2"]),
            "mean_bias_pred_minus_true": clean_json_obj(r["retrospective_test_bias"]),
            "median_ae": clean_json_obj(r["retrospective_test_median_ae"]),
            "p90_ae": None,
            "p95_ae": None,
            "pred_obs_std_ratio": None,
            "mae_ci95_lo": None,
            "mae_ci95_hi": None,
            "rmse_ci95_lo": None,
            "rmse_ci95_hi": None,
            "r2_ci95_lo": None,
            "r2_ci95_hi": None,
            "bias_ci95_lo": None,
            "bias_ci95_hi": None,
            "data_governance_note": "Previously exposed 2026-12-17 during Streamlit dashboard build; NOT an untouched holdout",
        })

    # Lookup 95% CIs from boot_df
    ci_map: dict[tuple[str, str, str], tuple[float | None, float | None]] = {}
    for _, br in boot_df.iterrows():
        ci_map[(str(br["cohort_id"]), str(br["head_id"]), str(br["metric"]))] = (
            clean_json_obj(br["ci_95_lower"]),
            clean_json_obj(br["ci_95_upper"]),
        )

    # 2) Phase 7 Confirmatory cohorts (sample-weighted + equal-block-weighted rows for Cohort A/C/B + all cohorts)
    for _, cr in all_cohort_df.iterrows():
        hid = str(cr["head_id"])
        cid = str(cr["cohort_id"])
        base98 = meta_by_head.get(hid, {})
        common = {
            "model_id": str(cr["model_id"]),
            "head_id": hid,
            "target_name": str(cr["target_name"]),
            "target_unit": "pH units" if cr["target_name"] == "ph_clean" else "% (percentage points)",
            "model_family": str(cr["model_family"]),
            "phase_step": str(base98.get("phase_step", "Confirmatory")),
            "modality_scope": str(cr["modality_scope"]),
            "predictor_count": clean_json_obj(base98.get("predictor_count")),
            "param_count": clean_json_obj(base98.get("param_count")),
            "artifact_bytes": clean_json_obj(base98.get("artifact_bytes")),
            "artifact_mb": clean_json_obj(base98.get("artifact_mb")),
            "inference_ms_per_sample_retro": clean_json_obj(base98.get("inference_ms_per_sample")),
            "is_confirmatory_selected": True,
        }
        mae_ci = ci_map.get((cid, hid, "mae"), (None, None))
        rmse_ci = ci_map.get((cid, hid, "rmse"), (None, None))
        r2_ci = ci_map.get((cid, hid, "r2"), (None, None))
        bias_ci = ci_map.get((cid, hid, "mean_bias_pred_minus_true"), (None, None))
        bw_ci = ci_map.get((cid, hid, "equal_block_weighted_mae"), (None, None))
        stage_tag = (
            "confirmatory_primary_inclusive"
            if cr["input_scenario"] == "primary_inclusive"
            else f"confirmatory_sensitivity_{cr['input_scenario']}"
        )
        gov = "Permanently evaluated in Phase 7 Step 4; NOT an untouched future holdout"
        consolidated_rows.append({
            **common,
            "evaluation_stage": stage_tag,
            "cohort_id": cid,
            "n_samples": int(cr["n_samples"]),
            "n_blocks": int(cr["n_blocks"]),
            "weighting": "sample_weighted",
            "mae": clean_json_obj(cr["mae"]),
            "mse": clean_json_obj(cr["mse"]),
            "rmse": clean_json_obj(cr["rmse"]),
            "r2": clean_json_obj(cr["r2"]),
            "mean_bias_pred_minus_true": clean_json_obj(cr["mean_bias_pred_minus_true"]),
            "median_ae": clean_json_obj(cr["median_ae"]),
            "p90_ae": clean_json_obj(cr["p90_ae"]),
            "p95_ae": clean_json_obj(cr["p95_ae"]),
            "pred_obs_std_ratio": clean_json_obj(cr["pred_obs_std_ratio"]),
            "mae_ci95_lo": mae_ci[0],
            "mae_ci95_hi": mae_ci[1],
            "rmse_ci95_lo": rmse_ci[0],
            "rmse_ci95_hi": rmse_ci[1],
            "r2_ci95_lo": r2_ci[0],
            "r2_ci95_hi": r2_ci[1],
            "bias_ci95_lo": bias_ci[0],
            "bias_ci95_hi": bias_ci[1],
            "data_governance_note": gov,
        })
        if cid in ("Cohort_A", "Cohort_C", "Cohort_B", "Cohort_C_outside_top3_blocks") and cr["input_scenario"] == "primary_inclusive":
            consolidated_rows.append({
                **common,
                "evaluation_stage": stage_tag,
                "cohort_id": cid,
                "n_samples": int(cr["n_samples"]),
                "n_blocks": int(cr["n_blocks"]),
                "weighting": "equal_block_weighted",
                "mae": clean_json_obj(cr["block_weighted_mae"]),
                "mse": clean_json_obj(cr["block_weighted_mse"]),
                "rmse": clean_json_obj(cr["block_weighted_rmse"]),
                "r2": None,  # Single-sample/constant blocks make block-mean R2 unstable; omit rather than mislead
                "mean_bias_pred_minus_true": clean_json_obj(cr["block_weighted_bias"]),
                "median_ae": clean_json_obj(cr["block_weighted_median_ae"]),
                "p90_ae": None,
                "p95_ae": None,
                "pred_obs_std_ratio": None,
                "mae_ci95_lo": bw_ci[0],
                "mae_ci95_hi": bw_ci[1],
                "rmse_ci95_lo": None,
                "rmse_ci95_hi": None,
                "r2_ci95_lo": None,
                "r2_ci95_hi": None,
                "bias_ci95_lo": None,
                "bias_ci95_hi": None,
                "data_governance_note": gov + " | equal weight per 50 km spatial block",
            })

    cons_df = pd.DataFrame(consolidated_rows)
    cons_df.to_csv(ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv", index=False)
    cons_df.to_csv(DATA_DIR / "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv", index=False)

    # Check exact block count from audit metadata
    split_counts = eval_meta["dataset_audit"]["split_counts"]
    sp_blocks = eval_meta["dataset_audit"]["spatial_block_counts"]

    # Master JSON (strict RFC-8259, zero private data)
    master_results = {
        "schema_version": "7.6.0",
        "generated_at_utc": now_utc,
        "project": "AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture",
        "phase_completed": "Phase 7 Step 6 (Final Research Evaluation Synthesis)",
        "governance": {
            "no_new_training": True,
            "no_new_confirmatory_inference": True,
            "no_new_satellite_or_weather_extraction": True,
            "confirmatory_dataset_status": "PERMANENTLY_EVALUATED_STEP4_NEVER_DESCRIBE_AS_UNTOUCHED",
            "retrospective_test_status": "EXPOSED_2026_12_17_BEFORE_STEP8_NOT_UNTOUCHED",
            "step8_formal_selection_preserved": True,
            "production_deployed_custom_models": 0,
            "step4_prediction_count_primary": 9480,
            "step4_prediction_count_all_scenarios": 33180,
            "step5_metric_reproduction_max_abs_diff": repro_chk["max_abs_diff"],
            "authoritative_ridge_retrospective_test_mae": AUTHORITATIVE_RIDGE_RETRO_MAE,
            "temporal_sensitivity_p_values_adjusted": temporal_has_holm,
            "private_data_excluded": True,
        },
        "inventory": {
            "total_saved_bundles": 92,
            "single_target_bundles": 86,
            "dual_head_multitask_bundles": 6,
            "total_prediction_heads": 98,
            "ph_heads_total": 49,
            "oc_heads_total": 49,
            "confirmatory_selected_bundles": 8,
            "confirmatory_evaluated_heads": 10,
            "by_phase_step": eval_meta["inventory"]["by_phase_step"],
        },
        "cohort_definitions": {
            "Dev_Train_7000": {"n_samples": split_counts["train"], "n_blocks_50km": sp_blocks["train"], "role": "5-fold spatial CV model training"},
            "Dev_Val_1500": {"n_samples": split_counts["validation"], "n_blocks_50km": sp_blocks["validation"], "role": "External development validation (Step 8 model selection basis)"},
            "Retro_Test_1500": {"n_samples": split_counts["test"], "n_blocks_50km": sp_blocks["test"], "role": "Previously exposed retrospective test (2026-12-17); NOT untouched"},
            "Cohort_A": {"n_samples": 948, "n_blocks_50km": 59, "n_states_uts": 20, "role": "Primary registered confirmatory benchmark (permanently evaluated)"},
            "Cohort_C": {"n_samples": 946, "n_blocks_50km": 57, "role": "Geographically valid terrestrial land-only sensitivity (excludes 2 offshore artifacts)"},
            "Cohort_B": {"n_samples": 919, "n_blocks_50km": 56, "role": "Complete 5-modality availability subset"},
            "Cohort_E_CompleteRaw126_Land": {"n_samples": 873, "n_blocks_50km": 55, "role": "Zero-imputation complete 126-feature terrestrial subset"},
            "Cohort_C_outside_top3_blocks": {"n_samples": 475, "n_blocks_50km": 54, "role": "Terrestrial subset excluding the 3 dominant blocks (471 sites = 49.68% of Cohort A)"},
            "Incomplete_Sat_Land": {"n_samples": 27, "n_blocks_50km": 5, "role": "Genuine partial/missing-satellite terrestrial locations"},
            "NoDay0Sat_Land_634": {"n_samples": 634, "n_blocks_50km": 40, "role": "Terrestrial subset with ALL 126 tabular predictors strictly pre-Day-0 under shifted-90 weather"},
            "HasDay0Sat_Land_312": {"n_samples": 312, "n_blocks_50km": 33, "role": "Terrestrial sites retaining Day-0 single-scene spectral summaries in 126-predictor models"},
        },
        "metric_units": {
            "ph_clean": "pH units",
            "oc_pct_clean": "% (percentage points, % organic carbon)",
            "r2": "dimensionless coefficient of determination (NOT classification accuracy; may be negative)",
            "pred_obs_std_ratio": "dimensionless dispersion ratio std(pred) / std(obs)",
            "moran_i": "dimensionless spatial autocorrelation index (expected E[I] = -1/(n-1))",
        },
        "prior_checksum_gates": checksum_gates,
        "step8_formal_selections": selections_sanitized,
        "confirmatory_primary_cohort_a": df_to_clean_records(primary_df),
        "confirmatory_all_cohorts": df_to_clean_records(all_cohort_df),
        "bootstrap_ci_1000": df_to_clean_records(boot_df),
        "bootstrap_ci_5000_sensitivity": df_to_clean_records(boot5k_df),
        "corrected_historical_comparison_10_heads": df_to_clean_records(corr_hist),
        "retrospective_98_head_comparison": df_to_clean_records(comp98),
        "paired_comparisons": df_to_clean_records(paired_df),
        "holm_adjusted_results": df_to_clean_records(holm_df),
        "morans_i_results": df_to_clean_records(moran_df),
        "block_influence": df_to_clean_records(block_df),
        "dominant_blocks_top3": [
            {"block_id": "ind7755_50km_74_80", "n_samples": 189, "pct_of_948": round(189 / 948 * 100, 2)},
            {"block_id": "ind7755_50km_101_83", "n_samples": 168, "pct_of_948": round(168 / 948 * 100, 2)},
            {"block_id": "ind7755_50km_97_87", "n_samples": 114, "pct_of_948": round(114 / 948 * 100, 2)},
        ],
        "state_coverage_descriptive_no_gps": state_rows,
        "soil_category_bootstrap_subgroups": df_to_clean_records(soil_cat_df),
        "high_oc_context_stratification": df_to_clean_records(high_oc_df),
        "distribution_shift_and_environment_strata": df_to_clean_records(shift_df),
        "temporal_paired_sensitivity_stats": df_to_clean_records(temp_df),
        "ridge_negative_predictions_audit": clean_json_obj(ridge_neg),
        "multitask_architecture_metadata": multitask_architecture_metadata,
        "classification_and_deferred_tasks": df_to_clean_records(cls_df),
        "runtime_environments": clean_json_obj(ex_man["runtime_environments"]),
        "scientific_limitations": [
            "Dominant-block concentration: 471/948 (49.68%) confirmatory sites lie in 3 of 59 spatial blocks; sample-weighted estimates strongly reflect dense clusters.",
            "Residual spatial autocorrelation: significant positive Moran's I persists across all 10 heads at primary sample level (pH 0.5625–0.6392, OC 0.7182–0.8086, p=0.001) and block-centroid k=6 NN (p=0.001–0.046), whereas alternative block-centroid k=8 inverse-distance weights were non-significant (p=0.092–0.401).",
            "Inconclusive primary/secondary hypothesis tests: 0/4 primary and 0/4 secondary Holm-adjusted tests rejected H0; non-significance does NOT prove equivalence.",
            "Exploratory E4 caveat: S7_M05 vs S5_A10_RF OC rejected H0 under sample weighting (p_holm=0.012999) only; equal-block-weighted p_holm=0.191981 and block-Wilcoxon p_holm=0.154359.",
            "OC predictability & dispersion collapse: all 5 OC R² 95% CIs include zero; pred_std/obs_std collapses to 0.3497–0.4885, with systematic High-OC underprediction (>0.75% bias -0.2584 to -0.3592; >=1.00% bias -0.8027 to -0.8814) and Low-OC overprediction (<0.40% bias +0.3108 to +0.4445).",
            "Unclipped Ridge negatives: S1_ridge_oc_pct_clean produced 2 physically impossible negative OC predictions (1 land, 1 offshore, both |z|>5 OOD; range [-0.9625%, -0.8691%]).",
            "Extreme pH tail bias: Acidic (<6.0) pH overpredicted (+0.1349 to +0.5533) and Alkaline (>7.5) pH underpredicted (-0.5009 to -0.5292).",
            "Temporal spectral limitation: 312/946 terrestrial sites retain Day-0 single-scene spectral summaries in 126-predictor models; 634 sites are strictly pre-Day-0 across all 126 predictors. Temporal sensitivity p-values are unadjusted nominal/exploratory.",
            "Two offshore coordinate artifacts (Bay of Bengal, 44.2–57.9 km offshore, ERA5 ocean-masked) remain in Cohort A for strict pre-registration fidelity and are excluded in Cohort C.",
            "No calibrated field-level prediction intervals: bootstrap CIs measure population metric uncertainty, NOT individual farmer field prediction intervals. Confirmatory labels must not be repurposed for calibration.",
            "Point-to-polygon covariate gap & training-to-inference schema divergence (sigma0 vs gamma0 SAR, GEE vs Open-Meteo ET0 -0.900 mm/day, MERIT Hydro vs 3x3 km D8 TWI, missing S2/LS sequences).",
            "No uniform nationwide generalization claim: 20 represented states/UTs include small samples (n=1–16 in several states); 0 custom research models deployed to production.",
            "Unmodeled scope: Crop Disease Detection, Available N, P, K, EC, Micronutrients, and FTW segmentation benchmark remain Not Evaluated.",
        ],
    }

    # Final safety assertion: zero prohibited private keys anywhere in serialized JSON
    raw_json_str = json.dumps(clean_json_obj(master_results), allow_nan=False)
    for bad_k in ('"sample_uid"', '"latitude"', '"longitude"', '"gps_lat"', '"gps_lon"'):
        if bad_k in raw_json_str.lower():
            raise RuntimeError(f"Privacy violation detected: key {bad_k} found in consolidated JSON!")

    write_strict_json(ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json", master_results)
    write_strict_json(DATA_DIR / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json", master_results)

    provenance = {
        "schema_version": "7.6.0",
        "generated_at_utc": now_utc,
        "builder_script": "services/api/model_development/phase7_step6_data_builder.py",
        "no_new_inference_or_training": True,
        "strict_rfc8259_json": True,
        "private_data_guard": {
            "gps_coordinates_included": False,
            "sample_uids_included": False,
            "raw_laboratory_records_included": False,
            "row_level_residual_parquets_exposed": False,
        },
        "source_artifacts": provenance_sources,
        "prior_checksum_gates": checksum_gates,
        "outputs": [
            {
                "path": "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json",
                "bytes": (ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json").stat().st_size,
                "sha256": sha256_file(ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json"),
            },
            {
                "path": "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv",
                "bytes": (ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv").stat().st_size,
                "sha256": sha256_file(ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv"),
            },
        ],
    }
    write_strict_json(ROOT / "AGRIFUSION_DASHBOARD_DATA_PROVENANCE.json", provenance)
    write_strict_json(DATA_DIR / "AGRIFUSION_DASHBOARD_DATA_PROVENANCE.json", provenance)

    # Also write sanitized state coverage CSV inside step6 data/
    pd.DataFrame(state_rows).to_csv(DATA_DIR / "state_coverage_aggregate_no_gps.csv", index=False)

    print(json.dumps({
        "status": "OK",
        "checksum_gates_passed": len(checksum_gates),
        "consolidated_metrics_rows": len(cons_df),
        "state_rows": len(state_rows),
        "temporal_has_holm": temporal_has_holm,
        "ridge_retro_mae_verified": ridge_98,
        "json_bytes": (ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json").stat().st_size,
        "csv_bytes": (ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv").stat().st_size,
    }, indent=2))
    return master_results


if __name__ == "__main__":
    build_consolidated_package()
