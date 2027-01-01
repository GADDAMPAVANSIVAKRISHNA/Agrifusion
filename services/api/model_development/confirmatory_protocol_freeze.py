"""Phase 7 Step 4 — Pre-Prediction Protocol & Execution Manifest Freeze.

Reads frozen registries, Step 3 prepared input hashes, and Step 4 weather supplement /
sensitivity input hashes to emit immutable pre-prediction protocol & execution manifests BEFORE
running Stage A inference or opening protected confirmatory targets.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(r"C:\OpenFarm\OpenFarm")
STEP4_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase7_step4_output"
SENS_DIR = STEP4_DIR / "sensitivity"
PY311 = r"C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _query_py311_versions() -> dict[str, str]:
    code = (
        "import json, sys, sklearn, xgboost, joblib, numpy; "
        "print(json.dumps({'python': sys.version.split()[0], 'sklearn': sklearn.__version__, "
        "'xgboost': xgboost.__version__, 'joblib': joblib.__version__, 'numpy': numpy.__version__}))"
    )
    out = subprocess.check_output([PY311, "-c", code], text=True).strip()
    return json.loads(out)


def main() -> int:
    import sklearn
    import torch

    reg = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json").read_text(encoding="utf-8"))
    eval_cfg = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json").read_text(encoding="utf-8"))
    art_man = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    inp_reg = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_INPUT_REGISTRY.json").read_text(encoding="utf-8"))
    preflight = json.loads((STEP4_DIR / "protocol" / "preflight_verification.json").read_text(encoding="utf-8"))
    wx_sup = json.loads((SENS_DIR / "weather_supplement_summary.json").read_text(encoding="utf-8"))
    sens_311 = json.loads((SENS_DIR / "sensitivity_prep_py311_manifest.json").read_text(encoding="utf-8"))
    sens_314 = json.loads((SENS_DIR / "sensitivity_prep_py314_manifest.json").read_text(encoding="utf-8"))

    assert preflight["overall_passed"] is True
    assert preflight["protected_targets_accessed"] is False
    assert wx_sup["remaining_missing_terrestrial_sites"] == 0

    cohort = pd.read_parquet(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet")
    uids = cohort["sample_uid"].astype(str).tolist()
    assert uids == sorted(uids) and len(uids) == 948
    uid_order_sha256 = hashlib.sha256("\n".join(uids).encode("utf-8")).hexdigest()

    py311_versions = _query_py311_versions()
    py314_versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }

    frozen_at = datetime.now(timezone.utc).isoformat()
    model_hashes: dict[str, list[dict[str, Any]]] = {}
    for bundle in art_man["artifacts"]:
        mid = bundle["model_id"]
        entries = []
        for fmeta in bundle["files"]:
            fp = REPO_ROOT / fmeta["path"]
            actual_sha = _sha256_file(fp)
            assert actual_sha == fmeta["sha256"], f"Hash drift on {fmeta['path']}"
            entries.append(
                {
                    "path": fmeta["path"],
                    "sha256": actual_sha,
                    "bytes": fp.stat().st_size,
                    "category": fmeta["category"],
                }
            )
        model_hashes[mid] = entries

    primary_input_hashes: dict[str, dict[str, Any]] = {}
    for mid, minfo in inp_reg["models"].items():
        rel = minfo["prepared_artifact"]
        actual = _sha256_file(REPO_ROOT / rel)
        assert actual == minfo["prepared_sha256"]
        primary_input_hashes[mid] = {
            "path": rel,
            "sha256": actual,
            "transformed_shape": minfo["details"].get("transformed_shape") or minfo["details"].get("tensor_shapes"),
        }

    sensitivity_scenarios: dict[str, Any] = {
        "strict_shifted90_wx_pre_day0_sat": {
            "description": (
                "Full shifted 90-day ERA5-Land weather window [sample_date - 90, sample_date - 1] (90/90 days for all 946 terrestrial sites; "
                "all 60d/30d/14d/7d sub-windows also shifted -1 day) + Day-0-excluded fixed-window satellite sequences "
                "(44-day realized S1/S2, 59-day realized LS). For 126-predictor models (S4 XGBoost, S1 Ridge), 34 weather columns are shifted [d-90, d-1] "
                "and 636/948 (634 terrestrial) sites with has_any_day0_sat == False are strictly pre-Day-0 across all 126 predictors; 312 sites retain Day-0 single-scene spectral columns."
            ),
            "inputs": {**sens_311["strict_shifted90_wx_pre_day0_sat"], **sens_314["strict_shifted90_wx_pre_day0_sat"]},
        },
        "strict_truncated89_wx_pre_day0_sat": {
            "description": (
                "Fixed original window with Day-0 removed: ERA5-Land weather [sample_date - 89, sample_date - 1] "
                "(shortened 89d/59d/29d/13d/6d sub-windows) + Day-0-excluded fixed-window satellite sequences (44d S1/S2, 59d LS)."
            ),
            "inputs": {**sens_311["strict_truncated89_wx_pre_day0_sat"], **sens_314["strict_truncated89_wx_pre_day0_sat"]},
        },
        "sat_only_day0_excluded_inclusive_wx": {
            "description": (
                "Isolates Day-0 removal in temporal satellite sequences ONLY (S7_M03, S7_M05, S6_D05_moddrop15_ph_clean) "
                "while keeping primary inclusive [d-89, d] ERA5-Land weather static features unchanged."
            ),
            "inputs": sens_314["sat_only_day0_excluded_inclusive_wx"],
        },
    }

    protocol_doc = {
        "schema_version": "7.4.0",
        "frozen_at_utc": frozen_at,
        "protected_targets_accessed": False,
        "confirmatory_predictions_generated": False,
        "zero_retraining_or_calibration": True,
        "source_model_registry": {
            "path": "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json",
            "schema_version": reg["schema_version"],
            "frozen_at_utc": reg["frozen_at_utc"],
            "sha256": _sha256_file(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json"),
        },
        "source_evaluation_config": {
            "path": "AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json",
            "version_meta": {k: eval_cfg[k] for k in eval_cfg if "version" in k or "frozen" in k or "generated" in k},
            "sha256": _sha256_file(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_EVALUATION_CONFIG.json"),
        },
        "source_protocol_amendment": {
            "path": "AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL_AMENDMENT.md",
            "sha256": _sha256_file(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL_AMENDMENT.md"),
        },
        "canonical_sample_ordering": {
            "sort_column": "sample_uid",
            "sort_order": "ascending_lexicographic",
            "n_samples": 948,
            "sample_uid_list_sha256": uid_order_sha256,
        },
        "cohorts": {
            "Cohort_A": {"label": "Original Complete Confirmatory Dataset (Primary Registered)", "n": int(cohort["cohort_A_all_eligible"].sum()), "n_blocks": 59},
            "Cohort_B": {"label": "Complete Five-Modality Intersection", "n": int(cohort["cohort_B_complete_5mod"].sum()), "n_blocks": 56},
            "Cohort_C": {"label": "Geographically Validated Terrestrial Land-Only (Primary Scientific Sensitivity)", "n": int(cohort["cohort_C_geovalid_land"].sum()), "n_blocks": 57},
            "Cohort_D": {"label": "Strict Pre-Day-0 Historical Sensitivity Scenarios", "n_terrestrial_wx90": 946, "n_strict_all126_pre_day0": int((~cohort["has_any_day0_sat"] & cohort["cohort_C_geovalid_land"]).sum())},
            "Cohort_E": {"label": "Model-Specific Technical Eligibility & Zero-Imputation Land Intersections", "n_all": 948, "n_zero_imp_126_land": 873, "n_zero_imp_44_land": 946},
            "Cohort_F": {"label": "Common Paired Comparison Intersections", "n_all_A": 948, "n_all_C": 946, "n_complete_B": 919, "n_zero_imp_land": 873},
        },
        "metrics": {
            "primary_metric": "mae",
            "secondary_metrics": [
                "mse", "rmse", "r2", "mean_bias_pred_minus_true", "median_ae", "p90_ae", "p95_ae",
                "pred_std", "obs_std", "pred_obs_std_ratio",
            ],
            "weighting_modes": ["sample_weighted", "equal_spatial_block_weighted"],
            "pre_registered_subgroups": {
                "ph_clean": ["Acidic (<6.0)", "Mild Acidic (6.0-6.5)", "Neutral (6.5-7.5)", "Alkaline (>7.5)"],
                "oc_pct_clean": ["Low (<0.40%)", "Medium (0.40-0.75%)", "High (>0.75%)"],
                "exploratory_subgroups": ["High OC (>=1.00%) [Exploratory]", "Acidic pH (<5.5) [Exploratory]", "Alkaline pH (>8.0) [Exploratory]"],
            },
            "undefined_metric_policy": "Report NaN/undefined cleanly when var(y_true)==0 or n<2; never suppress negative R2; never convert R2 to classification accuracy.",
        },
        "missing_prediction_policy": "Verify 948/948 finite predictions for all 10 heads; if any NaN/Inf occurred, log error and score valid subset without imputation or fabrication.",
        "pairwise_comparisons_reserved_for_step5": eval_cfg.get("planned_comparisons", {}),
        "expected_primary_predictions": {"bundles": 8, "heads": 10, "records_per_head": 948, "total_scalar_predictions": 9480},
        "step4_pre_evaluation_amendment": {
            "amendment_id": "PA-7.4-01",
            "timestamp_utc": frozen_at,
            "summary": (
                "Adds Step 4 extracted ECMWF/ERA5_LAND/DAILY_AGGR [d-90, d-1] full shifted 90d weather features "
                "for all 946 terrestrial locations alongside truncated [d-89, d-1] fixed-window weather and Step 3 Day-0-excluded sequences; "
                "explicitly isolates 634 terrestrial sites without Day-0 single-scene spectral columns for 126-predictor sensitivity evaluation."
            ),
        },
    }

    manifest_doc = {
        "schema_version": "7.4.0",
        "frozen_at_utc": frozen_at,
        "protected_targets_accessed": False,
        "stage_a_prediction_complete": False,
        "stage_b_evaluation_complete": False,
        "random_seed": 42,
        "os_platform": platform.platform(),
        "runtime_environments": {"python311_tabular": py311_versions, "python314_torch": py314_versions},
        "frozen_model_and_preprocessor_hashes": model_hashes,
        "primary_prepared_input_hashes": primary_input_hashes,
        "sensitivity_scenarios": sensitivity_scenarios,
    }

    for out_path, payload in [
        (REPO_ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_PROTOCOL.json", protocol_doc),
        (REPO_ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json", manifest_doc),
        (STEP4_DIR / "protocol" / "AGRIFUSION_CONFIRMATORY_EXECUTION_PROTOCOL.json", protocol_doc),
        (STEP4_DIR / "protocol" / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json", manifest_doc),
    ]:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Initialize handover document BEFORE Stage A starts
    handover_lines = [
        "# Phase 7 Step 4 Progress Handover",
        "",
        f"- **Updated (UTC):** `{frozen_at}`",
        "- **Current Stage:** Pre-Prediction Protocol Frozen (`Stage A Pending`)",
        "- **Completed Models:** `0/8` bundles (`0/10` heads)",
        "- **Pending Models:** `S4_opt_xgboost_ph_clean`, `S6_D01_oc_pct_clean`, `S5_A10_random_forest_oc_pct_clean`, `S7_M03`, `S6_D01_ph_clean`, `S1_ridge_oc_pct_clean`, `S7_M05`, `S6_D05_moddrop15_ph_clean`",
        "- **Prediction Freeze Status:** `NOT_YET_FROZEN`",
        "- **Protected Label Access Status:** `UNACCESSED (false)`",
        "- **Weather Supplement:** Completed (`403` missing terrestrial sites / `122` ERA5 cells fetched via `13` GEE RPCs; `0` remaining missing days)",
        "- **Generated Artifacts (Pre-Stage A):** `AGRIFUSION_CONFIRMATORY_EXECUTION_PROTOCOL.json`, `AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json`, weather supplement cache & sensitivity inputs",
        "- **Checksums:** Step 1 `26/26`, Step 2 `44/44`, Step 3 `56/56`, Step 8 `37/37`, Selected Artifacts `25/25`",
        "- **Resume Command (Stage A):** `C:\\Users\\Pavan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe services\\api\\model_development\\confirmatory_predict_stage_a.py`",
        "- **Exact Next Action:** Execute Stage A target-blind frozen prediction across all 8 bundles (10 heads), verify & atomically freeze `AGRIFUSION_CONFIRMATORY_PREDICTIONS.parquet` and `AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json`.",
        "",
    ]
    (REPO_ROOT / "PHASE_7_STEP_4_PROGRESS_HANDOVER.md").write_text("\n".join(handover_lines), encoding="utf-8")

    print(json.dumps({"protocol_frozen": True, "frozen_at_utc": frozen_at, "uid_order_sha256": uid_order_sha256}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
