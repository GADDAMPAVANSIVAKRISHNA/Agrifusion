"""Phase 7 Step 4 — Mandatory Pre-Execution Integrity Verification.

Verifies historical checksums (Step 1, Step 2, Step 3, Phase 6 Step 8),
selected frozen model & preprocessor artifact hashes, prepared input shapes,
canonical sample_uid ordering, and strict isolation from protected confirmatory targets.
Does NOT access protected confirmatory labels.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
STEP3_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase7_step3_output"
STEP4_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase7_step4_output"

FORBIDDEN_TARGET_NAMES = {"ph_clean", "oc_pct_clean", "ph", "oc_pct", "oc", "ph_label", "oc_label"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum_manifest(manifest_rel: str, expected_count: int) -> Dict[str, Any]:
    mpath = REPO_ROOT / manifest_rel
    data = json.loads(mpath.read_text(encoding="utf-8"))
    files_map: Dict[str, Dict[str, Any]] = data["files"]
    total = len(files_map)
    ok = 0
    mismatches: List[Dict[str, Any]] = []
    missing: List[str] = []
    for rel, meta in files_map.items():
        fp = REPO_ROOT / rel
        if not fp.exists():
            missing.append(rel)
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != meta["sha256"]:
            mismatches.append(
                {
                    "path": rel,
                    "expected": meta["sha256"],
                    "actual": actual_hash,
                }
            )
        else:
            ok += 1
    passed = (total == expected_count) and (ok == expected_count) and not mismatches and not missing
    return {
        "manifest": manifest_rel,
        "expected_count": expected_count,
        "actual_entries": total,
        "verified_ok": ok,
        "missing": missing,
        "mismatches": mismatches,
        "passed": passed,
    }


def verify_selected_model_artifacts() -> Dict[str, Any]:
    man = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    entries_total = 0
    entries_ok = 0
    unique_paths = set()
    failures: List[Dict[str, Any]] = []
    for bundle in man["artifacts"]:
        mid = bundle["model_id"]
        for fmeta in bundle["files"]:
            entries_total += 1
            rel = fmeta["path"]
            unique_paths.add(rel)
            fp = REPO_ROOT / rel
            if not fp.exists():
                failures.append({"model_id": mid, "path": rel, "error": "missing"})
                continue
            actual = sha256_file(fp)
            if actual != fmeta["sha256"]:
                failures.append(
                    {"model_id": mid, "path": rel, "expected": fmeta["sha256"], "actual": actual}
                )
            else:
                entries_ok += 1
    return {
        "total_manifest_entries": entries_total,
        "unique_artifact_files": len(unique_paths),
        "verified_ok": entries_ok,
        "failures": failures,
        "passed": entries_total == 25 and entries_ok == 25 and not failures,
    }


def verify_prepared_inputs() -> Dict[str, Any]:
    cohort = pd.read_parquet(REPO_ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet")
    uids = cohort["sample_uid"].astype(str).tolist()
    assert len(uids) == 948, f"Expected 948 cohort rows, got {len(uids)}"
    assert len(set(uids)) == 948, "Duplicate sample_uids in cohort manifest"
    assert uids == sorted(uids), "Cohort manifest is not canonically sorted by sample_uid"

    input_reg = json.loads((REPO_ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_INPUT_REGISTRY.json").read_text(encoding="utf-8"))
    models_reg = input_reg["models"]
    checks: Dict[str, Any] = {}
    all_passed = True

    expected_shapes = {
        "S4_opt_xgboost_ph_clean": {"X": (948, 130)},
        "S6_D01_oc_pct_clean": {"static": (948, 48)},
        "S5_A10_random_forest_oc_pct_clean": {"X": (948, 48)},
        "S7_M03": {"static": (948, 48), "s1_x": (948, 5, 7), "s2_x": (948, 32, 7), "ls_x": (948, 24, 5)},
        "S6_D01_ph_clean": {"static": (948, 48)},
        "S1_ridge_oc_pct_clean": {"X": (948, 208)},
        "S7_M05": {"static": (948, 48), "s1_x": (948, 5, 7), "s2_x": (948, 32, 7), "ls_x": (948, 24, 5)},
        "S6_D05_moddrop15_ph_clean": {"static": (948, 48), "s1_x": (948, 5, 7), "s2_x": (948, 32, 7), "ls_x": (948, 24, 5)},
    }

    for mid, minfo in models_reg.items():
        art_rel = minfo["prepared_artifact"]
        art_path = REPO_ROOT / art_rel
        actual_sha = sha256_file(art_path)
        sha_ok = actual_sha == minfo["prepared_sha256"]
        z = np.load(art_path, allow_pickle=False)
        uid_ok = z["sample_uid"].astype(str).tolist() == uids
        leaks = [k for k in z.files if k.lower() in FORBIDDEN_TARGET_NAMES]
        if "feature_names" in z.files:
            leaks.extend([str(fn) for fn in z["feature_names"] if str(fn).lower() in FORBIDDEN_TARGET_NAMES])
        if "static_cols" in z.files:
            leaks.extend([str(fn) for fn in z["static_cols"] if str(fn).lower() in FORBIDDEN_TARGET_NAMES])

        shape_ok = True
        nan_info: Dict[str, int] = {}
        inf_info: Dict[str, int] = {}
        for arr_key, exp_shape in expected_shapes[mid].items():
            arr = z[arr_key]
            if tuple(arr.shape) != exp_shape:
                shape_ok = False
            nan_info[arr_key] = int(np.isnan(arr).sum())
            inf_info[arr_key] = int(np.isinf(arr).sum())

        if mid == "S4_opt_xgboost_ph_clean":
            finite_policy_ok = (nan_info["X"] == 976) and (sum(inf_info.values()) == 0)
        else:
            finite_policy_ok = (sum(nan_info.values()) == 0) and (sum(inf_info.values()) == 0)

        passed = sha_ok and uid_ok and shape_ok and finite_policy_ok and not leaks
        if not passed:
            all_passed = False
        checks[mid] = {
            "prepared_artifact": art_rel,
            "sha256": actual_sha,
            "sha256_ok": sha_ok,
            "uid_order_ok": uid_ok,
            "shape_ok": shape_ok,
            "nan_counts": nan_info,
            "inf_counts": inf_info,
            "finite_policy_ok": finite_policy_ok,
            "target_leaks": leaks,
            "passed": passed,
        }

    return {
        "cohort_rows": len(cohort),
        "cohort_b_complete_5mod": int(cohort["cohort_B_complete_5mod"].sum()),
        "cohort_c_geovalid_land": int(cohort["cohort_C_geovalid_land"].sum()),
        "cohort_blocks": int(cohort["spatial_block_50km_id"].nunique()),
        "models_checked": len(checks),
        "all_passed": all_passed,
        "models": checks,
    }


def ensure_step4_dirs() -> None:
    for sub in ["protocol", "checkpoints", "private", "sensitivity", "metrics", "reports", "charts", "logs"]:
        (STEP4_OUT / sub).mkdir(parents=True, exist_ok=True)


def main() -> int:
    ensure_step4_dirs()
    checksum_specs = [
        ("AGRIFUSION_CONFIRMATORY_CHECKSUMS.json", 26),
        ("AGRIFUSION_CONFIRMATORY_EXTRACTION_CHECKSUMS.json", 44),
        ("AGRIFUSION_CONFIRMATORY_STEP3_CHECKSUMS.json", 56),
        ("AGRIFUSION_FINAL_MODEL_CHECKSUMS.json", 37),
    ]
    manifest_results = [verify_checksum_manifest(m, n) for m, n in checksum_specs]
    selected_artifacts = verify_selected_model_artifacts()
    prepared_inputs = verify_prepared_inputs()

    overall_passed = (
        all(r["passed"] for r in manifest_results)
        and selected_artifacts["passed"]
        and prepared_inputs["all_passed"]
    )
    summary = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "protected_targets_accessed": False,
        "overall_passed": overall_passed,
        "checksum_manifests": manifest_results,
        "selected_model_artifacts": selected_artifacts,
        "prepared_inputs": prepared_inputs,
    }
    out_path = STEP4_OUT / "protocol" / "preflight_verification.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "overall_passed": overall_passed,
        "manifests": [(r["manifest"], f"{r['verified_ok']}/{r['expected_count']}", r["passed"]) for r in manifest_results],
        "selected_artifacts": f"{selected_artifacts['verified_ok']}/{selected_artifacts['total_manifest_entries']} (passed={selected_artifacts['passed']})",
        "prepared_inputs_passed": prepared_inputs["all_passed"],
        "report_path": str(out_path.relative_to(REPO_ROOT)),
    }, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
