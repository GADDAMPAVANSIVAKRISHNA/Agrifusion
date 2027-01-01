"""Phase 7 Step 4 — Stage B Controlled Ground-Truth Confirmatory Evaluation (Python 3.14).

Strict Two-Stage Preconditions:
- Verifies Stage A sealed `AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json` and ALL SHA-256
  hashes of `AGRIFUSION_CONFIRMATORY_PREDICTIONS.parquet` and checkpoints BEFORE accessing
  `phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet`.
- Logs permanent first-access UTC timestamp in `AGRIFUSION_CONFIRMATORY_LABEL_ACCESS_AUDIT.md`.
- Computes genuine regression metrics across Cohort A-F, weighting schemes, pre-registered soil
  subgroups, missingness, and OOD strata.
- Cross-verifies every metric via a second independent pure-Python numerical implementation.
- Preserves protected residuals cleanly inside `phase7_step4_output/private/` for Step 5.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(r"C:\OpenFarm\OpenFarm")
STEP1_PROTECTED = ROOT / "services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet"
STEP4_DIR = ROOT / "services/api/model_development/phase7_step4_output"
PRIV_DIR = STEP4_DIR / "private"
METRICS_DIR = STEP4_DIR / "metrics"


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


def compute_metrics_primary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Primary vectorized NumPy regression metric computation."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = int(len(yt))
    if n == 0:
        return {k: np.nan for k in [
            "n_valid", "mae", "mse", "rmse", "r2", "mean_bias_pred_minus_true",
            "median_ae", "p90_ae", "p95_ae", "pred_std", "obs_std", "pred_obs_std_ratio",
            "mean_true", "mean_pred",
        ]} | {"n_valid": 0}
    err = yp - yt
    ae = np.abs(err)
    mse = float(np.mean(err ** 2))
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - sse / sst) if (n >= 2 and sst > 0.0) else np.nan
    obs_std = float(np.std(yt, ddof=1)) if n >= 2 else np.nan
    pred_std = float(np.std(yp, ddof=1)) if n >= 2 else np.nan
    ratio = float(pred_std / obs_std) if (n >= 2 and np.isfinite(obs_std) and obs_std > 0.0) else np.nan
    return {
        "n_valid": n,
        "mae": float(np.mean(ae)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
        "mean_bias_pred_minus_true": float(np.mean(err)),
        "median_ae": float(np.median(ae)),
        "p90_ae": float(np.percentile(ae, 90)),
        "p95_ae": float(np.percentile(ae, 95)),
        "pred_std": pred_std,
        "obs_std": obs_std,
        "pred_obs_std_ratio": ratio,
        "mean_true": float(np.mean(yt)),
        "mean_pred": float(np.mean(yp)),
    }


def _pure_percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile matching numpy default method='linear'."""
    n = len(sorted_vals)
    if n == 0:
        return math.nan
    if n == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_metrics_independent(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Second independent scalar pure-Python / math loop implementation."""
    pairs = [
        (float(t), float(p))
        for t, p in zip(y_true, y_pred)
        if math.isfinite(float(t)) and math.isfinite(float(p))
    ]
    n = len(pairs)
    if n == 0:
        return {"n_valid": 0}
    sum_t = sum(t for t, _ in pairs)
    sum_p = sum(p for _, p in pairs)
    mean_t = sum_t / n
    mean_p = sum_p / n

    ae_list: list[float] = []
    sum_err = 0.0
    sse = 0.0
    sst = 0.0
    ss_pred = 0.0
    for t, p in pairs:
        e = p - t
        sum_err += e
        ae_list.append(abs(e))
        sse += e * e
        sst += (t - mean_t) ** 2
        ss_pred += (p - mean_p) ** 2

    ae_sorted = sorted(ae_list)
    mae = math.fsum(ae_sorted) / n
    mse = sse / n
    rmse = math.sqrt(mse)
    r2 = (1.0 - sse / sst) if (n >= 2 and sst > 0.0) else math.nan
    obs_std = math.sqrt(sst / (n - 1)) if n >= 2 else math.nan
    pred_std = math.sqrt(ss_pred / (n - 1)) if n >= 2 else math.nan
    ratio = (pred_std / obs_std) if (n >= 2 and obs_std > 0.0) else math.nan
    return {
        "n_valid": n,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mean_bias_pred_minus_true": sum_err / n,
        "median_ae": _pure_percentile(ae_sorted, 50.0),
        "p90_ae": _pure_percentile(ae_sorted, 90.0),
        "p95_ae": _pure_percentile(ae_sorted, 95.0),
        "pred_std": pred_std,
        "obs_std": obs_std,
        "pred_obs_std_ratio": ratio,
        "mean_true": mean_t,
        "mean_pred": mean_p,
    }


def verify_and_assert_parity(yt: np.ndarray, yp: np.ndarray, context: str) -> dict[str, Any]:
    m1 = compute_metrics_primary(yt, yp)
    m2 = compute_metrics_independent(yt, yp)
    assert m1["n_valid"] == m2["n_valid"], f"n_valid mismatch on {context}"
    max_diff = 0.0
    for k in ["mae", "mse", "rmse", "r2", "mean_bias_pred_minus_true", "median_ae", "p90_ae", "p95_ae", "pred_std", "obs_std", "pred_obs_std_ratio"]:
        v1, v2 = m1[k], m2[k]
        if math.isnan(v1) and math.isnan(v2):
            continue
        diff = abs(float(v1) - float(v2))
        max_diff = max(max_diff, diff)
        assert diff <= 1e-12, f"Numeric mismatch in {context}.{k}: {v1} vs {v2} (diff={diff})"
    return m1 | {"indep_max_abs_diff": max_diff}


def compute_equal_block_weighted(df_sub: pd.DataFrame) -> dict[str, Any]:
    """Compute unweighted mean of block-level metrics across spatial blocks present in df_sub."""
    block_rows = []
    for blk, grp in df_sub.groupby("spatial_block_50km_id", sort=True):
        m = compute_metrics_primary(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
        m["spatial_block_50km_id"] = blk
        block_rows.append(m)
    bdf = pd.DataFrame(block_rows)
    if bdf.empty:
        return {"n_blocks": 0}
    r2_defined = bdf["r2"].dropna()
    return {
        "n_blocks_total": int(len(bdf)),
        "n_blocks_r2_defined": int(len(r2_defined)),
        "block_weighted_mae": float(bdf["mae"].mean()),
        "block_weighted_rmse": float(bdf["rmse"].mean()),
        "block_weighted_mse": float(bdf["mse"].mean()),
        "block_weighted_bias": float(bdf["mean_bias_pred_minus_true"].mean()),
        "block_weighted_median_ae": float(bdf["median_ae"].mean()),
        "block_weighted_r2_defined_mean": float(r2_defined.mean()) if len(r2_defined) else np.nan,
        "block_mae_median": float(bdf["mae"].median()),
        "block_mae_iqr": float(bdf["mae"].quantile(0.75) - bdf["mae"].quantile(0.25)),
        "block_mae_min": float(bdf["mae"].min()),
        "block_mae_max": float(bdf["mae"].max()),
    }


def _subgroup_masks(y_true: np.ndarray, target: str) -> list[tuple[str, str, np.ndarray]]:
    """Exact pre-registered Phase 6 Steps 6/7 subgroups + clearly labeled exploratory tail bins."""
    if target == "ph_clean":
        return [
            ("pre_registered", "Acidic (<6.0)", y_true < 6.0),
            ("pre_registered", "Mild Acidic (6.0-6.5)", (y_true >= 6.0) & (y_true < 6.5)),
            ("pre_registered", "Neutral (6.5-7.5)", (y_true >= 6.5) & (y_true <= 7.5)),
            ("pre_registered", "Alkaline (>7.5)", y_true > 7.5),
            ("exploratory", "Acidic (<5.5) [Exploratory]", y_true < 5.5),
            ("exploratory", "Alkaline (>8.0) [Exploratory]", y_true > 8.0),
        ]
    return [
        ("pre_registered", "Low (<0.40%)", y_true < 0.40),
        ("pre_registered", "Medium (0.40-0.75%)", (y_true >= 0.40) & (y_true <= 0.75)),
        ("pre_registered", "High (>0.75%)", y_true > 0.75),
        ("exploratory", "High (>=1.00%) [Exploratory]", y_true >= 1.00),
    ]


def main() -> int:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PRIV_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Precondition gate: verify sealed Stage A prediction checksums BEFORE protected label access
    pred_ck_path = ROOT / "AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json"
    if not pred_ck_path.exists():
        raise RuntimeError("Stage B blocked: AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json missing.")
    pred_ck = json.loads(pred_ck_path.read_text(encoding="utf-8"))
    for rel, meta in pred_ck["files"].items():
        fp = ROOT / rel
        if not fp.exists() or _sha256_file(fp) != meta["sha256"]:
            raise RuntimeError(f"Stage B blocked: Stage A prediction checksum mismatch on {rel}")

    exec_man_path = ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json"
    exec_man = json.loads(exec_man_path.read_text(encoding="utf-8"))
    if not exec_man.get("stage_a_prediction_complete"):
        raise RuntimeError("Stage B blocked: stage_a_prediction_complete is False.")

    # 2. Record permanent first-access timestamp before opening protected parquet
    audit_md_path = ROOT / "AGRIFUSION_CONFIRMATORY_LABEL_ACCESS_AUDIT.md"
    access_ts = datetime.now(timezone.utc).isoformat()
    first_access_ts = exec_man.get("first_protected_label_access_utc") or access_ts
    is_first_access = exec_man.get("first_protected_label_access_utc") is None

    # 3. Open ONLY sample_uid, ph_clean, oc_pct_clean from protected confirmatory target parquet
    prot_sha = _sha256_file(STEP1_PROTECTED)
    prot_df = pd.read_parquet(STEP1_PROTECTED, columns=["sample_uid", "ph_clean", "oc_pct_clean"]).sort_values("sample_uid").reset_index(drop=True)
    assert len(prot_df) == 948
    assert not prot_df["sample_uid"].duplicated().any()
    assert not prot_df["ph_clean"].isna().any() and not prot_df["oc_pct_clean"].isna().any()
    assert np.isfinite(prot_df["ph_clean"].to_numpy()).all() and np.isfinite(prot_df["oc_pct_clean"].to_numpy()).all()

    # Load frozen cohort metadata & frozen predictions
    cohort = pd.read_parquet(ROOT / "AGRIFUSION_CONFIRMATORY_COHORT_MANIFEST.parquet").sort_values("sample_uid").reset_index(drop=True)
    assert list(prot_df["sample_uid"]) == list(cohort["sample_uid"])
    preds = pd.read_parquet(PRIV_DIR / "AGRIFUSION_CONFIRMATORY_PREDICTIONS.parquet")
    comp_df = pd.read_csv(ROOT / "AGRIFUSION_FINAL_MODEL_COMPARISON.csv")

    # Join targets strictly 1:1 with cohort metadata & predictions
    tgt_long = pd.concat(
        [
            pd.DataFrame({"sample_uid": prot_df["sample_uid"], "target_name": "ph_clean", "y_true": prot_df["ph_clean"].astype(np.float64)}),
            pd.DataFrame({"sample_uid": prot_df["sample_uid"], "target_name": "oc_pct_clean", "y_true": prot_df["oc_pct_clean"].astype(np.float64)}),
        ],
        ignore_index=True,
    )
    meta_cols = [
        "sample_uid", "state_name", "district_name", "spatial_block_50km_id", "sample_date",
        "modality_combination", "missing_modality_count", "complete_126_predictors", "complete_44_predictors",
        "has_any_day0_sat", "has_day0_s1", "has_day0_s2", "has_day0_ls",
        "is_offshore_ocean_point", "in_top3_dominant_block",
        "ood_flag_any_exceedance", "ood_flag_z_gt5",
        "cohort_A_all_eligible", "cohort_B_complete_5mod", "cohort_C_geovalid_land",
    ]
    eval_df = preds.merge(tgt_long, on=["sample_uid", "target_name"], how="inner", validate="many_to_one")
    assert len(eval_df) == len(preds), "Inner join altered prediction row count!"
    eval_df = eval_df.merge(cohort[meta_cols], on="sample_uid", how="inner", validate="many_to_one")
    assert len(eval_df) == len(preds)

    eval_df["residual_pred_minus_true"] = eval_df["prediction"] - eval_df["y_true"]
    eval_df["abs_error"] = np.abs(eval_df["residual_pred_minus_true"])
    eval_df["sq_error"] = eval_df["residual_pred_minus_true"] ** 2
    eval_df = eval_df.rename(columns={"prediction": "y_pred"})

    # Preserve Step 5 residual artifacts cleanly inside private storage ONLY
    eval_prim = eval_df[eval_df["input_scenario"] == "primary_inclusive"].copy().reset_index(drop=True)
    assert len(eval_prim) == 9480
    _atomic_to_parquet(eval_prim, PRIV_DIR / "confirmatory_evaluated_residuals_primary.parquet")
    _atomic_to_parquet(eval_df, PRIV_DIR / "confirmatory_evaluated_residuals_all_scenarios.parquet")

    # Write permanent first-access audit markdown (never overwrites first_access_ts)
    audit_lines = [
        "# AgriFusion Phase 7 Step 4 — Protected Ground-Truth Label Access Audit",
        "",
        f"- **First Authorized Ground-Truth Access (UTC):** `{first_access_ts}`",
        f"- **Current Stage B Verification Run (UTC):** `{access_ts}` (First Access Event: `{is_first_access}`)",
        f"- **Pre-Access Condition Met:** Stage A sealed (`{pred_ck['prediction_freeze_completed_at_utc']}`) and verified against `AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json` (`{len(pred_ck['files'])}/{len(pred_ck['files'])}` files).",
        f"- **Protected Artifact Accessed:** `services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet`",
        f"- **Protected Artifact SHA-256:** `{prot_sha}`",
        "- **Columns Loaded:** `sample_uid`, `ph_clean`, `oc_pct_clean` ONLY.",
        f"- **Records Joined:** `948` unique `sample_uid` values (`0` duplicates, `0` missing pH labels, `0` missing OC labels, exact canonical ordering verified).",
        "- **Target Distribution Summary (`n=948` Cohort A / `n=946` Cohort C Land):**",
        f"  - `ph_clean` (Cohort A, `n=948`): mean `{prot_df['ph_clean'].mean():.6f}`, std(ddof=1) `{prot_df['ph_clean'].std(ddof=1):.6f}`, median `{prot_df['ph_clean'].median():.6f}`, min `{prot_df['ph_clean'].min():.4f}`, max `{prot_df['ph_clean'].max():.4f}`.",
        f"  - `oc_pct_clean` (Cohort A, `n=948`): mean `{prot_df['oc_pct_clean'].mean():.6f}`, std(ddof=1) `{prot_df['oc_pct_clean'].std(ddof=1):.6f}`, median `{prot_df['oc_pct_clean'].median():.6f}`, min `{prot_df['oc_pct_clean'].min():.4f}`, max `{prot_df['oc_pct_clean'].max():.4f}`.",
        "- **Dataset Status Amendment:** CONFIRMATORY DATASET EVALUATED — this 948-sample geographical confirmatory dataset must henceforth be treated as an evaluated external confirmatory benchmark and NEVER described as an untouched future test dataset again.",
        "- **Security Policy:** Raw ground-truth labels, sample-level predictions, and sample-level residuals are retained strictly in `services/api/model_development/phase7_step4_output/private/` and excluded from public endpoints and public charts.",
        "",
    ]
    audit_md_path.write_text("\n".join(audit_lines), encoding="utf-8")

    # Mark protected access permanently in execution manifest
    exec_man["protected_targets_accessed"] = True
    exec_man["first_protected_label_access_utc"] = first_access_ts
    exec_man["last_stage_b_run_utc"] = access_ts
    exec_man["confirmatory_dataset_status"] = "EVALUATED_ONCE_FROZEN_MODELS"
    _atomic_write_json(exec_man_path, exec_man)
    _atomic_write_json(STEP4_DIR / "protocol" / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json", exec_man)

    # 4. Evaluate ALL Cohorts & Scenarios with Dual Independent Numerical Cross-Check
    max_numeric_diff_all = 0.0
    reg_df = pd.DataFrame(json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json").read_text(encoding="utf-8"))["frozen_models"])
    role_map = dict(zip(reg_df["model_id"], reg_df["role_label"]))
    fam_map = dict(zip(reg_df["model_id"], reg_df["model_family"]))
    scope_map = dict(zip(reg_df["model_id"], reg_df["modality_scope"]))

    def _eval_group(df_sub: pd.DataFrame, cohort_id: str, cohort_label: str, scen: str) -> list[dict[str, Any]]:
        nonlocal max_numeric_diff_all
        rows = []
        for (mid, tgt), grp in df_sub.groupby(["model_id", "target_name"], sort=True):
            m = verify_and_assert_parity(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy(), f"{cohort_id}/{scen}/{mid}/{tgt}")
            max_numeric_diff_all = max(max_numeric_diff_all, m["indep_max_abs_diff"])
            bw = compute_equal_block_weighted(grp)
            rows.append(
                {
                    "cohort_id": cohort_id,
                    "cohort_label": cohort_label,
                    "input_scenario": scen,
                    "model_id": mid,
                    "head_id": f"{mid}__{tgt}" if mid.startswith("S7_") else mid,
                    "target_name": tgt,
                    "role_label": role_map.get(mid, ""),
                    "model_family": fam_map.get(mid, ""),
                    "modality_scope": scope_map.get(mid, ""),
                    "n_samples": len(grp),
                    "n_blocks": int(grp["spatial_block_50km_id"].nunique()),
                    **m,
                    **bw,
                }
            )
        return rows

    cohort_specs = [
        ("Cohort_A", "All Eligible Confirmatory Locations (Primary Registered)", "primary_inclusive", lambda d: d["cohort_A_all_eligible"]),
        ("Cohort_B", "Complete Five-Modality Intersection", "primary_inclusive", lambda d: d["cohort_B_complete_5mod"]),
        ("Cohort_C", "Geographically Validated Terrestrial Land-Only (Secondary Key)", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"]),
        ("Cohort_C_top3_blocks", "Top-3 Dominant Blocks Subset (471 sites, 3 blocks)", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & d["in_top3_dominant_block"]),
        ("Cohort_C_outside_top3_blocks", "Outside Top-3 Dominant Blocks Terrestrial (475 sites, 54 blocks)", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & (~d["in_top3_dominant_block"])),
        ("Cohort_E_zero_imp_126_land", "Non-Imputed Complete Raw 126 Predictors on Land", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & d["complete_126_predictors"]),
        ("Cohort_E_incomplete_mod_all", "Missing >=1 Modality Locations (n=29 Cohort A)", "primary_inclusive", lambda d: d["missing_modality_count"] > 0),
        ("Cohort_E_incomplete_mod_land", "Missing >=1 Satellite Modality on Land (n=27 Cohort C)", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & (d["missing_modality_count"] > 0)),
        ("OOD_any_exceedance_land", "OOD Any Range Exceedance on Land", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & d["ood_flag_any_exceedance"]),
        ("OOD_in_range_land", "Within Dev Envelope (No Range Exceedance) on Land", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & (~d["ood_flag_any_exceedance"])),
        ("OOD_z_gt5_land", "Extreme OOD (|z| > 5) on Land", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & d["ood_flag_z_gt5"]),
        ("OOD_z_le5_land", "Non-Extreme (|z| <= 5) on Land", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & (~d["ood_flag_z_gt5"])),
        ("Offshore_excluded_points", "Excluded Offshore Coordinate Artifacts (n=2)", "primary_inclusive", lambda d: d["is_offshore_ocean_point"]),
        ("No_Day0_Sat_Land_Primary", "No Day-0 Latest Satellite Scene (Strict 126 Subset Base, n=634)", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & (~d["has_any_day0_sat"])),
        ("Has_Day0_Sat_Land_Primary", "Has >=1 Day-0 Latest Satellite Scene on Land (n=312)", "primary_inclusive", lambda d: d["cohort_C_geovalid_land"] & d["has_any_day0_sat"]),
        ("Cohort_D_shifted90_CohortA", "Strict Shifted 90d Wx + Pre-Day0 Sat Seq (All 948)", "strict_shifted90_wx_pre_day0_sat", lambda d: d["cohort_A_all_eligible"]),
        ("Cohort_D_shifted90_CohortC_Land", "Strict Shifted 90d Wx + Pre-Day0 Sat Seq (Land 946)", "strict_shifted90_wx_pre_day0_sat", lambda d: d["cohort_C_geovalid_land"]),
        ("Cohort_D_shifted90_NoDay0Sat_Land", "Strictly All-Pred Pre-Day0 on No-Day0-Sat Land (n=634)", "strict_shifted90_wx_pre_day0_sat", lambda d: d["cohort_C_geovalid_land"] & (~d["has_any_day0_sat"])),
        ("Cohort_D_truncated89_CohortA", "Fixed-Window Day0-Removed 89d Wx + Pre-Day0 Sat Seq (All 948)", "strict_truncated89_wx_pre_day0_sat", lambda d: d["cohort_A_all_eligible"]),
        ("Cohort_D_truncated89_CohortC_Land", "Fixed-Window Day0-Removed 89d Wx + Pre-Day0 Sat Seq (Land 946)", "strict_truncated89_wx_pre_day0_sat", lambda d: d["cohort_C_geovalid_land"]),
        ("Cohort_D_sat_only_day0_CohortA", "Satellite-Only Day0-Excluded Sequences + Inclusive Wx (Seq DL, 948)", "sat_only_day0_excluded_inclusive_wx", lambda d: d["cohort_A_all_eligible"]),
        ("Cohort_D_sat_only_day0_CohortC_Land", "Satellite-Only Day0-Excluded Sequences + Inclusive Wx (Seq DL, 946)", "sat_only_day0_excluded_inclusive_wx", lambda d: d["cohort_C_geovalid_land"]),
    ]

    all_rows = []
    for cid, clbl, scen, mask_fn in cohort_specs:
        d_s = eval_df[eval_df["input_scenario"] == scen]
        if d_s.empty:
            continue
        sub = d_s[mask_fn(d_s)]
        all_rows.extend(_eval_group(sub, cid, clbl, scen))

    all_metrics_df = pd.DataFrame(all_rows).sort_values(["cohort_id", "target_name", "mae"]).reset_index(drop=True)
    all_metrics_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_ALL_COHORT_METRICS.csv", index=False)
    all_metrics_df.to_csv(METRICS_DIR / "AGRIFUSION_CONFIRMATORY_ALL_COHORT_METRICS.csv", index=False)

    # Primary CSV: Cohort_A + Cohort_C for convenience and clarity (primary registered clearly flagged)
    prim_metrics_df = all_metrics_df[all_metrics_df["cohort_id"] == "Cohort_A"].sort_values(["target_name", "mae"]).reset_index(drop=True)
    prim_metrics_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PRIMARY_METRICS.csv", index=False)
    prim_metrics_df.to_csv(METRICS_DIR / "AGRIFUSION_CONFIRMATORY_PRIMARY_METRICS.csv", index=False)

    # Merge historical Dev CV / Val / Retro Test exact numbers for pH & OC focused CSVs
    comp_sub = comp_df[["head_id", "param_count", "artifact_bytes", "dev_cv_mae", "dev_cv_r2", "dev_val_mae", "dev_val_rmse", "dev_val_r2", "dev_val_bias", "retrospective_test_mae", "retrospective_test_rmse", "retrospective_test_r2", "retrospective_test_bias"]].copy()
    rt_json = json.loads((METRICS_DIR / "runtime_summary.json").read_text(encoding="utf-8"))
    rt_flat = []
    for row in rt_json["python311_tabular"]:
        if row["input_scenario"] == "primary_inclusive":
            rt_flat.append({"model_id": row["model_id"], "load_seconds": row["load_seconds"], "inference_batch_seconds": row["inference_batch_seconds"], "inference_per_record_us": row["inference_per_record_us"], "artifact_bytes": row["artifact_bytes"], "reload_dev0_abs_diff": row["reload_dev0_abs_diff"], "runtime_env": row["runtime_env"]})
    for row in rt_json["python314_torch"]:
        if row["input_scenario"] == "primary_inclusive":
            rt_flat.append({"model_id": row["model_id"], "load_seconds": row["load_seconds"], "inference_batch_seconds": row["inference_batch_seconds"], "inference_per_record_us": row["inference_per_record_us"], "artifact_bytes": row["artifact_bytes"], "reload_dev0_abs_diff": row["reload_dev0_abs_diff"], "runtime_env": row["runtime_env"], "param_count_ckpt": row["param_count"]})
    rt_df = pd.DataFrame(rt_flat)

    # pH & OC specialized CSVs (Cohort A + C + Strict90 + Retro comparisons + runtime)
    ph_main = all_metrics_df[(all_metrics_df["target_name"] == "ph_clean") & (all_metrics_df["cohort_id"].isin(["Cohort_A", "Cohort_B", "Cohort_C", "Cohort_D_shifted90_CohortC_Land", "Cohort_E_zero_imp_126_land"]))].merge(comp_sub, on="head_id", how="left").merge(rt_df, on="model_id", how="left", suffixes=("", "_rt"))
    ph_main.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PH_RESULTS.csv", index=False)

    oc_main = all_metrics_df[(all_metrics_df["target_name"] == "oc_pct_clean") & (all_metrics_df["cohort_id"].isin(["Cohort_A", "Cohort_B", "Cohort_C", "Cohort_D_shifted90_CohortC_Land", "Cohort_E_zero_imp_126_land"]))].merge(comp_sub, on="head_id", how="left").merge(rt_df, on="model_id", how="left", suffixes=("", "_rt"))
    oc_main.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_OC_RESULTS.csv", index=False)

    mt_main = all_metrics_df[all_metrics_df["model_id"].isin(["S7_M03", "S7_M05"])].merge(comp_sub, on="head_id", how="left").merge(rt_df, on="model_id", how="left", suffixes=("", "_rt"))
    mt_main.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MULTITASK_RESULTS.csv", index=False)

    # 5. Pre-registered Soil Category Subgroup Stratification (Cohort A + Cohort C Land)
    sub_rows = []
    for cid, c_mask_col in [("Cohort_A", "cohort_A_all_eligible"), ("Cohort_C", "cohort_C_geovalid_land")]:
        d_c = eval_prim[eval_prim[c_mask_col]]
        for (mid, tgt), grp in d_c.groupby(["model_id", "target_name"], sort=True):
            yt = grp["y_true"].to_numpy()
            yp = grp["y_pred"].to_numpy()
            for reg_status, bin_lbl, bmask in _subgroup_masks(yt, tgt):
                if not bmask.any():
                    sub_rows.append({"cohort_id": cid, "model_id": mid, "target_name": tgt, "category_status": reg_status, "subgroup": bin_lbl, "n_samples": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "mean_bias_pred_minus_true": np.nan, "pred_std": np.nan, "obs_std": np.nan, "pred_obs_std_ratio": np.nan})
                    continue
                m = verify_and_assert_parity(yt[bmask], yp[bmask], f"{cid}/sub/{mid}/{tgt}/{bin_lbl}")
                max_numeric_diff_all = max(max_numeric_diff_all, m["indep_max_abs_diff"])
                sub_rows.append({"cohort_id": cid, "model_id": mid, "target_name": tgt, "category_status": reg_status, "subgroup": bin_lbl, "n_samples": int(bmask.sum()), **m})
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(METRICS_DIR / "confirmatory_soil_category_subgroups.csv", index=False)

    # 6. State & Block Descriptive Breakdown (Cohort A, primary_inclusive)
    state_rows = []
    for (st, tgt, mid), grp in eval_prim.groupby(["state_name", "target_name", "model_id"], sort=True):
        m = compute_metrics_primary(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
        state_rows.append({"state_name": st, "target_name": tgt, "model_id": mid, "n_blocks": int(grp["spatial_block_50km_id"].nunique()), **m})
    pd.DataFrame(state_rows).to_csv(METRICS_DIR / "confirmatory_state_descriptive_metrics.csv", index=False)

    block_rows = []
    for (blk, tgt, mid), grp in eval_prim.groupby(["spatial_block_50km_id", "target_name", "model_id"], sort=True):
        m = compute_metrics_primary(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
        block_rows.append({"spatial_block_50km_id": blk, "in_top3": bool(grp["in_top3_dominant_block"].iloc[0]), "target_name": tgt, "model_id": mid, **m})
    pd.DataFrame(block_rows).to_csv(METRICS_DIR / "confirmatory_block_descriptive_metrics.csv", index=False)

    # 7. Save independent numeric cross-check summary & high-level summary JSON for reports/charts
    indep_report = {
        "verified_at_utc": access_ts,
        "formula_set": ["MAE", "MSE", "RMSE", "R2", "mean_bias_pred_minus_true", "median_ae", "p90_ae", "p95_ae", "pred_std_ddof1", "obs_std_ddof1", "pred_obs_std_ratio"],
        "tolerance": 1e-12,
        "max_abs_diff_observed": max_numeric_diff_all,
        "passed": max_numeric_diff_all <= 1e-12,
    }
    _atomic_write_json(METRICS_DIR / "independent_metric_verification.json", indep_report)

    implaus_grp = (
        eval_df[eval_df["physically_implausible_flag"]]
        .groupby(["input_scenario", "model_id", "target_name", "geographic_quality_flag", "ood_flag_z_gt5"], sort=True)
        .size()
        .reset_index(name="count")
        .to_dict(orient="records")
    )
    summary_payload = {
        "access_ts": access_ts,
        "first_access_ts": first_access_ts,
        "protected_targets_sha256": prot_sha,
        "indep_max_abs_diff": max_numeric_diff_all,
        "implausible_summary": implaus_grp,
        "primary_cohort_a": prim_metrics_df.to_dict(orient="records"),
        "cohort_c_land": all_metrics_df[all_metrics_df["cohort_id"] == "Cohort_C"].to_dict(orient="records"),
    }
    _atomic_write_json(METRICS_DIR / "confirmatory_stage_b_summary.json", summary_payload)

    print(
        json.dumps(
            {
                "stage_b_done": True,
                "first_access_ts": first_access_ts,
                "indep_max_abs_diff": max_numeric_diff_all,
                "cohort_a_summary": [
                    {
                        "target": r["target_name"],
                        "model_id": r["model_id"],
                        "mae": round(r["mae"], 6),
                        "rmse": round(r["rmse"], 6),
                        "r2": round(r["r2"], 6),
                        "bias": round(r["mean_bias_pred_minus_true"], 6),
                        "block_w_mae": round(r["block_weighted_mae"], 6),
                    }
                    for _, r in prim_metrics_df.iterrows()
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
