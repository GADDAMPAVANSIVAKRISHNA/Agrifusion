"""Phase 7 Step 5 — Spatial Block Bootstrap, Formal Paired Comparisons, Holm-Bonferroni,
Moran's I, Dominant Block Influence, High-OC, Distribution-Shift, Temporal & Multitask Statistics.

Strict Constraints:
- Reads ONLY frozen Step 4 predictions/residuals, eligibility coordinates, and tabular metadata.
- ZERO model training, ZERO confirmatory inference, ZERO new feature extraction.
- Stores sensitive bootstrap replicates & paired row diagnostics strictly inside `phase7_step5_output/private/`.
- Uses strict RFC-8259 JSON serialization (`allow_nan=False`).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.stats as stats

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services/api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from model_development.confirmatory_evaluate_stage_b import compute_metrics_independent, compute_metrics_primary  # noqa: E402
from model_development.confirmatory_step5_historical_audit import atomic_write_rfc8259  # noqa: E402

STEP2_DIR = ROOT / "services/api/model_development/phase7_step2_output"
STEP4_DIR = ROOT / "services/api/model_development/phase7_step4_output"
STEP5_DIR = ROOT / "services/api/model_development/phase7_step5_output"
TABLES_DIR = STEP5_DIR / "tables"
SENS_DIR = STEP5_DIR / "sensitivity"
PRIV_DIR = STEP5_DIR / "private"


def holm_bonferroni_primary(p_values: list[float], alpha: float = 0.05) -> tuple[list[float], list[bool], list[float]]:
    """Method A: Sort-and-stepdown monotonic cumulative maximum Holm-Bonferroni adjustment."""
    m = len(p_values)
    if m == 0:
        return [], [], []
    indexed = sorted(enumerate(p_values), key=lambda kv: float(kv[1]))
    adj = [0.0] * m
    thresholds = [0.0] * m
    reject = [False] * m
    running_max = 0.0
    step_rejected = True
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        p_f = float(p_val)
        if not (0.0 <= p_f <= 1.0):
            raise ValueError(f"Invalid p-value outside [0,1]: {p_f}")
        running_max = max(running_max, min(1.0, factor * p_f))
        adj[orig_idx] = running_max
        thresholds[orig_idx] = alpha / factor
        if step_rejected and p_f <= alpha / factor:
            reject[orig_idx] = True
        else:
            step_rejected = False
            reject[orig_idx] = False
    return adj, reject, thresholds


def holm_bonferroni_independent_check(p_values: list[float], alpha: float = 0.05) -> list[float]:
    """Method B: Independent vectorized NumPy verification of Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    p = np.asarray(p_values, dtype=np.float64)
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("Invalid p-values outside [0, 1]")
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    scaled = np.minimum(1.0, sorted_p * np.arange(m, 0, -1, dtype=np.float64))
    mono = np.maximum.accumulate(scaled)
    out = np.empty(m, dtype=np.float64)
    out[order] = mono
    return out.tolist()


def verify_step4_reproduction(rp: pd.DataFrame) -> dict[str, Any]:
    """Verify exact numeric reproduction of Step 4 metrics from saved residuals (zero inference)."""
    prim = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PRIMARY_METRICS.csv")
    all_m = pd.read_csv(ROOT / "AGRIFUSION_CONFIRMATORY_ALL_COHORT_METRICS.csv")
    cohc = all_m[all_m["cohort_id"] == "Cohort_C"]
    max_diff = 0.0
    checked = 0
    for cid, df_ref, mask_col in [("Cohort_A", prim, "cohort_A_all_eligible"), ("Cohort_C", cohc, "cohort_C_geovalid_land")]:
        sub_r = rp[rp[mask_col]]
        for _, row in df_ref.iterrows():
            grp = sub_r[(sub_r["model_id"] == row["model_id"]) & (sub_r["target_name"] == row["target_name"])]
            yt = grp["y_true"].to_numpy(dtype=np.float64)
            yp = grp["y_pred"].to_numpy(dtype=np.float64)
            m1 = compute_metrics_primary(yt, yp)
            m2 = compute_metrics_independent(yt, yp)
            bw_mae = float(grp.groupby("spatial_block_50km_id")["abs_error"].mean().mean())
            for k in ["mae", "mse", "rmse", "r2", "mean_bias_pred_minus_true", "median_ae", "p90_ae", "p95_ae", "pred_std", "obs_std", "pred_obs_std_ratio"]:
                d1 = abs(float(m1[k]) - float(row[k]))
                d2 = abs(float(m2[k]) - float(row[k]))
                max_diff = max(max_diff, d1, d2)
                assert d1 <= 1e-12 and d2 <= 1e-12, f"Mismatch {cid}/{row['model_id']}/{k}: {d1}, {d2}"
            dbw = abs(bw_mae - float(row["block_weighted_mae"]))
            max_diff = max(max_diff, dbw)
            assert dbw <= 1e-12
            checked += 1
    assert checked == 20
    return {"checked_head_cohorts": checked, "max_abs_diff": max_diff, "passed": max_diff <= 1e-12}


def _block_arrays_for_cohort(df_sub: pd.DataFrame, model_ids_targets: list[tuple[str, str]]):
    """Build aligned per-block arrays so every model uses IDENTICAL block ordering and row indexing."""
    sample_base = (
        df_sub[(df_sub["model_id"] == model_ids_targets[0][0]) & (df_sub["target_name"] == model_ids_targets[0][1])]
        .sort_values("sample_uid")
        .reset_index(drop=True)
    )
    uids = sample_base["sample_uid"].astype(str).tolist()
    blocks = sample_base["spatial_block_50km_id"].astype(str).to_numpy()
    unique_blocks = np.unique(blocks)
    block_indices = [np.where(blocks == b)[0] for b in unique_blocks]
    head_data: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for mid, tgt in model_ids_targets:
        g = (
            df_sub[(df_sub["model_id"] == mid) & (df_sub["target_name"] == tgt)]
            .sort_values("sample_uid")
            .reset_index(drop=True)
        )
        assert g["sample_uid"].astype(str).tolist() == uids, f"Alignment break on {mid}/{tgt}"
        head_data[(mid, tgt)] = {
            "yt": g["y_true"].to_numpy(dtype=np.float64),
            "yp": g["y_pred"].to_numpy(dtype=np.float64),
            "ae": g["abs_error"].to_numpy(dtype=np.float64),
            "se": g["sq_error"].to_numpy(dtype=np.float64),
            "res": g["residual_pred_minus_true"].to_numpy(dtype=np.float64),
        }
    return uids, unique_blocks, block_indices, head_data


def _compute_metrics_from_idx(
    yt: np.ndarray,
    yp: np.ndarray,
    err: np.ndarray,
    ae: np.ndarray,
    se: np.ndarray,
    blk_maes: np.ndarray,
    draw: np.ndarray,
    blk_idx_list: list[np.ndarray],
) -> dict[str, float]:
    """Compute exact Step 4 metrics preserving multiplicity of block indices in `draw`."""
    flat = np.concatenate([blk_idx_list[b] for b in draw])
    yt_s = yt[flat]
    yp_s = yp[flat]
    err_s = err[flat]
    ae_s = ae[flat]
    se_s = se[flat]
    n = len(yt_s)
    mae = float(np.mean(ae_s))
    mse = float(np.mean(se_s))
    rmse = math.sqrt(mse)
    sse = float(np.sum(se_s))
    sst = float(np.sum((yt_s - float(np.mean(yt_s))) ** 2))
    r2 = (1.0 - sse / sst) if (n >= 2 and sst > 1e-15) else float("nan")
    bias = float(np.mean(err_s))
    med_ae = float(np.median(ae_s))
    p90_ae = float(np.percentile(ae_s, 90))
    p95_ae = float(np.percentile(ae_s, 95))
    obs_std = float(np.std(yt_s, ddof=1)) if n >= 2 else float("nan")
    pred_std = float(np.std(yp_s, ddof=1)) if n >= 2 else float("nan")
    ratio = (pred_std / obs_std) if (math.isfinite(obs_std) and obs_std > 1e-15) else float("nan")
    eq_blk_mae = float(np.mean(blk_maes[draw]))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mean_bias_pred_minus_true": bias,
        "median_ae": med_ae,
        "p90_ae": p90_ae,
        "p95_ae": p95_ae,
        "pred_obs_std_ratio": ratio,
        "equal_block_weighted_mae": eq_blk_mae,
    }


def run_spatial_block_bootstrap(
    cohort_id: str,
    df_sub: pd.DataFrame,
    heads: list[tuple[str, str]],
    *,
    n_replicates: int = 1000,
    seed: int = 42,
    save_private_draws: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, list[np.ndarray], dict[tuple[str, str], dict[str, np.ndarray]], np.ndarray]:
    """Run paired spatial block bootstrap using identical block draws across all heads."""
    uids, unique_blocks, blk_idx_list, head_data = _block_arrays_for_cohort(df_sub, heads)
    b_cnt = len(unique_blocks)
    n_obs = len(uids)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, b_cnt, size=(n_replicates, b_cnt))

    metric_names = [
        "mae", "mse", "rmse", "r2", "mean_bias_pred_minus_true",
        "median_ae", "p90_ae", "p95_ae", "pred_obs_std_ratio", "equal_block_weighted_mae",
    ]
    rows: list[dict[str, Any]] = []
    private_records: list[pd.DataFrame] = []

    for mid, tgt in heads:
        hd = head_data[(mid, tgt)]
        yt, yp, err, ae, se = hd["yt"], hd["yp"], hd["res"], hd["ae"], hd["se"]
        blk_maes = np.array([float(np.mean(ae[bi])) for bi in blk_idx_list], dtype=np.float64)

        pt = _compute_metrics_from_idx(yt, yp, err, ae, se, blk_maes, np.arange(b_cnt, dtype=np.int64), blk_idx_list)

        rep_vals: dict[str, np.ndarray] = {m: np.empty(n_replicates, dtype=np.float64) for m in metric_names}
        for r in range(n_replicates):
            res_r = _compute_metrics_from_idx(yt, yp, err, ae, se, blk_maes, draws[r], blk_idx_list)
            for m in metric_names:
                rep_vals[m][r] = res_r[m]

        if save_private_draws:
            p_df = pd.DataFrame(rep_vals)
            p_df["cohort_id"] = cohort_id
            p_df["model_id"] = mid
            p_df["target_name"] = tgt
            p_df["replicate_idx"] = np.arange(n_replicates)
            private_records.append(p_df)

        for m in metric_names:
            arr = rep_vals[m]
            finite = np.isfinite(arr)
            n_val = int(finite.sum())
            n_undef = int(n_replicates - n_val)
            valid_arr = arr[finite]
            ci_lo = float(np.percentile(valid_arr, 2.5)) if n_val >= 2 else float("nan")
            ci_hi = float(np.percentile(valid_arr, 97.5)) if n_val >= 2 else float("nan")
            se_boot = float(np.std(valid_arr, ddof=1)) if n_val >= 2 else float("nan")
            rows.append(
                {
                    "cohort_id": cohort_id,
                    "model_id": mid,
                    "head_id": f"{mid}__{tgt}" if mid.startswith("S7_") else mid,
                    "target_name": tgt,
                    "metric": m,
                    "point_estimate": pt[m],
                    "ci_95_lower": ci_lo,
                    "ci_95_upper": ci_hi,
                    "bootstrap_se": se_boot,
                    "n_blocks": b_cnt,
                    "n_observations": n_obs,
                    "n_replicates_requested": n_replicates,
                    "n_valid_replicates": n_val,
                    "n_undefined_replicates": n_undef,
                    "seed": seed,
                }
            )

    if save_private_draws and private_records:
        out_p = PRIV_DIR / f"bootstrap_replicates_{cohort_id}.parquet"
        pd.concat(private_records, ignore_index=True).to_parquet(out_p, index=False)

    return pd.DataFrame(rows), draws, blk_idx_list, head_data, unique_blocks


def run_paired_comparisons_and_holm(
    cohort_id: str,
    comp_groups: dict[str, list[dict[str, Any]]],
    draws: np.ndarray,
    blk_idx_list: list[np.ndarray],
    head_data: dict[tuple[str, str], dict[str, np.ndarray]],
    *,
    n_perm: int = 10000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run paired comparisons using identical block draws + valid H0 block sign-flip permutation."""
    b_cnt = len(blk_idx_list)
    n_obs = sum(len(x) for x in blk_idx_list)
    n_rep = draws.shape[0]
    rng_perm = np.random.default_rng(seed)
    sign_flips = rng_perm.choice(np.array([-1.0, 1.0]), size=(n_perm, b_cnt))
    blk_lens = np.array([len(bi) for bi in blk_idx_list], dtype=np.float64)

    paired_rows: list[dict[str, Any]] = []
    private_paired_draws: list[pd.DataFrame] = []

    for fam_name, comps in comp_groups.items():
        for spec in comps:
            cid = spec["comp_id"]
            tgt = spec["target"]
            ma = spec["model_a"]
            mb = spec["model_b"]
            ha = head_data[(ma, tgt)]
            hb = head_data[(mb, tgt)]

            ae_a, ae_b = ha["ae"], hb["ae"]
            se_a, se_b = ha["se"], hb["se"]
            diff_ae = ae_a - ae_b  # negative favors model_a (challenger)
            diff_se = se_a - se_b

            obs_mae_a = float(np.mean(ae_a))
            obs_mae_b = float(np.mean(ae_b))
            obs_delta_mae = float(np.mean(diff_ae))
            pct_red_b_to_a = ((obs_mae_b - obs_mae_a) / obs_mae_b * 100.0) if obs_mae_b > 0 else float("nan")

            obs_rmse_a = float(math.sqrt(np.mean(se_a)))
            obs_rmse_b = float(math.sqrt(np.mean(se_b)))
            obs_delta_rmse = obs_rmse_a - obs_rmse_b
            obs_delta_mse = float(np.mean(diff_se))

            blk_sums_ae = np.array([float(np.sum(diff_ae[bi])) for bi in blk_idx_list], dtype=np.float64)
            blk_means_ae = np.array([float(np.mean(diff_ae[bi])) for bi in blk_idx_list], dtype=np.float64)
            blk_sums_se = np.array([float(np.sum(diff_se[bi])) for bi in blk_idx_list], dtype=np.float64)
            obs_bw_delta_mae = float(np.mean(blk_means_ae))

            # 1. Identical block-bootstrap draws across model A & B (1,000 reps)
            boot_dmae = np.empty(n_rep, dtype=np.float64)
            boot_drmse = np.empty(n_rep, dtype=np.float64)
            boot_dmse = np.empty(n_rep, dtype=np.float64)
            boot_bw_dmae = np.empty(n_rep, dtype=np.float64)
            boot_se_est = np.empty(n_rep, dtype=np.float64)
            for r in range(n_rep):
                d_r = draws[r]
                flat = np.concatenate([blk_idx_list[b] for b in d_r])
                boot_dmae[r] = float(np.mean(diff_ae[flat]))
                boot_dmse[r] = float(np.mean(diff_se[flat]))
                boot_drmse[r] = math.sqrt(float(np.mean(se_a[flat]))) - math.sqrt(float(np.mean(se_b[flat])))
                boot_bw_dmae[r] = float(np.mean(blk_means_ae[d_r]))
                # Exact Taylor-linearized ratio-of-sums cluster-robust SE within replicate
                m_r = float(np.sum(blk_lens[d_r]))
                resid_c = blk_sums_ae[d_r] - blk_lens[d_r] * boot_dmae[r]
                boot_se_est[r] = math.sqrt((b_cnt / max(b_cnt - 1, 1)) * float(np.sum(resid_c * resid_c))) / m_r

            private_paired_draws.append(
                pd.DataFrame(
                    {
                        "cohort_id": cohort_id,
                        "family": fam_name,
                        "comp_id": cid,
                        "target_name": tgt,
                        "model_a": ma,
                        "model_b": mb,
                        "replicate_idx": np.arange(n_rep),
                        "boot_delta_mae": boot_dmae,
                        "boot_delta_rmse": boot_drmse,
                        "boot_bw_delta_mae": boot_bw_dmae,
                    }
                )
            )

            ci_mae_lo, ci_mae_hi = [float(x) for x in np.percentile(boot_dmae, [2.5, 97.5])]
            ci_rmse_lo, ci_rmse_hi = [float(x) for x in np.percentile(boot_drmse, [2.5, 97.5])]
            ci_bw_lo, ci_bw_hi = [float(x) for x in np.percentile(boot_bw_dmae, [2.5, 97.5])]
            boot_se_delta = float(np.std(boot_dmae, ddof=1))

            # 2. Valid H0: Delta=0 Paired Block Sign-Flip Permutation Null Test (10,000 reps)
            perm_sw_stats = (sign_flips @ blk_sums_ae) / float(n_obs)
            p_perm_sw = (1.0 + float(np.sum(np.abs(perm_sw_stats) >= abs(obs_delta_mae)))) / (1.0 + n_perm)

            perm_bw_stats = np.mean(sign_flips * blk_means_ae[None, :], axis=1)
            p_perm_bw = (1.0 + float(np.sum(np.abs(perm_bw_stats) >= abs(obs_bw_delta_mae)))) / (1.0 + n_perm)

            perm_se_stats = (sign_flips @ blk_sums_se) / float(n_obs)
            p_perm_mse = (1.0 + float(np.sum(np.abs(perm_se_stats) >= abs(obs_delta_mse)))) / (1.0 + n_perm)

            # 3. Centered studentized cluster bootstrap test (Hall & Wilson valid null H0=0)
            obs_resid_c = blk_sums_ae - blk_lens * obs_delta_mae
            obs_cr_se = math.sqrt((b_cnt / max(b_cnt - 1, 1)) * float(np.sum(obs_resid_c * obs_resid_c))) / float(n_obs)
            t_obs = abs(obs_delta_mae) / max(obs_cr_se, 1e-12)
            t_null = np.abs(boot_dmae - obs_delta_mae) / np.maximum(boot_se_est, 1e-12)
            p_centered_boot = (1.0 + float(np.sum(t_null >= t_obs))) / (1.0 + n_rep)

            # 4. Block-level paired Wilcoxon signed-rank test across B blocks
            nonzero = np.abs(blk_means_ae) > 0
            if int(nonzero.sum()) >= 5:
                _, p_wilcox = stats.wilcoxon(blk_means_ae, zero_method="wilcox", alternative="two-sided")
                p_wilcox = float(p_wilcox)
            else:
                p_wilcox = float("nan")

            # 5. Legacy uncentered bootstrap tail (audit reference ONLY — not a centered null test)
            p_pos = (1.0 + float(np.sum(boot_dmae >= 0.0))) / (1.0 + n_rep)
            p_neg = (1.0 + float(np.sum(boot_dmae <= 0.0))) / (1.0 + n_rep)
            p_uncentered_ref = float(min(1.0, 2.0 * min(p_pos, p_neg)))

            paired_rows.append(
                {
                    "cohort_id": cohort_id,
                    "family_tier": fam_name,
                    "comp_id": cid,
                    "comparison_label": spec["label"],
                    "target_name": tgt,
                    "model_a_challenger": ma,
                    "model_b_reference": mb,
                    "direction_rule": "delta_mae = MAE(model_a) - MAE(model_b); negative favors model_a",
                    "n_samples": n_obs,
                    "n_blocks": b_cnt,
                    "mae_a": obs_mae_a,
                    "mae_b": obs_mae_b,
                    "observed_delta_mae_a_minus_b": obs_delta_mae,
                    "pct_error_reduction_b_to_a": pct_red_b_to_a,
                    "paired_ci_95_lower": ci_mae_lo,
                    "paired_ci_95_upper": ci_mae_hi,
                    "paired_ci_crosses_zero": bool(ci_mae_lo <= 0.0 <= ci_mae_hi),
                    "bootstrap_se_delta_mae": boot_se_delta,
                    "taylor_cr_se_delta_mae": obs_cr_se,
                    "rmse_a": obs_rmse_a,
                    "rmse_b": obs_rmse_b,
                    "observed_delta_rmse_a_minus_b": obs_delta_rmse,
                    "rmse_ci_95_lower": ci_rmse_lo,
                    "rmse_ci_95_upper": ci_rmse_hi,
                    "observed_bw_delta_mae": obs_bw_delta_mae,
                    "bw_ci_95_lower": ci_bw_lo,
                    "bw_ci_95_upper": ci_bw_hi,
                    "raw_p_block_signflip_perm": p_perm_sw,
                    "raw_p_bw_signflip_perm": p_perm_bw,
                    "raw_p_mse_signflip_perm": p_perm_mse,
                    "raw_p_centered_boot_studentized": p_centered_boot,
                    "raw_p_block_wilcoxon": p_wilcox,
                    "audit_only_legacy_uncentered_boot_p": p_uncentered_ref,
                    "perm_replicates": n_perm,
                    "boot_replicates": n_rep,
                    "favoring_observed": ma if obs_delta_mae < 0 else mb,
                }
            )

    paired_df = pd.DataFrame(paired_rows)

    # Strictly separated Holm-Bonferroni families + dual independent verification
    holm_records: list[dict[str, Any]] = []
    family_defs = [
        ("Primary_Pooled4", paired_df["family_tier"] == "primary_family"),
        ("Primary_PerTarget_pH", (paired_df["family_tier"] == "primary_family") & (paired_df["target_name"] == "ph_clean")),
        ("Primary_PerTarget_OC", (paired_df["family_tier"] == "primary_family") & (paired_df["target_name"] == "oc_pct_clean")),
        ("Secondary_Pooled4", paired_df["family_tier"] == "secondary_family"),
        ("Secondary_PerTarget_pH", (paired_df["family_tier"] == "secondary_family") & (paired_df["target_name"] == "ph_clean")),
        ("Secondary_PerTarget_OC", (paired_df["family_tier"] == "secondary_family") & (paired_df["target_name"] == "oc_pct_clean")),
        ("Exploratory_Separate5", paired_df["family_tier"] == "exploratory_family_strictly_separate"),
    ]
    for fam_lbl, mask in family_defs:
        sub = paired_df[mask].copy().reset_index(drop=True)
        if sub.empty:
            continue
        raw_p = sub["raw_p_block_signflip_perm"].tolist()
        adj_a, rej_a, thr_a = holm_bonferroni_primary(raw_p, alpha=0.05)
        adj_b = holm_bonferroni_independent_check(raw_p, alpha=0.05)
        for v1, v2 in zip(adj_a, adj_b):
            assert abs(v1 - v2) <= 1e-12, f"Holm mismatch on {fam_lbl}"

        adj_bw, rej_bw, _ = holm_bonferroni_primary(sub["raw_p_bw_signflip_perm"].tolist(), alpha=0.05)
        adj_cb, _, _ = holm_bonferroni_primary(sub["raw_p_centered_boot_studentized"].tolist(), alpha=0.05)
        adj_wil, _, _ = holm_bonferroni_primary([1.0 if math.isnan(x) else x for x in sub["raw_p_block_wilcoxon"].tolist()], alpha=0.05)

        ranks = np.argsort(np.argsort(raw_p, kind="mergesort")) + 1
        for i, row in sub.iterrows():
            sig = bool(rej_a[i])
            holm_records.append(
                {
                    "cohort_id": cohort_id,
                    "holm_family": fam_lbl,
                    "is_pre_registered": not fam_lbl.startswith("Exploratory"),
                    "comp_id": row["comp_id"],
                    "comparison_label": row["comparison_label"],
                    "target_name": row["target_name"],
                    "model_a": row["model_a_challenger"],
                    "model_b": row["model_b_reference"],
                    "delta_mae_a_minus_b": row["observed_delta_mae_a_minus_b"],
                    "ci_95_lower": row["paired_ci_95_lower"],
                    "ci_95_upper": row["paired_ci_95_upper"],
                    "raw_p_signflip": raw_p[i],
                    "rank_in_family": int(ranks[i]),
                    "holm_alpha_threshold": thr_a[i],
                    "holm_adjusted_p": adj_a[i],
                    "holm_dual_check_diff": abs(adj_a[i] - adj_b[i]),
                    "holm_adjusted_p_bw_perm": adj_bw[i],
                    "holm_reject_bw_perm": bool(rej_bw[i]),
                    "holm_adjusted_p_centered_boot": adj_cb[i],
                    "holm_adjusted_p_block_wilcoxon": adj_wil[i],
                    "reject_null_alpha_0_05": sig,
                    "decision_label": ("Statistically Significant (alpha=0.05)" if sig else "Statistically Inconclusive (Cannot Reject H0)"),
                }
            )

    hf = pd.DataFrame(holm_records)
    pooled_map = hf[hf["holm_family"].isin(["Primary_Pooled4", "Secondary_Pooled4", "Exploratory_Separate5"])].set_index("comp_id")
    paired_df["holm_adjusted_p_family"] = paired_df["comp_id"].map(pooled_map["holm_adjusted_p"])
    paired_df["holm_reject_family"] = paired_df["comp_id"].map(pooled_map["reject_null_alpha_0_05"])
    paired_df["statistical_decision"] = paired_df["comp_id"].map(pooled_map["decision_label"])

    pp_df = pd.concat(private_paired_draws, ignore_index=True)
    return paired_df, hf, pp_df


def compute_morans_i_exact(
    coords_m: np.ndarray,
    values: np.ndarray,
    spec: str,
    *,
    k: int = 6,
    band_m: float = 50000.0,
    n_perm: int = 999,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Spatial Moran's I in projected EPSG:7755 meters with explicit connectivity & permutation checks."""
    n = len(values)
    assert coords_m.shape == (n, 2)
    assert np.isfinite(coords_m).all() and np.isfinite(values).all()
    dmat = np.linalg.norm(coords_m[:, None, :] - coords_m[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    dup_coords = int(np.sum(dmat == 0.0)) // 2

    W = np.zeros((n, n), dtype=np.float64)
    if spec == "knn_sym_rowstd":
        nn = np.argsort(dmat, axis=1)[:, :k]
        rows = np.arange(n)[:, None]
        W[rows, nn] = 1.0
        W = 0.5 * (W + W.T)
    elif spec == "knn_invdist_km_raw":
        nn = np.argsort(dmat, axis=1)[:, :k]
        rows = np.arange(n)[:, None]
        dists_km = np.maximum(dmat[rows, nn] / 1000.0, 1.0)
        W[rows, nn] = 1.0 / dists_km
    elif spec == "band_invdist_rowstd":
        mask = (dmat <= band_m) & np.isfinite(dmat)
        W[mask] = 1.0 / np.maximum(dmat[mask] / 1000.0, 1.0)
    else:
        raise ValueError(f"Unknown Moran spec {spec}")

    assert float(np.max(np.abs(np.diag(W)))) == 0.0, "Self-neighbor edge present!"
    row_sums = W.sum(axis=1)
    n_isolated = int(np.sum(row_sums == 0.0))
    if spec in {"knn_sym_rowstd", "band_invdist_rowstd"}:
        rs_safe = np.where(row_sums > 0.0, row_sums, 1.0)
        W = W / rs_safe[:, None]

    adj = sp.csr_matrix(((W + W.T) > 0).astype(int))
    n_comp, _ = csgraph.connected_components(adj, directed=False)

    z = values - float(np.mean(values))
    denom = float(np.sum(z * z))
    s0 = float(np.sum(W))
    if denom <= 1e-15 or s0 <= 0.0:
        return {
            "n": n,
            "dup_coord_pairs": dup_coords,
            "n_isolated": n_isolated,
            "n_connected_components": int(n_comp),
            "s0": s0,
            "moran_i": float("nan"),
            "expected_i": float("nan"),
            "z_normal_approx": float("nan"),
            "perm_p_one_sided_pos": float("nan"),
            "perm_p_two_sided": float("nan"),
            "permutations": n_perm,
        }

    W_csr = sp.csr_matrix(W)
    moran_obs = (n / s0) * float(z @ (W_csr @ z)) / denom
    ei = -1.0 / (n - 1)

    s1 = 0.5 * float(np.sum((W + W.T) ** 2))
    s2 = float(np.sum((W.sum(axis=1) + W.sum(axis=0)) ** 2))
    var_n = ((n * ((n**2 - 3*n + 3)*s1 - n*s2 + 3*(s0**2))) / ((n - 1)*(n - 2)*(n - 3)*(s0**2))) - ei**2
    z_norm = (moran_obs - ei) / math.sqrt(max(var_n, 1e-15))

    rng = np.random.default_rng(seed)
    scale = (n / s0) / denom
    perm_i = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        zp = rng.permutation(z)
        perm_i[r] = scale * float(zp @ (W_csr @ zp))
    p_pos = (1.0 + float(np.sum(perm_i >= moran_obs))) / (1.0 + n_perm)
    p_two = (1.0 + float(np.sum(np.abs(perm_i - ei) >= abs(moran_obs - ei)))) / (1.0 + n_perm)
    return {
        "n": n,
        "dup_coord_pairs": dup_coords,
        "n_isolated": n_isolated,
        "n_connected_components": int(n_comp),
        "s0": s0,
        "moran_i": float(moran_obs),
        "expected_i": float(ei),
        "z_normal_approx": float(z_norm),
        "perm_p_one_sided_pos": float(p_pos),
        "perm_p_two_sided": float(p_two),
        "permutations": n_perm,
    }


def run_all_moran_analyses(rp: pd.DataFrame, elig: pd.DataFrame, heads: list[tuple[str, str]]) -> pd.DataFrame:
    tr = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:7755", always_xy=True)
    x_m, y_m = tr.transform(elig["longitude"].to_numpy(dtype=np.float64), elig["latitude"].to_numpy(dtype=np.float64))
    coord_df = pd.DataFrame({"sample_uid": elig["sample_uid"].astype(str), "x_m": x_m, "y_m": y_m})

    rows = []
    for cid, mcol in [("Cohort_A", "cohort_A_all_eligible"), ("Cohort_C", "cohort_C_geovalid_land")]:
        sub_c = rp[rp[mcol]].merge(coord_df, on="sample_uid", how="inner")
        for mid, tgt in heads:
            g = sub_c[(sub_c["model_id"] == mid) & (sub_c["target_name"] == tgt)].sort_values("sample_uid").reset_index(drop=True)
            coords_s = g[["x_m", "y_m"]].to_numpy(dtype=np.float64)
            res_s = g["residual_pred_minus_true"].to_numpy(dtype=np.float64)

            m_s6 = compute_morans_i_exact(coords_s, res_s, "knn_sym_rowstd", k=6, n_perm=999, seed=42)
            rows.append({"cohort_id": cid, "scale": "sample_level", "is_supplementary": False, "weights_spec": "EPSG:7755 symmetrized k=6 NN row-standardized", "model_id": mid, "target_name": tgt, **m_s6})

            m_s50 = compute_morans_i_exact(coords_s, res_s, "band_invdist_rowstd", band_m=50000.0, n_perm=999, seed=42)
            rows.append({"cohort_id": cid, "scale": "sample_level", "is_supplementary": True, "weights_spec": "EPSG:7755 50km distance-band inverse-distance row-std [Supplementary]", "model_id": mid, "target_name": tgt, **m_s50})

            blk = g.groupby("spatial_block_50km_id", sort=True, as_index=False).agg(x_m=("x_m", "mean"), y_m=("y_m", "mean"), res=("residual_pred_minus_true", "mean"))
            coords_b = blk[["x_m", "y_m"]].to_numpy(dtype=np.float64)
            res_b = blk["res"].to_numpy(dtype=np.float64)
            m_b6 = compute_morans_i_exact(coords_b, res_b, "knn_sym_rowstd", k=6, n_perm=999, seed=42)
            rows.append({"cohort_id": cid, "scale": "block_centroid_level", "is_supplementary": False, "weights_spec": "EPSG:7755 block-centroid symmetrized k=6 NN row-standardized", "model_id": mid, "target_name": tgt, **m_b6})

            m_b8 = compute_morans_i_exact(coords_b, res_b, "knn_invdist_km_raw", k=8, n_perm=999, seed=42)
            rows.append({"cohort_id": cid, "scale": "block_centroid_level", "is_supplementary": True, "weights_spec": "EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary]", "model_id": mid, "target_name": tgt, **m_b8})

    return pd.DataFrame(rows)


def run_block_influence_and_lobo(rp: pd.DataFrame, heads: list[tuple[str, str]]) -> pd.DataFrame:
    """Evaluate top-3 dominant block exclusions AND complete Leave-One-Block-Out (57 terrestrial blocks)."""
    sample_one = rp[(rp["model_id"] == "S7_M05") & (rp["target_name"] == "ph_clean") & rp["cohort_A_all_eligible"]]
    top3_vc = sample_one["spatial_block_50km_id"].value_counts().head(3)
    top_blocks = top3_vc.index.tolist()
    top_counts = top3_vc.tolist()
    assert top_counts == [189, 168, 114], f"Unexpected top-3 block counts: {list(zip(top_blocks, top_counts))}"
    assert sum(top_counts) == 471

    scenarios: list[tuple[str, str, pd.DataFrame]] = [
        ("Cohort_A_all", "NONE", rp[rp["cohort_A_all_eligible"]]),
        ("Cohort_C_land", "NONE", rp[rp["cohort_C_geovalid_land"]]),
        (f"Excl_Dom1_{top_blocks[0]}_n{top_counts[0]}", top_blocks[0], rp[rp["cohort_C_geovalid_land"] & (rp["spatial_block_50km_id"] != top_blocks[0])]),
        (f"Excl_Dom2_{top_blocks[1]}_n{top_counts[1]}", top_blocks[1], rp[rp["cohort_C_geovalid_land"] & (rp["spatial_block_50km_id"] != top_blocks[1])]),
        (f"Excl_Dom3_{top_blocks[2]}_n{top_counts[2]}", top_blocks[2], rp[rp["cohort_C_geovalid_land"] & (rp["spatial_block_50km_id"] != top_blocks[2])]),
        ("Excl_All_Top3_Rem475", ",".join(top_blocks), rp[rp["cohort_C_geovalid_land"] & (~rp["in_top3_dominant_block"])]),
    ]
    land_rp = rp[rp["cohort_C_geovalid_land"]]
    all_land_blocks = sorted(land_rp["spatial_block_50km_id"].unique().tolist())
    assert len(all_land_blocks) == 57

    ref_c = {}
    for mid, tgt in heads:
        g = land_rp[(land_rp["model_id"] == mid) & (land_rp["target_name"] == tgt)]
        ref_c[(mid, tgt)] = compute_metrics_primary(g["y_true"].to_numpy(), g["y_pred"].to_numpy())

    out_rows = []
    for reg_id, omitted, df_s in scenarios:
        temp = []
        for mid, tgt in heads:
            g = df_s[(df_s["model_id"] == mid) & (df_s["target_name"] == tgt)]
            m = compute_metrics_primary(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
            bw_mae = float(g.groupby("spatial_block_50km_id")["abs_error"].mean().mean())
            rf = ref_c[(mid, tgt)]
            temp.append(
                {
                    "analysis_type": "aggregate_exclusion",
                    "scenario_id": reg_id,
                    "omitted_block_id": omitted,
                    "omitted_n": int(946 - len(g)) if omitted != "NONE" else 0,
                    "model_id": mid,
                    "target_name": tgt,
                    "n_samples": len(g),
                    "n_blocks": int(g["spatial_block_50km_id"].nunique()),
                    **m,
                    "equal_block_weighted_mae": bw_mae,
                    "delta_mae_vs_cohort_c": m["mae"] - rf["mae"],
                    "delta_rmse_vs_cohort_c": m["rmse"] - rf["rmse"],
                    "delta_r2_vs_cohort_c": m["r2"] - rf["r2"],
                    "delta_bias_vs_cohort_c": m["mean_bias_pred_minus_true"] - rf["mean_bias_pred_minus_true"],
                }
            )
        tdf = pd.DataFrame(temp)
        tdf["rank_mae"] = tdf.groupby("target_name")["mae"].rank(method="min").astype(int)
        out_rows.extend(tdf.to_dict(orient="records"))

    for blk in all_land_blocks:
        df_s = land_rp[land_rp["spatial_block_50km_id"] != blk]
        blk_n = int(land_rp[(land_rp["spatial_block_50km_id"] == blk) & (land_rp["model_id"] == "S7_M05") & (land_rp["target_name"] == "ph_clean")].shape[0])
        temp = []
        for mid, tgt in heads:
            g = df_s[(df_s["model_id"] == mid) & (df_s["target_name"] == tgt)]
            m = compute_metrics_primary(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
            bw_mae = float(g.groupby("spatial_block_50km_id")["abs_error"].mean().mean())
            rf = ref_c[(mid, tgt)]
            temp.append(
                {
                    "analysis_type": "lobo_single_block",
                    "scenario_id": f"LOBO_{blk}",
                    "omitted_block_id": blk,
                    "omitted_n": blk_n,
                    "model_id": mid,
                    "target_name": tgt,
                    "n_samples": len(g),
                    "n_blocks": int(g["spatial_block_50km_id"].nunique()),
                    **m,
                    "equal_block_weighted_mae": bw_mae,
                    "delta_mae_vs_cohort_c": m["mae"] - rf["mae"],
                    "delta_rmse_vs_cohort_c": m["rmse"] - rf["rmse"],
                    "delta_r2_vs_cohort_c": m["r2"] - rf["r2"],
                    "delta_bias_vs_cohort_c": m["mean_bias_pred_minus_true"] - rf["mean_bias_pred_minus_true"],
                }
            )
        tdf = pd.DataFrame(temp)
        tdf["rank_mae"] = tdf.groupby("target_name")["mae"].rank(method="min").astype(int)
        out_rows.extend(tdf.to_dict(orient="records"))

    return pd.DataFrame(out_rows)


def run_subgroup_highoc_ood_temporal(rp: pd.DataFrame, ra: pd.DataFrame, s44: pd.DataFrame, heads: list[tuple[str, str]]) -> dict[str, Any]:
    """Run deep subgroup, High-OC, terrain/weather/OOD, modality, Ridge negative & paired temporal sensitivity analyses."""
    feat_cols = ["sample_uid", "ter_elevation_m", "ter_slope_deg", "ter_twi_mean", "wx_90d_precip_sum_mm", "wx_90d_temp_mean_c"]
    rp_f = rp.merge(s44[feat_cols], on="sample_uid", how="left")

    # Audit S1_ridge negative OC predictions without exposing GPS/UIDs
    ridge_neg = rp[(rp["model_id"] == "S1_ridge_oc_pct_clean") & (rp["target_name"] == "oc_pct_clean") & (rp["y_pred"] < 0.0)]
    ridge_neg_audit = {
        "count_total": int(len(ridge_neg)),
        "count_land": int(ridge_neg["cohort_C_geovalid_land"].sum()),
        "count_offshore": int(ridge_neg["is_offshore_ocean_point"].sum()),
        "count_ood_z_gt5": int(ridge_neg["ood_flag_z_gt5"].sum()),
        "min_pred_oc_pct": float(ridge_neg["y_pred"].min()) if len(ridge_neg) else None,
        "max_pred_oc_pct": float(ridge_neg["y_pred"].max()) if len(ridge_neg) else None,
        "mean_obs_oc_pct": float(ridge_neg["y_true"].mean()) if len(ridge_neg) else None,
        "preserved_unclipped": True,
    }
    atomic_write_rfc8259(TABLES_DIR / "ridge_negative_predictions_audit.json", ridge_neg_audit)

    # 1. Pre-registered Soil Category + Block Bootstrap CIs
    sub_specs = {
        "ph_clean": [
            ("pre_registered", "Acidic (<6.0)", lambda d: d["y_true"] < 6.0),
            ("pre_registered", "Mild Acidic (6.0-6.5)", lambda d: (d["y_true"] >= 6.0) & (d["y_true"] < 6.5)),
            ("pre_registered", "Neutral (6.5-7.5)", lambda d: (d["y_true"] >= 6.5) & (d["y_true"] <= 7.5)),
            ("pre_registered", "Alkaline (>7.5)", lambda d: d["y_true"] > 7.5),
            ("exploratory", "Acidic (<5.5) [Exploratory]", lambda d: d["y_true"] < 5.5),
            ("exploratory", "Alkaline (>8.0) [Exploratory]", lambda d: d["y_true"] > 8.0),
        ],
        "oc_pct_clean": [
            ("pre_registered", "Low (<0.40%)", lambda d: d["y_true"] < 0.40),
            ("pre_registered", "Medium (0.40-0.75%)", lambda d: (d["y_true"] >= 0.40) & (d["y_true"] <= 0.75)),
            ("pre_registered", "High (>0.75%)", lambda d: d["y_true"] > 0.75),
            ("exploratory", "High (>=1.00%) [Exploratory]", lambda d: d["y_true"] >= 1.00),
        ],
    }
    sub_ci_rows = []
    for tgt, s_list in sub_specs.items():
        t_heads = [(m, t) for m, t in heads if t == tgt]
        for reg_st, s_lbl, mfn in s_list:
            d_ref = rp_f[(rp_f["model_id"] == t_heads[0][0]) & (rp_f["target_name"] == tgt) & rp_f["cohort_A_all_eligible"]]
            uids_sub = set(d_ref.loc[mfn(d_ref), "sample_uid"].astype(str))
            sub_df = rp_f[(rp_f["target_name"] == tgt) & (rp_f["sample_uid"].isin(uids_sub))]
            n_blks = int(sub_df["spatial_block_50km_id"].nunique())
            ci_df, _, _, _, _ = run_spatial_block_bootstrap(f"Subgroup_{s_lbl}", sub_df, t_heads, n_replicates=1000, seed=42, save_private_draws=False)
            for mid, _ in t_heads:
                g = sub_df[sub_df["model_id"] == mid]
                m_pt = compute_metrics_primary(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
                med_signed_err = float(np.median(g["residual_pred_minus_true"]))
                c_mae = ci_df[(ci_df["model_id"] == mid) & (ci_df["metric"] == "mae")].iloc[0]
                c_bias = ci_df[(ci_df["model_id"] == mid) & (ci_df["metric"] == "mean_bias_pred_minus_true")].iloc[0]
                c_rat = ci_df[(ci_df["model_id"] == mid) & (ci_df["metric"] == "pred_obs_std_ratio")].iloc[0]
                sub_ci_rows.append(
                    {
                        "target_name": tgt,
                        "category_status": reg_st,
                        "subgroup": s_lbl,
                        "model_id": mid,
                        "n_samples": len(g),
                        "n_blocks": n_blks,
                        "mae": m_pt["mae"],
                        "mae_ci95_lo": c_mae["ci_95_lower"],
                        "mae_ci95_hi": c_mae["ci_95_upper"],
                        "rmse": m_pt["rmse"],
                        "r2": m_pt["r2"],
                        "mean_bias_pred_minus_true": m_pt["mean_bias_pred_minus_true"],
                        "bias_ci95_lo": c_bias["ci_95_lower"],
                        "bias_ci95_hi": c_bias["ci_95_upper"],
                        "median_signed_error": med_signed_err,
                        "mean_true": m_pt["mean_true"],
                        "mean_pred": m_pt["mean_pred"],
                        "pred_std": m_pt["pred_std"],
                        "obs_std": m_pt["obs_std"],
                        "pred_obs_std_ratio": m_pt["pred_obs_std_ratio"],
                        "ratio_ci95_lo": c_rat["ci_95_lower"],
                        "ratio_ci95_hi": c_rat["ci_95_upper"],
                    }
                )
    pd.DataFrame(sub_ci_rows).to_csv(TABLES_DIR / "soil_category_bootstrap_subgroups.csv", index=False)

    # 2. High OC (>0.75% Land) Context Variation Across Terrain, Weather, Missingness & OOD [Exploratory]
    d_base_c = rp_f[(rp_f["model_id"] == "S7_M05") & (rp_f["target_name"] == "oc_pct_clean") & rp_f["cohort_C_geovalid_land"]]
    hi_uids = set(d_base_c.loc[d_base_c["y_true"] > 0.75, "sample_uid"].astype(str))
    hi_masks = [
        ("High OC Overall (>0.75% Land)", lambda d: pd.Series(True, index=d.index)),
        ("Slope <2 deg [Exploratory]", lambda d: d["ter_slope_deg"] < 2.0),
        ("Slope 2-10 deg [Exploratory]", lambda d: (d["ter_slope_deg"] >= 2.0) & (d["ter_slope_deg"] <= 10.0)),
        ("Slope >10 deg [Exploratory]", lambda d: d["ter_slope_deg"] > 10.0),
        ("Elev <150 m [Exploratory]", lambda d: d["ter_elevation_m"] < 150.0),
        ("Elev 150-600 m [Exploratory]", lambda d: (d["ter_elevation_m"] >= 150.0) & (d["ter_elevation_m"] <= 600.0)),
        ("Elev >600 m [Exploratory]", lambda d: d["ter_elevation_m"] > 600.0),
        ("90d Precip <50 mm [Exploratory]", lambda d: d["wx_90d_precip_sum_mm"] < 50.0),
        ("90d Precip 50-200 mm [Exploratory]", lambda d: (d["wx_90d_precip_sum_mm"] >= 50.0) & (d["wx_90d_precip_sum_mm"] <= 200.0)),
        ("90d Precip >200 mm [Exploratory]", lambda d: d["wx_90d_precip_sum_mm"] > 200.0),
        ("Complete 5-Mod [Cohort B]", lambda d: d["cohort_B_complete_5mod"]),
        ("Missing >=1 Sat Modality", lambda d: ~d["cohort_B_complete_5mod"]),
        ("Extreme OOD (|z|>5)", lambda d: d["ood_flag_z_gt5"]),
        ("In Envelope (|z|<=5)", lambda d: ~d["ood_flag_z_gt5"]),
        ("Top-3 Blocks", lambda d: d["in_top3_dominant_block"]),
        ("Outside Top-3 Blocks", lambda d: ~d["in_top3_dominant_block"]),
    ]
    hi_ctx_rows = []
    oc_heads = [(m, t) for m, t in heads if t == "oc_pct_clean"]
    for c_lbl, mfn in hi_masks:
        for mid, _ in oc_heads:
            g = rp_f[(rp_f["model_id"] == mid) & (rp_f["target_name"] == "oc_pct_clean") & (rp_f["sample_uid"].isin(hi_uids))]
            g = g[mfn(g)]
            if g.empty:
                continue
            met = compute_metrics_primary(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
            hi_ctx_rows.append({"context_stratum": c_lbl, "model_id": mid, "n_samples": len(g), "n_blocks": int(g["spatial_block_50km_id"].nunique()), **met})
    pd.DataFrame(hi_ctx_rows).to_csv(TABLES_DIR / "high_oc_context_stratification.csv", index=False)

    # 3. Full Distribution Shift, Terrain/Weather, Modality & State Statistics
    land_strata = [
        ("All Eligible (Cohort A, 948)", rp_f[rp_f["cohort_A_all_eligible"]]),
        ("Valid Land (Cohort C, 946)", rp_f[rp_f["cohort_C_geovalid_land"]]),
        ("Complete 5-Mod (Cohort B, 919)", rp_f[rp_f["cohort_B_complete_5mod"]]),
        ("Complete Raw 126 Land (Cohort E, 873)", rp_f[rp_f["cohort_C_geovalid_land"] & rp_f["complete_126_predictors"]]),
        ("Incomplete Sat Land (n=27)", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["missing_modality_count"] > 0)]),
        ("OOD Any Range Exceedance Land (n=84)", rp_f[rp_f["cohort_C_geovalid_land"] & rp_f["ood_flag_any_exceedance"]]),
        ("OOD Within Range Land (n=862)", rp_f[rp_f["cohort_C_geovalid_land"] & (~rp_f["ood_flag_any_exceedance"])]),
        ("OOD Extreme |z|>5 Land (n=180)", rp_f[rp_f["cohort_C_geovalid_land"] & rp_f["ood_flag_z_gt5"]]),
        ("OOD |z|<=5 Land (n=766)", rp_f[rp_f["cohort_C_geovalid_land"] & (~rp_f["ood_flag_z_gt5"])]),
        ("Slope <2 deg [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["ter_slope_deg"] < 2.0)]),
        ("Slope 2-10 deg [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["ter_slope_deg"] >= 2.0) & (rp_f["ter_slope_deg"] <= 10.0)]),
        ("Slope >10 deg [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["ter_slope_deg"] > 10.0)]),
        ("Elev <150 m [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["ter_elevation_m"] < 150.0)]),
        ("Elev 150-600 m [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["ter_elevation_m"] >= 150.0) & (rp_f["ter_elevation_m"] <= 600.0)]),
        ("Elev >600 m [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["ter_elevation_m"] > 600.0)]),
        ("90d Temp <18C [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["wx_90d_temp_mean_c"] < 18.0)]),
        ("90d Temp 18-26C [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["wx_90d_temp_mean_c"] >= 18.0) & (rp_f["wx_90d_temp_mean_c"] <= 26.0)]),
        ("90d Temp >26C [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["wx_90d_temp_mean_c"] > 26.0)]),
        ("90d Precip <50mm [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["wx_90d_precip_sum_mm"] < 50.0)]),
        ("90d Precip 50-200mm [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["wx_90d_precip_sum_mm"] >= 50.0) & (rp_f["wx_90d_precip_sum_mm"] <= 200.0)]),
        ("90d Precip >200mm [Exploratory]", rp_f[rp_f["cohort_C_geovalid_land"] & (rp_f["wx_90d_precip_sum_mm"] > 200.0)]),
    ]
    shift_rows = []
    for s_lbl, df_sub in land_strata:
        for mid, tgt in heads:
            g = df_sub[(df_sub["model_id"] == mid) & (df_sub["target_name"] == tgt)]
            met = compute_metrics_primary(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
            shift_rows.append({"stratum": s_lbl, "model_id": mid, "target_name": tgt, "n_samples": len(g), "n_blocks": int(g["spatial_block_50km_id"].nunique()), **met})
    pd.DataFrame(shift_rows).to_csv(TABLES_DIR / "distribution_shift_and_environment_strata.csv", index=False)

    # 4. Strict Matched-Denominator Paired Temporal Sensitivity Statistics
    temp_rows = []
    ra_land = ra[ra["cohort_C_geovalid_land"]].copy()
    temp_pairs = [
        ("Cohort_C_946", lambda d: pd.Series(True, index=d.index), "primary_inclusive", "strict_shifted90_wx_pre_day0_sat", "Strict Shifted 90d Wx + Day0-Excl Seq (946 Land vs Primary)"),
        ("Cohort_C_946", lambda d: pd.Series(True, index=d.index), "primary_inclusive", "strict_truncated89_wx_pre_day0_sat", "Truncated 89d Wx + Day0-Excl Seq (946 Land vs Primary)"),
        ("Cohort_C_946", lambda d: pd.Series(True, index=d.index), "primary_inclusive", "sat_only_day0_excluded_inclusive_wx", "Sat-Seq Day0 Excluded Only (946 Land vs Primary)"),
        ("Cohort_C_946", lambda d: pd.Series(True, index=d.index), "strict_truncated89_wx_pre_day0_sat", "strict_shifted90_wx_pre_day0_sat", "Strict Shifted 90d vs Truncated 89d Wx (946 Land)"),
        ("NoDay0Sat_Land_634", lambda d: ~d["has_any_day0_sat"], "primary_inclusive", "strict_shifted90_wx_pre_day0_sat", "Strictly Pre-Day0 All-Predictor Matched Subset (n=634 vs Primary)"),
        ("HasDay0Sat_Land_312", lambda d: d["has_any_day0_sat"], "primary_inclusive", "strict_shifted90_wx_pre_day0_sat", "Day0 Spectral Retained Matched Subset (n=312 Wx90 vs Primary)"),
    ]
    for sub_id, mfn, sc_ref, sc_alt, desc in temp_pairs:
        base_sub = ra_land[mfn(ra_land)]
        for mid, tgt in heads:
            g_ref = base_sub[(base_sub["input_scenario"] == sc_ref) & (base_sub["model_id"] == mid) & (base_sub["target_name"] == tgt)].sort_values("sample_uid").reset_index(drop=True)
            g_alt = base_sub[(base_sub["input_scenario"] == sc_alt) & (base_sub["model_id"] == mid) & (base_sub["target_name"] == tgt)].sort_values("sample_uid").reset_index(drop=True)
            if g_alt.empty or g_ref.empty:
                continue
            assert g_ref["sample_uid"].tolist() == g_alt["sample_uid"].tolist()
            d_ae = g_alt["abs_error"].to_numpy() - g_ref["abs_error"].to_numpy()
            blks = g_ref["spatial_block_50km_id"].to_numpy()
            ub = np.unique(blks)
            bi = [np.where(blks == b)[0] for b in ub]
            b_sums = np.array([float(np.sum(d_ae[idx])) for idx in bi], dtype=np.float64)
            rng_t = np.random.default_rng(42)
            flips = rng_t.choice(np.array([-1.0, 1.0]), size=(5000, len(ub)))
            obs_d = float(np.mean(d_ae))
            p_perm = (1.0 + float(np.sum(np.abs((flips @ b_sums) / len(d_ae)) >= abs(obs_d)))) / 5001.0
            draws_t = rng_t.integers(0, len(ub), size=(1000, len(ub)))
            bd = np.array([float(np.mean(d_ae[np.concatenate([bi[b] for b in dr])])) for dr in draws_t])
            ci_lo, ci_hi = [float(x) for x in np.percentile(bd, [2.5, 97.5])]
            is_strict_all = (mid not in {"S4_opt_xgboost_ph_clean", "S1_ridge_oc_pct_clean"}) or (sub_id == "NoDay0Sat_Land_634")
            temp_rows.append(
                {
                    "subset_id": sub_id,
                    "description": desc,
                    "model_id": mid,
                    "target_name": tgt,
                    "scenario_ref": sc_ref,
                    "scenario_alt": sc_alt,
                    "all_predictors_strictly_pre_day0": is_strict_all,
                    "n_samples": len(g_ref),
                    "n_blocks": len(ub),
                    "mae_ref": float(np.mean(g_ref["abs_error"])),
                    "mae_alt": float(np.mean(g_alt["abs_error"])),
                    "delta_mae_alt_minus_ref": obs_d,
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                    "signflip_p_5000": p_perm,
                }
            )
    pd.DataFrame(temp_rows).to_csv(TABLES_DIR / "temporal_paired_sensitivity_stats.csv", index=False)

    return {
        "subgroup_rows": len(sub_ci_rows),
        "high_oc_context_rows": len(hi_ctx_rows),
        "shift_rows": len(shift_rows),
        "temporal_rows": len(temp_rows),
        "ridge_negative_audit": ridge_neg_audit,
    }


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    PRIV_DIR.mkdir(parents=True, exist_ok=True)

    t0 = datetime.now(timezone.utc)
    rp = pd.read_parquet(STEP4_DIR / "private/confirmatory_evaluated_residuals_primary.parquet")
    ra = pd.read_parquet(STEP4_DIR / "private/confirmatory_evaluated_residuals_all_scenarios.parquet")
    elig = pd.read_parquet(ROOT / "AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet").sort_values("sample_uid").reset_index(drop=True)
    s44 = pd.read_parquet(STEP2_DIR / "features/static/AGRIFUSION_CONFIRMATORY_STATIC_44.parquet").sort_values("sample_uid").reset_index(drop=True)
    exec_man = json.loads((ROOT / "AGRIFUSION_STATISTICAL_EXECUTION_MANIFEST.json").read_text(encoding="utf-8"))

    heads = [
        ("S4_opt_xgboost_ph_clean", "ph_clean"),
        ("S7_M05", "ph_clean"),
        ("S6_D01_ph_clean", "ph_clean"),
        ("S6_D05_moddrop15_ph_clean", "ph_clean"),
        ("S7_M03", "ph_clean"),
        ("S7_M05", "oc_pct_clean"),
        ("S6_D01_oc_pct_clean", "oc_pct_clean"),
        ("S7_M03", "oc_pct_clean"),
        ("S1_ridge_oc_pct_clean", "oc_pct_clean"),
        ("S5_A10_random_forest_oc_pct_clean", "oc_pct_clean"),
    ]

    # 1. Independently verify all Step 4 metrics
    repro = verify_step4_reproduction(rp)
    atomic_write_rfc8259(TABLES_DIR / "step4_metric_reproduction_check.json", repro)

    # 2. Spatial Block Bootstrap (1,000 registered across A, C, B, Out3)
    ci_parts = []
    paired_parts = []
    holm_parts = []
    pp_parts = []
    comp_groups = exec_man["pre_registered_comparisons"]

    for cid, mcol, save_priv in [
        ("Cohort_A", "cohort_A_all_eligible", True),
        ("Cohort_C", "cohort_C_geovalid_land", True),
        ("Cohort_B", "cohort_B_complete_5mod", False),
        ("Cohort_C_outside_top3_blocks", None, False),
    ]:
        if cid == "Cohort_C_outside_top3_blocks":
            sub_df = rp[rp["cohort_C_geovalid_land"] & (~rp["in_top3_dominant_block"])]
        else:
            sub_df = rp[rp[mcol]]
        ci_df, draws, blk_idx, hd, _ = run_spatial_block_bootstrap(cid, sub_df, heads, n_replicates=1000, seed=42, save_private_draws=save_priv)
        ci_parts.append(ci_df)
        p_df, h_df, pp_df = run_paired_comparisons_and_holm(cid, comp_groups, draws, blk_idx, hd, n_perm=10000, seed=42)
        paired_parts.append(p_df)
        holm_parts.append(h_df)
        if save_priv:
            pp_parts.append(pp_df)

    # Zero-imputation (873) & Incomplete Land (27) paired sensitivity comparisons
    land_rp = rp[rp["cohort_C_geovalid_land"]]
    for fid, c_list, filter_fn in [
        (
            "Cohort_F_ZeroImp_873",
            [spec for fam in comp_groups.values() for spec in fam if ("S4_opt" in spec["model_a"] or "S4_opt" in spec["model_b"] or "S1_ridge" in spec["model_a"] or "S1_ridge" in spec["model_b"])],
            lambda d: d["complete_126_predictors"],
        ),
        (
            "Cohort_F_Incomplete_Land_27",
            [
                {"comp_id": "EXPL_INC1", "target": "ph_clean", "model_a": "S7_M05", "model_b": "S7_M03", "label": "Exploratory Incomplete Land (n=27): S7 M05 vs S7 M03 (pH)"},
                {"comp_id": "EXPL_INC2", "target": "ph_clean", "model_a": "S6_D05_moddrop15_ph_clean", "model_b": "S7_M03", "label": "Exploratory Incomplete Land (n=27): S6 D05 ModDrop15 vs S7 M03 (pH)"},
                {"comp_id": "EXPL_INC3", "target": "oc_pct_clean", "model_a": "S7_M05", "model_b": "S7_M03", "label": "Exploratory Incomplete Land (n=27): S7 M05 vs S7 M03 (OC)"},
            ],
            lambda d: d["missing_modality_count"] > 0,
        ),
    ]:
        sub_f = land_rp[filter_fn(land_rp)]
        req_heads = sorted({(s["model_a"], s["target"]) for s in c_list} | {(s["model_b"], s["target"]) for s in c_list})
        _, draws_f, blk_f, hd_f, _ = run_spatial_block_bootstrap(fid, sub_f, req_heads, n_replicates=1000, seed=42, save_private_draws=False)
        pf_df, _, _ = run_paired_comparisons_and_holm(fid, {"exploratory_family_strictly_separate": c_list}, draws_f, blk_f, hd_f, n_perm=10000, seed=42)
        paired_parts.append(pf_df)

    all_ci_df = pd.concat(ci_parts, ignore_index=True)
    all_ci_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BOOTSTRAP_CONFIDENCE_INTERVALS.csv", index=False)
    all_ci_df.to_csv(TABLES_DIR / "AGRIFUSION_CONFIRMATORY_BOOTSTRAP_CONFIDENCE_INTERVALS.csv", index=False)

    all_paired_df = pd.concat(paired_parts, ignore_index=True)
    all_paired_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_PAIRED_COMPARISONS.csv", index=False)
    all_paired_df.to_csv(TABLES_DIR / "AGRIFUSION_CONFIRMATORY_PAIRED_COMPARISONS.csv", index=False)

    all_holm_df = pd.concat(holm_parts, ignore_index=True)
    all_holm_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_HOLM_ADJUSTED_RESULTS.csv", index=False)
    all_holm_df.to_csv(TABLES_DIR / "AGRIFUSION_CONFIRMATORY_HOLM_ADJUSTED_RESULTS.csv", index=False)

    pd.concat(pp_parts, ignore_index=True).to_parquet(PRIV_DIR / "paired_bootstrap_draws_private.parquet", index=False)

    # 3. 5,000-Replicate Bootstrap Stability Check [Sensitivity-Only] on Cohort A & C
    sens5k_a, _, _, _, _ = run_spatial_block_bootstrap("Cohort_A_5000_sensitivity", rp[rp["cohort_A_all_eligible"]], heads, n_replicates=5000, seed=42, save_private_draws=False)
    sens5k_c, _, _, _, _ = run_spatial_block_bootstrap("Cohort_C_5000_sensitivity", rp[rp["cohort_C_geovalid_land"]], heads, n_replicates=5000, seed=42, save_private_draws=False)
    pd.concat([sens5k_a, sens5k_c], ignore_index=True).to_csv(SENS_DIR / "bootstrap_5000_sensitivity.csv", index=False)

    # 4. Moran's I Spatial Autocorrelation
    moran_df = run_all_moran_analyses(rp, elig, heads)
    moran_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_MORANS_I_RESULTS.csv", index=False)
    moran_df.to_csv(TABLES_DIR / "AGRIFUSION_CONFIRMATORY_MORANS_I_RESULTS.csv", index=False)

    # 5. Dominant Geographical Block & 57-Block LOBO Influence
    blk_inf_df = run_block_influence_and_lobo(rp, heads)
    blk_inf_df.to_csv(ROOT / "AGRIFUSION_CONFIRMATORY_BLOCK_INFLUENCE.csv", index=False)
    blk_inf_df.to_csv(TABLES_DIR / "AGRIFUSION_CONFIRMATORY_BLOCK_INFLUENCE.csv", index=False)

    # 6. Subgroups, High OC, OOD, Modality & Temporal Sensitivity Stats
    extra_counts = run_subgroup_highoc_ood_temporal(rp, ra, s44, heads)

    # 7. Save compact Step 5 Summary JSON (strict RFC-8259)
    runtime_sec = (datetime.now(timezone.utc) - t0).total_seconds()
    p_a = all_holm_df[(all_holm_df["cohort_id"] == "Cohort_A") & (all_holm_df["holm_family"].isin(["Primary_Pooled4", "Secondary_Pooled4", "Exploratory_Separate5"]))]
    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": runtime_sec,
        "step4_reproduction_max_abs_diff": repro["max_abs_diff"],
        "cohort_a_holm_summary": p_a[["holm_family", "comp_id", "target_name", "delta_mae_a_minus_b", "ci_95_lower", "ci_95_upper", "raw_p_signflip", "holm_adjusted_p", "holm_adjusted_p_bw_perm", "holm_adjusted_p_block_wilcoxon", "reject_null_alpha_0_05"]].to_dict(orient="records"),
        "moran_primary_cohort_a": moran_df[(moran_df["cohort_id"] == "Cohort_A") & (~moran_df["is_supplementary"])][["scale", "model_id", "target_name", "moran_i", "expected_i", "perm_p_two_sided", "n_isolated", "n_connected_components"]].to_dict(orient="records"),
        "moran_primary_cohort_c": moran_df[(moran_df["cohort_id"] == "Cohort_C") & (~moran_df["is_supplementary"])][["scale", "model_id", "target_name", "moran_i", "expected_i", "perm_p_two_sided", "n_isolated", "n_connected_components"]].to_dict(orient="records"),
        "extra_table_counts": extra_counts,
    }
    atomic_write_rfc8259(TABLES_DIR / "step5_statistics_summary.json", summary)
    print(json.dumps({"step5_statistics_done": True, "runtime_seconds": round(runtime_sec, 2), "repro_diff": repro["max_abs_diff"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

