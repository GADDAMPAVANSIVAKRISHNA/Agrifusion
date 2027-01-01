"""Phase 6 Step 5: Statistical comparison, missing-modality stress testing, and residual audits.

Computes from verified Phase 6 Step 5 validation/OOF predictions and Step 4 references:
- Paired 50 km EPSG:7755 spatial block-bootstrap AE & SE comparisons with Holm-Bonferroni correction.
- Controlled missing-modality stress test (masking complete inputs for A11 models vs native retrained A12..A16/A10 models).
- Regional, target-regime, complete-vs-partial, temporal-period, and Moran's I spatial residual analyses.
- Sequence metadata audit for Phase 6 Step 6 temporal DL recommendations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from model_development.ablation_schema import build_predictor_modality_catalog
from model_development.hyperopt_search import (
    APPROVED_TARGETS,
    FUSED_DEFAULT,
    MASTER_DEFAULT,
    ROOT,
    SCHEMA_DEFAULT,
    SEED,
    load_train_and_validation_partitions,
    transform_with_xgb_preprocessor,
)
from model_development.metrics import regression_metrics
from model_development.train_optimized_models import (
    _block_residual_moran_i,
    improvement_pct,
    spatial_block_bootstrap_diff,
)

STEP5_DIR = ROOT / "services/api/model_development/phase6_step5_output"


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = (m - rank) * float(p_val)
        running_max = max(running_max, min(1.0, scaled))
        adj[orig_idx] = running_max
    return adj


def spatial_block_bootstrap_with_pvalue(
    df_meta: pd.DataFrame,
    err_a: np.ndarray,
    err_b: np.ndarray,
    *,
    n_replicates: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute spatial block bootstrap summary plus two-sided empirical bootstrap p-value."""
    base = spatial_block_bootstrap_diff(df_meta, err_a, err_b, n_replicates=n_replicates, seed=seed)
    diff = np.asarray(err_a, dtype=float) - np.asarray(err_b, dtype=float)
    tmp = pd.DataFrame({"block": df_meta["spatial_block_50km_id"].values, "diff": diff})
    blocks = [grp["diff"].to_numpy() for _, grp in tmp.groupby("block")]
    n_blocks = len(blocks)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_replicates, dtype=float)
    for r in range(n_replicates):
        idxs = rng.integers(0, n_blocks, size=n_blocks)
        boot_means[r] = float(np.mean(np.concatenate([blocks[i] for i in idxs])))
    p_pos = (1.0 + float(np.sum(boot_means >= 0.0))) / (1.0 + n_replicates)
    p_neg = (1.0 + float(np.sum(boot_means <= 0.0))) / (1.0 + n_replicates)
    base["empirical_two_sided_p"] = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return base


def _load_val_preds(ckpt_df: pd.DataFrame) -> dict[tuple[str, str, str], pd.DataFrame]:
    cache: dict[tuple[str, str, str], pd.DataFrame] = {}
    for _, row in ckpt_df.iterrows():
        if row["status"] != "success":
            continue
        p = ROOT / str(row["val_pred_path"])
        cache[(str(row["experiment_id"]), str(row["target"]), str(row["algorithm"]))] = pq.read_table(p).to_pandas()
    return cache


def compute_all_paired_comparisons(
    ckpt_df: pd.DataFrame,
    val_meta_by_target: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute paired AE/SE block-bootstrap comparisons for key fusion and algorithm pairs."""
    preds_cache = _load_val_preds(ckpt_df)
    confirmatory_rows: list[dict[str, Any]] = []
    algo_pair_rows: list[dict[str, Any]] = []

    for target in APPROVED_TARGETS:
        vmeta = val_meta_by_target[target]
        for algo in ("random_forest", "xgboost"):
            sub = ckpt_df[(ckpt_df["target"] == target) & (ckpt_df["algorithm"] == algo) & (ckpt_df["status"] == "success")]
            single = sub[sub["experiment_id"].isin(["A01", "A02", "A03", "A04", "A05"])].sort_values("val_mae")
            best_single_id = str(single.iloc[0]["experiment_id"])
            reduced = sub[(sub["experiment_id"] != "A11") & (sub["duplicate_of"].isna() if "duplicate_of" in sub.columns else True)].sort_values("val_mae")
            reduced = sub[sub["experiment_id"] != "A11"].sort_values("val_mae")
            best_reduced_id = str(reduced.iloc[0]["experiment_id"])

            # Convention: A - B < 0 means A has lower error than B.
            # For LOMO comparisons: LOMO(A12..A16) - A11 -> positive means removing modality increased error.
            pairs: list[tuple[str, str, str, str]] = [
                ("full_vs_best_single", f"A11 vs {best_single_id}", "A11", best_single_id),
                ("full_vs_best_reduced", f"A11 vs {best_reduced_id}", "A11", best_reduced_id),
                ("full_vs_all_sat", "A11 vs A07 (All Sat)", "A11", "A07"),
                ("full_vs_env_only", "A11 vs A10 (Wx+Ter)", "A11", "A10"),
                ("lomo_minus_s1", "A12 (-S1) - A11", "A12", "A11"),
                ("lomo_minus_s2", "A13 (-S2) - A11", "A13", "A11"),
                ("lomo_minus_landsat", "A14 (-LS) - A11", "A14", "A11"),
                ("lomo_minus_weather", "A15 (-Wx) - A11", "A15", "A11"),
                ("lomo_minus_terrain", "A16 (-Ter) - A11", "A16", "A11"),
                ("best_reduced_vs_best_single", f"{best_reduced_id} vs {best_single_id}", best_reduced_id, best_single_id),
                ("sat_wx_vs_sat_only", "A08 (Sat+Wx) - A07 (Sat)", "A08", "A07"),
                ("sat_ter_vs_sat_only", "A09 (Sat+Ter) - A07 (Sat)", "A09", "A07"),
                ("all_sat_vs_env_only", "A07 (Sat) - A10 (Wx+Ter)", "A07", "A10"),
                ("optical_vs_s2_only", "A06 (S2+LS) - A02 (S2)", "A06", "A02"),
            ]
            seen_pair: set[tuple[str, str]] = set()
            family_start = len(confirmatory_rows)
            for tag, desc, exp_a, exp_b in pairs:
                if (exp_a, exp_b) in seen_pair or exp_a == exp_b:
                    continue
                seen_pair.add((exp_a, exp_b))
                fa = preds_cache[(exp_a, target, algo)]
                fb = preds_cache[(exp_b, target, algo)]
                assert list(fa["sample_uid"]) == vmeta["sample_uid"].astype(str).tolist()
                assert list(fb["sample_uid"]) == vmeta["sample_uid"].astype(str).tolist()
                y = fa["target_value"].to_numpy(dtype=float)
                ra = fa["predicted_value"].to_numpy(dtype=float) - y
                rb = fb["predicted_value"].to_numpy(dtype=float) - y
                ae_stat = spatial_block_bootstrap_with_pvalue(vmeta, np.abs(ra), np.abs(rb))
                se_stat = spatial_block_bootstrap_with_pvalue(vmeta, ra * ra, rb * rb)
                wins_a = int(np.sum(np.abs(ra) < np.abs(rb)))
                wins_b = int(np.sum(np.abs(rb) < np.abs(ra)))
                ties = int(len(y) - wins_a - wins_b)
                confirmatory_rows.append({
                    "target": target,
                    "algorithm": algo,
                    "comparison_tag": tag,
                    "comparison_label": desc,
                    "exp_a": exp_a,
                    "exp_b": exp_b,
                    "n_records": len(y),
                    "n_blocks": ae_stat["n_blocks"],
                    "wins_a_lower_ae": wins_a,
                    "wins_b_lower_ae": wins_b,
                    "ties": ties,
                    "ae_diff_a_minus_b": ae_stat["observed_mean_diff"],
                    "ae_ci90_low": ae_stat["p05"],
                    "ae_ci90_high": ae_stat["p95"],
                    "ae_ci95_low": ae_stat["p025"],
                    "ae_ci95_high": ae_stat["p975"],
                    "ae_crosses_zero_90": ae_stat["crosses_zero_90"],
                    "ae_crosses_zero_95": ae_stat["crosses_zero_95"],
                    "ae_raw_p": ae_stat["empirical_two_sided_p"],
                    "se_diff_a_minus_b": se_stat["observed_mean_diff"],
                    "se_ci95_low": se_stat["p025"],
                    "se_ci95_high": se_stat["p975"],
                    "se_crosses_zero_95": se_stat["crosses_zero_95"],
                })
            # Holm-Bonferroni correction within each target x algorithm family
            fam_p = [r["ae_raw_p"] for r in confirmatory_rows[family_start:]]
            adj_p = holm_bonferroni_adjust(fam_p)
            for idx_offset, ap in enumerate(adj_p):
                confirmatory_rows[family_start + idx_offset]["ae_holm_p"] = ap

        # Compare XGBoost vs Random Forest under every identical feature config A01..A16
        exp_ids = sorted(ckpt_df["experiment_id"].unique())
        xgb_vs_rf_start = len(algo_pair_rows)
        for eid in exp_ids:
            fx = preds_cache[(eid, target, "xgboost")]
            fr = preds_cache[(eid, target, "random_forest")]
            y = fx["target_value"].to_numpy(dtype=float)
            rx = fx["predicted_value"].to_numpy(dtype=float) - y
            rr = fr["predicted_value"].to_numpy(dtype=float) - y
            ae_stat = spatial_block_bootstrap_with_pvalue(vmeta, np.abs(rx), np.abs(rr))
            se_stat = spatial_block_bootstrap_with_pvalue(vmeta, rx * rx, rr * rr)
            algo_pair_rows.append({
                "target": target,
                "experiment_id": eid,
                "comparison_label": f"{eid}: XGBoost - Random Forest",
                "n_records": len(y),
                "n_blocks": ae_stat["n_blocks"],
                "xgb_mae": float(np.mean(np.abs(rx))),
                "rf_mae": float(np.mean(np.abs(rr))),
                "ae_diff_xgb_minus_rf": ae_stat["observed_mean_diff"],
                "ae_ci90_low": ae_stat["p05"],
                "ae_ci90_high": ae_stat["p95"],
                "ae_ci95_low": ae_stat["p025"],
                "ae_ci95_high": ae_stat["p975"],
                "ae_crosses_zero_95": ae_stat["crosses_zero_95"],
                "ae_raw_p": ae_stat["empirical_two_sided_p"],
                "se_diff_xgb_minus_rf": se_stat["observed_mean_diff"],
                "se_crosses_zero_95": se_stat["crosses_zero_95"],
            })
        fam_p2 = [r["ae_raw_p"] for r in algo_pair_rows[xgb_vs_rf_start:]]
        adj_p2 = holm_bonferroni_adjust(fam_p2)
        for idx_offset, ap in enumerate(adj_p2):
            algo_pair_rows[xgb_vs_rf_start + idx_offset]["ae_holm_p"] = ap

    return pd.DataFrame(confirmatory_rows), pd.DataFrame(algo_pair_rows)


def _apply_modality_mask(df: pd.DataFrame, mask_mods: set[str], catalog: dict[str, Any]) -> pd.DataFrame:
    """Create a masked copy simulating unavailable modality at inference without altering original frame."""
    out = df.copy()
    for col, meta in catalog.items():
        if meta.modality in mask_mods and col in out.columns:
            if meta.is_observation_count_indicator:
                out[col] = 0
            elif pd.api.types.is_numeric_dtype(out[col]):
                out[col] = np.nan
            else:
                out[col] = None
    return out


def run_missing_modality_stress_test(
    ckpt_df: pd.DataFrame,
    val_meta_by_target: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare naturally partial records and controlled masked complete-validation inference vs retrained models."""
    catalog = build_predictor_modality_catalog(SCHEMA_DEFAULT)
    approved = json.loads(SCHEMA_DEFAULT.read_text(encoding="utf-8"))["approved_predictors"]
    preds_cache = _load_val_preds(ckpt_df)

    # 1. Naturally missing subgroup breakdown across A11 and single/LOMO models
    natural_rows: list[dict[str, Any]] = []
    for target in APPROVED_TARGETS:
        vmeta = val_meta_by_target[target]
        subgroups = {
            "all_validation": np.ones(len(vmeta), dtype=bool),
            "complete_all_5": (vmeta["completeness_tier"] == "complete_all_5").to_numpy(),
            "partial_any": (vmeta["completeness_tier"] != "complete_all_5").to_numpy(),
            "missing_s1": (~vmeta["mod_sentinel1_sar"]).to_numpy(),
            "missing_s2": (~vmeta["mod_sentinel2_optical"]).to_numpy(),
            "missing_landsat": (~vmeta["mod_landsat_c2_l2"]).to_numpy(),
        }
        for eid in ("A01", "A02", "A03", "A07", "A10", "A11", "A12", "A13", "A14"):
            for algo in ("random_forest", "xgboost"):
                vp = preds_cache[(eid, target, algo)]
                y = vp["target_value"].to_numpy(dtype=float)
                yp = vp["predicted_value"].to_numpy(dtype=float)
                for sg_name, sg_mask in subgroups.items():
                    cnt = int(sg_mask.sum())
                    if cnt == 0:
                        continue
                    met = regression_metrics(y[sg_mask], yp[sg_mask])
                    natural_rows.append({
                        "target": target,
                        "experiment_id": eid,
                        "algorithm": algo,
                        "subgroup": sg_name,
                        "n_records": cnt,
                        "mae": met["mae"],
                        "rmse": met["rmse"],
                        "r2": met["r2"] if cnt >= 10 else None,
                        "mean_bias": met["mean_bias_pred_minus_true"],
                    })

    # 2. Controlled stress test: frozen A11 full-fusion models evaluated on 1,446 complete rows WITH masked inputs
    #    paired explicitly with retrained modality-excluded models on the EXACT SAME 1,446 complete rows.
    stress_scenarios: list[tuple[str, set[str], str | None]] = [
        ("baseline_unmasked", set(), "A11"),
        ("mask_sentinel1", {"sentinel1"}, "A12"),
        ("mask_sentinel2", {"sentinel2"}, "A13"),
        ("mask_landsat", {"landsat"}, "A14"),
        ("mask_optical_s2_plus_ls", {"sentinel2", "landsat"}, None),
        ("mask_all_satellites", {"sentinel1", "sentinel2", "landsat"}, "A10"),
        ("mask_weather", {"weather"}, "A15"),
        ("mask_terrain", {"terrain"}, "A16"),
    ]
    stress_rows: list[dict[str, Any]] = []
    art_manifest = json.loads((ROOT / "AGRIFUSION_OPTIMIZED_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    for target in APPROVED_TARGETS:
        _, val_df, _ = load_train_and_validation_partitions(target)
        vmeta = val_meta_by_target[target]
        comp_idx = (vmeta["completeness_tier"] == "complete_all_5").to_numpy()
        val_comp = val_df.loc[comp_idx].reset_index(drop=True)
        y_comp = val_comp[target].to_numpy(dtype=float)

        for algo in ("random_forest", "xgboost"):
            art = next(a for a in art_manifest["artifacts"] if a["target"] == target and a["algorithm"] == f"optimized_{algo}")
            model_path = ROOT / art["model_artifact_path"]
            prep_path = ROOT / art["preprocessor_artifact_path"]
            if algo == "random_forest":
                model_obj = joblib.load(model_path)
            else:
                model_obj = xgb.XGBRegressor()
                model_obj.load_model(model_path)
                prep_obj = joblib.load(prep_path)

            base_pred = None
            for scen_name, mask_mods, retrained_eid in stress_scenarios:
                masked_comp = _apply_modality_mask(val_comp, mask_mods, catalog)
                if algo == "random_forest":
                    y_pred = model_obj.predict(masked_comp[approved])
                else:
                    X_comp = transform_with_xgb_preprocessor(prep_obj, masked_comp)
                    y_pred = model_obj.predict(X_comp)
                if scen_name == "baseline_unmasked":
                    base_pred = np.asarray(y_pred, dtype=float)
                m_met = regression_metrics(y_comp, y_pred)

                retrained_mae = None
                retrained_rmse = None
                retrained_r2 = None
                if retrained_eid is not None:
                    ret_df = preds_cache[(retrained_eid, target, algo)]
                    y_ret = ret_df.loc[comp_idx, "predicted_value"].to_numpy(dtype=float)
                    r_met = regression_metrics(y_comp, y_ret)
                    retrained_mae = r_met["mae"]
                    retrained_rmse = r_met["rmse"]
                    retrained_r2 = r_met["r2"]

                stress_rows.append({
                    "target": target,
                    "algorithm": algo,
                    "scenario": scen_name,
                    "masked_modalities": ",".join(sorted(mask_mods)) or "none",
                    "complete_n": int(len(val_comp)),
                    "masked_full_fusion_mae": m_met["mae"],
                    "masked_full_fusion_rmse": m_met["rmse"],
                    "masked_full_fusion_r2": m_met["r2"],
                    "delta_mae_vs_unmasked": float(m_met["mae"] - regression_metrics(y_comp, base_pred)["mae"]),
                    "paired_retrained_exp": retrained_eid,
                    "retrained_complete_mae": retrained_mae,
                    "retrained_complete_rmse": retrained_rmse,
                    "retrained_complete_r2": retrained_r2,
                    "retrained_minus_masked_mae": (
                        float(retrained_mae - m_met["mae"]) if retrained_mae is not None else None
                    ),
                })
    return pd.DataFrame(natural_rows), pd.DataFrame(stress_rows)


def compute_regional_and_residual_analysis(
    ckpt_df: pd.DataFrame,
    val_meta_by_target: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Evaluate state, agroclimatic, regime, temporal period, and spatial autocorrelation residuals."""
    preds_cache = _load_val_preds(ckpt_df)
    key_exps = ["A01", "A02", "A03", "A04", "A05", "A07", "A08", "A09", "A10", "A11", "A12", "A13", "A14"]
    out: dict[str, Any] = {"moran_i": [], "regimes": [], "states": [], "agroclimatic": [], "periods": []}

    for target in APPROVED_TARGETS:
        vmeta = val_meta_by_target[target]
        for eid in key_exps:
            for algo in ("random_forest", "xgboost"):
                vp = preds_cache[(eid, target, algo)]
                merged = vp.merge(vmeta, on="sample_uid", how="left", validate="one_to_one")
                mi = _block_residual_moran_i(merged)
                out["moran_i"].append({
                    "target": target, "experiment_id": eid, "algorithm": algo,
                    "moran_i_50km_k8": mi,
                })

                # Target tail regimes
                y = merged["target_value"].to_numpy(dtype=float)
                p = merged["predicted_value"].to_numpy(dtype=float)
                if target == "ph_clean":
                    regimes = {
                        "acidic_lt_5.5": y < 5.5,
                        "neutral_5.5_to_8.0": (y >= 5.5) & (y <= 8.0),
                        "alkaline_gt_8.0": y > 8.0,
                    }
                else:
                    regimes = {
                        "low_oc_le_0.30": y <= 0.30,
                        "mid_oc_0.30_to_1.00": (y > 0.30) & (y < 1.00),
                        "high_oc_ge_1.00": y >= 1.00,
                    }
                for rname, rmask in regimes.items():
                    rm = regression_metrics(y[rmask], p[rmask])
                    out["regimes"].append({
                        "target": target, "experiment_id": eid, "algorithm": algo,
                        "regime": rname, "n": int(rmask.sum()),
                        "mae": rm["mae"], "rmse": rm["rmse"], "bias": rm["mean_bias_pred_minus_true"],
                    })

                # Agroclimatic regions
                for region, grp in merged.groupby("agroclimatic_region"):
                    if len(grp) < 5:
                        continue
                    gm = regression_metrics(grp["target_value"].to_numpy(dtype=float), grp["predicted_value"].to_numpy(dtype=float))
                    out["agroclimatic"].append({
                        "target": target, "experiment_id": eid, "algorithm": algo,
                        "region": str(region), "n": int(len(grp)), "mae": gm["mae"], "rmse": gm["rmse"], "bias": gm["mean_bias_pred_minus_true"],
                    })

                # State breakdown (for key benchmark configs to keep concise & informative)
                if eid in ("A02", "A04", "A05", "A07", "A08", "A10", "A11"):
                    for st, grp in merged.groupby("state_name"):
                        gm = regression_metrics(grp["target_value"].to_numpy(dtype=float), grp["predicted_value"].to_numpy(dtype=float))
                        out["states"].append({
                            "target": target, "experiment_id": eid, "algorithm": algo,
                            "state": str(st), "n": int(len(grp)), "small_n_caution": int(len(grp)) < 20,
                            "mae": gm["mae"], "rmse": gm["rmse"], "bias": gm["mean_bias_pred_minus_true"],
                        })

                # Temporal window/period analysis (post vs pre 2024-06-06 holdout cutoff)
                if "sample_date" in merged.columns and eid in ("A02", "A04", "A05", "A07", "A08", "A10", "A11"):
                    sd = merged["sample_date"].astype(str).str.slice(0, 10)
                    periods = {
                        "2023": sd < "2024-01-01",
                        "2024_pre_june6": (sd >= "2024-01-01") & (sd < "2024-06-06"),
                        "2024_ge_june6": sd >= "2024-06-06",
                    }
                    for pname, pmask in periods.items():
                        cnt = int(pmask.sum())
                        if cnt == 0:
                            continue
                        pm = regression_metrics(y[pmask], p[pmask])
                        out["periods"].append({
                            "target": target, "experiment_id": eid, "algorithm": algo,
                            "period": pname, "n": cnt, "mae": pm["mae"], "rmse": pm["rmse"], "bias": pm["mean_bias_pred_minus_true"],
                        })
    return out


def audit_sequence_readiness_for_step6() -> dict[str, Any]:
    """Audit real temporal sequence arrays across train+validation (8,500) ONLY for Step 6 planning."""
    seq_path = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/agrifusion_sequences_with_splits_10000_v1.0.0.parquet"
    seq = pq.read_table(seq_path).to_pandas()
    dev = seq.loc[seq["primary_split"].isin(["train", "validation"])].copy()
    if len(dev) != 8500 or "test" in set(dev["primary_split"]):
        raise AssertionError("Sequence audit must strictly exclude locked test split!")

    summary: dict[str, Any] = {
        "dev_rows_audited": int(len(dev)),
        "train_rows": int((dev["primary_split"] == "train").sum()),
        "validation_rows": int((dev["primary_split"] == "validation").sum()),
        "spatial_image_patches_available": int((dev["spatial_image_patches_available"] > 0).sum()),
        "weather_sequence_flag_available": int((dev["weather_sequence_available"] > 0).sum()),
        "terrain_static_flag_available": int((dev["terrain_static_available"] > 0).sum()),
        "modalities": {},
    }
    for mod in ("s1", "s2", "ls"):
        cnts = dev[f"{mod}_observation_count"].to_numpy(dtype=int)
        avail = int((dev[f"{mod}_availability_mask"] == 1).sum())
        non_empty = dev.loc[dev[f"{mod}_availability_mask"] == 1]
        intervals: list[int] = []
        max_offsets: list[int] = []
        channels: list[str] = []
        for idx, row in non_empty.iterrows():
            offs = sorted([o for o in json.loads(row[f"{mod}_time_offset_days_json"]) if o is not None])
            if offs:
                max_offsets.append(max(offs))
                for i in range(1, len(offs)):
                    intervals.append(offs[i] - offs[i - 1])
            if not channels:
                items = json.loads(row[f"{mod}_temporal_seq_json"])
                if items:
                    channels = [k for k in items[0].keys() if k != "date"]
        summary["modalities"][mod] = {
            "available_count": avail,
            "availability_pct": round(avail / len(dev) * 100.0, 2),
            "channels": channels,
            "channel_count": len(channels),
            "length_min": int(cnts.min()),
            "length_median": float(np.median(cnts)),
            "length_mean": round(float(cnts.mean()), 2),
            "length_p95": float(np.percentile(cnts, 95)),
            "length_max": int(cnts.max()),
            "median_inter_obs_days": float(np.median(intervals)) if intervals else None,
            "max_lookback_offset_days": int(max(max_offsets)) if max_offsets else None,
        }
    return summary


def load_dev_validation_metadata() -> dict[str, pd.DataFrame]:
    """Load exact validation metadata for analysis ONLY (excludes primary_split == 'test')."""
    cols = [
        "sample_uid", "latitude", "longitude", "state_name", "district_name",
        "agroclimatic_region", "sample_date", "sampling_season", "completeness_tier",
        "mod_sentinel1_sar", "mod_sentinel2_optical", "mod_landsat_c2_l2",
        "mod_weather_windows", "mod_terrain_dem",
    ]
    fused_meta = pq.read_table(FUSED_DEFAULT, columns=cols).to_pandas()
    out: dict[str, pd.DataFrame] = {}
    for target in APPROVED_TARGETS:
        _, va, _ = load_train_and_validation_partitions(target)
        keep = [c for c in ["sample_uid", "spatial_block_50km_id", "location_group_id"] if c in va.columns]
        merged = va[keep].merge(fused_meta, on="sample_uid", how="left", validate="one_to_one")
        out[target] = merged
    return out
