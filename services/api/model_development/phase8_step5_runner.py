"""Phase 8 Step 5 — Stages 5A-5F Offline Reliability, Shift, Stability, Disagreement & Calibration Runner.

STRICTLY:
- ZERO targets accessed (all target columns dropped immediately upon Parquet read).
- ZERO test (`n=1,500`) or confirmatory (`n=948`) access.
- ZERO retraining, parameter updates, calibration fitting on real data, or production serving.
- ZERO external API / GEE RPCs, ZERO Field 11/43 coordinate transmission, ZERO DB/Redis/UI/Docker edits.
- Wraps sealed `agrifusion_inference_engine` read-only via `agrifusion_reliability`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[3]
API_DIR = REPO_ROOT / "services" / "api"
for p in (str(REPO_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agrifusion_feature_adapter.contracts import load_frozen_feature_contract  # noqa: E402
from agrifusion_feature_adapter.sequence_builder import (  # noqa: E402
    SENSOR_CAPS,
    build_transformer_sequence_row,
    normalize_packed_sequences,
    pack_sequences,
    safe_json_list,
)
from agrifusion_feature_adapter.validators import validate_location  # noqa: E402
from agrifusion_inference_engine.engine import AgriFusionInferenceEngine  # noqa: E402
from agrifusion_inference_engine.executors import load_pytorch_handle, run_pytorch_inference, run_tabular_subprocess  # noqa: E402
from agrifusion_inference_engine.registry import build_inference_model_registry  # noqa: E402
from agrifusion_inference_engine.security import sha256_file  # noqa: E402
from agrifusion_reliability import CALIBRATION_FRAMEWORK_VERSION, RELIABILITY_CONTRACT_VERSION, RELIABILITY_VERSION  # noqa: E402
from agrifusion_reliability.assessor import AgriFusionReliabilityAssessor  # noqa: E402
from agrifusion_reliability.calibration_readiness import (  # noqa: E402
    compute_real_calibration_status,
    compute_required_calibration_sample_size,
    run_synthetic_conformal_self_test,
)
from agrifusion_reliability.contracts import DEFAULT_POLICY_RULES, build_reliability_contract, write_strict_json  # noqa: E402
from agrifusion_reliability.disagreement import TARGET_ACTIVE_MODELS, TARGET_RESEARCH_ONLY_REFS, summarize_batch_disagreement  # noqa: E402
from agrifusion_reliability.feature_readiness import assess_spatial_compatibility  # noqa: E402
from agrifusion_reliability.ood_diagnostics import compute_covariate_shift_table, evaluate_multimethod_ood  # noqa: E402
from agrifusion_reliability.reference_stats import TARGET_COLUMNS_DROP, build_temporal_train_baseline, build_train_reference_profile  # noqa: E402
from agrifusion_reliability.stability import (  # noqa: E402
    apply_numeric_noise_perturbation,
    drop_landsat_thermal_only,
    drop_sequence_modality,
    drop_tabular_modality,
    summarize_stability_deltas,
)

STEP3_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step3_output"
STEP4_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step4_output"
OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step5_output"
PRIV_DIR = OUT_DIR / "private"
LOGS_DIR = OUT_DIR / "logs"

SPLITS_DIR = API_DIR / "data" / "features" / "stage_10000_splits_v1.0.0"
TRAIN_PQ = SPLITS_DIR / "agrifusion_train_10000_v1.0.0.parquet"
VAL_PQ = SPLITS_DIR / "agrifusion_validation_10000_v1.0.0.parquet"
SEQ_PQ = SPLITS_DIR / "agrifusion_sequences_with_splits_10000_v1.0.0.parquet"


def _load_target_free_split(pq_path: Path, expected_split: str, expected_n: int) -> pd.DataFrame:
    df = pq.read_table(pq_path).to_pandas()
    df = df.drop(columns=[c for c in df.columns if c in TARGET_COLUMNS_DROP], errors="ignore").copy()
    assert len(df) == expected_n, f"Expected {expected_n} rows in {expected_split}, got {len(df)}"
    assert set(df["primary_split"].unique()) == {expected_split}, f"Unexpected split in {pq_path.name}"
    return df


def _select_dev_128_matching_step4(val_df: pd.DataFrame, val_seq_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str], list[tuple[float, float]]]:
    """Identical deterministic selection to Phase 8 Step 4 (ZERO targets, validation only)."""
    df = val_df.merge(
        val_seq_df[["sample_uid"] + [c for c in val_seq_df.columns if c not in val_df.columns]],
        on="sample_uid", how="inner", validate="one_to_one",
    )
    assert len(df) == 1500
    art_man = json.loads((REPO_ROOT / "AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    val0_uid = art_man["artifacts"][0]["reload_verification"]["val0_sample_uid"]

    df["s2_len"] = df["s2_temporal_seq_json"].map(lambda x: len(safe_json_list(x)))
    df["has_s1"] = df["mod_sentinel1_sar"].astype(bool)
    df["has_s2"] = df["mod_sentinel2_optical"].astype(bool)
    df["has_ls"] = df["mod_landsat_c2_l2"].astype(bool)
    df["miss_lst"] = df["ls_lst_c_usable"].isna()

    chosen_uids: list[str] = [val0_uid]
    used = {val0_uid}

    def _pick(mask: pd.Series, k: int) -> None:
        cands = df.loc[mask & (~df["sample_uid"].isin(used))].sort_values("sample_uid")
        if len(cands) == 0:
            return
        step = max(1, len(cands) // k)
        for u in cands.iloc[::step].head(k)["sample_uid"].tolist():
            if u not in used:
                used.add(u)
                chosen_uids.append(u)

    _pick(~df["has_s1"], 8)
    _pick(~df["has_s2"], 8)
    _pick(~df["has_ls"], 8)
    _pick(df["has_ls"] & df["miss_lst"], 8)
    _pick(df["s2_len"] > 32, 10)
    _pick((df["s2_len"] > 0) & (df["s2_len"] <= 2), 10)
    _pick(pd.to_numeric(df["s1_days_before_ref"], errors="coerce") > 30, 8)
    _pick(df["has_s1"] & df["has_s2"] & df["has_ls"], 128 - len(chosen_uids))

    sel = df.set_index("sample_uid").loc[chosen_uids].reset_index()
    assert len(sel) == 128
    ref_dates = sel["sample_date"].astype(str).str.slice(0, 10).tolist()
    locs = [(float(r["latitude"]), float(r["longitude"])) for _, r in sel.iterrows()]
    seq_recs = [
        {
            "reference_date": ref_dates[i],
            "sample_date": ref_dates[i],
            **build_transformer_sequence_row(
                reference_date=ref_dates[i],
                s1_seq_raw=sel.iloc[i]["s1_temporal_seq_json"],
                s2_seq_raw=sel.iloc[i]["s2_temporal_seq_json"],
                ls_seq_raw=sel.iloc[i]["ls_temporal_seq_json"],
                weather_available=bool(sel.iloc[i]["mod_weather_windows"]),
                terrain_available=bool(sel.iloc[i]["mod_terrain_dem"]),
            ),
        }
        for i in range(len(sel))
    ]
    return sel, seq_recs, ref_dates, locs


def _prep_torch_static(handle: dict[str, Any], df_in: pd.DataFrame, req_cols: list[str]) -> np.ndarray:
    prep = handle["prep"]
    base_prep = prep.base if handle["is_multitask"] else prep
    sub = df_in[req_cols].copy()
    for c in req_cols:
        if c == "ter_landform_class":
            sub[c] = sub[c].astype(object).where(sub[c].notna(), np.nan)
        else:
            sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float64)
    return np.asarray(base_prep.static_transformer.transform(sub), dtype=np.float32)


def _prep_torch_seq(handle: dict[str, Any], seq_recs: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    prep = handle["prep"]
    base_prep = prep.base if handle["is_multitask"] else prep
    packed = pack_sequences(seq_recs, caps=SENSOR_CAPS, enforce_cutoff_check=True)
    return normalize_packed_sequences(packed, handle["seq_sensors"], base_prep.seq_mean, base_prep.seq_std)


def main() -> None:
    t_start = time.perf_counter()
    for d in (OUT_DIR, PRIV_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    f_ctr = load_frozen_feature_contract()
    approved_126: list[str] = list(f_ctr["approved_predictors_126"])
    static_44: list[str] = list(f_ctr["approved_static_44"])
    modality_map: dict[str, str] = {f["feature_name"]: f["modality"] for f in f_ctr["features"]}

    reg = build_inference_model_registry(REPO_ROOT)
    pre_hashes = {
        m["model_id"]: {bf["path"]: sha256_file(REPO_ROOT / bf["path"]) for bf in m["bundle_files"]}
        for m in reg["models"]
    }

    # ── Stage 5A: Persist Versioned Contracts & Specs ──
    write_strict_json(OUT_DIR / "AGRIFUSION_RELIABILITY_CONTRACT_V1.json", build_reliability_contract())
    write_strict_json(OUT_DIR / "AGRIFUSION_RELIABILITY_POLICY_RULES.json", DEFAULT_POLICY_RULES)
    real_cal_status = compute_real_calibration_status()
    synth_conformal = run_synthetic_conformal_self_test(seed=2026)
    write_strict_json(
        OUT_DIR / "AGRIFUSION_CALIBRATION_READINESS_SPEC.json",
        {"real_calibration_status": real_cal_status, "synthetic_framework_self_test": synth_conformal},
    )
    write_strict_json(
        OUT_DIR / "AGRIFUSION_MODEL_RELIABILITY_PROFILES.json",
        {
            "contract_version": RELIABILITY_CONTRACT_VERSION,
            "model_count": len(reg["models"]),
            "models": {
                m["model_id"]: {
                    "tier": m["engineering_tier"],
                    "runtime_id": m["runtime_id"],
                    "targets": m["targets"],
                    "required_feature_count": m["required_feature_count"],
                    "required_temporal_sequences": m["required_temporal_sequences"],
                    "research_only": m["research_only"],
                    "calibration_status": real_cal_status["status"],
                }
                for m in reg["models"]
            },
        },
    )

    # ── Stage 5B: Build Train-Only Reference Profiles (ZERO Targets!) ──
    train_df = _load_target_free_split(TRAIN_PQ, "train", 7000)
    val_df = _load_target_free_split(VAL_PQ, "validation", 1500)
    seq_all = pq.read_table(SEQ_PQ).to_pandas().drop(columns=list(TARGET_COLUMNS_DROP), errors="ignore")
    train_seq_df = seq_all[seq_all["primary_split"] == "train"].copy()
    val_seq_df = seq_all[seq_all["primary_split"] == "validation"].copy()
    assert len(train_seq_df) == 7000 and len(val_seq_df) == 1500

    prof_126 = build_train_reference_profile(train_df, approved_126, modality_map, profile_id="train_ref_126_v1")
    prof_44 = build_train_reference_profile(train_df, static_44, modality_map, profile_id="train_ref_44_v1")
    temp_base = build_temporal_train_baseline(train_seq_df)
    train_stds = {
        c: float(prof_126["features"][c]["std"] or 0.0)
        for c in approved_126
        if prof_126["features"][c]["type"] == "numeric"
    }

    write_strict_json(LOGS_DIR / "train_reference_profiles_v1.json", {"profile_126": prof_126, "profile_44": prof_44, "temporal_baseline": temp_base})
    write_strict_json(
        OUT_DIR / "AGRIFUSION_TEMPORAL_TRAIN_BASELINE.json",
        temp_base,
    )

    # ── Stage 5C-1: Target-Free Covariate Shift Audit (train n=7,000 vs val n=1,500) ──
    shift_rows = compute_covariate_shift_table(train_df, val_df, approved_126, modality_map)
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(OUT_DIR / "AGRIFUSION_COVARIATE_SHIFT_AUDIT.csv", index=False)
    shift_counts = dict(Counter(shift_df["shift_level"]))
    mod_shift_summary = (
        shift_df.groupby("modality")
        .agg(
            n_features=("feature", "count"),
            mean_psi=("psi", "mean"),
            max_psi=("psi", "max"),
            max_ks=("ks_stat", "max"),
            max_smd=("smd", "max"),
            n_minor=("shift_level", lambda s: int((s == "MINOR").sum())),
            n_major=("shift_level", lambda s: int((s == "MAJOR").sum())),
        )
        .round(5)
        .reset_index()
    )
    mod_shift_summary.to_csv(OUT_DIR / "AGRIFUSION_MODALITY_SHIFT_SUMMARY.csv", index=False)

    # ── Stage 5C-2: Multi-Method OOD Audit Across ALL 1,500 Validation Rows (44 vs 126) ──
    ood_val_summary_rows = []
    for dim_lbl, cols, prof in (("126_full", approved_126, prof_126), ("44_static", static_44, prof_44)):
        flag_counter: Counter[str] = Counter()
        combo_counter: Counter[str] = Counter()
        any_ood = 0
        uni_only = 0
        mahal_cnt = 0
        pca_cnt = 0
        mahal_vals = []
        pca_vals = []
        outside_bbox = 0
        for i in range(len(val_df)):
            r_in = val_df.iloc[i]
            rd = {c: (None if pd.isna(r_in[c]) else r_in[c]) for c in cols}
            in_india = validate_location(float(r_in["latitude"]), float(r_in["longitude"]))["in_india_advisory_bbox"]
            if not in_india:
                outside_bbox += 1
            res = evaluate_multimethod_ood(rd, prof, in_india_bbox=in_india)
            mahal_vals.append(res["mahalanobis_dist"])
            pca_vals.append(res["pca_recon_error"])
            if res["mahalanobis_exceeds_p99"]:
                mahal_cnt += 1
            if res["pca_recon_exceeds_p99"]:
                pca_cnt += 1
            if res["is_ood_flagged"]:
                any_ood += 1
                combo_counter["+".join(sorted(res["flags"]))] += 1
            for fl in res["flags"]:
                flag_counter[fl] += 1
            if res["flags"] and set(res["flags"]).issubset({"OUT_OF_DISTRIBUTION_UNIVARIATE", "OUTSIDE_TRAIN_ENVELOPE", "EXCESSIVE_MISSINGNESS"}):
                uni_only += 1

        # Univariate legacy-compatible count (matches Step 3 addendum semantics!)
        legacy_set_count = sum(
            v for k, v in combo_counter.items()
            if any(tok in k for tok in ("OUT_OF_DISTRIBUTION_UNIVARIATE", "OUTSIDE_TRAIN_ENVELOPE", "EXCESSIVE_MISSINGNESS", "PHYSICAL_RANGE_VIOLATION", "UNSEEN_CATEGORY", "GEOGRAPHIC_EXTRAPOLATION"))
        )
        ood_val_summary_rows.append({
            "feature_scope": dim_lbl,
            "n_validation_rows": len(val_df),
            "any_multimethod_ood_count": any_ood,
            "any_multimethod_ood_pct": round(any_ood / len(val_df) * 100.0, 2),
            "legacy_univariate_union_count": legacy_set_count,
            "legacy_univariate_union_pct": round(legacy_set_count / len(val_df) * 100.0, 2),
            "univariate_z_gt5_count": int(flag_counter["OUT_OF_DISTRIBUTION_UNIVARIATE"]),
            "outside_train_envelope_count": int(flag_counter["OUTSIDE_TRAIN_ENVELOPE"]),
            "excessive_missing_ge50_count": int(flag_counter["EXCESSIVE_MISSINGNESS"]),
            "mahalanobis_gt_p99_count": mahal_cnt,
            "mahalanobis_gt_p99_pct": round(mahal_cnt / len(val_df) * 100.0, 2),
            "pca_recon_gt_p99_count": pca_cnt,
            "pca_recon_gt_p99_pct": round(pca_cnt / len(val_df) * 100.0, 2),
            "outside_india_bbox_count": outside_bbox,
            "mahalanobis_train_p99": prof["multivariate"]["mahalanobis_quantiles"]["p99"],
            "mahalanobis_val_p50": round(float(np.percentile(mahal_vals, 50)), 4),
            "mahalanobis_val_p95": round(float(np.percentile(mahal_vals, 95)), 4),
            "mahalanobis_val_max": round(float(np.max(mahal_vals)), 4),
            "pca_recon_train_p99": prof["multivariate"]["pca_recon_quantiles"]["p99"],
            "pca_recon_val_p50": round(float(np.percentile(pca_vals, 50)), 4),
            "pca_recon_val_p95": round(float(np.percentile(pca_vals, 95)), 4),
            "pca_recon_val_max": round(float(np.max(pca_vals)), 4),
            "top_flag_combo": combo_counter.most_common(1)[0][0] if combo_counter else "NONE",
            "top_flag_combo_count": combo_counter.most_common(1)[0][1] if combo_counter else 0,
        })
    ood_val_df = pd.DataFrame(ood_val_summary_rows)
    ood_val_df.to_csv(OUT_DIR / "AGRIFUSION_MULTIMETHOD_OOD_VALIDATION_1500.csv", index=False)

    # ── Stage 5C-3: Full Assessment on Authorized n=128 Dev Fixtures + Parity vs Step 4 ──
    sel_df, seq_recs, ref_dates, locs = _select_dev_128_matching_step4(val_df, val_seq_df)
    step4_priv_preds = pd.read_parquet(STEP4_OUT / "private" / "dev_128_predictions_private.parquet")
    ood_env_s2 = json.loads((REPO_ROOT / "services" / "api" / "model_development" / "phase8_step2_output" / "logs" / "ood_train_envelope_v1.json").read_text(encoding="utf-8"))
    engine = AgriFusionInferenceEngine(ood_envelope=ood_env_s2, max_cached_torch_models=1, repo_root=REPO_ROOT)
    assessor = AgriFusionReliabilityAssessor(
        profiles_by_dim={126: prof_126, 44: prof_44},
        modality_map=modality_map,
        engine=engine,
        repo_root=REPO_ROOT,
    )

    base_preds: dict[str, dict[str, np.ndarray]] = {}
    all_rel_records: list[dict[str, Any]] = []
    parity_vs_step4_max = 0.0
    tier_rows = []
    stab_rows = []
    dropout_rows = []
    flag_global_counts: Counter[str] = Counter()

    # Pre-build noise perturbations on full 126 columns (sliced per model!)
    noise_dfs = {
        "noise_1pct_std": apply_numeric_noise_perturbation(sel_df[approved_126], approved_126, modality_map, train_stds, sigma_frac=0.01, seed=42),
        "noise_2pct_std": apply_numeric_noise_perturbation(sel_df[approved_126], approved_126, modality_map, train_stds, sigma_frac=0.02, seed=43),
        "noise_5pct_std": apply_numeric_noise_perturbation(sel_df[approved_126], approved_126, modality_map, train_stds, sigma_frac=0.05, seed=44),
    }
    tab_drops = {
        "drop_sentinel1": drop_tabular_modality(sel_df[approved_126], approved_126, modality_map, "sentinel1"),
        "drop_sentinel2": drop_tabular_modality(sel_df[approved_126], approved_126, modality_map, "sentinel2"),
        "drop_landsat": drop_tabular_modality(sel_df[approved_126], approved_126, modality_map, "landsat"),
        "drop_landsat_thermal": drop_landsat_thermal_only(sel_df[approved_126], None)[0],
    }
    seq_drops = {
        "drop_s1_seq": drop_sequence_modality(seq_recs, "s1"),
        "drop_s2_seq": drop_sequence_modality(seq_recs, "s2"),
        "drop_ls_seq": drop_sequence_modality(seq_recs, "ls"),
        "drop_ls_thermal": drop_landsat_thermal_only(sel_df[static_44], seq_recs)[1],
    }

    for m in reg["models"]:
        mid = m["model_id"]
        rt = m["runtime_id"]
        req_cols = list(m["required_feature_names"])
        uses_seq = len(m["required_temporal_sequences"]) > 0
        df_in = sel_df[req_cols].copy()

        # Baseline assessment through isolated wrapper
        ar = assessor.assess_batch(
            model_id=mid, df_features=df_in, reference_dates=ref_dates,
            request_id_prefix=f"p8s5_{mid}", sequence_records=seq_recs if uses_seq else None,
            locations_lat_lon=locs, batch_size=64, n_threads=1,
        )
        base_preds[mid] = {t: np.asarray(ar["raw_predictions"][t], dtype=np.float64) for t in m["targets"]}
        all_rel_records.extend(ar["reliability_records"])

        # Exact parity check vs sealed Phase 8 Step 4 private predictions
        for t in m["targets"]:
            ref_s4 = step4_priv_preds[f"{mid}__{t}"].to_numpy(dtype=np.float64)
            diff_s4 = float(np.max(np.abs(base_preds[mid][t] - ref_s4)))
            parity_vs_step4_max = max(parity_vs_step4_max, diff_s4)
            assert diff_s4 <= 1e-6, f"Drift vs Step 4 for {mid}/{t}: {diff_s4}"

        # Per-head tier counts
        for t in m["targets"]:
            recs_t = [rc for rc in ar["reliability_records"] if rc["target_variable"] == t]
            tc = Counter(rc["reliability_tier"] for rc in recs_t)
            for rc in recs_t:
                for fl in rc["reliability_flags"]:
                    flag_global_counts[fl] += 1
            tier_rows.append({
                "model_id": mid, "target": t, "runtime_id": rt, "n": len(recs_t),
                "WITHHELD_UNRELIABLE": int(tc["WITHHELD_UNRELIABLE"]),
                "RESEARCH_ONLY_SUPPRESSED": int(tc["RESEARCH_ONLY_SUPPRESSED"]),
                "EXPERIMENTAL_LOW_RELIABILITY": int(tc["EXPERIMENTAL_LOW_RELIABILITY"]),
                "EXPERIMENTAL_CAUTION": int(tc["EXPERIMENTAL_CAUTION"]),
                "EXPERIMENTAL_ELIGIBLE": int(tc["EXPERIMENTAL_ELIGIBLE"]),
            })

        # Perturbation stability & modality dropout experiments
        if rt == "python311_tabular":
            # Batch ALL perturbations in ONE subprocess call per tabular model for speed!
            blocks: list[tuple[str, pd.DataFrame, str]] = []
            for p_name, p_df in noise_dfs.items():
                blocks.append((p_name, p_df[req_cols], "noise"))
            if len(req_cols) == 126:
                for d_name, d_df in tab_drops.items():
                    blocks.append((d_name, d_df[req_cols], "dropout"))
            stacked = pd.concat([b[1] for b in blocks], ignore_index=True)
            sub_res = run_tabular_subprocess(mid, stacked, batch_size=64, n_threads=1)
            t = m["targets"][0]
            all_p = np.asarray(sub_res["predictions"][t], dtype=np.float64)
            for bi, (name, _, kind) in enumerate(blocks):
                sl = all_p[bi * 128 : (bi + 1) * 128]
                st = summarize_stability_deltas(base_preds[mid][t], sl, target=t)
                row_o = {"model_id": mid, "target": t, "runtime_id": rt, "perturbation": name, **st}
                if kind == "noise":
                    stab_rows.append(row_o)
                else:
                    dropout_rows.append(row_o)
            if len(req_cols) == 44:
                for d_name in ("drop_sentinel1", "drop_sentinel2", "drop_landsat", "drop_landsat_thermal"):
                    dropout_rows.append({
                        "model_id": mid, "target": t, "runtime_id": rt, "perturbation": d_name,
                        "n_comparable": 0, "mean_abs_delta": None, "median_abs_delta": None,
                        "p95_abs_delta": None, "max_abs_delta": None, "signed_mean_delta": None,
                        "n_changed_gt_1e_6": 0, "n_bound_flips": 0,
                    })
        else:
            # PyTorch in-process with loaded frozen handle (eval + inference_mode + buffer hash check)
            handle = load_pytorch_handle(engine.registry, mid, repo_root=REPO_ROOT)
            seq_base_norm = _prep_torch_seq(handle, seq_recs) if uses_seq else None
            # Deterministic repeat check
            st_base = _prep_torch_static(handle, df_in, req_cols)
            rep_res = run_pytorch_inference(handle, st_base, seq_base_norm, batch_size=64, n_threads=1)
            for t in m["targets"]:
                assert float(np.max(np.abs(np.asarray(rep_res["predictions"][t]) - base_preds[mid][t]))) == 0.0

            for p_name, p_df in noise_dfs.items():
                st_p = _prep_torch_static(handle, p_df[req_cols], req_cols)
                p_res = run_pytorch_inference(handle, st_p, seq_base_norm, batch_size=64, n_threads=1)
                for t in m["targets"]:
                    st = summarize_stability_deltas(base_preds[mid][t], p_res["predictions"][t], target=t)
                    stab_rows.append({"model_id": mid, "target": t, "runtime_id": rt, "perturbation": p_name, **st})

            if uses_seq:
                for d_name, d_seqs in seq_drops.items():
                    seq_dn = _prep_torch_seq(handle, d_seqs)
                    d_res = run_pytorch_inference(handle, st_base, seq_dn, batch_size=64, n_threads=1)
                    for t in m["targets"]:
                        st = summarize_stability_deltas(base_preds[mid][t], d_res["predictions"][t], target=t)
                        dropout_rows.append({"model_id": mid, "target": t, "runtime_id": rt, "perturbation": d_name, **st})
            else:
                for t in m["targets"]:
                    for d_name in ("drop_sentinel1", "drop_sentinel2", "drop_landsat", "drop_landsat_thermal"):
                        dropout_rows.append({
                            "model_id": mid, "target": t, "runtime_id": rt, "perturbation": d_name,
                            "n_comparable": 0, "mean_abs_delta": None, "median_abs_delta": None,
                            "p95_abs_delta": None, "max_abs_delta": None, "signed_mean_delta": None,
                            "n_changed_gt_1e_6": 0, "n_bound_flips": 0,
                        })
            engine.release_all()

    pd.DataFrame(tier_rows).to_csv(OUT_DIR / "AGRIFUSION_RELIABILITY_TIER_SUMMARY.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(OUT_DIR / "AGRIFUSION_PERTURBATION_STABILITY.csv", index=False)
    pd.DataFrame(dropout_rows).to_csv(OUT_DIR / "AGRIFUSION_MODALITY_DROPOUT_SENSITIVITY.csv", index=False)

    # ── Stage 5C-4: Cross-Model Disagreement Diagnostics (Zero Ensembling!) ──
    ph_mat = {mid: base_preds[mid]["ph_clean"] for mid in TARGET_ACTIVE_MODELS["ph_clean"]}
    oc_mat_all = {mid: base_preds[mid]["oc_pct_clean"] for mid in (*TARGET_ACTIVE_MODELS["oc_pct_clean"], *TARGET_RESEARCH_ONLY_REFS["oc_pct_clean"])}
    dis_ph = summarize_batch_disagreement(ph_mat, target="ph_clean")
    dis_oc = summarize_batch_disagreement(oc_mat_all, target="oc_pct_clean")
    # Also quantify research-only OC deviation vs active median (diagnostic only!)
    oc_active_med = np.median(np.vstack([oc_mat_all[m] for m in TARGET_ACTIVE_MODELS["oc_pct_clean"]]), axis=0)
    oc_ref_gaps = {
        ref_m: {
            "mean_abs_gap_to_active_median": round(float(np.mean(np.abs(oc_mat_all[ref_m] - oc_active_med))), 6),
            "p95_abs_gap_to_active_median": round(float(np.percentile(np.abs(oc_mat_all[ref_m] - oc_active_med), 95)), 6),
            "max_abs_gap_to_active_median": round(float(np.max(np.abs(oc_mat_all[ref_m] - oc_active_med))), 6),
            "negative_pred_count": int((oc_mat_all[ref_m] < 0.0).sum()),
        }
        for ref_m in TARGET_RESEARCH_ONLY_REFS["oc_pct_clean"]
    }
    write_strict_json(
        OUT_DIR / "AGRIFUSION_CROSS_MODEL_DISAGREEMENT.json",
        {"ph_active_5": dis_ph, "oc_active_3": dis_oc, "oc_research_only_gaps": oc_ref_gaps},
    )
    dis_csv_rows = [
        {"target": "ph_clean", "pool": "active_5", "n_models": 5, "range_mean": dis_ph["range_mean"], "range_median": dis_ph["range_median"], "range_p90": dis_ph["range_p90"], "range_p95": dis_ph["range_p95"], "range_max": dis_ph["range_max"], "std_median": dis_ph["std_median"], "std_p95": dis_ph["std_p95"], "iqr_median": dis_ph["iqr_median"], "physical_bound_conflict_count": dis_ph["physical_bound_conflict_count"]},
        {"target": "oc_pct_clean", "pool": "active_3", "n_models": 3, "range_mean": dis_oc["range_mean"], "range_median": dis_oc["range_median"], "range_p90": dis_oc["range_p90"], "range_p95": dis_oc["range_p95"], "range_max": dis_oc["range_max"], "std_median": dis_oc["std_median"], "std_p95": dis_oc["std_p95"], "iqr_median": dis_oc["iqr_median"], "physical_bound_conflict_count": dis_oc["physical_bound_conflict_count"]},
    ]
    pd.DataFrame(dis_csv_rows).to_csv(OUT_DIR / "AGRIFUSION_CROSS_MODEL_DISAGREEMENT.csv", index=False)

    # ── Stage 5C-5: Non-Coordinate Spatial Compatibility Stress Test (Step 3 Aggregate Geometries) ──
    geom_df = pd.read_csv(STEP3_OUT / "AGRIFUSION_FIELD_GEOMETRY_METRICS.csv")
    spatial_stress_rows = []
    for _, gr in geom_df.iterrows():
        gd = gr.to_dict()
        for smode in ("centroid", "max_interior"):
            sc = assess_spatial_compatibility(gd, sampling_mode=smode)
            spatial_stress_rows.append({
                "field_alias": sc["field_alias"],
                "sampling_mode": sc["sampling_mode"],
                "area_ha_utm": sc["area_ha_utm"],
                "interior_hole_count": sc["interior_hole_count"],
                "effective_clearance_m": sc["effective_clearance_m"],
                "native_tirs_100m_px_equiv": sc["native_tirs_100m_px_equiv"],
                "tier": sc["tier"],
                "flags": "|".join(sc["flags"]) if sc["flags"] else "NONE",
            })
    pd.DataFrame(spatial_stress_rows).to_csv(OUT_DIR / "AGRIFUSION_SPATIAL_RELIABILITY_STRESS_TEST.csv", index=False)

    # ── Stage 5C-6: Prospective Calibration Sample-Size Power Table (Gate 10 / Gate 15) ──
    power_rows = []
    for cov in (0.80, 0.90, 0.95):
        for hw in (0.03, 0.05):
            for icc in (0.05, 0.15, 0.30):
                power_rows.append(
                    compute_required_calibration_sample_size(
                        target_coverage=cov, half_width_ci=hw, intraclass_corr_icc=icc, samples_per_block=5
                    )
                )
    pd.DataFrame(power_rows).to_csv(OUT_DIR / "AGRIFUSION_CALIBRATION_POWER_TABLE.csv", index=False)

    # ── Save Private Reliability Outputs (strictly excluded from sealed public checksums!) ──
    write_strict_json(PRIV_DIR / "dev_128_reliability_records_private.json", {"records": all_rel_records})

    # ── Post-Run SHA-256 Verification of ALL 8 Model Bundles ──
    post_hashes = {
        m["model_id"]: {bf["path"]: sha256_file(REPO_ROOT / bf["path"]) for bf in m["bundle_files"]}
        for m in reg["models"]
    }
    assert pre_hashes == post_hashes, "Model bundle SHA-256 mutated during Step 5!"

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reliability_version": RELIABILITY_VERSION,
        "reliability_contract_version": RELIABILITY_CONTRACT_VERSION,
        "calibration_framework_version": CALIBRATION_FRAMEWORK_VERSION,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "train_ref_rows": 7000,
        "validation_screened_rows": 1500,
        "dev_fixtures_assessed": 128,
        "total_head_decisions": len(all_rel_records),
        "parity_vs_step4_max_abs_diff": round(parity_vs_step4_max, 12),
        "covariate_shift_feature_counts": shift_counts,
        "ood_126_any_multimethod": int(ood_val_df.loc[ood_val_df["feature_scope"] == "126_full", "any_multimethod_ood_count"].iloc[0]),
        "ood_126_legacy_union": int(ood_val_df.loc[ood_val_df["feature_scope"] == "126_full", "legacy_univariate_union_count"].iloc[0]),
        "ood_44_any_multimethod": int(ood_val_df.loc[ood_val_df["feature_scope"] == "44_static", "any_multimethod_ood_count"].iloc[0]),
        "ood_44_mahal_gt_p99": int(ood_val_df.loc[ood_val_df["feature_scope"] == "44_static", "mahalanobis_gt_p99_count"].iloc[0]),
        "ood_126_mahal_gt_p99": int(ood_val_df.loc[ood_val_df["feature_scope"] == "126_full", "mahalanobis_gt_p99_count"].iloc[0]),
        "tier_totals": {
            col: int(pd.DataFrame(tier_rows)[col].sum())
            for col in ("WITHHELD_UNRELIABLE", "RESEARCH_ONLY_SUPPRESSED", "EXPERIMENTAL_LOW_RELIABILITY", "EXPERIMENTAL_CAUTION", "EXPERIMENTAL_ELIGIBLE")
        },
        "top_10_flags": dict(flag_global_counts.most_common(10)),
        "ph_disagreement_range_median": dis_ph["range_median"],
        "ph_disagreement_range_p95": dis_ph["range_p95"],
        "oc_disagreement_range_median": dis_oc["range_median"],
        "oc_disagreement_range_p95": dis_oc["range_p95"],
        "calibration_status": real_cal_status["status"],
        "synthetic_conformal_split_coverage": synth_conformal["split_eval"]["empirical_coverage"],
        "synthetic_conformal_block_coverage": synth_conformal["block_eval"]["empirical_coverage"],
        "post_run_model_hashes_unchanged": True,
        "targets_accessed": False,
        "test_or_confirmatory_accessed": False,
        "external_rpcs_performed": 0,
        "contains_raw_gps": False,
    }
    write_strict_json(LOGS_DIR / "phase8_step5_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
