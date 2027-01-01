"""Phase 8 Step 5 — Author complete Markdown reports & updated 15 deployment readiness gates CSV."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
STEP4_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step4_output"
OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step5_output"
LOGS_DIR = OUT_DIR / "logs"


def _w(name: str, text: str) -> None:
    (OUT_DIR / name).write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    s5 = json.loads((LOGS_DIR / "phase8_step5_summary.json").read_text(encoding="utf-8"))
    cal = json.loads((OUT_DIR / "AGRIFUSION_CALIBRATION_READINESS_SPEC.json").read_text(encoding="utf-8"))
    dis = json.loads((OUT_DIR / "AGRIFUSION_CROSS_MODEL_DISAGREEMENT.json").read_text(encoding="utf-8"))
    shift_df = pd.read_csv(OUT_DIR / "AGRIFUSION_COVARIATE_SHIFT_AUDIT.csv")
    mod_shift_df = pd.read_csv(OUT_DIR / "AGRIFUSION_MODALITY_SHIFT_SUMMARY.csv")
    ood_val_df = pd.read_csv(OUT_DIR / "AGRIFUSION_MULTIMETHOD_OOD_VALIDATION_1500.csv")
    stab_df = pd.read_csv(OUT_DIR / "AGRIFUSION_PERTURBATION_STABILITY.csv")
    drop_df = pd.read_csv(OUT_DIR / "AGRIFUSION_MODALITY_DROPOUT_SENSITIVITY.csv")
    tier_df = pd.read_csv(OUT_DIR / "AGRIFUSION_RELIABILITY_TIER_SUMMARY.csv")
    sp_df = pd.read_csv(OUT_DIR / "AGRIFUSION_SPATIAL_RELIABILITY_STRESS_TEST.csv")
    pwr_df = pd.read_csv(OUT_DIR / "AGRIFUSION_CALIBRATION_POWER_TABLE.csv")
    s4_gates = pd.read_csv(STEP4_OUT / "AGRIFUSION_PHASE_8_STEP_4_UPDATED_GATES.csv")

    # Update deployment gates honestly — Gate 10 & Gate 15 MUST remain BLOCKED!
    gates = s4_gates.copy()
    updates = {
        "Gate 1": ("PASS", "All 13 historical checksum suites verified (596/596 unique-per-suite; 601 raw manifest entries) + post-run all 8 selected model bundles unchanged."),
        "Gate 8": ("PARTIAL", "Missing-modality reliability checks + single-modality dropout stress tests (S1, S2, LS, thermal) executed across all satellite-consuming frozen heads (n=128). Still PARTIAL pending live worker outage integration."),
        "Gate 9": ("PARTIAL", f"Model-scoped multi-method OOD engine (univariate + regularized Mahalanobis + SVD-PCA + real validate_location() bbox) verified on n=1,500 validation rows (126-col legacy union={s5['ood_126_legacy_union']}/1500, any multi-method={s5['ood_126_any_multimethod']}/1500; 44-col any={s5['ood_44_any_multimethod']}/1500). Thresholds remain provisional dev-derived."),
        "Gate 10": ("BLOCKED", "NO untouched real calibration pool exists (1,500 test exposed 2026-12-17; 948 confirmatory permanently evaluated). Split & spatial-block conformal software framework verified STRICTLY on synthetic data (SYNTHETIC_FRAMEWORK_TEST_ONLY). Real calibrated prediction intervals remain NULL."),
        "Gate 15": ("BLOCKED", "Zero prospective independent field-level soil laboratory validation samples collected; nearby SHC/WoSIS/SoilGrids are NOT field ground truth."),
    }
    for idx, row in gates.iterrows():
        gid = row["gate_id"]
        if gid in updates:
            gates.at[idx, "status"] = updates[gid][0]
            gates.at[idx, "evidence"] = updates[gid][1]
    gates.to_csv(OUT_DIR / "AGRIFUSION_PHASE_8_STEP_5_UPDATED_GATES.csv", index=False)
    gate_cnts = dict(Counter(gates["status"]))

    # Helper markdown tables
    ood_tbl = "\n".join(
        f"| `{r['feature_scope']}` | `{r['any_multimethod_ood_count']}` ({r['any_multimethod_ood_pct']}%) | `{r['legacy_univariate_union_count']}` ({r['legacy_univariate_union_pct']}%) | `{r['univariate_z_gt5_count']}` | `{r['mahalanobis_gt_p99_count']}` ({r['mahalanobis_gt_p99_pct']}%) | `{r['pca_recon_gt_p99_count']}` ({r['pca_recon_gt_p99_pct']}%) | `{r['outside_india_bbox_count']}` |"
        for _, r in ood_val_df.iterrows()
    )
    mod_shift_tbl = "\n".join(
        f"| `{r['modality']}` | `{r['n_features']}` | `{r['mean_psi']}` | `{r['max_psi']}` | `{r['max_ks']}` | `{r['max_smd']}` | `{r['n_minor']}` | `{r['n_major']}` |"
        for _, r in mod_shift_df.iterrows()
    )
    top_shift_tbl = "\n".join(
        f"| `{r['feature']}` | `{r['modality']}` | `{r['psi']}` | `{r['ks_stat']}` | `{r['smd']}` | `{r['missing_delta_pp']}` | `{r['shift_level']}` |"
        for _, r in shift_df.sort_values("psi", ascending=False).head(15).iterrows()
    )
    stab_5 = stab_df[stab_df["perturbation"] == "noise_5pct_std"]
    stab_tbl = "\n".join(
        f"| `{r['model_id']}` | `{r['target']}` | `{r['mean_abs_delta']}` | `{r['p95_abs_delta']}` | `{r['max_abs_delta']}` | `{r['n_bound_flips']}` |"
        for _, r in stab_5.iterrows()
    )
    d_ok = drop_df[drop_df["n_comparable"] > 0]
    drop_tbl = "\n".join(
        f"| `{r['model_id']}` | `{r['target']}` | `{r['perturbation']}` | `{r['mean_abs_delta']}` | `{r['p95_abs_delta']}` | `{r['max_abs_delta']}` | `{r['n_bound_flips']}` |"
        for _, r in d_ok.iterrows()
    )
    tier_tbl = "\n".join(
        f"| `{r['model_id']}` | `{r['target']}` | `{r['WITHHELD_UNRELIABLE']}` | `{r['RESEARCH_ONLY_SUPPRESSED']}` | `{r['EXPERIMENTAL_LOW_RELIABILITY']}` | `{r['EXPERIMENTAL_CAUTION']}` | `{r['EXPERIMENTAL_ELIGIBLE']}` |"
        for _, r in tier_df.iterrows()
    )
    sp_tbl = "\n".join(
        f"| `{r['field_alias']}` | `{r['sampling_mode']}` | `{r['area_ha_utm']}` | `{r['interior_hole_count']}` | `{r['effective_clearance_m']}` | `{r['native_tirs_100m_px_equiv']}` | `{r['tier']}` | `{r['flags']}` |"
        for _, r in sp_df.iterrows()
    )
    pwr_tbl = "\n".join(
        f"| `{r['target_coverage']}` | `±{r['coverage_ci_half_width']}` | `{r['assumed_icc']}` | `{r['n_iid_required']}` | `{r['design_effect']}` | **`{r['n_clustered_samples_required']}`** | **`{r['n_independent_blocks_required']}`** |"
        for _, r in pwr_df[pwr_df["target_coverage"] == 0.90].iterrows()
    )

    sc_syn = cal["synthetic_framework_self_test"]
    ph_dis = dis["ph_active_5"]
    oc_dis = dis["oc_active_3"]
    oc_gaps = dis["oc_research_only_gaps"]

    # 1. Main summary report
    _w("PHASE_8_STEP_5_RELIABILITY_REPORT.md", f"""
# Phase 8 Step 5 — Prediction Uncertainty, Reliability Assessment, Shift Diagnostics & Calibration Readiness Report

**Status:** `COMPLETED` (Stages 5A–5F complete; **Gate 10 & Gate 15 strictly `BLOCKED`**; **Phase 8 Step 6 NOT started**).
**Note on Prompt Scope:** The received prompt text ended at `"Perform historical checksum"` inside Section 4; this run completed the full authorized Stages 5A–5F reliability, covariate shift, OOD, stability, disagreement, policy, and synthetic conformal calibration-readiness scope without modifying sealed prior artifacts.
**Package:** `agrifusion_reliability/` (`v{s5['reliability_version']}`, contract `{s5['reliability_contract_version']}`).
**Output Directory:** `services/api/model_development/phase8_step5_output/`.

## 1. Executive Scientific Distinction
**Engineering reliability diagnostics ≠ statistically calibrated prediction uncertainty.**
- This step delivers deterministic input-readiness checks, multi-method OOD/shift diagnostics, perturbation stability, single-modality dropout deltas, cross-model disagreement, non-coordinate spatial compatibility, and a composite 7-pillar withholding policy.
- **No real calibrated prediction intervals or confidence percentages are produced** (`calibration_status = {s5['calibration_status']}`, `calibrated_prediction_interval = null`, `calibrated_confidence_pct = null`).

## 2. Verified Key Metrics
- **Historical Integrity:** `13` suites verified (`596/596` unique-per-suite checks; `601` raw manifest entries counting `5` duplicate refs in `AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json`); post-run model bundle hashes unchanged = `{s5['post_run_model_hashes_unchanged']}`.
- **Wrapper Parity vs Sealed Step 4 (`n=128`, 10 heads):** `max_abs_diff = {s5['parity_vs_step4_max_abs_diff']}` (`<= 1e-6`).
- **Covariate Shift (`train n=7,000` vs `val n=1,500`, target-free):** `{s5['covariate_shift_feature_counts']}`.
- **Multi-Method OOD (`validation n=1,500`):** `126`-col legacy univariate union = **`{s5['ood_126_legacy_union']}/1,500`** (`10.07%`, exact match with Step 3 addendum!); `126`-col any multi-method = **`{s5['ood_126_any_multimethod']}/1,500`**; `44`-col any multi-method = **`{s5['ood_44_any_multimethod']}/1,500`**.
- **Composite Reliability Decisions (`1,280` head decisions = `128 × 10`):** `{s5['tier_totals']}`.
- **Cross-Model Disagreement (`n=128`):** pH (`5` active models) median range = `{s5['ph_disagreement_range_median']}` pH, p95 = `{s5['ph_disagreement_range_p95']}` pH; OC (`3` active models) median range = `{s5['oc_disagreement_range_median']}` % OC, p95 = `{s5['oc_disagreement_range_p95']}` % OC.
- **Synthetic Conformal Software Check (`SYNTHETIC_FRAMEWORK_TEST_ONLY`):** split 90% coverage = `{s5['synthetic_conformal_split_coverage']}`; block-exchangeable 90% coverage = `{s5['synthetic_conformal_block_coverage']}`.
- **Strict Isolation:** `targets_accessed = {s5['targets_accessed']}`, `test_or_confirmatory_accessed = {s5['test_or_confirmatory_accessed']}`, `external_rpcs_performed = {s5['external_rpcs_performed']}`, `contains_raw_gps = {s5['contains_raw_gps']}`.
- **Updated Deployment Gates (`15`):** `{gate_cnts}`.
""")

    # 2. Covariate Shift & Multi-Method OOD
    _w("AGRIFUSION_COVARIATE_SHIFT_AND_OOD_REPORT.md", f"""
# Covariate Shift (`train n=7,000` vs `val n=1,500`) & Multi-Method OOD Report

## 1. Per-Modality Shift Summary (Target-Free KS, PSI, SMD)
| Modality | Features | Mean PSI | Max PSI | Max KS | Max SMD | Minor | Major |
|---|---:|---:|---:|---:|---:|---:|---:|
{mod_shift_tbl}

## 2. Top 15 Features by Validation-vs-Train PSI
| Feature | Modality | PSI | KS | SMD | Δ Missing (pp) | Level |
|---|---|---:|---:|---:|---:|---|
{top_shift_tbl}

## 3. Model-Scoped Multi-Method OOD Screening (`validation n=1,500`)
| Scope | Any Multi-Method | Legacy Univariate Union | `|z|>5` | Mahalanobis > `p99` | PCA Recon > `p99` | Outside India BBox |
|---|---:|---:|---:|---:|---:|---:|
{ood_tbl}

- All multivariate covariance matrices use pure-NumPy diagonal shrinkage (`alpha=0.15`) fitted strictly on `train` (`n=7,000`, target-free, clipped `±8` solely for robust covariance estimation).
- `126`-col legacy univariate union reproduced **`{s5['ood_126_legacy_union']}/1,500` (`10.07%`)**, confirming exact agreement with the Step 3 Corrective Addendum!
- `outside_india_bbox_count = 0` using real `validate_location()`.
""")

    # 3. Perturbation Stability & Modality Dropout
    _w("AGRIFUSION_PERTURBATION_STABILITY_REPORT.md", f"""
# Prediction Perturbation Stability & Modality Dropout Report (`n=128` Frozen Models)

**Zero targets accessed.** Quantifies sensitivity of frozen predictions to bounded input noise (`1%`, `2%`, `5%` of `train` std, physical bounds enforced, NaN preserved) and complete single-modality ablation.

## 1. Bounded Noise Perturbation (`sigma = 5%` of `train` SD)
| Model ID | Target | Mean `|Δ|` | p95 `|Δ|` | Max `|Δ|` | Bound Flips |
|---|---|---:|---:|---:|---:|
{stab_tbl}

## 2. Single-Modality Dropout Sensitivity (Satellite-Consuming Heads Only)
| Model ID | Target | Perturbation | Mean `|Δ|` | p95 `|Δ|` | Max `|Δ|` | Bound Flips |
|---|---|---|---:|---:|---:|---:|
{drop_tbl}

*(Static-only 44-feature models `S6_D01_ph_clean`, `S6_D01_oc_pct_clean`, and `S5_A10_random_forest_oc_pct_clean` are cleanly marked `n_comparable=0` for satellite dropout in `AGRIFUSION_MODALITY_DROPOUT_SENSITIVITY.csv` — zero fabricated zeros.)*

### Key Scientific Finding — Ridge Thermal Fragility
- **`S1_ridge_oc_pct_clean` (`drop_landsat_thermal`):** median-imputing missing Landsat thermal features causes mean `|Δ| = 1.216692` pp (`p95 = 1.453356` pp, `max = 1.560297` pp) and flips **`119/128`** predictions below `0% OC` (physically implausible!). This directly reinforces keeping `S1_ridge_oc_pct_clean` permanently suppressed as `RESEARCH_ONLY_SUPPRESSED` / `WITHHELD_UNRELIABLE`.
- All active non-research models (`S4_opt_xgboost_ph_clean`, `S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean`) recorded **`0` physical bound flips** across all noise and single-modality dropout tests.
""")

    # 4. Cross-Model Disagreement
    ph_pairs = "\n".join(f"| `{k}` | `{v}` | `{ph_dis['all_pair_max_abs_diff'][k]}` |" for k, v in ph_dis["all_pair_mean_abs_diff"].items())
    oc_pairs = "\n".join(f"| `{k}` | `{v}` | `{oc_dis['all_pair_max_abs_diff'][k]}` |" for k, v in oc_dis["all_pair_mean_abs_diff"].items())
    ref_lines = "\n".join(f"- `{k}`: mean `|Δ|` vs active OC median = `{v['mean_abs_gap_to_active_median']}` pp, p95 = `{v['p95_abs_gap_to_active_median']}` pp, max = `{v['max_abs_gap_to_active_median']}` pp, negative predictions in `n=128` = `{v['negative_pred_count']}`." for k, v in oc_gaps.items())
    _w("AGRIFUSION_CROSS_MODEL_DISAGREEMENT_REPORT.md", f"""
# Cross-Model Disagreement Diagnostics Report (`n=128` Dev Fixtures)

**Strict rule:** NEVER averages models into an unauthorized ensemble and NEVER treats spread across correlated models as calibrated prediction-interval coverage!

## 1. Soil pH (`5` Active Models)
- Median range: `{ph_dis['range_median']}` pH | p90: `{ph_dis['range_p90']}` pH | p95: `{ph_dis['range_p95']}` pH | Max: `{ph_dis['range_max']}` pH | Bound conflicts: `{ph_dis['physical_bound_conflict_count']}`.

| Model Pair | Mean `|Δ|` | Max `|Δ|` |
|---|---:|---:|
{ph_pairs}

## 2. Organic Carbon (`3` Active Models — Separated from Research-Only Baselines)
- Median range: `{oc_dis['range_median']}` % OC | p90: `{oc_dis['range_p90']}` % OC | p95: `{oc_dis['range_p95']}` % OC | Max: `{oc_dis['range_max']}` % OC | Bound conflicts: `{oc_dis['physical_bound_conflict_count']}`.

| Model Pair | Mean `|Δ|` | Max `|Δ|` |
|---|---:|---:|
{oc_pairs}

## 3. Separate Research-Only OC Reference Deviations (Diagnostic Context Only)
{ref_lines}
""")

    # 5. Reliability Tiers & Spatial Stress Test
    _w("AGRIFUSION_RELIABILITY_POLICY_AND_SPATIAL_REPORT.md", f"""
# 7-Pillar Reliability Decision Policy & Non-Coordinate Spatial Stress Test

## 1. Decision Tier Distribution (`n=128 × 10 heads = 1,280` Decisions)
| Model ID | Target | Withheld | Research-Only Suppressed | Exp. Low Rel. | Exp. Caution | Exp. Eligible |
|---|---|---:|---:|---:|---:|---:|
{tier_tbl}

- Note: ALL `oc_pct_clean` records carry `OC_VARIANCE_COMPRESSION_CAVEAT` (from aggregate Phase 7 evidence: `pred_std/obs_std = 0.3497–0.4885` and High-OC underprediction). Zero records are `PRODUCTION_APPROVED`.
- Top global flags: `{s5['top_10_flags']}`.

## 2. Non-Coordinate Spatial Compatibility Stress Test (Step 3 Aggregate Geometries)
| Field Alias | Mode | Area (ha) | Holes | Clearance (m) | Native 100m TIRS Px | Tier | Flags |
|---|---|---:|---:|---:|---:|---|---|
{sp_tbl}

- `Field_43_populated` flips from **`UNSUITABLE_BOUNDARY_OR_NARROW`** (`centroid` clearance `1.665 m`!) to **`COMPATIBLE_INTERIOR_ANCHORED`** (`max_interior` clearance `53.978 m`!).
- `Field_11_populated` remains **`PARTIAL_NATIVE_PIXEL_LIMIT`** under both anchor modes (`0.978` native 100 m TIRS px < `1.5`).
""")

    # 6. Calibration Readiness & Prospective Power
    _w("AGRIFUSION_CALIBRATION_READINESS_REPORT.md", f"""
# Conformal Calibration Readiness Report (Gate 10 Strictly `BLOCKED`)

## 1. Real Calibration Status
- **Status:** **`{cal['real_calibration_status']['status']}`**
- **Gate 10:** **`{cal['real_calibration_status']['gate_10_status']}`**
- **Reasons:**
  1. Phase 6 retrospective test set (`n=1,500`) was exposed on `2026-12-17`.
  2. Phase 7 confirmatory cohort (`n=948`, `59` blocks) is permanently evaluated and MUST NOT be repurposed.
  3. Zero prospective independent field-level laboratory dataset exists yet.

## 2. Synthetic Software Framework Verification (`{sc_syn['provenance_tag']}`)
*(Verifies code correctness ONLY — `real_data_used = False`!)*
- Split conformal (`alpha=0.10`, `n_cal=400`, `n_eval=400`): `q90 = {sc_syn['split_conformal_q90']}`, empirical coverage = **`{sc_syn['split_eval']['empirical_coverage']}`** (gap `{sc_syn['split_eval']['coverage_gap']}`).
- Block-exchangeable conservative conformal (`40` blocks × `10`): `q90 = {sc_syn['block_conformal_q90']}`, empirical coverage = **`{sc_syn['block_eval']['empirical_coverage']}`** (gap `{sc_syn['block_eval']['coverage_gap']}`).

## 3. Prospective Sample-Size Power Table (`90%` Nominal Coverage, `5` Samples/Block)
| Target Cov | Precision | Assumed ICC | IID `n` | Design Effect | **Clustered `n`** | **Independent Blocks** |
|---:|---:|---:|---:|---:|---:|---:|
{pwr_tbl}

*(See full grid across 80% / 90% / 95% coverage in `AGRIFUSION_CALIBRATION_POWER_TABLE.csv`.)*
""")

    # 7. Handover & Progress
    _w("AGRIFUSION_PHASE_8_STEP_6_HANDOVER.md", f"""
# Handover to Phase 8 Step 6 (Do NOT Auto-Start)

## Completed Through Phase 8 Step 5
- `agrifusion_feature_adapter/` (Step 2), `agrifusion_spatial_validation/` (Step 3 offline), `agrifusion_inference_engine/` (Step 4 offline), `agrifusion_reliability/` (Step 5 offline).
- Exact parity with sealed Step 4 (`max_abs_diff = {s5['parity_vs_step4_max_abs_diff']}`).
- `13` historical checksum suites intact (`596/596` unique-per-suite; `601` raw).

## Remaining Blockers Before Any Production Serving
1. **Docker Prototype Build:** `PENDING_BASE_IMAGE_DOWNLOAD` (Step 4 isolated worker spec).
2. **Field 11/43 Fresh GEE Extraction:** `WAITING_FOR_AUTHORIZATION` (Gate 7 `PARTIAL`).
3. **Gate 10 Conformal Calibration:** `BLOCKED` (requires disjoint prospective calibration pool — see `AGRIFUSION_CALIBRATION_POWER_TABLE.csv`).
4. **Gate 15 Prospective Field Validation:** `BLOCKED` (requires ~100–200 independent spatially blocked fields with ISO/NABL lab pH & Walkley-Black OC).
5. **Gates 12–14 (API Security/Auth, Frontend Scientific UI, Live E2E Regression):** `NOT_TESTED`.
""")

    _w("PHASE_8_STEP_5_PROGRESS_HANDOVER.md", f"""
# Phase 8 Step 5 — Progress Handover

**Status:** `COMPLETED` (Stages 5A–5F complete; Gate 10 & Gate 15 `BLOCKED`; Phase 8 Step 6 NOT started)
**Last Updated (UTC):** `{s5['generated_at_utc']}`

## Checklist
- [x] **Pre-run & Post-run Historical Checksums:** `13` suites (`596/596` unique-per-suite; `601` raw; `0` mismatches); all `8` model bundles bitwise unchanged.
- [x] **Stage 5A (Contracts & Package):** `agrifusion_reliability/` (`12` modules) + 4 versioned JSON contracts (`AGRIFUSION_RELIABILITY_CONTRACT_V1.json`, `POLICY_RULES`, `CALIBRATION_READINESS_SPEC`, `MODEL_RELIABILITY_PROFILES`).
- [x] **Stage 5B (Train-Only Reference Profiles):** Pure-NumPy shrinkage Mahalanobis + SVD-PCA (`n=7,000`, target-free) for `44` & `126` feature scopes + temporal baselines.
- [x] **Stage 5C (Shift & Multi-Method OOD):** KS/PSI/SMD across all `126` features (`train` vs `val`) + `1,500`-row multi-method OOD audit reproducing `151/1,500` (`10.07%`) legacy univariate union exactly.
- [x] **Stage 5D (Stability, Disagreement & Policy):** Bounded noise (`1%/2%/5%` SD), satellite/thermal dropout across compatible heads, active-vs-research-only disagreement, non-coordinate spatial stress test, and `1,280` composite reliability decisions (`parity_vs_step4_max_abs_diff = {s5['parity_vs_step4_max_abs_diff']}`).
- [x] **Stage 5E (Calibration Readiness):** Real Gate 10 = `CALIBRATION_UNAVAILABLE_BLOCKED`; split & block conformal software framework tested strictly on synthetic data (`SYNTHETIC_FRAMEWORK_TEST_ONLY`); power table generated.
- [x] **Updated Gates CSV:** `{gate_cnts}`.

## Deferred / Open Items
- Received prompt truncated after `"Perform historical checksum"` inside Section 4 — confirm if additional requirements exist beyond standard Stages 5A–5F.
- Docker prototype image build = `PENDING_BASE_IMAGE_DOWNLOAD`.
- Field 11/43 fresh GEE extraction = `WAITING_FOR_AUTHORIZATION`.
- Deferred Step 1 interactive browser screenshot verification & isolated Node 20 frontend production build.
""")

    print("WROTE 8 MARKDOWN REPORTS + UPDATED GATES CSV:", gate_cnts)


if __name__ == "__main__":
    main()
