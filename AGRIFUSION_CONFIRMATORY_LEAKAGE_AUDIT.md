# AgriFusion Confirmatory Sample & Target Leakage Audit

Every candidate inside the `73` unseen `50 km` blocks (`5,626` base rows after coordinate/temporal/target gating) was audited against all `10,000` Phase 5–6 research records (`7,000` train, `1,500` val, `1,500` retrospective test) and checked for internal pseudo-replication:

| Leakage / Duplicate Check | Observed Overlap Count | Disposition & Action |
| :--- | :---: | :--- |
| **`sample_uid` exact match (`10k` + `test_predictions.parquet`)** | `0` | Clean — zero sample ID reuse anywhere in previous research/eval exports. |
| **`slusi_id` original SLUSI ID match (`10k`)** | `0` | Clean — zero raw portal ID reuse. |
| **`location_group_id` (`~11 m` `loc4`) overlap (`10k`)** | `0` | Clean — zero co-located cross-cycle repeats shared with `10k`. |
| **`(lat6, lon6)` / `(lat5, lon5)` / `(lat4, lon4)` overlap (`10k`)** | `0` / `0` / `0` | Clean — zero identical GPS coordinates down to ~11 m precision. |
| **`spatial_block_50km_id` & `spatial_block_25km_id` overlap (`10k`)** | `0` / `0` | Clean — complete disjointness verified across both `25 km` & `50 km` blocks. |
| **Cross-set 12-nutrient lab-assay vector match (`ph`..`b` vs `10k`)** | **`3`** (`1` post-Step 6) | **CAUGHT & EXCLUDED:** `3` matches inside `5,626` base pool (`2` already dropped at Step 6 conflicting-lab; `1` surviving row `shc_slusi_gps:8_103_shc_2023-24.5084` in `Jaisalmer, Rajasthan` dropped at Step 7 because all measured macro- & micronutrients `Zn=0.45, Fe=3.1, Cu=0.24, Mn=2.4` match `10k` sample `8_103_shc_2023-24.2498`). |
| **`same_site_date_conflicting_lab` inside `5,626` base pool** | **`3,745`** | **EXCLUDED:** Matches strict Phase 5 non-conflicting protocol (reduces `5,626 -> 1,881`, `73 -> 66` blocks). |
| **Within-11m `location_group_id` repeats after buffer (`~1 m` jitter / longitudinal)** | **`764`** | **COLLAPSED TO 1 DETERMINISTIC SAMPLE:** Eliminates pseudo-replicated clusters (e.g., `ind7755_50km_90_70` Odisha `407` rows inside `14` `~11 m` boxes) using earliest `sample_date` + SHA-256 `(seed=42:sample_uid)`, zero target dependence. |
| **Shifted-GPS identical `(state, district, sample_date, 12-nutrient)` portal clones** | **`6`** | **COLLAPSED TO 1 DETERMINISTIC SAMPLE:** Removes multi-point composite batch duplicates separated by 5 m–4 km on the exact same district & sampling date (reduces `Barmer`, `Patiala`, `Puri`, `South Garo Hills` clones cleanly). |
| **Prior training, tuning, ablation, scaling, calibration, or evaluation exposure** | `0` | **CONFIRMED UNSEEN:** Zero of the `948` final sites appear in `shc_candidates_1000/5000/10000`, `AGRIFUSION_MASTER_SPLIT_MANIFEST`, `agrifusion_fused_10000`, preprocessors, or `model_evaluation/results/`. |
