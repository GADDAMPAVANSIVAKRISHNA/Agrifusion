# Phase 7 Step 1 — Independent Confirmatory Dataset Eligibility, Spatial Isolation & Leakage Audit

- **Generated (UTC):** `2026-12-19T03:23:24.819888+00:00`
- **Status:** **STEP 1 COMPLETE (AUDIT & PROTOCOL FREEZE ONLY — `0` confirmatory predictions, metrics, or model evaluations generated).**
- **Phase 6 Preservation:** Verified all `92` saved bundles (`98` heads) and `37` Step 8 SHA-256 checksums intact (`all_intact=True`). The existing `10,000`-row split manifest (`7,000` train / `1,500` val / `1,500` retrospective test across `1,156` blocks) remains unmodified; the `1,500` test partition continues to be labeled strictly as **retrospective held-out evidence** (`exposed 2026-12-17`).

## 1. Independent Verification of Preliminary Step 8 Counts vs Strict Step 1 Eligibility

| Audit Checkpoint | Row Count | Unique ~11 m Locations | Unique 50 km Blocks | States / UTs | Scientific Audit Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PostgreSQL Raw SHC Table (`shc_samples`)** | `5,181,660` | — | — | `33` | Complete ingested SLUSI/Bharat Atlas GPS source (CC0-1.0). |
| **Canonical Deduplicated SHC (`canonical_shc_cleaned/`)** | `5,124,657` | — | `1,229` (valid) | `33` | `57,003` exact clones removed in Phase 5 Step 2; `33` state Zstd Parquet shards. |
| **Unseen Locations Outside 10k Research Set (All Blocks)** | `2,282,908` | `~1.79M+` | `1,229` | `30` | Step 8 figure `2,282,908` reproduced exactly (`2,281,027` sit inside the `1,156` already-sampled `50 km` research blocks and are excluded by spatial blocking). |
| **Unseen 50 km Blocks (Raw Canonical Rows)** | `81,153` | — | `227` | `29` | All canonical rows outside the `1,156` research blocks prior to coordinate/temporal filtering. |
| **Valid Coord + Temporal + Both Targets (`base`)** | `5,626` | `1,562` | `73` | `21` | Confirmed `73` unseen valid blocks (`21` states, NOT `22` — `73` was the block count before filtering conflicting assays). |
| **Strict Non-Conflicting (`dup_class != conflicting_lab`)** | `1,881` | `1,091` | `66` | `20` | Reproduced `1,881` exact rows (`7` blocks contained *only* conflicting same-site-date assays and dropped out -> **`66` blocks, `20` states**). Caught a `407`-row -> `14`-location village cluster in `ind7755_50km_90_70` (Odisha) plus `1` cross-set 12-nutrient lab clone vs `10k` and `135` locations `< 10 km` across block edges (`min = 0.490 km`). |
| **Final Confirmatory Eligible (`AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST`)** | **`948`** | **`948`** | **`59`** | **`20`** | **Approved confirmatory pool** after: (a) removing `1` cross-set 12-nutrient clone, (b) enforcing pre-registered **`>= 10.0 km` geodesic buffer** + **`0` shared `0.1°` ERA5-Land weather cell**, (c) deterministic **`1` sample per `location_group_id` (`~11 m`)** deduplication, and (d) collapsing shifted-GPS identical 12-nutrient assay copies. |

## 2. Full Inclusion & Exclusion Cascade

| Stage | Remaining Rows | Excluded at Step | 50 km Blocks | States | Scientific Rule |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1_all_canonical_shc | 5,124,657 | 0 | 1,229 | 33 | Full deduplicated canonical SHC Parquet pool (5,181,660 raw - 57,003 exact clones) |
| 2_unseen_50km_blocks_raw | 81,153 | 5,043,504 | 227 | 29 | Retain only rows outside all 1,156 training/validation/retrospective-test 50 km EPSG:7755 blocks |
| 3_coord_valid_india_district_qc | 80,670 | 483 | 198 | 27 | Exclude outside-India / coarse <=2dec / >250 km district-centroid outliers |
| 4_temporal_exact_day_cycle_ok | 5,635 | 75,035 | 75 | 22 | Exclude missing/imprecise-date SHC cycles (2015-17, 2017-19, 2019-21) |
| 5_both_targets_ph_oc_present | 5,626 | 9 | 73 | 21 | Require both valid ph_clean and oc_pct_clean targets (Step 8 preliminary count: 5,626 rows / 73 blocks) |
| 6_exclude_conflicting_same_site_date | 1,881 | 3,745 | 66 | 20 | Exclude same_site_date_conflicting_lab rows (Step 8 preliminary count: 1,881 rows / 66 blocks / 20 states) |
| 7_exclude_cross_set_lab12_clones | 1,880 | 1 | 66 | 20 | Exclude cross-set identical 12-nutrient lab assay clone vs 10,000-row dataset |
| 8_exclude_lt10km_and_era5_overlap | 1,718 | 162 | 59 | 20 | Enforce pre-registered >= 10.0 km geodesic buffer + disjoint 0.1-deg ERA5-Land weather cell |
| 9_dedup_within_11m_loc_group | 954 | 764 | 59 | 20 | Retain 1 deterministic row per location_group_id (~11 m) matching 10k research protocol (eliminates 407-row Odisha cluster pseudoreplication) |
| 10_dedup_within_confirmatory_lab12_clones | 948 | 6 | 59 | 20 | Collapse shifted-GPS identical (state, district, sample_date, 12-nutrient lab hash) portal copies to 1 representative |

## 3. Geographical Coverage & Representativeness Assessment

| State / UT | Final Sites | Share % | 50 km Blocks | Districts | Min Dist (km) | Med Dist (km) | Phase 5-6 10k Sites |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Madhya Pradesh | 189 | 19.940 | 1 | 3 | 10.141 | 16.637 | 869 |
| Meghalaya | 168 | 17.720 | 1 | 1 | 10.015 | 17.307 | 117 |
| West Bengal | 121 | 12.760 | 5 | 4 | 13.409 | 29.939 | 470 |
| Andaman And Nicobar Islands | 77 | 8.120 | 5 | 3 | 22.837 | 261.268 | 50 |
| Gujarat | 58 | 6.120 | 2 | 2 | 10.090 | 36.011 | 592 |
| Himachal Pradesh | 53 | 5.590 | 4 | 3 | 19.123 | 27.199 | 149 |
| Rajasthan | 44 | 4.640 | 5 | 3 | 10.161 | 24.406 | 956 |
| Odisha | 43 | 4.540 | 10 | 9 | 36.908 | 67.178 | 149 |
| Maharashtra | 42 | 4.430 | 3 | 3 | 11.647 | 15.481 | 924 |
| Punjab | 41 | 4.320 | 3 | 3 | 19.937 | 22.710 | 151 |
| Tamil Nadu | 28 | 2.950 | 4 | 3 | 10.109 | 13.589 | 513 |
| Mizoram | 28 | 2.950 | 1 | 1 | 18.774 | 20.820 | 112 |
| Andhra Pradesh | 16 | 1.690 | 5 | 6 | 10.087 | 27.258 | 601 |
| Uttarakhand | 12 | 1.270 | 2 | 2 | 23.540 | 23.885 | 179 |
| Karnataka | 9 | 0.950 | 2 | 1 | 10.633 | 11.131 | 706 |
| Assam | 5 | 0.530 | 1 | 1 | 10.443 | 11.655 | 202 |
| Arunachal Pradesh | 5 | 0.530 | 3 | 3 | 16.279 | 34.637 | 170 |
| Jammu And Kashmir | 4 | 0.420 | 1 | 1 | 20.454 | 20.915 | 192 |
| Bihar | 4 | 0.420 | 3 | 2 | 51.000 | 98.330 | 485 |
| Sikkim | 1 | 0.110 | 1 | 1 | 12.308 | 12.308 | 59 |

### Critical Representativeness Limitations (Documented Before Step 2)
1. **Geographical Skewness — Cannot Claim Unqualified National Coverage:** Although `20` states/UTs contribute records across `59` disjoint `50 km` blocks (`min = 10.015 km`, `median = 22.656 km`, `max = 402.392 km`), the top 3 states contribute **`50.42%`** of sites and the top 3 blocks contribute **`49.68%`** (`max block = 189` sites in `ind7755_50km_74_80`). Meanwhile major Indo-Gangetic / southern belts heavily represented in Phase 5–6 (`Uttar Pradesh`, `Haryana`, `Telangana`, `Kerala`) have **`0`** unseen `50 km` blocks remaining because Phase 5's `10,000`-row sample already touched all their `50 km` grid cells!
2. **Same-Source Geographic Confirmation Only:** Because Phase 7 confirmatory sites originate from the same Bharat Atlas / SLUSI SHC campaign (`2023-24`, `2024-25`, `0–15 cm` STL assumed depth) rather than an independent third-party soil laboratory campaign (PostgreSQL `wosis_ml_horizons` has `0` post-2017 horizons), Phase 7 evaluates **geographic generalization across unseen regions**, not cross-laboratory protocol independence.
3. **Target Label Isolation:** Actual values of `ph_clean`, `oc_pct_clean`, and `soc_g_kg_standardized` are stored strictly in `services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet` and stripped from both candidate/eligibility feature manifests.
