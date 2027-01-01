# AgriFusion Soil Data Quality, Coordinate QC & Outlier Report (Phase 5 — Step 2)

**Audit date:** 2026-12-10  
**Scope:** Complete empirical quality audit across all `5,181,660` stored `shc_samples` rows and `1,192` `wosis_ml_horizons` rows without modifying source database records.

## 1. Geographical Coordinate Quality & Boundary Validation

PostGIS & `soil_standardization.py` audit across `5,181,660` stored SHC records:

| Check Category | Exact Row Count | Disposition |
|---|---:|---|
| Within strict India bounding box (`6.0..38.0 N`, `68.0..98.0 E`) | 5,181,659 | Retained for precision & district consistency checks |
| Outside strict India bbox (`< 68.0 E`) | **1** | Quarantined (`6_73_shc_2023-24.877` in Rohtak, Haryana stored at `28.744531 N, 67.577251 E` — `67`/`76` digit-transposition error placing an Indian farm in Balochistan; never auto-corrected) |
| Null Island (`0.0, 0.0`) or swapped `(lon, lat)` | **0** | Checked explicitly and blocked cleanly |
| Distance `> 250 km` from own `district_code` median centroid | **2,405** (`2,366` after clone removal; `1,141` > 500 km) | Quarantined (e.g., Kangra HP at `14.31 N, 74.95 E` `1,980 km` away in Karnataka; Uttar Dinajpur WB at `23.80 N, 68.71 E` `1,971 km` away in Gujarat; Washim MH in Assam `1,619.5 km` away) |
| Coarse precision (`<= 2` decimal places, `>= 1.1 km` uncertainty) | **883** (`846` post-clone) | Quarantined from pixel-level satellite extraction |
| Medium precision (`3` decimal places, `~111 m`) | **803** (`802` post-clone) | Retained with `medium_3dec_approx_110m` warning |
| High precision (`>= 4` decimal places, `<= ~11 m` reported) | `5,123,008` (post-clone) | Eligible for satellite pixel matching if temporally valid *(horizontal GPS error radius still unverified upstream)* |

## 2. Duplicate Taxonomy Across the ~42% Repeated Coordinates

Classifying all `5,181,660` SHC records cleanly distinguishes clones, conflicting village-camp points, and legitimate temporal repeats:

| Taxonomy Class | Count | Action Taken in Canonical Dataset |
|---|---:|---|
| **Unique singleton coordinates** (`unique_lat6_lon6` n=1) | `2,848,401` canonical (`2,848,384` raw singletons) | Retained as clean single-point candidates |
| **Confirmed exact duplicate clones** (identical `lat6, lon6, sample_date, cycle, ph, oc_pct, n, p, k, ec`) | **`57,003` excess rows** (`51,504` signatures) | **Removed** deterministically keeping lexicographically first `slusi_id` -> `5,124,657` canonical rows |
| **Same-coordinate, same-date conflicting lab assays** | **`2,118,772` canonical** (`2,139,049` raw rows across `417,489` groups) | **Preserved in canonical dataset with `dup_class = same_site_date_conflicting_lab`**, sharing one `location_group_id`; excluded from primary non-conflicting single-pixel candidate draws when non-conflicting sites suffice (e.g. `2,303,241` strict non-conflicting pH candidates) |
| **Legitimate longitudinal repeats** (same coordinate, different date/cycle, non-conflicting) | **`157,484` canonical** (`99,872` coords with >1 date; `2,842` with >1 cycle) | **Preserved** cleanly with shared `location_group_id` so multi-visit records stay in one train/val/test split |

## 3. Target-Specific Distribution & Unusual-Tail Preservation (SHC)

All quantile estimates below were computed on **physically valid non-null rows** for data auditing only (never to fit model scalers). Statistically unusual extreme soils (acidic Assam `pH < 4.0`, sodic Indo-Gangetic `pH > 9.5`, hypersaline `EC > 8 dS/m`) were **preserved cleanly** with `valid_statistically_unusual_tail` rather than truncated:

| Property | Clean Non-Null | Min | P05 | Q1 | Median | Q3 | P95 | P99 | Max | Unusual Tails Preserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **pH** (`pH`) | 5,160,419 | 2.50 | 5.10 | 6.584 | **7.30** | 7.74 | 8.30 | 8.70 | 11.50 | 5,091 (`<4.0` or `>9.5`) |
| **OC** (`%`) | 5,156,937 | 0.0001 | 0.18 | 0.33 | **0.48** | 0.68 | 1.152 | 1.98 | 15.00 | 17,716 (`<0.05` or `>5.0%`) |
| **Avail N** (`kg/ha`) | 4,301,363 | 0.001 | 60.80 | 141.90 | **217.00** | 315.00 | 553.00 | 628.00 | 2000.00 | 19,938 (`<10` or `>1000`) |
| **EC** (`dS/m`) | 5,159,186 | 0.00 | 0.06 | 0.19 | **0.34** | 0.58 | 0.956 | 2.01 | 100.00 | 6,901 (`>8.0`; `18,442` valid zeros) |
| **Avail P** (`kg/ha`) | 5,147,729 | 0.001 | 5.94 | 13.50 | **21.50** | 35.00 | 74.91 | 153.70 | 500.00 | 39,759 (`<1` or `>200`) |
| **Avail K** (`kg/ha`) | 5,157,125 | 0.002 | 78.68 | 160.00 | **225.00** | 317.00 | 580.04 | 926.00 | 2500.00 | 33,735 (`<10` or `>1200`) |
| **S** (`mg/kg`) | 4,867,088 | 0.0001 | 3.53 | 9.82 | **14.48** | 24.30 | 58.77 | 134.20 | 500.00 | 81,016 |
| **Zn** (`mg/kg`) | 5,021,921 | 0.0001 | 0.22 | 0.49 | **0.75** | 1.194 | 2.82 | 9.00 | 50.00 | 31,916 |
| **Fe** (`mg/kg`) | 5,000,827 | 0.0001 | 1.47 | 4.40 | **7.20** | 13.49 | 35.26 | 70.90 | 500.00 | 61,863 |
| **Cu** (`mg/kg`) | 4,959,535 | 0.0001 | 0.21 | 0.45 | **0.80** | 1.47 | 3.70 | 8.94 | 50.00 | 33,955 |
| **Mn** (`mg/kg`) | 4,997,662 | 0.0001 | 0.93 | 2.80 | **4.77** | 8.90 | 25.96 | 52.68 | 499.66 | 125,061 |
| **B** (`mg/kg`) | 4,292,940 | 0.0001 | 0.04 | 0.31 | **0.55** | 0.86 | 2.78 | 9.00 | 30.00 | 304,743 (`737,664` raw zeros masked!) |

## 4. Target-Specific Eligibility Funnel Summary

Exact pipeline funnels across the 4 primary/secondary SHC candidates (all 12 targets stored in [`AGRIFUSION_TARGET_ELIGIBILITY_COUNTS.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_ELIGIBILITY_COUNTS.json)):

- **Soil pH (`shc_ph`):** `5,181,660` raw -> `5,160,419` valid value -> `5,157,169` valid coord -> `4,464,556` cycle-date eligible -> `51,282` clones dropped -> **`4,413,274` deduplicated time-dependent candidates** (`2,303,241` strict non-conflicting site-date).
- **Soil OC (`shc_oc_pct` -> `g/kg`):** `5,181,660` -> `5,156,937` valid -> `5,154,184` valid coord -> `4,459,706` date eligible -> `51,219` clones dropped -> **`4,408,487` deduplicated candidates** (`2,301,562` strict non-conflicting).
- **Available N (`shc_avail_n_kg_ha`):** `5,181,660` -> `4,301,363` valid (`736,746` zeros/outliers nulled) -> `4,298,315` valid coord -> `3,796,302` date eligible -> `49,534` clones dropped -> **`3,746,768` deduplicated candidates** (`1,962,414` strict non-conflicting).
- **Electrical Conductivity (`shc_ec_ds_m`):** `5,181,660` -> `5,159,186` valid -> `5,155,909` valid coord -> `4,476,942` date eligible -> `51,634` clones dropped -> **`4,425,308` deduplicated candidates** (`2,309,296` strict non-conflicting).
- **WoSIS India (`wosis_india_standardized_v1.0.0.parquet`):** `1,192` horizons / `221` profiles (`538` topsoil `< 30 cm`, `216` circa-100 m horizons), **`0`** horizons with `ml_spatial_eligible=True` AND `exact_day >= 2013` -> segregated cleanly as static/historical laboratory reference only.
