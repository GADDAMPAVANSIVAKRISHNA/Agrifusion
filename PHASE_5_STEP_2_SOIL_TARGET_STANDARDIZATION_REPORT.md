# AgriFusion Phase 5 — Step 2: Soil Target Cleaning and Standardization Report

**Date:** 2026-12-10  
**Repository:** OpenFarm / AgriFusion (`c:\OpenFarm\OpenFarm`)  
**Scope:** Reproducible soil target cleaning, unit standardization, coordinate validation, duplicate taxonomy, outlier segregation, projected `EPSG:7755` equal-area metric spatial blocking, zero-copy canonical Zstd Parquet partitioning, and deterministic `1,000` / `5,000` / `10,000` candidate extraction manifests across all `5,181,660` SHC and `1,192` WoSIS India records without altering source DB rows, training models, or running large-scale satellite extraction.

---

## 1. Pipeline Architecture & Runtime Metrics

- **Reusable domain core:** Implemented [`soil_standardization.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_standardization.py) and [`soil_candidate_builder.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_candidate_builder.py), reusing [`feature_allowlist.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/feature_allowlist.py) and consolidating `STATE_AGRO_REGION` cleanly across [`pilot_batch.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/pilot_batch.py).
- **Zero-bloat canonical storage strategy:** Streamed all `5,181,660` `shc_samples` rows state-by-state via PostGIS indexed queries (`473.77 s` initial export, `214.53 s` boolean patch & balanced candidate re-sampling) into **33 state-partitioned Zstd Parquet shards** (`5,124,657` canonical rows, **`258.28 MB` total**), accompanied by zero-copy DuckDB/PyArrow target view SQL definitions ([`create_target_views.sql`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/target_views/create_target_views.sql)) instead of duplicating 4.4M rows per target.
- **Historical WoSIS segregation:** Exported [`wosis_india_standardized_v1.0.0.parquet`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/wosis_india_standardized_v1.0.0.parquet) (`1,192` horizons / `221` profiles, `61,325 B`, SHA-256 `4fb5e7cf...`), keeping all historical WoSIS measurements (`1963–2014`) strictly separated from SHC.

---

## 2. Key Empirical Discoveries & Blockers Addressed

1. **District-Consistency Coordinate QC Uncovered 2,366 Severe Domestic Misplacements:**
   - Broad India bounds caught `1` transposition typo (`6_73_shc_2023-24.877`, Rohtak at `67.577251 E` in Balochistan), whereas comparing every coordinate against its own PostGIS `district_code` median centroid uncovered **`2,405` raw (`2,366` post-clone) points placed `> 250 km` outside their reported district** (`1,141` `> 500 km`, up to `1,980 km`, e.g., Kangra HP stored in Karnataka, Uttar Dinajpur WB in Gujarat, Washim MH in Assam). All suspicious points plus **`846` coarse `<= 2`-decimal centroid points** were quarantined cleanly without speculative auto-correction.
2. **Duplicate Taxonomy Distinguished Exact Clones, Conflicting Village-Camp Points & Longitudinal Repeats:**
   - Out of `5,181,660` stored SHC rows (`3,285,643` exact `(lat6, lon6)` pairs), **`57,003` excess exact duplicate clones** were deterministically removed.
   - **`2,118,772` canonical rows** (`2,139,049` raw across `417,489` groups) share exact `(lat6, lon6, sample_date)` with conflicting lab values (`same_site_date_conflicting_lab`) and were segregated cleanly from primary single-pixel candidate draws (`2,303,241` strict non-conflicting pH candidates) while grouped under `location_group_id` (`loc4_~11m`).
   - **`157,484` longitudinal repeats** across distinct valid sampling dates/cycles (`99,872` coords with `>1` date) were preserved cleanly with shared `location_group_id`.
3. **Unit Standardization & Invalid-Conversion Blocking:**
   - Standardized SHC `oc_pct` (`%`) to `soc_g_kg_standardized` (`% × 10.0`) and micronutrients (`ppm -> mg/kg`, `1:1`) while preserving raw values and original units (`AGRIFUSION_SOIL_UNIT_STANDARDIZATION.md`).
   - Enforced `ValueError` in `convert_kg_ha_to_mg_kg()` when measured soil depth AND bulk density are absent; kept SHC available N/P/K (`kg/ha`) separate from WoSIS Total N (`g/kg`) and P retention (`%`), and separated OC from Soil Organic Matter (SOM).
4. **Equal-Distance `EPSG:7755` Metric Blocking & Balanced `1k / 5k / 10k` Candidate Manifests:**
   - Replaced provisional degree grids with **`EPSG:7755`** (`WGS 84 / India NSF LCC`) **`25 km`, `50 km`, and `100 km`** equal-area metric blocks (`1,231` `50 km` blocks across time-dependent SHC).
   - Identified and corrected an initial `+27.66%` upward OC bias caused by `sqrt(N)` over-weighting of small NE/hill states; switching to `0.65 × unique_50km_blocks + 0.35 × sqrt(unique_locations)` (min 5/state, `seed = 42`) retained all **30 eligible states** (`895` `50 km` blocks at `1k`; **`1,156`** blocks at `5k` & `10k`) while keeping **pH shift within `0.00% to -0.82%`**, **OC within `+2.13% to +6.38%`**, and **Available N within `+0.46% to +1.37%`**.

---

## 3. Target-Specific Eligibility & Readiness Matrix

Complete counts are machine-readable in [`AGRIFUSION_TARGET_ELIGIBILITY_COUNTS.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_ELIGIBILITY_COUNTS.json) and [`AGRIFUSION_TARGET_READINESS_MATRIX.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_READINESS_MATRIX.json):

| Target | Original Rows | Valid Value | Valid Coord + Dist QC | Valid Cycle-Date | Clones Dropped | Clean Timedep Candidates | Strict Non-Conflicting | Soil Label Readiness / Next Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Soil pH (`shc_ph`)** | 5,181,660 | 5,160,419 | 5,157,169 | 4,464,556 | 51,282 | **4,413,274** | 2,303,241 | **Conditionally suitable** *(0–15 cm assumed; reagent/ratio unrecorded per point; needs Phase 5 Step 3 spatial/temporal holdout validation)* |
| **Soil OC (`shc_oc_pct` / `g/kg`)** | 5,181,660 | 5,156,937 | 5,154,184 | 4,459,706 | 51,219 | **4,408,487** | 2,301,562 | **Conditionally suitable** *(0–15 cm assumed; Walkley-Black method heterogeneity unrecorded; bare-soil masking needed)* |
| **Avail N (`shc_avail_n_kg_ha`)** | 5,181,660 | 4,301,363 | 4,298,315 | 3,796,302 | 49,534 | **3,746,768** | 1,962,414 | **Conditionally suitable (SHC only)** *(736,746 raw 0/outlier cells masked; high seasonal management volatility; distinct from WoSIS 231 Total N)* |
| **EC (`shc_ec_ds_m`)** | 5,181,660 | 5,159,186 | 5,155,909 | 4,476,942 | 51,634 | **4,425,308** | 2,309,296 | **Conditionally suitable** *(1:2 vs 1:2.5 vs paste ratio unrecorded per point)* |
| **Avail P (`shc_avail_p_kg_ha`)** | 5,181,660 | 5,147,729 | 5,144,454 | 4,450,097 | 50,829 | 4,399,268 | 2,297,420 | **Requires additional data** *(AP village CV 0.542; Olsen/Bray unknown; fertilizer history lacking)* |
| **Avail K (`shc_avail_k_kg_ha`)** | 5,181,660 | 5,157,125 | 5,153,852 | 4,456,799 | 50,852 | 4,405,947 | 2,300,461 | **Requires additional data** *(AP village CV 0.384; zero WoSIS exchangeable-K cross-check)* |
| **S, Zn, Fe, Cu, Mn, B (`mg/kg`)** | 5,181,660 | 4.29M–5.02M | 4.29M–5.02M | 3.79M–4.43M | 48.4k–50.6k | 3.74M–4.38M | 1.96M–2.28M | **Requires additional data** *(Boron has 737,664 raw zero/outliers; indirect/absent trace spectral physics)* |
| **WoSIS India (`1,192` horizons)** | 1,192 | 231–1,102 | 216 (`~100m`) | **0** post-2013 100m | 0 | **0** modern sat | **0** | **Static / legacy lab reference only** |
| **Crop Disease Risk** | 0 | 0 | 0 | 0 | 0 | **0** | **0** | **Currently unsuitable (blocked)** — no verified georeferenced crop disease labels |

---

## 4. Verification & Infrastructure Status

- **Backend unit & regression suite (`docker exec openfarm-api-1 python -m unittest discover -s tests -v`):** **`49/49` passed in `0.199 s`** (all 42 prior tests intact + 7 new Phase 5 Step 2 cleaning, unit-conversion, Rohtak/district-centroid coordinate QC, metric block, outlier separation, and reproducible candidate sampling tests in [`test_phase5_step2_soil_cleaning.py`](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_phase5_step2_soil_cleaning.py)).
- **Frontend verification:** `next lint` **`No ESLint warnings or errors`**; `tsc --noEmit` **`passed`**.
- **Parquet readback verification:** Canonical SHC **`5,124,657` rows (`258.28 MB`)** across 33 shards, WoSIS **`1,192` rows (`216` `circa-100m`, `0` modern-eligible)**, and candidate pools (`1,000`, `5,000`, `10,000` unique `location_group_id`s) verified on disk via PyArrow.
- **Services & Data Preservation:** All 8 Docker containers (`api`, `db`, `minio`, `ml-processor`, `processor`, `redis`, `tiler`, `web`) healthy; `http://localhost:3000/` (`200`), `http://localhost:8000/docs` (`200`), `http://localhost:8080/healthz` (`200`), `http://localhost:9000/minio/health/live` (`200`).

---

## 5. Recommendations for Phase 5 — Step 3

1. Perform **Metric Spatial-Block (`50 km` / `100 km` buffered) + Independent State Holdout + Temporal (`2023-24` vs `2024-25`) splitting** using `shc_candidates_5000_v1.0.0.parquet` / `10000_v1.0.0.parquet`.
2. Upgrade point-level Sentinel-2 feature extraction (`services/api/app/tasks/pipeline.py` / `multimodal_features.py`) from NDVI-only to full `B02, B03, B04, B08, B11, B12` (SWIR/bare-soil indices BSI/NDMI/NDVI) on the `1,000`/`5,000` candidate pools with tile-grouped batching and grid caching before training baseline models for **Soil pH** and **Soil Organic Carbon**.

---

## 6. Deliverables Created

1. [`PHASE_5_STEP_2_SOIL_TARGET_STANDARDIZATION_REPORT.md`](file:///c:/OpenFarm/OpenFarm/PHASE_5_STEP_2_SOIL_TARGET_STANDARDIZATION_REPORT.md)
2. [`AGRIFUSION_SOIL_CLEANING_RULES.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_SOIL_CLEANING_RULES.json)
3. [`AGRIFUSION_SOIL_UNIT_STANDARDIZATION.md`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_SOIL_UNIT_STANDARDIZATION.md)
4. [`AGRIFUSION_SOIL_DATA_QUALITY_REPORT.md`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_SOIL_DATA_QUALITY_REPORT.md)
5. [`AGRIFUSION_TARGET_ELIGIBILITY_COUNTS.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_ELIGIBILITY_COUNTS.json)
6. [`AGRIFUSION_SPATIAL_GROUPING_REPORT.md`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_SPATIAL_GROUPING_REPORT.md)
7. [`AGRIFUSION_TARGET_READINESS_MATRIX.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_READINESS_MATRIX.json) *(updated v1.1.0)*
8. [`canonical_shc_cleaned/`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/canonical_shc_cleaned/), [`wosis_india_standardized_v1.0.0.parquet`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/wosis_india_standardized_v1.0.0.parquet), & [`create_target_views.sql`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/target_views/create_target_views.sql)
9. Candidate manifests (`1,000`, `5,000`, `10,000`): [`candidate_manifest_1000.json`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/candidates/candidate_manifest_1000.json), [`candidate_manifest_5000.json`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/candidates/candidate_manifest_5000.json), [`candidate_manifest_10000.json`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/candidates/candidate_manifest_10000.json) + corresponding Zstd Parquets
10. [`dataset_provenance_manifest.json`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/dataset_provenance_manifest.json)
