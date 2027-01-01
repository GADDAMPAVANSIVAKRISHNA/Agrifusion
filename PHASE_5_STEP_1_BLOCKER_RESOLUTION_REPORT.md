# AgriFusion Phase 5 — Step 1: Blocker Resolution Report

**Date:** 2026-12-10  
**Repository:** OpenFarm / AgriFusion (`c:\OpenFarm\OpenFarm`)  
**Scope:** Resolve dataset readiness, temporal provenance, target leakage, scalability, and UI lint blockers identified in Phase 4 without training AI/ML models or running national-scale extraction.  
**Disposition:** Technical temporal-provenance, allowlist/denylist leakage-guard, scalability-planning, and frontend hook blockers resolved and verified (`42/42` backend tests, `0` ESLint warnings/errors, `0` future satellite/weather observations in v0.2.0 Parquet). Scientific label-quality blockers remain honestly enforced: **no prediction target is promoted to `Ready for baseline model development` yet** until spatial-block metric splits, SHC method/depth metadata controls, and baseline cross-validation are executed in Phase 5 Step 2.

---

## 1. Summary of Blockers Discovered, Resolved, and Remaining

| Area | Phase 4 Blocker Discovered | Phase 5 Step 1 Resolution | Status |
|---|---|---|---|
| **Weather temporal provenance** | `v0.1.0` Parquet lacked retained daily weather min/max dates, counts, coverage %, and validation status, preventing per-row Parquet audit of future weather cutoffs. | Upgraded [`weather_features.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/weather_features.py) and [`pilot_batch.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/pilot_batch.py) to persist 20 `wx_*` provenance fields (`schema v1.1.0`, `136` columns) and revalidated `207/207` eligible pilot rows in `v0.2.0` with **`0` future weather observations**. | **Resolved (code + v0.2.0 verified)** |
| **Target leakage & allowlist governance** | Rules existed only in prose Markdown; no machine-enforced per-target predictor allowlist/denylist blocked co-measured lab assays, village aggregates, SoilGrids overlap, or split IDs. | Created [`feature_allowlist.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/feature_allowlist.py), exported [`AGRIFUSION_TARGET_FEATURE_ALLOWLIST.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_FEATURE_ALLOWLIST.json), and added unit tests catching all 8 leakage classes. | **Resolved (enforced + tested)** |
| **SHC national date & coordinate audit** | Unquantified date-precision & duplicate-coordinate overlap across 5,181,660 rows; Rohtak coordinate transposition (`67.577 E`) spotted in bounds check. | Audited all 5.18M rows in PostGIS: confirmed `697,647` missing dates in 2015–21 (`0` time-dependent eligible), `4,450,177` strict time-dependent rows collapsing to **`2,579,622` unique coordinates** (`~42%` overlap), plus flagged `23_406_shc_2023-24.8421` (`2027-03-17`) & `6_73_shc_2023-24.877` (`67.577 E` Balochistan typo). | **Audited & gated** *(district-polygon & STL SOP metadata still missing upstream)* |
| **WoSIS India temporal/spatial overlap** | Uncertain exact count passing both `circa 100 m` spatial precision AND modern satellite dates (`>= 2013`). | Confirmed in PostGIS: **`0` of 1,192 WoSIS horizons** satisfy both `ml_spatial_eligible=True` and `exact_day >= 2013`. Restricted WoSIS to legacy/static soil reference only; total N (`231` rows, `g/kg`) kept strictly separate from SHC available N (`kg/ha`). | **Verified & segregated** |
| **Extraction throughput & Open-Meteo 429s** | 300-row pilot needed `506.66 s` (`20` S1 read/403 errors); `4`-worker weather revalidation hit `3` transient Open-Meteo `429`/empty limits (`1.45%`). | Recovered `3/3` failed weather fetches via sequential retry, measured laptop Docker resource envelope (`16` logical CPUs, `6.699 GiB` WSL2 RAM cap), and wrote [`AGRIFUSION_EXTRACTION_SCALABILITY_PLAN.md`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_EXTRACTION_SCALABILITY_PLAN.md) covering 1k–50k records. | **Planned & retry-verified** |
| **Frontend React-hook ESLint warnings** | `2` `react-hooks/exhaustive-deps` warnings in `ndvi-tab.tsx` and `location-search.tsx`. | Fixed `ndvi-tab.tsx` using safe `onDataLoadedRef` (preventing infinite refetch) and added `[locale]` dependency in `location-search.tsx`; verified **`0` ESLint warnings/errors** and passing Node 20 build. | **Resolved (clean lint & build)** |
| **SHC lab methods, per-row depth & GPS accuracy** | SLUSI CSV omits assay extractant (`H2O` vs `CaCl2`, `1:2` vs `1:2.5`, Olsen vs Bray), sample depth (`0–15 cm` assumed), and numeric GPS error radius. | Retained as documented scientific conditionality constraint; cannot be fabricated from existing DB columns. | **Remaining upstream data blocker** |
| **Satellite crop disease labels** | `0` georeferenced, dated, crop-specific, severity-labeled field disease observations; Indian portals (`NPSS`/`CROPSAP`) restrict raw GPS downloads; synthetic NDVI labels prohibited. | Kept satellite crop disease risk **`Currently unsuitable` (blocked)**; scoped standalone leaf-image CV module (`PlantVillage`/`PlantDoc`) strictly as non-satellite supplementary vision benchmark only. | **Remaining data blocker (blocked)** |

---

## 2. Target-Specific Readiness Summary

Full 12-dimension machine-readable evidence is published in [`AGRIFUSION_TARGET_READINESS_MATRIX.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_READINESS_MATRIX.json).

| Target | SHC Time-Dep Eligible / Unique Coords | WoSIS Available (Spatial Elig `~100m`) | Readiness Decision | Primary Blocker Preventing `Ready` Status |
|---|---:|---|---|---|
| **Soil pH** *(Priority 1)* | `4,450,177` / `2,579,622` | `896` H2O (`9`), `278` CaCl2, `262` KCl (`0` modern post-2013 100m+date) | **Conditionally suitable** | Unevaluated spatial holdout; missing per-row reagent/ratio, depth, numeric GPS accuracy; point S2 extractor lacks SWIR/Red-Edge bands. |
| **Soil Organic Carbon** *(Priority 1)* | `4,450,177` / `2,579,622` (`%`) | `1,102` (`173` circa-100m, `g/kg`; `684` Walkley-Black) | **Conditionally suitable** | Unvalidated baseline metrics; unrecorded Walkley-Black vs combustion method in SHC; bare-soil vs canopy stratification pending. |
| **Nitrogen** | `3,774,074` / `2,174,487` (`Avail N kg/ha`) | `231` Total N (`96` circa-100m, `g/kg`) | **Conditionally suitable** *(SHC Avail-N only)* | `736,746` raw zero/outlier cells in SHC; management/urea timing volatility; cannot pool SHC available N with WoSIS total N. |
| **Electrical Conductivity** | `4,447,844` | `137` (1:2), `311` (1:2.5), `296` (sat paste) | **Conditionally suitable** | Missing per-point extraction ratio (>2x spread between 1:2.5 and paste) and irrigation context. |
| **Phosphorus** | `4,425,876` | `62` P-retention (`0` Olsen/Bray equiv.) | **Requires additional data** | High within-village CV (`0.542` AP audit), unknown Olsen vs Bray method, fertilizer management dominates. |
| **Potassium** | `4,432,099` | `0` exchangeable K | **Requires additional data** | High within-village CV (`0.384` AP audit), zero WoSIS cross-check, management heterogeneity. |
| **S, Zn, Fe, Cu, Mn, B** | `3,768,141` (`B`) – `4,402,458` (`Fe`) | `0` | **Requires additional data** | Heavy portal zero noise (`737,664` raw B anomalies) and weak/indirect spectral physics without extractant/trial metadata. |
| **WoSIS Texture/CEC/BD/AWC** | `n/a` | `304`–`1,002` horizons (`0` post-2013 100m+date) | **Requires additional data** | Zero modern satellite alignment and direct training-overlap risk with SoilGrids 250m. |
| **Crop Disease Risk** | `0` | `0` | **Currently unsuitable** | Zero georeferenced dated crop pathology labels; leaf-image benchmarks (`PlantVillage`/`PlantDoc`) cannot validate satellite pixels. |

---

## 3. Target Leakage Prevention & Allowlist/Denylist Rules

Implemented in [`feature_allowlist.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/feature_allowlist.py) and codified in [`AGRIFUSION_TARGET_FEATURE_ALLOWLIST.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_FEATURE_ALLOWLIST.json):

- **Allowed predictors (`dynamic_multimodal`, `38` covariates):** Sentinel-1 SAR (`s1_vv_db_mean`, `s1_vh_db_mean`, `s1_vv_vh_ratio_linear`, `s1_vh_vv_ratio_linear`, `s1_rvi_mean`, `s1_days_before_ref`), Sentinel-2 (`s2_ndvi_mean`, `s2_days_before_ref`), Landsat 8/9 C2 L2 (`ls_ndvi_mean`, `ls_evi_mean`, `ls_savi_mean`, `ls_ndwi_mean`, `ls_ndmi_mean`, `ls_bsi_mean`, `ls_lst_c_mean`, `ls_st_qa_k_mean`, `ls_valid_pixel_pct`, `ls_days_before_ref`), Open-Meteo ERA5-Land `7d`/`30d`/`90d` historical weather windows (`15` predictors), and Copernicus DEM GLO-30 UTM terrain (`10` static predictors).
- **Strictly denied columns (`98` column keys + external joins):**
  1. Target self & all `29` SHC/WoSIS co-measured lab assay columns (prevents co-assay leakage unattainable during remote-sensing-only field inference).
  2. Identifiers, grouping/block keys, admin strings, and raw `latitude`/`longitude` (forces regional physical generalization rather than spatial memorization).
  3. Temporal metadata/acquisition timestamps and forecast rows (`is_forecast=True`, `obs_date > sampling_date`).
  4. `shc_village_aggregates` & `shc_district_summaries` overlapping survey years/villages.
  5. `soilgrids_250m_*` same-target predictions (restricted to independent benchmark baseline evaluation due to WoSIS training-sample overlap).
  6. Quality/completeness/outlier flags (`ml_eligible_flag`, `completeness_tier`, `outlier_count`, `pk_ml_advisory`).

---

## 4. Revalidated Pilot Dataset (`v0.2.0`) Verification

Preserved Phase 4's `v0.1.0` Parquet intact (`services/api/data/pilot/phase4_step6/`) and emitted new versioned dataset `services/api/data/pilot/phase5_step1/agrifusion_phase5_pilot_v0.2.0.parquet` + `provenance_manifest.json`:

| Metric | Value Verified in `v0.2.0` Parquet & Manifest |
|---|---|
| Rows × Columns | **300 × 136** (`300` unique `sample_uid`, `0` duplicates) |
| Compression / Size / SHA-256 | Zstandard (`170,345` bytes), `6a0a0b2e6e7e5c97f0fc66e3e1ac675466455fbb0f78f8b9c342e7c87db68bc8` |
| Complete / Partial / Excluded / Failed | **`117`** complete / **`90`** partial / **`93`** excluded or terrain-only / **`0`** total failures |
| Target-eligible SHC counts (`present / eligible / w/ sat`) | pH `200/186/180`, OC `200/186/180`, N `177/163/157`, P `190/176/170`, K `189/175/169`, EC `200/186/180` |
| Target-eligible WoSIS counts (spatial+exact post-2013) | **`0`** across all WoSIS targets (`0` horizons pass both spatial & modern exact-day guards) |
| Modality Missingness (`%` of 300) | S1 `47.00%` (`159` avail), S2 `53.00%` (`141` avail), Landsat `47.67%` (`157` avail), Weather `31.00%` (`207` avail), Terrain `1.33%` (`296` avail) |
| Weather Validation Statuses | `valid_strict_cutoff_le_ref`: **`207`** (`100.0%` 30d/90d daily coverage), `missing_sampling_date`: `14`, `imprecise_year_only`: `79` |
| Future Satellite Acquisitions (`acq > sample_date`) | **`0`** |
| Future Weather Observations (`wx_latest > sample_date`) | **`0`** |
| Credential Secret Pattern Hits | **`0`** (`38` redacted URL query markers preserved safely) |

---

## 5. Regression & Infrastructure Verification

- **Backend unit & regression suite (`unittest discover -s tests -v` inside `openfarm-api-1`):** **`42/42` passed in `0.200 s`** (all Phase 3–4 tests intact + 3 new Phase 5 Step 1 temporal provenance & leakage guard tests passing).
- **Frontend verification:** `next lint` **`No ESLint warnings or errors`**; `tsc --noEmit` **`passed`**; Node 20 production build inside `openfarm-web` Docker image **`passed`**.
- **Live services & HTTP checks (`docker compose ps`):** All `8` containers (`api`, `db`, `minio`, `ml-processor`, `processor`, `redis`, `tiler`, `web`) healthy; `http://localhost:3000/` (`200`), `http://localhost:3000/en` (`200`), `http://localhost:8000/docs` (`200`), `http://localhost:8000/openapi.json` (`76` routes), `http://localhost:8080/healthz` (`200`), `http://localhost:9000/minio/health/live` (`200`).
- **Database integrity preservation:** Zero database deletions, zero volume resets. Field 43 (`4.4727 ha`: `174` S2 rasters, `13` S1 obs, `14` Landsat obs, `368` weather days, `1` terrain row, `1` SoilGrids profile), Field 11 (`0.9778 ha`: `5` S2 rasters, `8` S1 obs, `14` Landsat obs, `366` weather days, `1` terrain row, `1` SoilGrids profile), WoSIS (`1,192` ML horizons), SHC (`5,181,660` points; `374,146` village rows; `2,861` district rows), and boundary detections (`119` rows) all verified intact; live `build_field_multimodal_snapshot` on Field 43 verified cleanly.

---

## 6. Recommended Next Actions for Phase 5 — Step 2

1. **Pre-deduplicate SHC exact coordinates & add strict district/state polygon bounds check** (filtering out coordinate transposition typos like `6_73_shc_2023-24.877`).
2. **Implement spatial-tile/grid-batched caching** (pre-grouping `0.1°` Open-Meteo archive cells, local `1°` Copernicus DEM COGs, and tile-grouped STAC queries + expanding point S2 extraction to include B02/B03/B04/B08/B11/B12 bands) per [`AGRIFUSION_EXTRACTION_SCALABILITY_PLAN.md`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_EXTRACTION_SCALABILITY_PLAN.md).
3. **Construct metric Equal-Area spatial block splits + independent state holdouts + temporal split** (`2023-24` train vs `2024-25` test) BEFORE any model fitting on a pre-deduplicated 5,000–10,000 point priority development subset targeting **Soil pH** and **Soil Organic Carbon (`soil_shc_oc_pct`)**.
4. **Keep Crop Disease Risk (`satellite`) paused** unless prospective field-verified pathology data is collected; evaluate a separate standalone leaf-image CV pipeline (`PlantVillage`/`PlantDoc`) only under explicit user approval.

---

## 7. Phase 5 — Step 1 Deliverables

1. [`PHASE_5_STEP_1_BLOCKER_RESOLUTION_REPORT.md`](file:///c:/OpenFarm/OpenFarm/PHASE_5_STEP_1_BLOCKER_RESOLUTION_REPORT.md)
2. [`AGRIFUSION_TARGET_READINESS_MATRIX.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_READINESS_MATRIX.json)
3. [`AGRIFUSION_TARGET_FEATURE_ALLOWLIST.json`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_FEATURE_ALLOWLIST.json)
4. [`AGRIFUSION_TEMPORAL_PROVENANCE_REPORT.md`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TEMPORAL_PROVENANCE_REPORT.md)
5. [`AGRIFUSION_EXTRACTION_SCALABILITY_PLAN.md`](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_EXTRACTION_SCALABILITY_PLAN.md)
6. [`services/api/data/pilot/phase5_step1/agrifusion_phase5_pilot_v0.2.0.parquet`](file:///c:/OpenFarm/OpenFarm/services/api/data/pilot/phase5_step1/agrifusion_phase5_pilot_v0.2.0.parquet) & [`services/api/data/pilot/phase5_step1/provenance_manifest.json`](file:///c:/OpenFarm/OpenFarm/services/api/data/pilot/phase5_step1/provenance_manifest.json)
