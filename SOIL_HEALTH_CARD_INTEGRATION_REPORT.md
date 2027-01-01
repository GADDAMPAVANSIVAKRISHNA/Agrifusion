# Phase 4 — Step 2: India Soil Health Card (SHC) Dataset Integration Report

**Completion Date:** 2026-12-10  
**Scope:** Phase 4 — Step 2 ONLY (Source audit, legally accessible SHC/SLUSI data retrieval & cleaning, PostgreSQL/PostGIS integration, hierarchical & coordinate APIs, AI/ML P & K suitability verification, Soil tab UI integration, and full testing). Model training and subsequent Phase 4 steps were NOT started.

---

## 1. Sources Inspected, Licensing & Access Findings

| Source | Inspection Findings | Granularity | License | Integration Decision |
| :--- | :--- | :--- | :--- | :--- |
| **1. Bharat Atlas / SLUSI Soil Health Map**<br>https://bharatlas.com/view/slusi_soil_health | JSON-LD metadata & direct open download (`SLUSI_SHC.parquet`, `316,787,572 bytes`) matched local `PHASE_2_DATA\02_India_SoilHealthCard\SLUSI_SHC.parquet`; covers 5 SHC cycles (`2015-17` to `2024-25`). | **Individual point GPS samples** (`EPSG:4326`, 5,187,225 raw rows) | **CC0-1.0 Universal** (Public Domain; free, no API key required) | **Integrated in full** (`5,181,660` validated India point samples) |
| **2. Official DAC Soil Health Card Portal**<br>https://soilhealth.dac.gov.in/ | Public React SPA; no bulk open academic API provided (access restrictions respected, zero bypasses). Existing legal open aggregate export `Downloads\soil-nutrient-analysis.csv` (`1,096,830,060 bytes`, `10,853,209` long rows for `2023-24` & `2024-25`) covers **32 states / 738 districts** across India. | **Village-level aggregated category counts** (`Low/Medium/High`, `Deficient/Sufficient`, `Acidic/Neutral/Alkaline`, `Saline/Non-Saline`; `has_gps = False`) | **NDSAP / Gov. of India Open Data** (`soilhealth.dac.gov.in`) | **Integrated losslessly** (`374,146` pivoted village-cycle rows; no fake GPS) |
| **3. Google Research India Soil Health Card**<br>https://github.com/google-research-datasets/india-soil-health-card | Repository (`updated 2026-07-06`) hosts Python/GCS/Spanner scraper code + R comparison scripts (`MSAnalysis/*.R`) and `india_shape.geojson`. No raw SHC datasets are hosted on GitHub or open buckets. Verified via `InitialCheck.R`: ~25.7% portal GPS gaps & `0.11%` out-of-India points. | Documentation & reference methodology | **Apache-2.0** (code only) | Referenced for schema validation (`pH, EC, OC, N, P, K, S, Zn, Fe, Mn, Cu, B`) and P/K variability methodology |

---

## 2. Dataset Audit & Record Counts

### 2.1 Nutrient Availability Across Both Integrated SHC Datasets (All 12 Target Properties Supported)

| Property | SLUSI Point Unit | SLUSI Valid Range | SLUSI Outliers / Zeros Nulled | DAC Village Aggregate Status Classes |
| :--- | :---: | :---: | ---: | :--- |
| **Nitrogen (N)** | `kg/ha` | `(0, 2000]` | 736,746 *(mostly `0` placeholders)* | `Low / Medium / High` counts |
| **Phosphorus (P)** | `kg/ha` | `(0, 500]` | 29,820 *(incl. 26,707 zeros & extreme typos)* | `Low / Medium / High` counts |
| **Potassium (K)** | `kg/ha` | `(0, 2500]` | 22,938 *(incl. 20,802 zeros & typos)* | `Low / Medium / High` counts |
| **Organic Carbon (OC)** | `%` | `(0, 15]` | 21,645 | `Low / Medium / High` counts |
| **Soil pH** | `pH` | `[2.5, 11.5]` | 17,244 *(incl. `0`, negatives, `2.24e20`)* | `Acidic / Neutral / Alkaline` counts |
| **Electrical Conductivity (EC)** | `dS/m` | `[0.0, 100.0]` | 2,445 | `Non Saline / Saline` counts |
| **Sulphur (S)** | `ppm` (`mg/kg`) | `(0, 500]` | 223,375 | `Sufficient / Deficient` counts |
| **Zinc (Zn)** | `ppm` | `(0, 50]` | 98,366 | `Sufficient / Deficient` counts |
| **Iron (Fe)** | `ppm` | `(0, 500]` | 105,212 *(coalesced `Fe` + `fe_1`)* | `Sufficient / Deficient` counts |
| **Copper (Cu)** | `ppm` | `(0, 50]` | 143,868 | `Sufficient / Deficient` counts |
| **Manganese (Mn)** | `ppm` | `(0, 500]` | 106,261 | `Sufficient / Deficient` counts |
| **Boron (B)** | `ppm` | `(0, 30]` | 737,664 *(mostly `0` placeholders)* | `Sufficient / Deficient` counts |

### 2.2 Original vs. Cleaned Counts & Geographical Coverage

- **SLUSI GPS Point Dataset (`shc_samples`):**
  - Raw Parquet rows: **`5,187,225`** (`80` row groups, zero duplicate `id` keys)
  - Dropped invalid/placeholder coordinates (`(0.42°E, 0.23°N)`, `(17.85°E, 8.68°N)`, etc. outside `lat 6°–38°N, lon 67°–98.5°E`): **`5,565`**
  - Cleaned India point rows loaded: **`5,181,660`** across **33 states/UTs** and **761 LGD district codes** (`2023-24`: `3,750,809`, `2024-25`: `733,204`, `2017-19`: `301,280`, `2019-21`: `216,223`, `2015-17`: `180,144`)
  - AI/ML base-eligible subset (`ml_base_eligible = True`: valid India GPS + `2023-24`/`2024-25` + clean `OC` & `pH`): **`4,452,391`**
  - `Fe` + `fe_1` schema split across survey cycles resolved via coalescing; LGD state/district names enriched from official codebooks.
- **DAC Village Aggregate Dataset (`shc_village_aggregates`):**
  - Raw CSV rows (`soil-nutrient-analysis.csv`): **`10,853,209`** (`2024-25`: `7,099,911`; `2023-24`: `3,753,298`; `0` invalid/unmapped rows)
  - Pivoted cleanly to **1 row per `(year, state, district, block, village)`**: **`374,146` village-year records** spanning **32 states** and **738 districts** (`spatial_granularity = "village_aggregate"`, `has_gps = False`).
- **Materialized District Summaries (`shc_district_summaries`):**
  - **`2,861` district-cycle rows** joining SLUSI nutrient medians with DAC village test counts.

---

## 3. AI/ML Readiness & P/K Scientific Suitability Verification

Empirical audit across **3,805 Andhra Pradesh villages (`>= 10` samples each, `2023-24`)** quantified within-village coefficient of variation (`CV`):
- **pH:** median CV = **`0.047`** (`4.7%`) → high spatial stability → **Tier 1 primary ML target** (`oc_pct` CV = `0.372`, `ph`, `ec_ds_m`)
- **N:** median CV = **`0.283`** (`28.3%`), but `~14.2%` national raw `0` placeholders (`736,746` cells) and strong OC estimation collinearity → **Tier 2 secondary / soil-forming** (strictly after `N > 0` filtering)
- **Potassium (K):** median CV = **`0.384`** (`38.4%`) and **Phosphorus (P):** median CV = **`0.542`** (`54.2%`) → highest plot-to-plot variance inside single villages, missing direct Sentinel-2 optical/SWIR absorption bands, strong recent-fertilizer confounding, and extraction-method heterogeneity.
- **Conclusion:** Cleaned `P` and `K` are **NOT scientifically suitable as primary standalone satellite-regression targets**; they are flagged `pk_ml_advisory = "auxiliary_management_sensitive"` (Tier 3) for multi-source district/village prior conditioning or spatially regularized modeling with explicit uncertainty intervals.

---

## 4. Files Created or Modified

**Backend (`services/api/`):**
- [services/api/app/core/shc_etl.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/shc_etl.py) — Streaming village CSV pivoter, vectorized SLUSI cleaner/outlier logger, LGD joiner, idempotent PostgreSQL loader, and manifest exporter
- [services/api/app/core/shc_service.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/shc_service.py) — Async PostGIS proximity service (`ST_DWithin` GIST + spherical `Geography` distance) and hierarchical lookup queries
- [services/api/app/models/tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py) — Added `ShcSample`, `ShcVillageAggregate`, `ShcDistrictSummary` (kept isolated from `soil_profiles` and `wosis_*`)
- [services/api/alembic/versions/0016_add_shc_tables.py](file:///c:/OpenFarm/OpenFarm/services/api/alembic/versions/0016_add_shc_tables.py) — PostGIS schema + GIST & B-tree indexes (`alembic_version = 0016`)
- [services/api/app/schemas/shc.py](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/shc.py), [services/api/app/routers/shc.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/shc.py), & [services/api/app/main.py](file:///c:/OpenFarm/OpenFarm/services/api/app/main.py)
- [services/api/data/shc/shc_audit_manifest.json](file:///c:/OpenFarm/OpenFarm/services/api/data/shc/shc_audit_manifest.json)
- [services/api/tests/test_shc_integration.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_shc_integration.py) — 5 unit & data-cleaning tests

**Frontend (`apps/web/`):**
- [apps/web/src/lib/api.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/lib/api.ts) — Added `ShcFieldContextResponse` and `soilApi.getShcContext()`
- [apps/web/src/components/field/soil-tab.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/field/soil-tab.tsx) — Added clearly badged **India Soil Health Card (Regional Reference)** section showing nearby SLUSI GPS sample counts, 12-nutrient medians/IQRs, DAC village aggregate counts (`No GPS`), and P/K & separation disclosures
- [apps/web/messages/en.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/en.json) & [apps/web/messages/es.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/es.json)

---

## 5. Verification & Test Results

- **Unit & Regression Suite (`docker exec openfarm-api-1 python -m unittest discover -s tests -v`):** **`19/19` PASSED** (`0.039s`) across Phase 3 (`9`), Phase 4 Step 1 WoSIS (`5`), and Phase 4 Step 2 SHC (`5`).
- **Repeated Ingestion Idempotency Check:** Re-running `ingest_shc_datasets` on real Chittoor/Tirupati subsets (`696` SLUSI rows + `4` pivoted village rows) produced **`INSERT 0 0` on `shc_samples`** and kept exact DB totals unchanged (`shc_samples = 5,181,660`, `shc_ml_base_eligible = 4,452,391`, `shc_village_aggregates = 374,146`, `shc_district_summaries = 2,861`).
- **Live Authenticated API Verification (`AgriFusion Test Farm` / `Field 43`, Andhra Pradesh):**
  - `GET /healthz` → `200 OK`
  - `GET /v1/shc/summary` → `200` (`108.8 ms`): `5,181,660` SLUSI pts, `374,146` village rows, `33` states, `765` summary district keys
  - `GET /v1/shc/states` → `200` (`21.3 ms`, `33` states/UTs) & `GET /v1/shc/districts?state_code=28` → `200` (`16.7 ms`, `86` district-cycle rows)
  - `GET /v1/shc/villages?state_code=28&district_code=503&limit=2` → `200` (`25.0 ms`, `1,258` Chittoor village-cycle rows, `has_gps=False`, `spatial_granularity="village_aggregate"`)
  - `GET /v1/shc/samples?state_code=28&latitude=13.628&longitude=79.419&radius_km=25&ml_eligible_only=true&limit=2` → `200` (`182.5 ms`)
  - `GET /v1/fields/{fid43}/soil/shc-context?radius_km=25` → **`200` (`105.0 ms`)**: **`500` SLUSI GPS samples (capped) within 25 km (`nearest = 0.65 km`, `403` ML-eligible), `10` matched Chittoor village aggregates**, full 12-nutrient medians (`N=213 kg/ha, P=27 kg/ha, K=246 kg/ha, OC=0.505%, pH=7.9, EC=0.11 dS/m, S=24 ppm, Zn=1.015 ppm, Fe=6.06 ppm, Cu=0.935 ppm, Mn=7.519 ppm, B=1.99 ppm`).
  - **Source Separation Confirmed:** Existing Field 43 WoSIS (`wosis_profiles = 221`, `wosis_obs = 9,456`, `/wosis-nearby -> 200`, `173.27 km`) and SoilGrids (`source = 'soilgrids'`, `6` layers, `/soil -> 200`) remain completely intact.
- **Frontend Build & Runtime:** `openfarm-web` Docker image rebuilt (`next lint`, `tsc --noEmit`, `next build` passed) and `http://localhost:3000` returns `HTTP 200`.

---

## 6. Remaining Limitations

1. **DAC Official Portal API Restriction:** `soilhealth.dac.gov.in` restricts bulk programmatic academic API queries; village counts rely on the accessible `2023-24` / `2024-25` open village nutrient aggregate snapshot rather than live per-card pulls.
2. **Legacy SHC Sample Metadata:** `702,450` SLUSI rows from cycles `2015-17`, `2017-19`, and `2019-21` lack `computedID` and explicit collection dates and rely on coordinate-bounded regional grouping.
3. **Soil Health vs. Direct Plot Measurement:** SLUSI GPS points (`nearest = 0.65 km` for Field 43) and DAC village aggregates reflect neighboring plots/villages; they enrich regional baselines and contextual advisories but do not substitute for an on-farm laboratory soil test.
