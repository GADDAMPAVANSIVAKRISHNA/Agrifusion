<div align="center">

# AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture

*Built non-destructively on [OpenFarm](https://github.com/superzero11/OpenFarm) (BSD-3-Clause)*

![Status: Research & Offline Demo](https://img.shields.io/badge/Status-Research%20%26%20Offline%20Demo-amber)
![Production Approved: False](https://img.shields.io/badge/Production%20Approved-False%20(Gates%2010%20%26%2015%20BLOCKED)-red)
![Docker Services: 9/9 Healthy](https://img.shields.io/badge/Docker%20Services-9%2F9%20Healthy-brightgreen)
![Trained Bundles: 92 / 98 Heads](https://img.shields.io/badge/Trained%20Models-92%20Bundles%20%7C%2098%20Heads-blue)
![Checksums: 668/668 + 32/32](https://img.shields.io/badge/SHA--256%20Checksums-668%2F668%20%2B%2032%2F32%20PASS-brightgreen)
![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)

**Multi-sensor satellite earth observation + Indian soil surveys + historical climate & terrain + reproducible spatial ML/DL + isolated CPU inference serving + full-stack precision agriculture dashboard.**

</div>

> **Scientific Governance & Honesty Notice (`PRODUCTION_APPROVED = false`):**
> AgriFusion integrates an isolated opt-in CPU inference worker, authenticated `/v1/ai-soil*` APIs, a Next.js **AI Soil** tab, and a standalone Streamlit evaluation dashboard (`v2.1 Final`) exclusively for **research and offline `dev_fixture` demonstration**.
> - **Gate 10** (calibrated field-level prediction intervals) and **Gate 15** (prospective blind field-level soil laboratory validation) remain **`BLOCKED`**. Confidence percentages and interval bounds are enforced as `NULL` via PostgreSQL `CheckConstraint`s.
> - **Soil Organic Carbon (`oc_pct_clean`)** is measured/predicted as **percentage organic carbon by weight (`% OC`)** — **never** conflated with SoilGrids **carbon stock (`topsoil_soc_stock_t_ha`, `t/ha`)**.
> - **SHC pH Lab Method Caveat:** Public India SHC/SLUSI CSV releases do **not** record per-sample extraction ratios (e.g., `1:2` vs `1:2.5 soil:water`). Only **ISRIC WoSIS** provides explicit per-row assay metadata (`ph_h2o`, `ph_cacl2`, `ph_kcl`).
> - **Immutability:** Confirmatory **Cohort A (`n=948`)** was permanently evaluated in Phase 7 Step 4; **Retrospective Test (`n=1,500`)** was exposed on `2026-12-17`. Neither is an untouched future holdout.
> - **Crop Disease Detection:** **`Not Evaluated`** (`0` trained classifiers, `0` georeferenced Indian pathology labels — **zero fabricated accuracy/F1 scores**).

---

## Visual Overview (Real Verified Captures & Diagrams)

### Final System Architecture
![AgriFusion Final System Architecture](services/api/model_development/phase8_step8_output/diagrams/diag_01_final_system_architecture.png)

### Authoritative 10-Head Regression Benchmark (`Dev Val` vs `Retro Test` vs `Confirmatory Cohort A`)
![Authoritative 10-Head MAE Comparison](services/api/model_development/phase8_step8_output/charts/chart_01_final_10head_mae_comparison.png)

### Verified Live Application Screenshots (`Google Chrome`, Desktop `1440×900` & Mobile `390×844`)
<p align="center">
  <img src="services/api/model_development/phase8_step8_output/demo_screenshots/02_ai_soil_top_results_desktop_1440x900.png" width="49%" alt="AI Soil Tab Desktop" />
  <img src="services/api/model_development/phase8_step8_output/demo_screenshots/03_ai_soil_availability_reliability_desktop_1440x900.png" width="49%" alt="Data Availability and Reliability Desktop" />
</p>
<p align="center">
  <img src="services/api/model_development/phase8_step8_output/demo_screenshots/08_streamlit_v21_overview_desktop_1440x900.png" width="49%" alt="Streamlit v2.1 Overview Desktop" />
  <img src="services/api/model_development/phase8_step8_output/demo_screenshots/09_streamlit_v21_classification_desktop_1440x900.png" width="49%" alt="Streamlit v2.1 Classification Audit" />
</p>
<p align="center">
  <img src="services/api/model_development/phase8_step8_output/demo_screenshots/05_ai_soil_drawer_top_mobile_390x844.png" width="26%" alt="AI Soil Mobile Top" />
  <img src="services/api/model_development/phase8_step8_output/demo_screenshots/06_ai_soil_history_mobile_390x844.png" width="26%" alt="AI Soil Mobile History" />
  <img src="services/api/model_development/phase8_step8_output/demo_screenshots/10_streamlit_v21_overview_mobile_390x844.png" width="26%" alt="Streamlit Mobile Overview" />
</p>

All 10 real captures (including OpenFarm home, repeat-run history badges, and FastAPI Swagger UI) live under [`services/api/model_development/phase8_step8_output/demo_screenshots/`](services/api/model_development/phase8_step8_output/demo_screenshots/).

---

## Table of Contents
1. [Project Overview & Objectives](#1-project-overview--objectives)
2. [Project Phases Completed](#2-project-phases-completed)
3. [System Architecture & Service Topology](#3-system-architecture--service-topology)
4. [Datasets & Spatial Splitting Strategy](#4-datasets--spatial-splitting-strategy)
5. [All Model Evaluation Scores (92 Bundles / 98 Heads)](#5-all-model-evaluation-scores-92-bundles--98-heads)
6. [Scientific Findings & Known Limitations](#6-scientific-findings--known-limitations)
7. [Isolated AI Inference Worker & Security Benchmarks](#7-isolated-ai-inference-worker--security-benchmarks)
8. [15 Deployment Readiness Gates](#8-15-deployment-readiness-gates)
9. [Main Source Code Files & Repository Map](#9-main-source-code-files--repository-map)
10. [Technology Stack](#10-technology-stack)
11. [Quick Start, Startup & Shutdown Commands](#11-quick-start-startup--shutdown-commands)
12. [Testing, Integrity & What Is Excluded From Git](#12-testing-integrity--what-is-excluded-from-git)
13. [Upstream Credit & License](#13-upstream-credit--license)

---

## 1. Project Overview & Objectives
**AgriFusion** extends the open-source **OpenFarm** crop intelligence platform into a scientifically audited, end-to-end multimodal AI research system focused on Indian agricultural soil intelligence:
- **Multi-Sensor Earth Observation:** Sentinel-2 L2A optical (`NDVI`, `EVI`, `SAVI`, `NDWI`, `NDMI` with corrected BOA offset scaling), Sentinel-1 SAR (`VV`, `VH`, `RVI`, ascending/descending orbit metadata), and Landsat 8/9 Collection 2 Level-2 (`SR` + thermal `ST_B10`).
- **Measured & Modeled Soil Reference Data:** Integrates **5.18M** India Soil Health Card (SHC/SLUSI) GPS records, **374K** village-year aggregates, **2,861** district summaries, **ISRIC WoSIS India** laboratory profiles (`9,456` observations / `1,192` ML horizons), and global **ISRIC SoilGrids v2.0** (`250 m`, `t/ha` SOC stock).
- **Historical Climate & Terrain:** ERA5-Land daily climate (`GEE`), Open-Meteo historical weather & 7-day forecast, Copernicus DEM GLO-30, and MERIT Hydro (`upa` TWI), including a paired `75,073`-day ET₀ bias audit (`GEE - OM = -0.9001 mm/day`, `MAE = 0.9728`).
- **Rigorous Spatial AI/ML Benchmarking:** Evaluated **`92` saved model bundles (`98` prediction heads: `49` Soil pH + `49` Organic Carbon)** across linear baselines, Random Forest, XGBoost, hyperparameter optimization, 16-configuration modality ablations, 1D Temporal CNN / Transformer hybrids, and multitask cross-task attention architectures using strict **50 km EPSG:7755 spatial blocking** (seed `42`).
- **Production-Pattern Isolation & Scientific UI:** Serves frozen bundles through a hardened, zero-port, non-root, read-only CPU microservice (`openfarm-ai-soil-inference-1`), authenticated FastAPI endpoints (`/v1/ai-soil*`), a bilingual (`EN`/`ES`) responsive **AI Soil** tab in Next.js, and a read-only **Streamlit v2.1 Final** research evaluation dashboard.

---

## 2. Project Phases Completed
| Phase | Scope | Key Verified Outcome |
|---|---|---|
| **Phase 1–2** | OpenFarm setup, Google OAuth, local fonts, Silo S3, FTW boundary detection | Full Docker stack running locally on Windows with Indian test farms (`Field 11`, `Field 43`) |
| **Phase 3** | Scientific corrections | BOA reflectance scaling, separate `NDMI`, GDD & backfill fixes, SOC stock / AWC / sampling-zone corrections |
| **Phase 4** | Dataset integration (6 steps) | SHC (`5,181,660` GPS), WoSIS (`9,456` obs), Sentinel-1, Landsat 8/9, ERA5-Land + DEM/MERIT, readiness audit |
| **Phase 5** | Cleaning, extraction & multimodal fusion | `5,124,657` canonical SHC records, `10,000` multimodal samples, `126` allowlisted predictors, 50 km EPSG:7755 splits |
| **Phase 6** | Model development (Steps 1–8) | `92` saved bundles / `98` heads across Baseline (`8`), RF (`2`), XGB (`2`), Opt (`4`), Ablation (`52`), Temporal DL (`18`), Multitask DL (`6`) |
| **Phase 7** | Independent confirmatory evaluation (Steps 1–6) | `948`-site Cohort A evaluated under frozen protocol, Holm-Bonferroni tests, Moran's I, block influence, Streamlit v2.0 |
| **Phase 8** | Integration, reliability, worker, UI & final polish (Steps 1–8) | Feature adapter, spatial support audit, unified inference engine, 7-pillar reliability policy, Option D worker, API, Next.js AI Soil tab, Chrome desktop/mobile verification (`10` real screenshots), Streamlit v2.1 Final |

---

## 3. System Architecture & Service Topology
| Container / Process | Port | Role | Security / Key Notes |
|---|---|---|---|
| `openfarm-web-1` | `:3000` | Next.js 14 + NextAuth Google OAuth + `AI Soil` tab | Local IBM Plex fonts, EN/ES i18n, MapLibre, ECharts, `27/27` static pages |
| `openfarm-api-1` | `:8000` | FastAPI backend (`81` OpenAPI paths, `6` AI Soil routes) | JWT + `X-Org-Id` RBAC, rate limits, idempotency, `live_gee_blocked=403` |
| `openfarm-db-1` | `:5432` | PostgreSQL 16 + PostGIS (Alembic `0020`) | Existing data untouched + isolated `ai_soil_prediction_jobs` & `ai_soil_predictions` (`4` `CheckConstraint`s) |
| `openfarm-redis-1` | `:6379` | Broker & queues (`default`/`celery`, `ml`, `ai_soil_inference`) | Heartbeat TTL 30s, cooperative cancellation keys TTL 3600s |
| `openfarm-processor-1` | — | Celery worker (S2, S1, Landsat, weather, soil, alerts) | Existing OpenFarm ingestion preserved |
| `openfarm-ml-processor-1` | — | Celery ML worker (FTW field boundary detection) | Upstream pretrained segmentation |
| `openfarm-tiler-1` | `:8080` | TiTiler dynamic COG tile server | Serves S2/S1/Landsat Cloud-Optimized GeoTIFFs |
| `openfarm-minio-1` | `:9000–9001` | `pgsty/silo` S3-compatible object storage + console | Field assets & COGs |
| `openfarm-ai-soil-inference-1` | **None** | Opt-in isolated CPU AI worker (`--profile ai-inference`) | `python:3.11-slim`, `uid/gid 10001`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges`, `2 GiB` / `1.0` CPU |
| **Streamlit v2.1 Final (host)** | `:8501` | Read-only Model Performance Evaluation Dashboard | Host Python 3.14, Streamlit `1.62.0`, Plotly `6.9.0` |

---

## 4. Datasets & Spatial Splitting Strategy

### Live PostgreSQL Tables (Verified Exact Counts)
| Table | Exact Rows | Type & Role |
|---|---:|---|
| `shc_samples` | `5,181,660` | Public India SHC/SLUSI GPS point samples (`5,124,657` canonical after clone removal) |
| `shc_village_aggregates` | `374,146` | Village-year aggregates (never converted into fabricated GPS points) |
| `shc_district_summaries` | `2,861` | District-level summaries |
| `wosis_sites` / `wosis_profiles` | `142` / `221` | ISRIC WoSIS India reference locations & soil profiles |
| `wosis_observations` / `wosis_ml_horizons` | `9,456` / `1,192` | Depth-resolved lab observations with explicit assay codes (`ph_h2o`, `ph_cacl2`, `ph_kcl`) |
| `orgs` / `farms` / `fields` | `1` / `3` / `24` | OpenFarm workspace records (incl. Field 11 & Field 43) |
| `soil_profiles` / `soil_field_summary` | `2` / `2` | ISRIC SoilGrids v2.0 250 m global modeled summaries (`t/ha` SOC stock) |

### Spatial Block Partitions (`50 km` Grid in `EPSG:7755`, Seed `42`)
| Cohort / Split | Samples (`n`) | 50 km Blocks | Role |
|---|---:|---:|---|
| `Dev_Train_7000` | `7000` | `690` | 5-fold spatial CV model training |
| `Dev_Val_1500` | `1500` | `233` | External development validation (Step 8 model selection basis) |
| `Retro_Test_1500` | `1500` | `233` | Previously exposed retrospective test (2026-12-17); NOT untouched |
| `Cohort_A` | `948` | `59` | Primary registered confirmatory benchmark (permanently evaluated) |
| `Cohort_C` | `946` | `57` | Geographically valid terrestrial land-only sensitivity (excludes 2 offshore artifacts) |
| `Cohort_B` | `919` | `56` | Complete 5-modality availability subset |
| `Cohort_E_CompleteRaw126_Land` | `873` | `55` | Zero-imputation complete 126-feature terrestrial subset |
| `Cohort_C_outside_top3_blocks` | `475` | `54` | Terrestrial subset excluding the 3 dominant blocks (471 sites = 49.68% of Cohort A) |
| `Incomplete_Sat_Land` | `27` | `5` | Genuine partial/missing-satellite terrestrial locations |
| `NoDay0Sat_Land_634` | `634` | `40` | Terrestrial subset with ALL 126 tabular predictors strictly pre-Day-0 under shifted-90 weather |
| `HasDay0Sat_Land_312` | `312` | `33` | Terrestrial sites retaining Day-0 single-scene spectral summaries in 126-predictor models |

### Predictor Feature Sets (`126` Allowlisted Columns)
- **`44` static predictors:** ERA5-Land historical weather features + Copernicus DEM GLO-30 + MERIT Hydro (`upa` TWI).
- **`82` satellite predictors:** Sentinel-1 (`sigma0` in ML training vs PC RTC `gamma0` in live app — tracked under Gate 3), Sentinel-2 SR Harmonized spectral indices, Landsat 8/9 C2 L2 reflectance + thermal (`ST_B10`).
- **Temporal sequences (for `D05`, `M03`, `M05`):** Caps `s1=5`, `s2=32`, `ls=24` (`s1=['vv_db','vh_db','rvi']`, `s2=['ndvi','ndmi','bsi']`, `ls=['lst_c','ndvi']`); strict pre-reference cutoff check prevents future leakage.

---

## 5. All Model Evaluation Scores (`92` Bundles / `98` Heads)

> **Metric Clarification:** Soil pH (`ph_clean`, pH units) and Soil Organic Carbon (`oc_pct_clean`, `% OC`) are **continuous regression tasks**. `R²` is the dimensionless coefficient of determination (may be negative) — **not** classification accuracy.
> - **`*Retro Test` (`n=1,500`):** Exposed `2026-12-17` prior to Step 8 selection — **not untouched**.
> - **`†Confirmatory A` (`n=948`):** Permanently evaluated in Phase 7 Step 4 — **not untouched**.

### 5.1 Inventory by Phase 6 Step
| Step | Bundles | Scope |
|---|---:|---|
| Step 1 (Baseline) | `8` | Dummy (mean/median), Ridge, Lasso, ElasticNet |
| Step 2 (Untuned RF) | `2` | Random Forest baseline (pH & OC) |
| Step 3 (Untuned XGB) | `2` | XGBoost baseline (pH & OC) |
| Step 4 (Optimized) | `4` | Tuned RF & XGBoost (spatial CV + nested CV) |
| Step 5 (Ablation) | `52` | 16 multimodal feature-subset ablations |
| Step 6 (Temporal DL) | `18` | D01–D08 static MLP, 1D Temporal CNN, Transformer, Hybrid + ModDrop |
| Step 7 (Multitask DL) | `6` | M01–M05 shared MLP / 1D Temporal CNN / Cross-Task Attention + ModDrop |
| **Total** | **`92`** | **`86` single-target + `6` dual-head = `98` heads (`49` pH + `49` OC)** |

### 5.2 Formal Phase 6 Step 8 Selected Models (8 Selected Bundles / 10 Heads)
| Formal Role | Model ID | Target(s) | Family | Modality Scope | Dev Val MAE | Retro Test MAE* | Status |
|---|---|---|---|---|---:|---:|---|
| Recommended Soil pH Model | `S4_opt_xgboost_ph_clean` | `ph_clean` | `xgboost` | Full Multimodal (126 predictors) | 0.51865 | 0.48011 | `Not ready for deployment` |
| Recommended Soil Organic Carbon Model (Research DL) | `S6_D01_oc_pct_clean` | `oc_pct_clean` | `pytorch_single` | Weather + Terrain (44 static) | 0.24355 | 0.22823 | `Requires feature alignment` |
| Recommended Unbiased Tree Calibration Companion (Soil OC & Zero-Satellite pH) | `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | `random_forest` | weather, terrain | 0.25606 | 0.23825 | `Requires feature alignment` |
| Recommended Unified Multitask Research Model | `S7_M03` | `ph_clean,oc_pct_clean` | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.53467 | 0.47031 | `Not ready for deployment` |
| Recommended Ultra-Lightweight Static Model (Soil pH) | `S6_D01_ph_clean` | `ph_clean` | `pytorch_single` | Weather + Terrain (44 static) | 0.54552 | 0.48865 | `Requires feature alignment` |
| Recommended Linear Interpretable Baseline (Soil OC) | `S1_ridge_oc_pct_clean` | `oc_pct_clean` | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.27413 | 0.26173 | `Not ready for deployment` |
| Recommended Missing-Modality Fallback Multitask Model | `S7_M05` | `ph_clean,oc_pct_clean` | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | 0.54803 | 0.48845 | `Not ready for deployment` |
| Recommended Missing-Modality Fallback Single-Target Model (pH) | `S6_D05_moddrop15_ph_clean` | `ph_clean` | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | 0.54052 | 0.50398 | `Not ready for deployment` |

### 5.3 Authoritative 10-Head Comparison (`Dev CV` vs `Dev Val` vs `Retro Test` vs `Confirmatory Cohort A`)
| Model ID | Target | Phase Step | Dev CV MAE | Dev Val MAE (`n=1,500`) | Dev Val R² | Retro Test MAE (`n=1,500`)* | Confirmatory A MAE (`n=948`)† | Confirmatory A RMSE | Confirmatory A R² | Confirmatory A Bias | Block-Wtd MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | Step 4 (Optimized) | 0.54326 | 0.51865 | 0.4368 | 0.48011 | 0.54335 | 0.67887 | 0.6019 | -0.03331 | 0.72905 |
| `S6_D01_ph_clean` | `ph_clean` | Step 6 (Temporal DL) | 0.57034 | 0.54552 | 0.3611 | 0.48865 | 0.56195 | 0.72409 | 0.5471 | 0.05739 | 0.76247 |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | Step 6 (Temporal DL) | — | 0.54052 | 0.3893 | 0.50398 | 0.56704 | 0.72403 | 0.5472 | -0.04766 | 0.77852 |
| `S7_M03` | `ph_clean` | Step 7 (Multitask DL) | 0.57952 | 0.53467 | 0.3980 | 0.47031 | 0.61844 | 0.79597 | 0.4527 | -0.05186 | 0.77025 |
| `S7_M05` | `ph_clean` | Step 7 (Multitask DL) | 0.57611 | 0.54803 | 0.3589 | 0.48845 | 0.55221 | 0.71885 | 0.5536 | -0.12630 | 0.75791 |
| `S7_M05` | `oc_pct_clean` | Step 7 (Multitask DL) | 0.27469 | 0.24836 | 0.1711 | 0.22800 | 0.29403 | 0.54217 | 0.1642 | -0.05882 | 0.33473 |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | Step 6 (Temporal DL) | 0.27512 | 0.24355 | 0.1893 | 0.22823 | 0.29875 | 0.53025 | 0.2005 | -0.04266 | 0.33728 |
| `S7_M03` | `oc_pct_clean` | Step 7 (Multitask DL) | 0.27648 | 0.24449 | 0.1859 | 0.22515 | 0.30275 | 0.52403 | 0.2192 | -0.07783 | 0.32890 |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | Step 1 (Baseline) | 0.29574 | 0.27413 | 0.1122 | 0.26173 | 0.32498 | 0.56454 | 0.0938 | 0.00011 | 0.40141 |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | Step 5 (Ablation) | 0.27704 | 0.25606 | 0.1725 | 0.23825 | 0.33088 | 0.56262 | 0.1000 | 0.01367 | 0.36551 |

### 5.4 Complete Soil pH Scores — All 49 Prediction Heads (Ranked by Dev Val MAE)
<details>
<summary><b>Click to expand all 49 Soil pH (<code>ph_clean</code>) model scores</b></summary>

| Rank | Model ID | Phase Step | Family | Scope | Dev CV MAE | Dev Val MAE | Dev Val RMSE | Dev Val R² | Dev Val Bias | Retro Test MAE* | Retro Test RMSE* | Retro Test R²* |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `S4_opt_xgboost_ph_clean` | Step 4 (Optimized) | `xgboost` | Full Multimodal (126 predictors) | 0.54326 | 0.51865 | 0.67840 | 0.4368 | -0.09797 | 0.48011 | 0.62282 | 0.5316 |
| 2 | `S5_A13_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, landsat, weather, terrain | 0.55957 | 0.51885 | 0.67917 | 0.4355 | -0.12957 | 0.49271 | 0.63378 | 0.5150 |
| 3 | `S5_A12_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel2, landsat, weather, terrain | 0.54290 | 0.51932 | 0.67917 | 0.4355 | -0.08666 | 0.47484 | 0.61994 | 0.5359 |
| 4 | `S5_A12_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel2, landsat, weather, terrain | 0.55834 | 0.52015 | 0.68178 | 0.4312 | -0.12876 | 0.48875 | 0.62900 | 0.5223 |
| 5 | `S5_A10_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | weather, terrain | 0.55058 | 0.52032 | 0.68160 | 0.4314 | -0.11768 | 0.49197 | 0.63497 | 0.5132 |
| 6 | `S5_A13_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, landsat, weather, terrain | 0.54373 | 0.52108 | 0.67888 | 0.4360 | -0.09385 | 0.47606 | 0.61903 | 0.5373 |
| 7 | `S2_rf_ph_clean` | Step 2 (Untuned RF) | `random_forest` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.56177 | 0.52135 | 0.68336 | 0.4285 | -0.13130 | 0.49203 | 0.63477 | 0.5134 |
| 8 | `S4_opt_random_forest_ph_clean` | Step 4 (Optimized) | `random_forest` | Full Multimodal (126 predictors) | 0.56177 | 0.52135 | 0.68336 | 0.4285 | -0.13130 | 0.49203 | 0.63477 | 0.5134 |
| 9 | `S5_A14_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, weather, terrain | 0.56073 | 0.52422 | 0.68638 | 0.4234 | -0.13289 | 0.49712 | 0.63983 | 0.5057 |
| 10 | `S5_A10_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | weather, terrain | 0.53847 | 0.52437 | 0.68625 | 0.4237 | -0.08965 | 0.48255 | 0.63284 | 0.5164 |
| 11 | `S5_A14_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, weather, terrain | 0.54808 | 0.52559 | 0.69022 | 0.4170 | -0.09464 | 0.49214 | 0.63898 | 0.5070 |
| 12 | `S3_xgb_ph_clean` | Step 3 (Untuned XGB) | `xgboost` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.55139 | 0.52966 | 0.68653 | 0.4232 | -0.09230 | 0.48422 | 0.62618 | 0.5265 |
| 13 | `S7_M03_cap` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.58410 | 0.53032 | 0.69983 | 0.4006 | 0.00129 | 0.48916 | 0.64091 | 0.5040 |
| 14 | `S5_A04_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | weather | 0.53457 | 0.53241 | 0.69341 | 0.4116 | -0.11755 | 0.49304 | 0.64265 | 0.5013 |
| 15 | `S5_A04_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | weather | 0.53589 | 0.53300 | 0.69733 | 0.4049 | -0.10092 | 0.48898 | 0.64401 | 0.4992 |
| 16 | `S7_M03` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.57952 | 0.53467 | 0.70134 | 0.3980 | -0.03274 | 0.47031 | 0.62113 | 0.5341 |
| 17 | `S5_A08_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, landsat, weather | 0.55099 | 0.53639 | 0.69621 | 0.4068 | -0.13613 | 0.50564 | 0.64918 | 0.4911 |
| 18 | `S6_D05_moddrop15_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | — | 0.54052 | 0.70641 | 0.3893 | — | 0.50398 | 0.65986 | 0.4742 |
| 19 | `S6_D05_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static | 0.57577 | 0.54091 | 0.71920 | 0.3670 | 0.03245 | 0.49697 | 0.65053 | 0.4890 |
| 20 | `S5_A08_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, landsat, weather | 0.54760 | 0.54178 | 0.70342 | 0.3945 | -0.11213 | 0.49868 | 0.64761 | 0.4936 |
| 21 | `S6_D01_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | Weather + Terrain (44 static) | 0.57034 | 0.54552 | 0.72256 | 0.3611 | -0.03329 | 0.48865 | 0.64925 | 0.4910 |
| 22 | `S7_M01` | Step 7 (Multitask DL) | `pytorch_multitask` | Weather + Terrain (44 static) | 0.57055 | 0.54591 | 0.72527 | 0.3563 | -0.10459 | 0.48265 | 0.63438 | 0.5140 |
| 23 | `S7_M05` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | 0.57611 | 0.54803 | 0.72379 | 0.3589 | -0.06805 | 0.48845 | 0.64120 | 0.5035 |
| 24 | `S6_D06_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static | 0.57942 | 0.55158 | 0.72711 | 0.3530 | -0.07265 | 0.50079 | 0.65811 | 0.4770 |
| 25 | `S6_D02_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | All 126 static predictors | 0.59443 | 0.55779 | 0.73331 | 0.3419 | -0.09191 | 0.50884 | 0.66500 | 0.4660 |
| 26 | `S6_D07_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static | 0.57833 | 0.55835 | 0.73682 | 0.3356 | -0.12916 | 0.49443 | 0.64817 | 0.4927 |
| 27 | `S6_D08_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + all 126 static | 0.60337 | 0.55910 | 0.74436 | 0.3219 | -0.02330 | 0.51014 | 0.67188 | 0.4549 |
| 28 | `S7_M02` | Step 7 (Multitask DL) | `pytorch_multitask` | Weather + Terrain (44 static) | 0.56396 | 0.56168 | 0.75232 | 0.3074 | -0.03518 | 0.48729 | 0.65506 | 0.4819 |
| 29 | `S7_M04` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.58501 | 0.56561 | 0.73711 | 0.3351 | -0.21160 | 0.52158 | 0.67113 | 0.4561 |
| 30 | `S1_ridge_ph_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.62387 | 0.58168 | 0.75629 | 0.3000 | -0.15443 | 0.54271 | 0.69815 | 0.4114 |
| 31 | `S1_linear_ph_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.62581 | 0.58296 | 0.75759 | 0.2976 | -0.15262 | 0.54305 | 0.69919 | 0.4097 |
| 32 | `S5_A09_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, landsat, terrain | 0.66044 | 0.58657 | 0.75549 | 0.3015 | -0.13950 | 0.56003 | 0.70988 | 0.3915 |
| 33 | `S5_A09_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, landsat, terrain | 0.67444 | 0.59356 | 0.75984 | 0.2934 | -0.18461 | 0.57583 | 0.72697 | 0.3618 |
| 34 | `S6_D04_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | Sequences only (S1+S2+LS) | 0.71252 | 0.60530 | 0.79902 | 0.2187 | -0.08113 | 0.59903 | 0.78611 | 0.2538 |
| 35 | `S5_A07_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, landsat | 0.68516 | 0.61500 | 0.79275 | 0.2309 | -0.17979 | 0.60709 | 0.77065 | 0.2829 |
| 36 | `S5_A06_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel2, landsat | 0.69394 | 0.61890 | 0.79069 | 0.2349 | -0.21039 | 0.61385 | 0.77550 | 0.2738 |
| 37 | `S5_A07_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, landsat | 0.70227 | 0.61898 | 0.78844 | 0.2392 | -0.22101 | 0.62378 | 0.78269 | 0.2603 |
| 38 | `S5_A06_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel2, landsat | 0.68245 | 0.62318 | 0.80296 | 0.2110 | -0.17169 | 0.60736 | 0.77113 | 0.2820 |
| 39 | `S6_D03_ph_clean` | Step 6 (Temporal DL) | `pytorch_single` | Sequences only (S1+S2+LS) | 0.70708 | 0.62402 | 0.81412 | 0.1889 | -0.16349 | 0.63135 | 0.81696 | 0.1941 |
| 40 | `S5_A03_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | landsat | 0.69612 | 0.62567 | 0.79928 | 0.2182 | -0.21395 | 0.61715 | 0.77934 | 0.2666 |
| 41 | `S5_A03_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | landsat | 0.68995 | 0.64136 | 0.82448 | 0.1681 | -0.17163 | 0.61110 | 0.78158 | 0.2624 |
| 42 | `S5_A02_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel2 | 0.75033 | 0.66700 | 0.86886 | 0.0761 | -0.23470 | 0.66719 | 0.84537 | 0.1370 |
| 43 | `S5_A02_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel2 | 0.74849 | 0.66912 | 0.84847 | 0.1190 | -0.26442 | 0.66566 | 0.83549 | 0.1571 |
| 44 | `S5_A05_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | terrain | 0.77216 | 0.69603 | 0.87265 | 0.0680 | -0.22551 | 0.69132 | 0.86136 | 0.1041 |
| 45 | `S1_median_ph_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.86508 | 0.70562 | 0.90721 | -0.0072 | -0.07677 | 0.71908 | 0.91087 | -0.0019 |
| 46 | `S5_A05_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | terrain | 0.79772 | 0.71994 | 0.91082 | -0.0153 | -0.21039 | 0.70928 | 0.89159 | 0.0401 |
| 47 | `S5_A01_random_forest_ph_clean` | Step 5 (Ablation) | `random_forest` | sentinel1 | 0.85543 | 0.76755 | 0.93271 | -0.0646 | -0.32635 | 0.78698 | 0.94605 | -0.0807 |
| 48 | `S5_A01_xgboost_ph_clean` | Step 5 (Ablation) | `xgboost` | sentinel1 | 0.88235 | 0.77777 | 0.95541 | -0.1171 | -0.30533 | 0.79732 | 0.97393 | -0.1454 |
| 49 | `S1_mean_ph_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.88890 | 0.80482 | 0.97144 | -0.1549 | -0.35577 | 0.81283 | 0.96407 | -0.1223 |

</details>

### 5.5 Complete Soil Organic Carbon Scores — All 49 Prediction Heads (Ranked by Dev Val MAE)
<details>
<summary><b>Click to expand all 49 Soil Organic Carbon (<code>oc_pct_clean</code>) model scores</b></summary>

| Rank | Model ID | Phase Step | Family | Scope | Dev CV MAE | Dev Val MAE | Dev Val RMSE | Dev Val R² | Dev Val Bias | Retro Test MAE* | Retro Test RMSE* | Retro Test R²* |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `S7_M02` | Step 7 (Multitask DL) | `pytorch_multitask` | Weather + Terrain (44 static) | 0.26852 | 0.24024 | 0.39381 | 0.1791 | -0.06500 | 0.22160 | 0.34277 | 0.1125 |
| 2 | `S6_D01_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | Weather + Terrain (44 static) | 0.27512 | 0.24355 | 0.39137 | 0.1893 | -0.04145 | 0.22823 | 0.33956 | 0.1291 |
| 3 | `S7_M03` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.27648 | 0.24449 | 0.39217 | 0.1859 | -0.04862 | 0.22515 | 0.34025 | 0.1256 |
| 4 | `S6_D05_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static | 0.27742 | 0.24468 | 0.39289 | 0.1829 | -0.05175 | 0.22975 | 0.34565 | 0.0976 |
| 5 | `S7_M01` | Step 7 (Multitask DL) | `pytorch_multitask` | Weather + Terrain (44 static) | 0.27169 | 0.24533 | 0.38896 | 0.1992 | -0.02534 | 0.22718 | 0.33680 | 0.1432 |
| 6 | `S6_D08_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + all 126 static | 0.28095 | 0.24565 | 0.40304 | 0.1402 | -0.06386 | 0.22811 | 0.34040 | 0.1248 |
| 7 | `S6_D05_moddrop15_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | — | 0.24629 | 0.39276 | 0.1835 | — | 0.22991 | 0.33806 | 0.1368 |
| 8 | `S6_D06_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static | 0.27617 | 0.24700 | 0.39077 | 0.1917 | -0.02189 | 0.23693 | 0.34607 | 0.0954 |
| 9 | `S7_M03_cap` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.27106 | 0.24720 | 0.40129 | 0.1476 | -0.03357 | 0.23045 | 0.34729 | 0.0890 |
| 10 | `S7_M05` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static (p=0.15 dropout) | 0.27469 | 0.24836 | 0.39573 | 0.1711 | -0.03622 | 0.22800 | 0.33367 | 0.1591 |
| 11 | `S7_M04` | Step 7 (Multitask DL) | `pytorch_multitask` | S1+S2+LS sequences + Wx+Ter static | 0.27589 | 0.24859 | 0.39642 | 0.1682 | -0.02773 | 0.22765 | 0.33216 | 0.1666 |
| 12 | `S5_A10_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | weather, terrain | 0.27704 | 0.25606 | 0.39538 | 0.1725 | 0.00301 | 0.23825 | 0.34141 | 0.1196 |
| 13 | `S6_D07_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | S1+S2+LS sequences + Wx+Ter static | 0.27525 | 0.25661 | 0.39834 | 0.1601 | -0.00896 | 0.24474 | 0.34673 | 0.0920 |
| 14 | `S5_A12_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel2, landsat, weather, terrain | 0.27702 | 0.25685 | 0.39847 | 0.1596 | -0.00475 | 0.23815 | 0.34048 | 0.1244 |
| 15 | `S6_D02_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | All 126 static predictors | 0.27800 | 0.25719 | 0.39745 | 0.1639 | -0.01992 | 0.23884 | 0.34181 | 0.1175 |
| 16 | `S5_A04_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | weather | 0.27801 | 0.25738 | 0.40003 | 0.1530 | 0.00303 | 0.23546 | 0.33433 | 0.1557 |
| 17 | `S5_A13_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, landsat, weather, terrain | 0.27853 | 0.25752 | 0.39837 | 0.1600 | -0.00259 | 0.23902 | 0.34119 | 0.1207 |
| 18 | `S4_opt_xgboost_oc_pct_clean` | Step 4 (Optimized) | `xgboost` | Full Multimodal (126 predictors) | 0.27731 | 0.25764 | 0.39890 | 0.1578 | -0.00296 | 0.24047 | 0.34174 | 0.1179 |
| 19 | `S5_A14_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, weather, terrain | 0.27702 | 0.25770 | 0.39798 | 0.1616 | -0.00195 | 0.24010 | 0.34252 | 0.1139 |
| 20 | `S5_A10_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | weather, terrain | 0.27755 | 0.25851 | 0.40091 | 0.1493 | -0.00134 | 0.23672 | 0.34032 | 0.1252 |
| 21 | `S5_A13_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, landsat, weather, terrain | 0.27753 | 0.25871 | 0.39705 | 0.1656 | 0.00491 | 0.23983 | 0.34128 | 0.1203 |
| 22 | `S5_A14_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, weather, terrain | 0.27744 | 0.25895 | 0.39638 | 0.1683 | 0.00490 | 0.24108 | 0.34238 | 0.1146 |
| 23 | `S5_A12_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel2, landsat, weather, terrain | 0.27705 | 0.25902 | 0.39606 | 0.1697 | 0.00576 | 0.24116 | 0.34194 | 0.1169 |
| 24 | `S5_A04_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | weather | 0.27638 | 0.25940 | 0.40486 | 0.1324 | 0.00006 | 0.23472 | 0.33577 | 0.1484 |
| 25 | `S4_opt_random_forest_oc_pct_clean` | Step 4 (Optimized) | `random_forest` | Full Multimodal (126 predictors) | 0.27790 | 0.25978 | 0.39716 | 0.1651 | 0.00729 | 0.24151 | 0.34159 | 0.1186 |
| 26 | `S5_A08_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, landsat, weather | 0.28072 | 0.25992 | 0.40255 | 0.1423 | 0.00046 | 0.24279 | 0.34236 | 0.1147 |
| 27 | `S2_rf_oc_pct_clean` | Step 2 (Untuned RF) | `random_forest` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.28134 | 0.26074 | 0.40345 | 0.1384 | 0.01532 | 0.23994 | 0.34359 | 0.1083 |
| 28 | `S5_A08_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, landsat, weather | 0.28025 | 0.26202 | 0.40114 | 0.1483 | 0.01318 | 0.24313 | 0.33850 | 0.1346 |
| 29 | `S3_xgb_oc_pct_clean` | Step 3 (Untuned XGB) | `xgboost` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.28678 | 0.26486 | 0.40723 | 0.1222 | -0.00119 | 0.25035 | 0.35389 | 0.0541 |
| 30 | `S5_A09_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, landsat, terrain | 0.28179 | 0.26790 | 0.40375 | 0.1371 | 0.00900 | 0.25126 | 0.34947 | 0.0775 |
| 31 | `S6_D03_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | Sequences only (S1+S2+LS) | 0.28613 | 0.26802 | 0.41922 | 0.0698 | -0.02035 | 0.25304 | 0.35943 | 0.0242 |
| 32 | `S5_A09_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, landsat, terrain | 0.28207 | 0.26881 | 0.40592 | 0.1279 | 0.00082 | 0.25202 | 0.35242 | 0.0619 |
| 33 | `S1_median_oc_pct_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.29978 | 0.27102 | 0.43882 | -0.0192 | -0.06030 | 0.25024 | 0.36448 | -0.0034 |
| 34 | `S6_D04_oc_pct_clean` | Step 6 (Temporal DL) | `pytorch_single` | Sequences only (S1+S2+LS) | 0.28920 | 0.27167 | 0.42738 | 0.0332 | -0.01857 | 0.25755 | 0.36584 | -0.0109 |
| 35 | `S1_ridge_oc_pct_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.29574 | 0.27413 | 0.40956 | 0.1122 | 0.01192 | 0.26173 | 0.35898 | 0.0266 |
| 36 | `S1_linear_oc_pct_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.29711 | 0.27521 | 0.40979 | 0.1111 | 0.01206 | 0.26156 | 0.35917 | 0.0256 |
| 37 | `S5_A05_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | terrain | 0.29146 | 0.27637 | 0.41425 | 0.0917 | 0.00446 | 0.26344 | 0.36187 | 0.0109 |
| 38 | `S5_A05_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | terrain | 0.28889 | 0.27642 | 0.41018 | 0.1095 | 0.00533 | 0.25946 | 0.35675 | 0.0387 |
| 39 | `S5_A07_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel1, sentinel2, landsat | 0.29711 | 0.28335 | 0.42097 | 0.0620 | 0.02698 | 0.27174 | 0.36749 | -0.0200 |
| 40 | `S5_A07_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel1, sentinel2, landsat | 0.29656 | 0.28350 | 0.42009 | 0.0659 | 0.03749 | 0.27231 | 0.36392 | -0.0003 |
| 41 | `S5_A06_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel2, landsat | 0.29647 | 0.28365 | 0.42346 | 0.0508 | 0.02531 | 0.27256 | 0.37078 | -0.0384 |
| 42 | `S5_A03_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | landsat | 0.29723 | 0.28415 | 0.42357 | 0.0504 | 0.02620 | 0.27264 | 0.37049 | -0.0368 |
| 43 | `S5_A06_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel2, landsat | 0.29639 | 0.28437 | 0.42119 | 0.0610 | 0.03656 | 0.27297 | 0.36613 | -0.0125 |
| 44 | `S5_A03_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | landsat | 0.29631 | 0.28479 | 0.42225 | 0.0563 | 0.03373 | 0.27338 | 0.36700 | -0.0173 |
| 45 | `S5_A02_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel2 | 0.30514 | 0.29334 | 0.42855 | 0.0279 | 0.05010 | 0.28418 | 0.37519 | -0.0632 |
| 46 | `S5_A02_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel2 | 0.30588 | 0.29468 | 0.43222 | 0.0112 | 0.04096 | 0.28588 | 0.38104 | -0.0967 |
| 47 | `S5_A01_random_forest_oc_pct_clean` | Step 5 (Ablation) | `random_forest` | sentinel1 | 0.31456 | 0.30170 | 0.43495 | -0.0013 | 0.06031 | 0.28759 | 0.37623 | -0.0691 |
| 48 | `S5_A01_xgboost_oc_pct_clean` | Step 5 (Ablation) | `xgboost` | sentinel1 | 0.31748 | 0.30313 | 0.43954 | -0.0226 | 0.05375 | 0.29100 | 0.38261 | -0.1057 |
| 49 | `S1_mean_oc_pct_clean` | Step 1 (Baseline) | `baseline` | All 126 predictors (S1+S2+LS+Wx+Ter) | 0.31725 | 0.30797 | 0.43931 | -0.0215 | 0.06376 | 0.29561 | 0.37811 | -0.0798 |

</details>

### 5.6 Non-Evaluated & Out-of-Scope Tasks (Zero Fabricated Metrics)
| Task | Type | Status | Trained Models | Test Samples | Accuracy / Precision / Recall / F1 / ROC-AUC | Reason |
|---|---|---|---:|---:|---|---|
| Crop Disease Detection (Classification) | Classification | `Not Evaluated` | 0 | 0 | N/A | No crop disease classification model weights or georeferenced India crop disease ground-truth field labels exist in AgriFusion/OpenFarm (0 verified field disease labels; NDVI/NDWI/NDMI stress proxies cannot isolate pathology from drought or nutrient deficiency). |
| Available Nitrogen (N, kg/ha) | Regression | `Not Evaluated` | 0 | 1262 | N/A | Although 8,422 SHC samples (5,849 train / 1,311 val / 1,262 test) exist, Phase 5/6 readiness assessment deferred N modeling (only pH and Organic Carbon were trained in Phase 6 Steps 1-7). |
| Electrical Conductivity (EC, dS/m) | Regression | `Not Evaluated` | 0 | 1498 | N/A | 9,985 SHC samples (6,989 train / 1,498 val / 1,498 test) exist, but salinity/EC targets were deferred from Phase 6 model training; zero saved EC model artifacts exist. |
| Phosphorus (P), Potassium (K) & Micronutrients (S, Zn, Fe, Cu, Mn, B) | Regression | `Not Evaluated` | 0 | 1497 | N/A | No trained models exist; SHC P/K & micronutrients are blocked from direct satellite-only regression without prior fertilization history, lab method harmonization, or field amendment ground truth. |
| Field Boundary Segmentation (FTW Pretrained U-Net / EfficientNet) | Semantic Segmentation (Inference-Only Pretrained) | `Not Evaluated` | 1 | 0 | N/A | OpenFarm ml-processor runs an upstream pretrained Fields of The World (ftw-tools) binary model on bi-temporal Sentinel-2 chips in production. Zero labeled ground-truth polygon masks for India fields exist in the repository to compute held-out IoU/F1. |

---

## 6. Scientific Findings & Known Limitations
1. Dominant-block concentration: 471/948 (49.68%) confirmatory sites lie in 3 of 59 spatial blocks; sample-weighted estimates strongly reflect dense clusters.
2. Residual spatial autocorrelation: significant positive Moran's I persists across all 10 heads at primary sample level (pH 0.5625–0.6392, OC 0.7182–0.8086, p=0.001) and block-centroid k=6 NN (p=0.001–0.046), whereas alternative block-centroid k=8 inverse-distance weights were non-significant (p=0.092–0.401).
3. Inconclusive primary/secondary hypothesis tests: 0/4 primary and 0/4 secondary Holm-adjusted tests rejected H0; non-significance does NOT prove equivalence.
4. Exploratory E4 caveat: S7_M05 vs S5_A10_RF OC rejected H0 under sample weighting (p_holm=0.012999) only; equal-block-weighted p_holm=0.191981 and block-Wilcoxon p_holm=0.154359.
5. OC predictability & dispersion collapse: all 5 OC R² 95% CIs include zero; pred_std/obs_std collapses to 0.3497–0.4885, with systematic High-OC underprediction (>0.75% bias -0.2584 to -0.3592; >=1.00% bias -0.8027 to -0.8814) and Low-OC overprediction (<0.40% bias +0.3108 to +0.4445).
6. Unclipped Ridge negatives: S1_ridge_oc_pct_clean produced 2 physically impossible negative OC predictions (1 land, 1 offshore, both |z|>5 OOD; range [-0.9625%, -0.8691%]).
7. Extreme pH tail bias: Acidic (<6.0) pH overpredicted (+0.1349 to +0.5533) and Alkaline (>7.5) pH underpredicted (-0.5009 to -0.5292).
8. Temporal spectral limitation: 312/946 terrestrial sites retain Day-0 single-scene spectral summaries in 126-predictor models; 634 sites are strictly pre-Day-0 across all 126 predictors. Temporal sensitivity p-values are unadjusted nominal/exploratory.
9. Two offshore coordinate artifacts (Bay of Bengal, 44.2–57.9 km offshore, ERA5 ocean-masked) remain in Cohort A for strict pre-registration fidelity and are excluded in Cohort C.
10. No calibrated field-level prediction intervals: bootstrap CIs measure population metric uncertainty, NOT individual farmer field prediction intervals. Confirmatory labels must not be repurposed for calibration.
11. Point-to-polygon covariate gap & training-to-inference schema divergence (sigma0 vs gamma0 SAR, GEE vs Open-Meteo ET0 -0.900 mm/day, MERIT Hydro vs 3x3 km D8 TWI, missing S2/LS sequences).
12. No uniform nationwide generalization claim: 20 represented states/UTs include small samples (n=1–16 in several states); 0 custom research models deployed to production.
13. Unmodeled scope: Crop Disease Detection, Available N, P, K, EC, Micronutrients, and FTW segmentation benchmark remain Not Evaluated.

14. **SHC pH Laboratory Method Provenance:** Public SHC/SLUSI CSV datasets contain no per-sample `1:2.5 soil:water` extraction ratio column, unlike ISRIC WoSIS (`ph_h2o`, `ph_cacl2`, `ph_kcl`).
15. **Unused CUDA Wheel Directory in Worker Image:** `xgboost 3.2.0` Linux wheel transitively pulled `nvidia-nccl-cu12 2.32.7` (`416.6 MiB` unused dir; `cuda_available: False`). Kept unchanged to preserve `0.0` exact numerical parity.
16. **Minor `scikit-learn` Patch Warning:** Worker `1.9.0` vs training `1.9.1` logs `InconsistentVersionWarning` with verified `0.0` exact prediction diff.

---

## 7. Isolated AI Inference Worker & Security Benchmarks

Container: **`openfarm-ai-soil-inference:latest`** (`python:3.11-slim`, `torch 2.10.0+cpu`, `uid/gid 10001`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges: true`, zero exposed ports, `mem_limit: 2048 MiB`, `1.0` CPU, zero `.env`/`data/`/confirmatory mounts).
- **Live E2E Peak RSS:** `548.80 MiB` (`26.8%` of `2 GiB` cap).
- **Verified `S7_M03` Missing-Satellite Behavior (Live Container Weights):** Baseline (`all 3 seq present`) → `EXPERIMENTAL_ELIGIBLE` (`7.053611` pH / `0.464205` % OC); `missing_s1`, `missing_s2`, `missing_ls`, and `missing_all_sat` → all finite, `EXPERIMENTAL_CAUTION`, `PARTIAL_MISSING_SATELLITE_MODALITY`, matching the frozen contract.
- **API Security (`Gate 12: PASS`):** Unauth/forged JWT `401`, missing `X-Org-Id` `400`, wrong org/viewer POST `403`, cross-org `404`, `live_gee_blocked` `403`, invalid payload/extra field `422`, idempotency conflict `409`, rate limit `10/min`, cooperative cancel `200`.

| Model ID | Target | Rows | Load (ms) | Cold 128 (ms) | Warm 128 (ms) | Throughput (rows/s) | Max Abs Diff vs Step 4 | Peak RSS (MiB) | Non-Finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S4_opt_xgboost_ph_clean` | `ph_clean` | 128 | 5030.972 | 5292.802 | 61.148 | 2093.3 | 0.0 | 498.86 | 0 |
| `S6_D01_oc_pct_clean` | `oc_pct_clean` | 128 | 881.827 | 1375.72 | 93.014 | 1376.1 | 8.94e-08 | 514.51 | 0 |
| `S5_A10_random_forest_oc_pct_clean` | `oc_pct_clean` | 128 | 333.267 | 408.125 | 74.815 | 1710.9 | 0.0 | 516.8 | 0 |
| `S7_M03` | `ph_clean` | 128 | 270.555 | 512.862 | 198.514 | 644.8 | 2.592e-07 | 527.77 | 0 |
| `S7_M03` | `oc_pct_clean` | 128 | 270.555 | 512.862 | 198.514 | 644.8 | 1.318e-07 | 527.77 | 0 |
| `S6_D01_ph_clean` | `ph_clean` | 128 | 185.369 | 217.496 | 30.353 | 4217.0 | 4.768e-07 | 527.77 | 0 |
| `S1_ridge_oc_pct_clean` | `oc_pct_clean` | 128 | 53.104 | 155.623 | 61.088 | 2095.3 | 0.0 | 527.98 | 0 |
| `S7_M05` | `ph_clean` | 128 | 259.079 | 453.798 | 192.579 | 664.7 | 2.592e-07 | 528.91 | 0 |
| `S7_M05` | `oc_pct_clean` | 128 | 259.079 | 453.798 | 192.579 | 664.7 | 1.318e-07 | 528.91 | 0 |
| `S6_D05_moddrop15_ph_clean` | `ph_clean` | 128 | 232.002 | 426.917 | 197.532 | 648.0 | 4.768e-07 | 529.14 | 0 |

---

## 8. 15 Deployment Readiness Gates
**Final Tally:** **`PASS`: 3** · **`PARTIAL`: 10** · **`BLOCKED`: 2**

| Gate | Name | Status | Risk | Evidence Summary |
|---|---|---|---|---|
| Gate 1 | Frozen model artifact integrity | **PASS** | LOW | All 16 historical checksum suites verified pre- and post-run (668/668 unique-per-suite; 673 raw entries; bad=0, missing=0). Frozen model weights untouched. |
| Gate 2 | Exact feature schema and preprocessing parity | **PARTIAL** | CRITICAL | Step 2 adapter wired into agrifusion_inference_engine achieving 10/10 heads exact parity (max_diff=4.311e-07, n=128 dev fixtures). Live production pipelines still disconnected. |
| Gate 3 | Satellite source compatibility | **PARTIAL** | CRITICAL | Research-compatible GEE S1_GRD_FLOAT/S2_SR_HARMONIZED/LC08-09 C2 L2 adapter verified (82/82 satellite predictors fresh GEE parity on n=20 dev locations; max_abs_diff=1e-06). Still PARTIAL because production app still uses PC RTC gamma0 + Lee & 5-COG S2, and n=20 pilot is not full operational validation. |
| Gate 4 | Weather source compatibility | **PARTIAL** | HIGH | Adapter reproduces GEE ERA5-Land daily FAO-56 ET0 (34/34 cached n=160 raw daily & fresh n=20). Resolved Step 1 sign ambiguity across 75,073 paired days (GEE - OM = -0.9001 mm/day; OM is +0.9001 mm/day higher, MAE=0.9728). Still PARTIAL because production weather_daily remains unsafe and operational archive lag awaits policy wiring. |
| Gate 5 | Terrain compatibility | **PARTIAL** | HIGH | Adapter reproduces Copernicus DEM GLO-30 + MERIT Hydro upa TWI (10/10 fresh n=20) and refuses silent D8 proxy substitution. Still PARTIAL because point-vs-polygon terrain smoothing on fields is deferred to Step 3. |
| Gate 6 | Temporal availability and historical cutoff validation | **PARTIAL** | HIGH | Matched A/B/C operational date shift audited on n=160 dev fixtures + Day-0 satellite incidence audited on ALL 8,500 dev rows (S1=1110, S2=1044, LS=756). Scenario C raw D-90 available for 39/160 cached rows; as-of publication timestamps unavailable. |
| Gate 7 | Point-to-polygon scientific validation | **PARTIAL** | CRITICAL | Offline projected-UTM geometry audit, 5 sampling strategies (A-E), 10 synthetic fixtures, native pixel support, and research buffer containment completed for Field 11 (0.9779 ha, 2 holes, max-int clr 29.34 m) and Field 43 (4.4729 ha, 5 holes, centroid clr 1.67 m vs max-int 53.98 m). Still PARTIAL: fresh GEE field extraction WAITING_FOR_AUTHORIZATION & zero independent field soil lab validation. |
| Gate 8 | Missing-modality handling | **PARTIAL** | MEDIUM | Missing-modality reliability checks + single-modality dropout stress tests (S1, S2, LS, thermal) executed across all satellite-consuming frozen heads (n=128). Still PARTIAL pending live worker outage integration. |
| Gate 9 | Out-of-distribution detection | **PARTIAL** | HIGH | Model-scoped multi-method OOD engine (univariate + regularized Mahalanobis + SVD-PCA + real validate_location() bbox) verified on n=1,500 validation rows (126-col legacy union=151/1500, any multi-method=152/1500; 44-col any=40/1500). Thresholds remain provisional dev-derived. |
| Gate 10 | Individual prediction uncertainty | **BLOCKED** | CRITICAL | NO untouched real calibration pool exists. Frontend explicitly displays Calibrated Prediction Interval: Unavailable (Gate 10 BLOCKED) and zero fabricated % confidence. |
| Gate 11 | Secure model serving architecture | **PARTIAL** | HIGH | Real isolated CPU-only ai-soil-inference container built (python:3.11-slim, torch 2.10.0+cpu, non-root 10001:10001, read_only FS, cap_drop ALL, mem_limit 2g, zero ports, profile ai-inference). Peak RSS 548.80 MiB (26.8% of 2 GiB); 10/10 heads pass numerical parity (max_diff=4.768e-07). Minor follow-up: xgboost 3.2 Linux wheel pulled unused nvidia-nccl-cu12; sklearn 1.9.1->1.9.0 unpickle warning (0.0 diff). |
| Gate 12 | API security and authorization | **PASS** | HIGH | Step 6 live RBAC/cross-org matrix (401/400/403/404/422/409, live_gee_blocked=403) + Step 8 live cooperative cancellation test passed (deterministic pending->cancelled HTTP 200, live enqueue->immediate cancel HTTP 202->200, Redis cancel key verified, DB CheckConstraints intact). |
| Gate 13 | Frontend scientific presentation | **PASS** | MEDIUM | Verified live in real Google Chrome on desktop (1440x900) and mobile (390x844) with 10 real screenshots saved in phase8_step8_output/demo_screenshots/. Confirmed zero fake confidence %, zero SoilGrids conflation, zero unsupported 1:2.5 pH labels, explicit Offline Demo (dev_fixture) labeling, per-card attribution, S7_M03 sequence counts (3/4/7 obs), repeat-submission badges, unobstructed mobile drawer toolbar, and accurate Streamlit v2.1 Overview (0.5433 / 0.2940% / S7_M05 vs S7_M03) & Crop Disease Not Evaluated status. |
| Gate 14 | End-to-end regression testing | **PARTIAL** | HIGH | Verified live: 9/9 Docker services healthy, live E2E API/Redis/Worker/DB + cooperative cancel PASS, S7_M03 5-scenario missing-satellite worker test PASS, Py3.14 pytest 20 passed, Py3.11 unittest 16 OK (1 skipped: torch absent), rebuilt openfarm-web (0 ESLint/TS errors, 27/27 pages), real Chrome desktop/mobile click-through & 10 screenshots captured. Still PARTIAL: JS evaluate_script denied by MCP policy (overflow checked visually) and CI-automated Playwright E2E not configured. |
| Gate 15 | Independent field-level validation | **BLOCKED** | CRITICAL | Zero prospective independent field-level soil laboratory validation samples collected; UI/integration checks are NOT scientific validation. |

---

## 9. Main Source Code Files & Repository Map

### Frontend (`apps/web/`)
- [`apps/web/src/components/field/ai-soil-tab.tsx`](apps/web/src/components/field/ai-soil-tab.tsx) — Complete 7-section AI Soil Prediction dashboard tab (disclaimer, controls, stacked per-card attributed results, 5-modality availability incl. `S7_M03` sequences, reliability tiers, separate reference cards, repeat/multitask history, plain-language guide).
- [`apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx`](apps/web/src/app/%5Blocale%5D/(authenticated)/farms/%5Bid%5D/fields/%5BfieldId%5D/page.tsx) — Field detail view integrating `AI Soil` alongside Info, Indices, Radar, Landsat, Weather & Terrain, Soil, Alerts, Scouting, and Share (mobile drawer z-index & toolbar fix).
- [`apps/web/src/lib/api.ts`](apps/web/src/lib/api.ts) — Typed API clients including `aiSoilApi` and `soilApi`.
- [`apps/web/src/components/landing-page.tsx`](apps/web/src/components/landing-page.tsx), [`apps/web/src/components/sidebar.tsx`](apps/web/src/components/sidebar.tsx), [`apps/web/src/lib/utils.ts`](apps/web/src/lib/utils.ts) — Navigation including `Model Performance` link (`:8501`).
- [`apps/web/src/app/[locale]/layout.tsx`](apps/web/src/app/%5Blocale%5D/layout.tsx) — Locally bundled `IBM Plex Sans` & `IBM Plex Mono` (`next/font/local`, offline Docker builds).
- [`apps/web/messages/en.json`](apps/web/messages/en.json) & [`apps/web/messages/es.json`](apps/web/messages/es.json) — English & Spanish i18n (`AI Soil` / `Suelo IA`).

### Backend API (`services/api/app/`)
- [`services/api/app/routers/ai_soil.py`](services/api/app/routers/ai_soil.py) — 6 authenticated `/v1/ai-soil*` routes (`models`, `submit`, `list`, `get`, `job`, `cancel`), RBAC, rate limiting, idempotency, `live_gee_blocked=403`.
- [`services/api/app/schemas/ai_soil.py`](services/api/app/schemas/ai_soil.py) — Strict Pydantic v2 schemas (`extra="forbid"`, `calibrated_confidence_pct: None`, `production_serving_authorized: False`).
- [`services/api/app/models/tables.py`](services/api/app/models/tables.py) — SQLAlchemy models including isolated `ai_soil_prediction_jobs` & `ai_soil_predictions` (`4` `CheckConstraint`s).
- [`services/api/alembic/versions/`](services/api/alembic/versions/) — Non-destructive migrations through Alembic `0020`.
- [`services/api/app/core/soil_standardization.py`](services/api/app/core/soil_standardization.py), [`services/api/app/core/wosis_etl.py`](services/api/app/core/wosis_etl.py), [`services/api/app/core/soil_intelligence.py`](services/api/app/core/soil_intelligence.py) — Soil ETL, standardization, and agronomic logic.
- [`services/api/app/tasks/`](services/api/app/tasks/) — Celery pipelines (`detection.py`, `indices.py`, `ndvi.py`, `soil.py`, `weather.py`, `vegetation.py`, `pipeline.py`).

### Isolated AI Inference Worker (`services/ai_soil_inference/`)
- [`services/ai_soil_inference/worker.py`](services/ai_soil_inference/worker.py) — Hardened Redis consumer (`concurrency=1`), SHA-256 pre-load verification, `LRU(1)` cache, 7-pillar reliability policy, `--selftest`.
- [`services/ai_soil_inference/Dockerfile`](services/ai_soil_inference/Dockerfile) & [`docker-compose.ai-inference.yml`](docker-compose.ai-inference.yml) — Opt-in `--profile ai-inference` CPU-only hardened deployment.

### Reusable AgriFusion Scientific Packages (Root)
- [`agrifusion_feature_adapter/`](agrifusion_feature_adapter/) — Training-compatible feature contracts, weather/satellite adapters, and strict temporal sequence builder (`sequence_builder.py`).
- [`agrifusion_inference_engine/`](agrifusion_inference_engine/) — Unified model registry (`registry.py`), SHA-256 bundle validator (`security.py`), PyTorch/tabular executors, and `BoundedModelCache`.
- [`agrifusion_reliability/`](agrifusion_reliability/) — 7-pillar reliability policy engine (`policy_engine.py`), feature/temporal/spatial readiness (`feature_readiness.py`), multi-method OOD diagnostics (`ood_diagnostics.py`), and contracts (`contracts.py`).
- [`agrifusion_spatial_validation/`](agrifusion_spatial_validation/) — Point-to-polygon UTM geometry audits & sampling strategies.

### Streamlit Model Performance Dashboard (`model_evaluation/`)
- [`model_evaluation/app_v2_final.py`](model_evaluation/app_v2_final.py) — **Recommended live dashboard (v2.1 Final)**: corrected OC metric attribution (`S7_M05` vs `S7_M03`), Phase 8 status, full-width Step 8 table, Title Case Classification headers.
- [`start_model_performance_dashboard_final.ps1`](start_model_performance_dashboard_final.ps1) — PowerShell launcher for `app_v2_final.py` (preserves sealed `app_v2.py` & `start_model_performance_dashboard.ps1` + legacy `app.py` untouched).
- [`model_evaluation/visualization.py`](model_evaluation/visualization.py), `regression_metrics.py`, `classification_metrics.py`, `evaluate.py`, `evaluate_tabular.py`.

### Key Research Reports, Manifests & Final Deliverables
- [`services/api/model_development/phase8_step8_output/`](services/api/model_development/phase8_step8_output/) — All final Step 8 reports, deployment gates CSV, quality corrections report, architecture diagram, 10-head chart, 10 real Chrome screenshots, manifest & checksums.
- [`AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json`](AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json) & [`AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv`](AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv) — Authoritative aggregate metrics across all 92 bundles / 98 heads.
- [`AGRIFUSION_FINAL_MODEL_REGISTRY.json`](AGRIFUSION_FINAL_MODEL_REGISTRY.json), [`AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json`](AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json), [`AGRIFUSION_FINAL_MODEL_CHECKSUMS.json`](AGRIFUSION_FINAL_MODEL_CHECKSUMS.json) — Frozen model selection & SHA-256 verification.
- [`AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf`](AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf) — Publication-ready Phase 7 scientific report.
- [`docker-compose.yml`](docker-compose.yml) (uses `pgsty/silo:latest` & `pgsty/mc:latest`), [`docker-compose.dev.yml`](docker-compose.dev.yml), [`docker-compose.ai-inference.yml`](docker-compose.ai-inference.yml).

---

## 10. Technology Stack
- **Frontend:** Next.js `^14.2.0`, React `^18.3.0`, TypeScript `^5.5.0`, Tailwind CSS `^3.4.0`, NextAuth `^4.24.0`, `next-intl` `^4.8.2`, `maplibre-gl` `^4.7.0`, `echarts` `^5.5.0`, local IBM Plex Sans & Mono.
- **Backend & Infra:** FastAPI, SQLAlchemy 2.0 (async), Alembic (`0020`), PostgreSQL 16 + PostGIS, Redis 7, Celery, `pgsty/silo` (S3), TiTiler, `rasterio`, `pystac-client`, `pyproj`, `shapely`.
- **AI Worker Container:** Python `3.11.18`, `torch 2.10.0+cpu`, `xgboost 3.2.0`, `scikit-learn 1.9.0`, `joblib 1.5.3`, `numpy 2.4.4`, `pandas 3.0.2`, `pyarrow 23.0.1`.
- **Host ML Research:** Tabular (`Python 3.11.9`, `scikit-learn 1.9.1`, `xgboost 3.2.0`) · PyTorch DL (`Python 3.14.5`, `torch 2.15.0+cpu`).
- **Evaluation Dashboard:** Streamlit `1.62.0`, Plotly `6.9.0`.

---

## 11. Quick Start, Startup & Shutdown Commands (Windows PowerShell)

1. **Configure `.env`:** Copy `.env.example` → `.env` and fill your own `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `NEXTAUTH_SECRET`, and `OPENFARM_JWT_SECRET` (never commit `.env`).
2. **Start all 9 Docker services (core 8 + opt-in AI inference worker):**
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference up -d
   docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference ps
   ```
3. **Start the corrected Streamlit Model Performance Dashboard v2.1 Final (`:8501`):**
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\start_model_performance_dashboard_final.ps1 -Port 8501 -Address 127.0.0.1
   ```
4. **Access URLs:**
   - Web App: http://localhost:3000/en
   - FastAPI Swagger Docs: http://localhost:8000/docs (Health: `/healthz`)
   - Silo (MinIO) Console: http://localhost:9001
   - TiTiler Tile Server: http://localhost:8080
   - Streamlit Model Performance v2.1 Final: http://127.0.0.1:8501
5. **Clean shutdown (preserves database volumes — never run `down -v`):**
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference stop
   ```

---

## 12. Testing, Integrity & What Is Excluded From Git

### Verification Results
- **SHA-256 Integrity Checksums:** `16/16` historical suites verified (`668/668` unique-per-suite; `673` raw entries; `bad=0, missing=0`) + Step 8 sealed (`31` artifacts + manifest → `32/32` verified).
- **Automated Tests:** Host Py3.14 `pytest` Steps 4–6 (`20 passed, 10 warnings`), Host Py3.11 `unittest` Steps 4–5 (`16/16 OK, 1 skipped` — `torch` absent in host Py3.11), worker `--selftest` (`10/10` heads, `max_abs_diff = 4.768e-07`), live E2E API/Redis/Worker/DB + cooperative cancel (`PASS`), `openfarm-web` Node 20 build (`0` ESLint/TS errors, `27/27` pages).
- **Live Chrome Testing:** Desktop (`1440×900`) and mobile (`390×844`) click-through verified with 10 real screenshots.

### Intentionally Excluded From Git (Privacy, Security & Size Limits)
- **Secrets & Local Config:** `.env`, `.env.*.local`, `*.pem`, `*.key`, credentials/tokens.
- **Large Local Caches & Raw Datasets (`services/api/data/`):** Multi-hundred-MB SQLite caches (`agrifusion_era5_cache.sqlite` 339 MB, `agrifusion_features_cache.sqlite` 90 MB), raw SHC state Parquet shards, WoSIS CSV exports.
- **Private Row-Level Data & Raw GPS:** All `**/private/` folders (confirmatory predictions/residuals, bootstrap draws, `dev_128_full_private.parquet`), all `*.parquet`, and `phase6_step3_output/*_paired_validation.csv` (contain raw sample `latitude`/`longitude`).
- **Non-Selected Heavy Model Weights:** Exploratory `.joblib`/`.pt`/`.npz`/`*_model.json` files (~300 MB). **The 8 selected frozen model bundles (`20` files, `9.45 MB` total) ARE included** so manifests and the inference architecture remain directly inspectable.

---

## 13. Upstream Credit & License
AgriFusion builds upon **[OpenFarm](https://github.com/superzero11/OpenFarm)** (`BSD-3-Clause`, see [LICENSE](LICENSE)). All AgriFusion extensions — multimodal datasets integration, scientific corrections, spatial AI/ML benchmarks, reliability policy, isolated CPU worker, AI Soil UI, and Streamlit v2.1 evaluation dashboard — are preserved with full attribution and transparent scientific limitations.
