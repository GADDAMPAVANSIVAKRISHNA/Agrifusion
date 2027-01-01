# AgriFusion — Final Dataset Summary & Provenance

## 1. Integrated Database Tables (Verified Exact Live Counts in Step 8)
| Table / Dataset | Live Record Count | Role & Granularity | Measurement Type |
|---|---:|---|---|
| `shc_samples` (India SHC / Google Research) | `5,181,660` | GPS-georeferenced point soil samples (`5,124,657` canonical after removing `57,003` clones) | Measured lab survey (public release) |
| `shc_village_aggregates` | `374,146` | Village-year soil aggregates (never fabricated into individual GPS points) | Aggregated survey |
| `shc_district_summaries` | `2,861` | District-level soil summaries | Aggregated survey |
| `wosis_sites` / `wosis_profiles` | `142` / `221` | ISRIC WoSIS India reference sites & profiles | Measured lab survey |
| `wosis_observations` / `wosis_ml_horizons` | `9,456` / `1,192` | Depth-resolved soil properties with explicit lab method codes (`ph_h2o`, `ph_cacl2`, `ph_kcl`) | Measured lab survey |
| `orgs` / `farms` / `fields` | `1` / `3` / `24` | OpenFarm user farms & polygons (including Field 11 & Field 43) | Application records |
| `soil_profiles` / `soil_field_summary` | `2` / `2` | Existing ISRIC SoilGrids v2.0 250 m model summaries (`t/ha` SOC stock) | Modeled global map |
| `ai_soil_prediction_jobs` / `ai_soil_predictions` | `0` / `0` | Isolated experimental AI tables (left clean after Step 6 & Step 8 E2E cleanup) | Experimental AI outputs |

## 2. ML Research Partitions (Spatial Blocks: 50 km EPSG:7755, Seed 42)
| Partition | Samples | 50 km Blocks | Status |
|---|---:|---:|---|
| `Dev_Train_7000` | `7,000` | `690` | 5-fold spatial CV training |
| `Dev_Val_1500` | `1,500` | `233` | External dev validation (Phase 6 Step 8 formal selection basis) |
| `Retro_Test_1500` | `1,500` | `233` | **Exposed `2026-12-17` — NOT untouched** |
| `Confirmatory Cohort A` | `948` | `59` (20 states/UTs) | **Permanently evaluated Phase 7 Step 4 — NOT untouched** |
| `Cohort C` (land-only sensitivity) | `946` | `57` | Excludes 2 Bay of Bengal offshore coordinate artifacts |
| `Cohort B` (5-modality complete) | `919` | `56` | Complete S1 + S2 + LS + ERA5 + DEM/MERIT availability |
| `Cohort E` (zero-imputation 126-col land) | `873` | `55` | Complete raw 126 predictors on land |

## 3. Predictors & Multi-Sensor Modalities (`126` Allowlisted Columns)
- **Sentinel-1 GRD (SAR):** GEE `S1_GRD_FLOAT` (`sigma0`) in ML training; OpenFarm live app uses Planetary Computer RTC (`gamma0` + Lee filter) — **radiometric mismatch tracked under Gate 3**.
- **Sentinel-2 SR Harmonized:** BOA-offset-corrected bands, NDVI, EVI, SAVI, NDWI, NDMI (Phase 3 verified).
- **Landsat 8 & 9 C2 L2:** Surface reflectance + thermal bands (`ST_B10`).
- **ERA5-Land Daily (Weather) vs Open-Meteo:** Paired 75,073-day audit resolved `GEE - OM = -0.9001 mm/day` ET0 bias (`MAE = 0.9728`) — **tracked under Gate 4**.
- **Copernicus DEM GLO-30 + MERIT Hydro:** Elevation, slope, aspect, TWI (`upa`). Live app D8 TWI is not silently substituted — **tracked under Gate 5**.
- **Static vs Full Modalities:** `44` static (weather + terrain) predictors; `82` satellite predictors (`126` total).

## 4. Critical Provenance & Unit Distinctions
- **pH Lab Method Provenance Caveat:** `SOIL_HEALTH_CARD_INTEGRATION_REPORT.md` confirms public SHC/SLUSI CSV datasets contain **no per-sample `1:2.5 soil:water` laboratory method column** (`1:2.5` is a conventional DAC&FW SOP assumption, not verified per row). In contrast, `PHASE4_STEP1_WOSIS_INTEGRATION_REPORT.md` explicitly distinguishes `H₂O` (`1:1, 1:2, 1:2.5`), `CaCl₂` (`1:2, 1:2.5`), and `KCl` (`1:1, 1:2.5`). Cross-dataset pH harmonization requires caution.
- **`% OC` vs SOC Stock:** `oc_pct_clean` predicts **percentage organic carbon by weight (`%`)**, whereas OpenFarm's SoilGrids `topsoil_soc_stock_t_ha` reports **carbon stock (`t/ha`)**. They are never conflated or subtracted directly in API or UI.
- **No Crop Disease Labels:** Zero georeferenced Indian crop pathology labels exist in this repository.
