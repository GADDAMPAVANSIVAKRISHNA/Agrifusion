# OpenFarm Scientific & Technical Fixes Report

**Completion Date:** 2026-12-09  
**Reference Verification Scope:** `AgriFusion Test Farm` (`43bbf0c5-feb3-478e-a8a2-30308acb0fcc`, Chittoor/Tirupati, Andhra Pradesh, India; timezone `Asia/Kolkata`), **Field 43** (`a59c6675-47e0-4c0d-8e6f-a9227a7b2564`, `4.4727 ha`), and **Field 11** (`0286c521-7539-4f3c-aafb-5fdc8b291653`)  
**Pre-Change Backups Preserved:**
- PostgreSQL dump: `openfarm_pre_fixes_backup.dump` (`298,790 bytes`) in session scratch directory
- Working tree diff snapshot: `pre_fixes_working_tree.patch` (`124,596 bytes`)

---

## 1. Summary of Bugs Identified and Corrected

| Task | Issue Identified in Audit | Root Cause | Fix Implemented |
| :---: | :--- | :--- | :--- |
| **1** | Sentinel-2 BOA double-offset zero-clipping | Element84 `sentinel-2-l2a` (`sentinel-cogs`) COGs already have `+1000` PB 04.00+ pedestal stripped (`src.scales=(1.0,), src.offsets=(0.0,)`), including mis-flagged `boa_offset_applied=False` items (e.g., `2026-04-29` `blue DN=219–1028`), while STAC `raster:bands` still carries `offset: -0.1`. | Added authoritative `resolve_band_scaling()` in `pipeline.py` trusting GeoTIFF native headers (`sentinel-2-c1-l2a`), honoring `earthsearch:boa_offset_applied=True`, and verifying `sentinel-2-l2a` catalog PB 04+ DNs before applying negative offsets. Added GDAL HTTP retry settings. |
| **2** | Mixed NDWI water/canopy semantics & missing canopy water index | Only McFeeters Green–NIR `NDWI` existed; `share.py` also used stale `-0.5,0.5` rescale for `NDWI`. | Retained `NDVI`, `EVI`, `SAVI`, and McFeeters `NDWI`; added **Gao (1996) `NDMI`** (`(B08 - B11) / (B08 + B11)`, rescale `-0.6..0.8`) across `indices.py`, `vegetation.py`, `schemas/monitoring.py`, `share.py`, `api.ts`, `chart-base.ts`, `alert-rules.ts`, `page.tsx`, and i18n bundles. |
| **3** | Stale/distorted historical layers (`2024–2026`) & async job DB commit race | `routers/jobs.py` dispatched Celery before `db.commit()`, causing rare `job_not_found`; historical layers mixed pre-fix scaling and cloudy `2026-04-17`/`2026-06-28` scenes. | Added `await db.commit()` before `celery_app.send_task` in `jobs.py`. Reprocessed `2024-12-08..2026-09-29` across `NDVI`, `EVI`, `SAVI`, `NDWI`, and `NDMI`, removed 11 stale `v2.0.0` unmasked/cloudy layers, and verified 0 duplicate rows on repeated runs. |
| **4** | `gdd_cumulative = 8146.4` on 30d/90d/180d + compounding backfill | `routers/weather.py` returned `MAX(gdd_cumulative)` instead of period `SUM(gdd_daily)`; `tasks/weather.py` seeded `cumulative_gdd` from existing DB rows on every backfill. | Fixed `_compute_summary()` to sum `WeatherDaily.gdd_daily` over `[start_date, end_date]`; changed `_update_water_balance()` to recompute calendar-year YTD `gdd_cumulative` deterministically in SQL; added IPv4 fallback for Open-Meteo `ConnectError`. |
| **5** | Unvalidated `drought_index = -14.53` | Divided 30-day cumulative `(P - ET0)` by 1-day daily `STDDEV` without $\sqrt{30}$ scaling or climatology, and skipped rows older than 90 days. | Replaced with bounded dimensionless **30-day Moisture Balance Ratio** `(P_30d - ET0_30d) / ET0_30d` (requiring `>= 30` days), annotated with `drought_index_method = "moisture_balance_ratio_30d"` and UI non-SPEI disclaimer. |
| **6** | `10×` SOC stock underestimate & un-adjusted AWC / drainage | `tasks/soil.py` used `0.01` instead of `0.1` for `g/kg × kg/dm³ × cm`; ignored `cfvo_pct` in AWC; averaged `Ksat`/`pH`/`texture` unweighted across unequal depths. | Fixed SOC stock multiplier (`0.1`), deducted `cfvo_pct` (`1 - cfvo/100`) in `_compute_layer_awc_mm()`, and used thickness-weighted harmonic mean `Ksat` for `_classify_drainage()`, thickness-weighted mode for `dominant_texture`, and thickness-weighted `pH`/`CEC` in `_acidification_risk()`. |
| **7** | Misleading `100%` SOC saturation | Used `0.01` multiplier, applied Hassink `< 20 µm` equation to `< 2 µm` clay alone, and compared `0–200 cm` SOC against topsoil capacity divided by `0.6`. | Matched Hassink (1997) strictly to `0–30 cm` topsoil when measured `< 20 µm` fine-mineral % is supplied; when absent (SoilGrids 250 m), returns `status = "unavailable"`, `saturation_pct = None`, and explicit `unavailable_reason`. |
| **8** | `100%` nutrient retention confidence alongside `0.0` data quality | Rule dominance `0.60 / 0.60 = 1.0` was displayed as `"100% confidence"`, ignoring SoilGrids input error. | Exposed `rule_score`, `input_data_quality`, `classification_basis = "rule_based_heuristic"`, tempered displayed score by `data_quality_score`, and relabeled UI as **Rule match** + quality badge. |
| **9** | Sampling zones reported `"pH varies by 4.4 units across depth"` & points could escape boundaries | Overwrote cross-depth `pH` range (`0.3`) with `Q95 - Q05` (`4.4`) and used unconstrained centroid `±r_deg` offsets. | Separated `depth_profile` variations from `model_uncertainty` (90% PI) labels, guaranteed interior anchoring via `representative_point()`, and bisected + inset points (`85%` inward pull at 6-decimal precision) strictly inside `field_geom`. |
| **10** | Contradictory drought message & broken soil alert persistence | `drought_index < -1.5` flipped `optimal` (`-62 < 142 AWC`) to `"Dry stress - exceeds rootzone capacity"`; `tasks/soil.py` read nonexistent `SoilAlertCandidate` attributes (`.rule_params`, `.trigger_value`). | Restricted `"exceeds rootzone AWC"` strictly to `water_balance_30d_mm < -awc`; fixed `tasks/soil.py` to persist `candidate.soil_context` with open-alert deduplication (`index_type="soil"`). |
| **11** | `Olive` (#1) and temperate `Wheat` in tropical Andhra Pradesh | Ignored Indian Kharif/Rabi/Zaid seasons, irrigation, and chilling requirements; evaluated crops on annual means (`27.5°C`, `577 mm`). | Added Kharif/Rabi/Zaid seasonal aggregation from `weather_daily`, `season` & `irrigated` controls (`All/Kharif/Rabi/Zaid`, `Irrigated/Rainfed`), winter chill penalty (`_CHILL_REQUIRED_MAX_MIN_TEMP`), and `Preliminary` screening labels. |
| **12** | Frontend type mismatch in Carbon card & chart/UI labels | `api.ts` typed `current_soc_t_ha` while API sent `current_soc_stock_t_ha` (hiding SOC card numbers!); missing `NDMI` UI & GDD/attribution units. | Aligned `api.ts` + `soil-tab.tsx` with backend carbon schema, rendered `unavailable` saturation cleanly, added `NDMI` chart/legend/map overlay + GDD `°C·d (Base 10°C)` + Open-Meteo CC BY 4.0 attribution + `en.json`/`es.json` updates. |

---

## 2. Files Modified / Added (Scientific Remediation Batch)

**Backend (`services/api/`):**
- [services/api/app/tasks/pipeline.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/pipeline.py) — `resolve_band_scaling()`, GDAL retries, provenance tracking (`v2.1.0`)
- [services/api/app/tasks/indices.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/indices.py) — Added Gao `_ndmi` and registered `ndmi` in `INDEX_REGISTRY`
- [services/api/app/tasks/vegetation.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/vegetation.py) — Added Celery task `process_ndmi`
- [services/api/app/schemas/monitoring.py](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/monitoring.py) — Added `"ndmi"` to `IndexType`
- [services/api/app/routers/share.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/share.py) — Synced tile colormap/rescale with `INDEX_REGISTRY` (`NDWI -1..1`, `NDMI -0.6..0.8`)
- [services/api/app/routers/jobs.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/jobs.py) — Committed `Job` row before `celery_app.send_task()`
- [services/api/app/tasks/weather.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/weather.py) — Idempotent YTD `gdd_cumulative`, 30d moisture balance ratio `(P - ET0)/ET0`, IPv4 fallback
- [services/api/app/routers/weather.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/weather.py) — Fixed period GDD summary (`SUM(gdd_daily)`), exposed `drought_index_method` & `gdd_base_temp_c`
- [services/api/app/schemas/weather.py](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/weather.py) — Added `drought_index_method` and `gdd_base_temp_c`
- [services/api/app/tasks/soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/soil.py) — Fixed `0.1` SOC stock factor, `cfvo` AWC correction, thickness-weighted summaries/harmonic `Ksat`, `SoilAlertCandidate` persistence
- [services/api/app/core/soil_intelligence.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_intelligence.py) — Depth-matched / `unavailable` carbon saturation, quality-adjusted nutrient rule score, interior-clamped sampling zones separating depth vs. uncertainty, consistent stress messages, seasonal + chill-aware Indian crop suitability
- [services/api/app/routers/soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/soil.py) & [services/api/app/schemas/soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/soil.py) — Kharif/Rabi/Zaid queries, geometry passing, quality & preliminary metadata
- [services/api/tests/test_scientific_fixes.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_scientific_fixes.py) — Unit and regression test suite (`9` test cases)

**Frontend (`apps/web/`):**
- [apps/web/src/lib/api.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/lib/api.ts) & [apps/web/src/lib/alert-rules.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/lib/alert-rules.ts)
- [apps/web/src/components/charts/chart-base.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/charts/chart-base.ts) & [apps/web/src/components/landing-page.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/landing-page.tsx)
- [apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/app/%5Blocale%5D/%28authenticated%29/farms/%5Bid%5D/fields/%5BfieldId%5D/page.tsx)
- [apps/web/src/components/field/soil-tab.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/field/soil-tab.tsx) & [apps/web/src/components/field/weather-tab.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/field/weather-tab.tsx)
- [apps/web/messages/en.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/en.json) & [apps/web/messages/es.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/es.json)

---

## 3. Scientific Formulas & Supporting References

1. **Sentinel-2 BOA Scaling:** $\rho = \text{clip}(\text{DN} \times s + b,\; 0.0,\; 1.5)$ where $s = 0.0001$, $b = -0.1$ *only* if native GeoTIFF tags carry `-0.1` (`sentinel-2-c1-l2a`) or if PB $\ge 04.00$ `+1000` pedestal is present (`Element84/earth-search` Issues #9, #66, #71); $b = 0.0$ for already harmonized `sentinel-cogs` items (`earthsearch:boa_offset_applied=True` or un-shifted `sentinel-2-l2a`).
2. **Vegetation & Moisture Indices:**
   - $\text{NDVI} = \frac{\rho_{\text{B08}} - \rho_{\text{B04}}}{\rho_{\text{B08}} + \rho_{\text{B04}}}$ (Rouse et al., 1974)
   - $\text{EVI} = 2.5\frac{\rho_{\text{B08}} - \rho_{\text{B04}}}{\rho_{\text{B08}} + 6\rho_{\text{B04}} - 7.5\rho_{\text{B02}} + 1.0}$ (Huete et al., 2002)
   - $\text{SAVI} = \frac{\rho_{\text{B08}} - \rho_{\text{B04}}}{\rho_{\text{B08}} + \rho_{\text{B04}} + L}(1+L),\ L=0.5$ (Huete, 1988)
   - $\text{NDWI} = \frac{\rho_{\text{B03}} - \rho_{\text{B08}}}{\rho_{\text{B03}} + \rho_{\text{B08}}}$ (McFeeters, 1996 surface water index; negative over canopy)
   - $\text{NDMI} = \frac{\rho_{\text{B08}} - \rho_{\text{B11}}}{\rho_{\text{B08}} + \rho_{\text{B11}}}$ (Gao, 1996 / Hardisky canopy water content)
3. **Growing Degree Days & Climatic Moisture Ratio:**
   - $\text{GDD}_{\text{period}} = \sum_{d=t_1}^{t_2} \max\!\left(0,\; \frac{T_{\max,d} + T_{\min,d}}{2} - 10.0\right)$
   - $\text{Moisture Balance Ratio}_{30\text{d}} = \frac{\sum_{30\text{d}} (P - \text{ET}_0)}{\sum_{30\text{d}} \text{ET}_0} \in [-1.0,\; +\infty)$ (short-term FAO P/ET₀ balance index, explicitly non-SPEI).
4. **Soil Stocks, Hydraulics & Carbon Saturation:**
   - $\text{SOC}_{\text{stock}} = \sum_i \text{SOC}_{i\,(\text{g/kg})} \times \rho_{b,i\,(\text{kg/dm}^3)} \times \Delta z_{i\,(\text{cm})} \times (1 - \frac{\text{CFVO}_{i\%}}{100}) \times 0.1$ (t C/ha; FAO GlobalSoilMap).
   - $\text{AWC}_{\text{rootzone}} = \sum_{0\text{--}100\,\text{cm}} \max(0, \theta_{\text{FC},i} - \theta_{\text{WP},i}) \times \Delta z_i \times 0.1 \times (1 - \frac{\text{CFVO}_{i\%}}{100})$ (mm; Schaap et al., 2001 Rosetta Model 3 + coarse-fragment displacement).
   - Effective drainage $K_{\text{sat}} = \frac{\sum \Delta z_i}{\sum (\Delta z_i / K_{\text{sat},i})}$ (thickness-weighted harmonic mean).
   - Hassink (1997) mineral-associated protection ($C_{\max} = 4.09 + 0.37 \cdot \%_{<20\,\mu\text{m}}$, `0–30 cm`) & Six et al. (2002) require `< 20 µm` / clay mineralogy inputs not measured by SoilGrids 250 m → rendered as `unavailable` when unmeasured.

---

## 4. Verified Before-and-After Results

### 4.1 Field 43 (`4.4727 ha`, Andhra Pradesh)

| Metric | Before Fixes | After Fixes (Verified Live) |
| :--- | :--- | :--- |
| **Satellite NDVI (`2026-09-29`)** | `0.6700` (`max=1.0`, zero-clipped after `-0.1` bug); `2026-01-17` was `0.9984` | **`0.4149`** (`0.1353 – 0.7255`, 35 `v2.1.0` scenes `2024-12-08..2026-09-29`, range `0.2386–0.8083`) |
| **Satellite EVI (`2026-09-29` / Peak)** | `~0.95–1.000` (unscaled DN bug, cloudy `2026-04-17` = `0.9479`) | **`0.3242`** (`0.0931 – 0.5835`; 35 `v2.1.0` scenes `0.1214–0.6334`) |
| **Satellite SAVI (`2026-09-29` / Peak)** | Up to `1.32` (unscaled DN bug) | **`0.3015`** (`0.1033 – 0.5065`; 35 `v2.1.0` scenes `0.1243–0.5594`) |
| **Satellite NDWI (`2026-09-29`)** | `-0.8141` (`min=-1.0`, zero-clipped) | **`-0.4798`** (`-0.6613 – -0.3276`, 35 `v2.1.0` scenes `-0.6856..-0.3293`) |
| **Satellite NDMI (New Gao Moisture)** | *Not available* | **`34` scenes** (`-0.1639 – +0.2620`; `2026-09-29 mean = -0.0492`; TiTiler PNG HTTP `200`) |
| **Weather GDD (`30d` / `90d` / `180d`)** | All showed **`8146.4`** | **`470.5`** (`30d`), **`1550.9`** (`90d`), **`3376.1`** (`180d`) |
| **Weather Drought Index** | **`-14.53`** (mis-scaled pseudo-Z-score) | **`-0.57`** (`moisture_balance_ratio_30d`) |
| **SOC Stock (`0–30 cm` / `0–200 cm`)** | `5.7 t/ha` / `18.17 t/ha` (`10×` error) | **`56.98 t/ha`** / **`181.73 t/ha`** |
| **Rootzone AWC (`0–100 cm`)** | `142.4 mm` (ignored `10.5–17.3%` CFVO) | **`121.2 mm`** (`cfvo`-corrected) |
| **Carbon Saturation** | `100.0%` (`6.8 t/ha` capacity) | **`unavailable`** (explicitly notes `<20 µm` / mineralogy missing from SoilGrids 250 m) |
| **Nutrient Context Confidence** | `100% confidence` (`1.0`) | **`0.35` (`35% Rule match · Low confidence` data)** (`rule_score = 1.0`, `input_data_quality = 0.0`) |
| **Sampling Zones (`pH` rationale)** | `"pH varies by 4.4 units across depth"` (`7.1–7.4` actual) | `"Wide SoilGrids pH prediction uncertainty (90% PI: 4.8–9.2, ±2.2 units; depth mean range 7.1–7.4)"`; **`0` outside polygon** |
| **Soil–Weather Stress** | `drought_stress` (`"exceeds rootzone capacity"`) | **`approaching_drought`** (`"Moderate deficit - within rootzone AWC capacity"`; `-65 mm` vs `121 mm AWC`) |
| **Crop Suitability Top 3 (`All`)** | `Olive (93.9)`, `Sorghum (93.2)`, `Sunflower (89.4)` | **`Sorghum (96.8, kharif)`**, **`Corn (94.3)`**, **`Soybean (94.3)`** (`Olive` dropped due to missing winter chill; `Rabi` highlights `Alfalfa`, `Sunflower`, `Chickpea`) |

### 4.2 Additional Field (`Field 11`, `0286c521-7539-4f3c-aafb-5fdc8b291653`)

- **Weather Backfill (`366` rows):** completed cleanly with `drought_index = -0.57`, matching `AgriFusion Test Farm`.
- **Soil (`SoilGrids 250 m`):** `clay loam`, `avg_ph = 7.21`, `total_soc_stock_t_ha = 165.03 t/ha`, `topsoil_soc_stock_t_ha = 50.69 t/ha`, `rootzone_awc_mm = 121.1 mm`, `drainage_class = "moderately well drained"`, `carbon status = "unavailable"`, `nutrient confidence = 0.35`, `stress = "approaching_drought"`, **`4/4` sampling zones strictly inside polygon** (`outside_boundary = 0`).
- **Satellite Indices (`2026-09-29`):** `NDVI = 0.4460`, `EVI = 0.3586`, `SAVI = 0.3321`, `NDWI = -0.4852`, `NDMI = -0.0090`.

---

## 5. Verification & Test Suite Results

- **Unit & Regression Suite (`docker exec openfarm-api-1 python -m unittest discover -s tests -v`):** **`9/9` PASSED** (`0.012s`).
- **Weather Idempotency Test:** Two consecutive `backfill_weather_for_field(fid43, days=365)` runs yielded identical DB state (`366` rows, `SUM(gdd_daily) = 6638.7`, `MAX(ytd_gdd) = 6342.0`).
- **Satellite Duplicate-Prevention Test:** Re-running `POST /fields/{fid43}/jobs/index` (`ndvi`, `2026-09-20..2026-12-09`) kept `NDVI` count unchanged (`38 -> 38`, and total `FieldStat` unchanged at `185 -> 185` before manual cleanup of 11 stale `v2.0.0` unmasked/cloudy layers).
- **Frontend Build Check (`openfarm-web` Docker multi-stage):** `next lint`, `tsc --noEmit`, and `next build` all passed with exit code `0`.
- **TiTiler COG Tile Rendering Check:** Verified `NDMI` tile `WebMercatorQuad/15/23600/15131.png` returns `HTTP 200 image/png` (`2,366 bytes`).

---

## 6. Remaining Limitations & Unresolved Operational Notes

1. **Optical Monsoon Gap (`2026-10-04` → `2026-12-09`):** Heavy cloud cover (`40.5%–98.9%`) prevented optical Sentinel-2 acquisitions over Field 43 after `2026-09-29`; bridging monsoon gaps requires future **Sentinel-1 SAR** integration.
2. **SoilGrids 250 m Spatial Resolution & `data_quality_score = 0.0`:** One `250 m` pixel (~`6.25 ha`) spans Field 43 (`4.47 ha`) with wide global 90% prediction intervals; `carbon saturation` accurately displays `unavailable` until measured `< 20 µm` / lab soil inputs are integrated.
3. **Soil Chemical Nutrients:** `Available P`, `Available K`, micronutrients (`Zn/B/Fe/S`), and `EC/ESP` are absent from SoilGrids and require future **Soil Health Card / laboratory data** integration.
4. **`ml-processor` Image Build:** Only `api`, `processor`, and `web` containers were rebuilt during this cycle per scope constraints; `ml-processor` runs cleanly on the dedicated `ml` queue for FTW boundary detection but does not carry the newly added `process_ndmi` worker task (which runs on `processor`). If you ever rebuild `ml-processor` cleanly, keeping `-Q ml` isolated in `docker-compose.yml` ensures separation.

---

## 7. Final Application Status

All 8 runtime services are running and healthy:
- **Web UI (`openfarm-web-1`):** `http://localhost:3000` (`HTTP 200`, healthy)
- **FastAPI Backend (`openfarm-api-1`):** `http://localhost:8000/docs` (`/healthz` `HTTP 200`, healthy)
- **TiTiler COG Server (`openfarm-tiler-1`):** `http://localhost:8080/healthz` (`HTTP 200`, healthy)
- **PostgreSQL + PostGIS (`openfarm-db-1`), Redis (`openfarm-redis-1`), Silo S3 (`openfarm-minio-1`), Celery Worker (`openfarm-processor-1`), FTW ML Worker (`openfarm-ml-processor-1`):** All Up & Healthy.
