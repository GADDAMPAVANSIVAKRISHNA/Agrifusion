"""Phase 8 Step 1 — Generate All Required Audit Reports, Gap Analyses & Implementation Plans.

Writes strictly inside `services/api/model_development/phase8_step1_output/`.
Zero modifications to existing application files, models, datasets, DB, or sealed Phase 6–7 artifacts.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(r"C:\OpenFarm\OpenFarm")
OUT = ROOT / "services" / "api" / "model_development" / "phase8_step1_output"
MAT = OUT / "matrices"


def _write(name: str, text: str) -> None:
    (OUT / name).write_text(text.strip() + "\n", encoding="utf-8")


def _md_table(df: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        vals = [str(r[c]).replace("\n", " ") if pd.notna(r[c]) else "N/A" for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    now_utc = datetime.now(timezone.utc).isoformat()
    # Copy the 4 CSV matrices directly to OUT root as requested in Section 21
    for fn in (
        "AGRIFUSION_MODEL_SERVING_COMPATIBILITY_MATRIX.csv",
        "AGRIFUSION_LIVE_126_FEATURE_COMPATIBILITY_MATRIX.csv",
        "AGRIFUSION_LIVE_44_STATIC_FEATURE_COMPATIBILITY_MATRIX.csv",
        "AGRIFUSION_PHASE_8_DEPLOYMENT_GATES.csv",
    ):
        shutil.copy2(MAT / fn, OUT / fn)

    df_126 = pd.read_csv(OUT / "AGRIFUSION_LIVE_126_FEATURE_COMPATIBILITY_MATRIX.csv")
    df_44 = pd.read_csv(OUT / "AGRIFUSION_LIVE_44_STATIC_FEATURE_COMPATIBILITY_MATRIX.csv")
    df_models = pd.read_csv(OUT / "AGRIFUSION_MODEL_SERVING_COMPATIBILITY_MATRIX.csv")
    df_gates = pd.read_csv(OUT / "AGRIFUSION_PHASE_8_DEPLOYMENT_GATES.csv")
    chk = json.loads((OUT / "logs" / "historical_checksum_audit.json").read_text(encoding="utf-8"))
    csum = json.loads((OUT / "logs" / "compatibility_summary.json").read_text(encoding="utf-8"))

    # Breakdown by modality x status
    mod_x_stat = pd.crosstab(df_126["modality"], df_126["primary_status"]).reset_index()

    chk_rows = [{"Suite": k, "Manifest": v["manifest"], "Verified": f"{v['ok']}/{v['total']}", "Bad": v["bad"], "Missing": v["miss"]} for k, v in chk.items()]
    chk_tbl = _md_table(pd.DataFrame(chk_rows), ["Suite", "Manifest", "Verified", "Bad", "Missing"])
    mod_tbl = _md_table(mod_x_stat, list(mod_x_stat.columns))
    model_tbl = _md_table(df_models, ["model_id", "role_key", "targets", "required_python_version", "bundle_total_kb", "compatibility_tier", "deployment_readiness"])
    gate_tbl = _md_table(df_gates, ["gate_id", "gate_name", "status", "risk_severity", "maps_to_phase7_blocker", "evidence"])

    # 1. PHASE_8_STEP_1_DEPLOYMENT_READINESS_AUDIT.md
    _write("PHASE_8_STEP_1_DEPLOYMENT_READINESS_AUDIT.md", f"""# Phase 8 Step 1 — Comprehensive Production Deployment Readiness Audit

- **Generated (UTC):** `{now_utc}`
- **Scope:** Read-only inspection, compatibility verification, and Phase 8 integration planning ONLY. Zero live model integration, zero retraining, zero new predictions, zero DB/code edits outside `phase8_step1_output/`.
- **Production Readiness Decision:** **NOT READY FOR PRODUCTION DEPLOYMENT (`0` custom research models deployed).** Local research demonstration (`model_evaluation/app_v2.py` + `AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf`) is READY; operational agricultural decision-making is **BLOCKED**.

## 1. Historical Research Integrity (9 / 9 Suites Verified)
{chk_tbl}

## 2. Executive Feature Compatibility Summary (`126` Approved Predictors)
- **`EXACT_MATCH`:** **`{csum['status_counts_126'].get('EXACT_MATCH', 0)} / 126`**
- **`PARTIAL_MATCH`:** **`{csum['status_counts_126'].get('PARTIAL_MATCH', 0)} / 126`**
- **`SPATIAL_MISMATCH`:** **`{csum['status_counts_126'].get('SPATIAL_MISMATCH', 0)} / 126`**
- **`SOURCE_MISMATCH`:** **`{csum['status_counts_126'].get('SOURCE_MISMATCH', 0)} / 126`**
- **`TRANSFORM_REQUIRED`:** **`{csum['status_counts_126'].get('TRANSFORM_REQUIRED', 0)} / 126`**
- **`MISSING`:** **`{csum['status_counts_126'].get('MISSING', 0)} / 126`**
- **`TEMPORAL_MISMATCH`:** **`{csum['status_counts_126'].get('TEMPORAL_MISMATCH', 0)} / 126`** *(primary status; temporal caveats tracked in `overlap_flags`)*
- **`NOT_VERIFIED`:** **`{csum['status_counts_126'].get('NOT_VERIFIED', 0)} / 126`**
- **Static `44` (Weather + Terrain):** `{dict(csum['status_counts_44_static'])}` (`0` `MISSING`, `0` `EXACT_MATCH`).

{mod_tbl}

## 3. Eight Formally Selected Models (Preserved Unchanged)
{model_tbl}

## 4. Expanded 15 Deployment Gates (`1 PASS`, `5 PARTIAL`, `5 BLOCKED`, `4 NOT_TESTED`)
{gate_tbl}

## 5. Key Strategic Recommendation for Phase 8 Step 2
Do **NOT** integrate all 8 models directly into `openfarm-api`. Start Phase 8 Step 2 with **Tier A (`weather + terrain` static 44 features)** via an isolated CPU inference worker (`Redis` queue + SHA-256 read-only artifact mount) after resolving `weather_features.py` archive-only enforcement, the `-0.900 mm/day` ET0 bias, and `MERIT Hydro` vs `3x3 km` D8 TWI alignment. Keep `S1_ridge_oc_pct_clean` blocked from live unclipped serving.
""")

    # 2. AGRIFUSION_EXISTING_APPLICATION_ARCHITECTURE.md
    _write("AGRIFUSION_EXISTING_APPLICATION_ARCHITECTURE.md", f"""# AgriFusion — Existing Application Architecture (Verified Phase 8 Step 1)

- **Generated (UTC):** `{now_utc}`
- **Diagram:** [existing_01_application_architecture.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase8_step1_output/diagrams/existing_01_application_architecture.png)

## 1. Eight Healthy Docker Services (`6.699 GiB` Docker RAM / `16` CPUs)
| Service | Container | Runtime / Image | Measured RAM | Responsibility |
| --- | --- | --- | ---: | --- |
| `web` | `openfarm-web-1` | Next.js (`apps/web`) | `98.42 MiB` | Frontend UI, MapLibre GL, DrawMap, field tabs, link to Streamlit `:8501` |
| `api` | `openfarm-api-1` | FastAPI (Py `3.12.16`) | `183.2 MiB` | REST API under prefix **`/v1`** (17 routers), auth/RBAC, SlowAPI; **no** sklearn/xgb/torch |
| `processor` | `openfarm-processor-1` | Celery Worker | `372.9 MiB` | S2 COGs, S1 PC RTC `gamma0` Lee, Landsat C2 L2, SoilGrids, Weather, D8 TWI |
| `ml-processor` | `openfarm-ml-processor-1` | Celery (Py `3.12.16`, `torch 2.6+cpu`) | `441.2 MiB` | Upstream pretrained FTW field-boundary segmentation (**inference-only, 0 India IoU labels**); **no** sklearn/xgb/joblib |
| `db` | `openfarm-db-1` | PostGIS `16-3.4` | `146.7 MiB` | Spatial DB (`shc_samples`: `5,181,660`, `wosis_observations`: `9,456`, `wosis_ml_horizons`: `1,192`) |
| `minio` | `openfarm-minio-1` | `pgsty/silo:latest` | `129.6 MiB` | S3-compatible COG/raster object storage (`:9000/:9001`) |
| `tiler` | `openfarm-tiler-1` | TiTiler (`uvicorn`) | `208 MiB` | Dynamic raster tile server (`:8080`) |
| `redis` | `openfarm-redis-1` | `redis:7-alpine` | `11.69 MiB` | Celery broker & result backend (`:6379`) |

## 2. Six-Category System Distinction
1. **Existing OpenFarm functionality:** User OAuth/RBAC, farms/fields CRUD, boundary drawing, alerts, scouting, share links, COG map tiling.
2. **Existing deterministic scientific calculations:** S2 vegetation indices (`NDVI/EVI/SAVI/NDWI/NDMI`), S1 linear-power RVI/ratios, Landsat C2 SR/ST scaling, FAO/GDD/VPD weather math, Horn slope/TRI/D8 TWI.
3. **Existing external pretrained models:** `ftw-tools` binary field boundary segmentation inside `openfarm-ml-processor-1`.
4. **Existing external soil products:** ISRIC **SoilGrids** (modeled 250 m), **ISRIC WoSIS** (measured regional profiles), **India SHC/SLUSI** (portal soil records). **Never confuse SoilGrids with custom AgriFusion AI predictions.**
5. **Custom-trained AgriFusion research models:** `92` saved bundles (`98` heads) stored offline in `services/api/model_development/phase6_step*` — **0 deployed live**.
6. **Planned future custom integration:** Isolated CPU inference worker + schema-aligned feature adapter + `/v1/fields/{{field_id}}/ai-soil-predictions` endpoints (Phase 8 Step 2+).
""")

    # 3. AGRIFUSION_EXISTING_APPLICATION_DATA_FLOW.md
    _write("AGRIFUSION_EXISTING_APPLICATION_DATA_FLOW.md", f"""# AgriFusion — Existing Application End-to-End Data Flow

1. **Frontend Field Selection (`apps/web`):** Authenticated user creates/selects a farm & field (`MultiPolygon`, EPSG:4326) at `apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx`.
2. **FastAPI Routers (`services/api/app/main.py`, prefix `/v1`):** 17 routers (`users`, `orgs`, `farms`, `fields`, `monitoring`, `jobs`, `alerts`, `scouting`, `share`, `uploads`, `detection`, `weather`, `soil`, `shc`, `sar`, `landsat`, `wosis`) validate auth/org ownership and enqueue Celery jobs via Redis (`redis:7-alpine`).
3. **Background Processing (`services/api/app/tasks/`):**
   - `detection.py` → `openfarm-ml-processor-1` (pretrained FTW boundary polygons).
   - `pipeline.py` / `indices.py` / `ndvi.py` → Element84 `sentinel-2-l2a` STAC → `S2` COGs in Silo S3 + stats in `field_stats` / `raster_layers`.
   - `sar.py` / `sar_processing.py` → Planetary Computer `sentinel-1-rtc` **`gamma0` + 3×3 Lee filter** → `sar_observations`.
   - `landsat.py` / `landsat_processing.py` → Planetary Computer `landsat-c2-l2` → `landsat_observations`.
   - `soil.py` / `soil_intelligence.py` → ISRIC SoilGrids (external modeled) → `soil_field_summary`, `soil_profiles`, `soil_layers`.
   - `weather.py` → Open-Meteo (mixed IFS forecast + archive depth aliases!) → `weather_daily`. Separate archive-only path exists in `core/weather_features.py`.
   - `core/terrain_features.py` → Element84 `cop-dem-glo-30` + local `3x3 km` D8 TWI → `field_terrain`.
4. **Visualization:** TiTiler (`:8080`) streams COGs to MapLibre GL; field tabs render SoilGrids, WoSIS, SHC, weather, SAR, Landsat, and NDVI graphs.
5. **Model Performance Link:** Sidebar (`sidebar.tsx`) & landing page (`landing-page.tsx`) open `NEXT_PUBLIC_MODEL_PERFORMANCE_URL` (`http://localhost:8501`) pointing to standalone Streamlit v2 (`model_evaluation/app_v2.py`).
""")

    # 4. Per-modality audits (S1, S2, LS, Weather, Terrain, Temporal)
    _write("AGRIFUSION_SENTINEL1_DEPLOYMENT_AUDIT.md", f"""# Sentinel-1 SAR Deployment Compatibility Audit (`24` Predictors)

- **Training Source:** Google Earth Engine `COPERNICUS/S1_GRD_FLOAT` — **`sigma0` (σ⁰)** linear power, **20 m point buffer**, single dominant `orbit_state` + `relative_orbit`, 45-day lookback, **no spatial speckle filter**.
- **Live Source:** Microsoft Planetary Computer `sentinel-1-rtc` (`services/api/app/core/sar_processing.py`, `tasks/sar.py`) — **`gamma0` (γ⁰) terrain-flattened**, **3×3 Lee speckle filter (ENL=4.4)**, whole-polygon zonal mean, single-scene snapshots in `public.sar_observations`.
- **Key Mismatch:** `sigma0` ≠ `gamma0` over sloped terrain; Lee smoothing alters variance/texture vs unsmoothed training. Do **not** assume `gamma0` converts accurately to `sigma0` without full incidence-angle/terrain geometry & processing provenance.
- **Missing Live Features:** 45-day rolling `std`, `rvi_mean_45d`, `scene_count_45d`, and temporal sequence `min/max/median/std` stats.
- **Safest Phase 8 Step 2 Recommendation:** Bypass S1 initially (deploy **Tier A** Wx+Ter static models or **SAR-free `S5_A12`** optical+Wx+Ter in research review), OR query GEE `S1_GRD_FLOAT` `sigma0` inside the isolated adapter — never feed live `gamma0` into `sigma0`-trained models.
""")

    _write("AGRIFUSION_SENTINEL2_DEPLOYMENT_AUDIT.md", f"""# Sentinel-2 Optical Deployment Compatibility Audit (`33` Predictors)

- **Training Source:** GEE `COPERNICUS/S2_SR_HARMONIZED` (PB04+ harmonized), scale `0.0001`, 20 m point buffer, SCL `{{0,1,3,8,9,10}}` mask, **10 bands (`B2..B12`) + 9 indices (`NDVI..CI_rededge`, `BSI`) + 45d stats**.
- **Live Source:** Element84 `sentinel-2-l2a` STAC (`services/api/app/tasks/pipeline.py`, `indices.py`) — PB>=04.00 scaling verified in Phase 3, polygon zonal clipping, persists **only 5 COG indices (`NDVI, EVI, SAVI, NDWI, NDMI`)**.
- **Compatibility Counts:** `5` `SPATIAL_MISMATCH` (polygon vs 20 m point buffer on the 5 indices); `28` `MISSING` (raw bands `B2..B12`, red-edge `NDRE1/2`, `CI_rededge`, `BSI`, and 45d summary/sequence stats).
- **Rule:** Never substitute unavailable raw bands with unrelated indices. Extend `tasks/pipeline.py` (or a dedicated inference feature extractor) before serving `S4_opt_xgboost_ph_clean`, `S5_A12`, or sequence models.
""")

    _write("AGRIFUSION_LANDSAT_DEPLOYMENT_AUDIT.md", f"""# Landsat 8 & 9 Deployment Compatibility Audit (`25` Predictors)

- **Training Source:** GEE `LC08/LC09 C2 T1_L2`, 30 m point buffer, 60-day lookback, 6 SR bands + 6 indices + `ls_lst_c_usable` cross-weather quarantine rule (`|LST - air| > 25 C & LST < 0 C`) + `ST_QA` + 60d sequence stats.
- **Live Source:** Planetary Computer `landsat-c2-l2` (`core/landsat_processing.py`, `tasks/landsat.py`, `public.landsat_observations`) — identical USGS C2 scaling (`0.0000275*DN - 0.2`, `0.00341802*DN + 149 - 273.15`) and `QA_PIXEL`/`QA_RADSAT` masking.
- **Gaps:** Missing `ls_lst_c_usable` cross-weather quarantine (`TRANSFORM_REQUIRED`), missing 60-day sequence stats (`MISSING`), and thermal mixed-pixel noise on small fields (`Field 11` = `0.9778 ha` ≈ `0.98` native 100 m TIRS pixels). Never invent missing LST values.
""")

    _write("AGRIFUSION_WEATHER_DEPLOYMENT_AUDIT.md", f"""# Historical Weather Deployment Compatibility Audit (`34` Predictors)

- **Training Source:** GEE `ECMWF/ERA5_LAND/DAILY_AGGR` (`0.1°`, ~11.1 km), `7/14/30/60/90d` windows, soil moisture depths `0–7 / 7–28 / 28–100 cm`, FAO-56 ET0, VPD, GDD.
- **Live Paths (CRITICAL HAZARD):**
  - **SAFE archive path:** `services/api/app/core/weather_features.py` (`open_meteo_era5_land_archive`) — verified vs GEE on `75,073` paired days: Temp bias `-0.067°C`, VPD `+0.079 kPa`, Soil Moisture `-0.0062 m³/m³`.
  - **UNSAFE daily table:** `tasks/weather.py` → `public.weather_daily` mixes IFS forecast hourly depths (`0–1, 1–3, 3–9, 9–27, 27–81 cm`) and aliases `0–7 cm` into `soil_moisture_0_1cm`! **Never read `weather_daily` for model inference.**
- **ET0 Bias (`SOURCE_MISMATCH`):** Open-Meteo FAO-56 ET0 shows systematic **`-0.900 mm/day` bias (`MAE 0.973 mm/day`)** vs GEE ERA5-Land. Do **not** apply arbitrary correction constants; resolve via direct GEE ET0 or retraining.
- **Archive Latency:** ERA5-Land archive lags **~5–7 days** behind real time; supported `reference_date` must satisfy `reference_date <= latest_verified_archive_date`.
""")

    _write("AGRIFUSION_TERRAIN_DEPLOYMENT_AUDIT.md", f"""# Terrain & Hydrology Deployment Compatibility Audit (`10` Predictors)

- **Training Source:** GEE `COPERNICUS/DEM/GLO30_2024_1` (30 m) + global **`MERIT/Hydro/v1_0_1`** (~90 m) TWI, point pixel extraction.
- **Live Source:** Element84 `cop-dem-glo-30` (`core/terrain_features.py`, `public.field_terrain`), UTM projected, polygon zonal mean, **local `3x3 km` Priority-Flood D8 TWI proxy** (NO MERIT Hydro).
- **Compatibility:** Elevation, Horn slope, circular northness/eastness, and Riley TRI match physically on 30 m grid (`SPATIAL_MISMATCH` due to polygon smoothing vs point pixel). **`ter_twi_mean` is `SOURCE_MISMATCH`** — local 3×3 km D8 truncates large catchments and must not be treated as interchangeable with global MERIT Hydro TWI.
""")

    _write("AGRIFUSION_TEMPORAL_SEQUENCE_COMPATIBILITY_REPORT.md", f"""# Temporal Sequence & Multimodal Compatibility Report (`D05`, `M03`, `M05`)

- **Frozen Schema:** `AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json`
  - **S1 (`45d` lookback):** `vv_db, vh_db, rvi` → `7-d` step vector `[norm(3), ch_mask(3), t_rel(1)]`, right-padded, observed dev max len `5` (med `4`).
  - **S2 (`45d` lookback):** `ndvi, ndmi, bsi` → `7-d` step vector, right-padded, trimmed `>32` oldest-first.
  - **Landsat (`60d` lookback):** `lst_c, ndvi` → `5-d` step vector, `lst_c < -5.0 C` masked per-channel, observed dev max len `24`.
- **Static Branch (`44` raw → `48` preprocessed):** `34` weather + `10` terrain predictors + `4` binary missing indicators.
- **Preprocessing Parity Rule:** Load frozen `preprocessor_meta.json` (`seq_mean`, `seq_std`, `y_mean`, `y_std`) and `static_transformer.joblib` verbatim — **never refit** scalers or imputers at inference time. Preserve `pad_mask` (`True` = valid token) and `avail_mask` (`1` if len>=1 else `0`) polarity.
- **Modality Dropout:** Active during **training only** (`p=0.15` in `M05` & `D05_moddrop15`); strictly disabled (`model.eval()`) at inference.
""")

    # 5. Point-to-polygon, Uncertainty, Serving Architecture, API, Frontend, Objectives, Roadmap, Detailed Plan
    _write("AGRIFUSION_POINT_TO_POLYGON_VALIDATION_PLAN.md", f"""# Point-to-Polygon Geographical Compatibility & Validation Plan (Gate 7)

## 1. Inspected Live Field Geometries (Read-Only PostGIS, Zero GPS Exposed)
| Field | Area (ha) | Geometry | Vertices | Perimeter (m) | Compactness | S2 20 m Px Est | LS 30 m Px Est | LS TIRS 100 m Px Est | Valid |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Field 11` (populated) | `0.9778` | `ST_MultiPolygon` | `19` | `541.6` | `0.419` | `24.4` | `10.9` | **`0.98`** | `t` |
| `Field 11` (empty dup) | `0.4406` | `ST_MultiPolygon` | `6` | `257.8` | `0.833` | `11.0` | `4.9` | **`0.44`** | `t` |
| `Field 43` (populated) | `4.4727` | `ST_MultiPolygon` | `40` | `1817.3` | `0.170` | `111.8` | `49.7` | **`4.47`** | `t` |

*Note how elongated/irregular `Field 43` is (`compactness = 0.170`) and how `Field 11` contains `<1` native Landsat thermal pixel.*

## 2. Comparison of Five Candidate Spatial Extraction Strategies
| Approach | Training Support Match | Cost / Latency | Small/Irregular Field Risk | Recommendation |
| --- | --- | --- | --- | --- |
| **A. Field centroid extraction** | High (point) | Lowest | High (centroid can fall outside concave polygons like Field 43!) | Reject for irregular fields |
| **B. Representative interior point** | High (point) | Low | Medium (misses within-field variation) | Acceptable minimal baseline |
| **C. Multi-point interior grid (3–5 pts)** | High (point) | Medium (3–5×) | Low (captures spread & flags heterogeneity) | **Recommended for Phase 8 validation** |
| **D. Whole-field polygon zonal mean** | Low (smoothing shifts std/extremes) | Low | Medium (mixed edge pixels) | Compare vs C during validation |
| **E. Hybrid (interior grid + coverage/heterogeneity check)** | High | Medium | Lowest | **Recommended target production design** |

*Mandatory Gate 7 Rule:* Do **not** claim point-to-polygon compatibility from feature similarity alone — independent field-level composite soil samples are required.
""")

    _write("AGRIFUSION_PREDICTION_UNCERTAINTY_READINESS.md", f"""# Prediction Uncertainty Readiness & Calibration Plan (Gate 10)

- **Current Status:** **BLOCKED.** Zero frozen, development-only calibrated conformal or quantile prediction-interval models exist among the `92` saved bundles.
- **No Valid Untouched Calibration Pool Available Locally:**
  - `948` confirmatory labels are **permanently evaluated** (MUST NOT be reused for calibration).
  - `1,500` retrospective test labels were **exposed on `2026-12-17`** (MUST NOT be treated as untouched calibration data).
  - `7,000` train / `1,500` val rows were already used for fitting and Step 8 model selection.
- **Mandatory Guardrails:**
  - Never present Phase 7 Step 5 population metric bootstrap CIs as individual field prediction intervals.
  - Never manufacture percentage "confidence" scores.
  - When inputs exceed training envelope (`min/max` or `|z| > 5`), return explicit `high_uncertainty_ood = true` warning and recommend laboratory testing.
- **Future Calibration Plan:** Reserve a **new independent, spatially disjoint calibration split** (outside 10k & 948 blocks) for split-conformal prediction intervals before enabling farmer-facing uncertainty bands.
""")

    _write("AGRIFUSION_MODEL_SERVING_ARCHITECTURE_RECOMMENDATION.md", f"""# Model Serving Architecture Recommendation (Gate 11)

- **Diagram:** [proposed_01_future_integration_architecture.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase8_step1_output/diagrams/proposed_01_future_integration_architecture.png)
- **Host/Docker Budget:** `16` CPUs, `6.699 GiB` Docker RAM (`~1.59 GiB` currently used by 8 healthy services), `185.0 GB` free disk.

## Options Comparison
| Option | Disruption | Runtime Parity | Memory | Verdict |
| --- | --- | --- | --- | --- |
| **A. Load directly in `openfarm-api`** | High (bloats slim Py3.12 API) | Poor (no sklearn/xgb/torch) | High | **Reject** |
| **B. Separate isolated inference microservice** | Low | Exact pinned versions | Medium (`~0.8–1.2 GiB`) | Good |
| **C. Extend `openfarm-ml-processor`** | Medium (conflicts `torch 2.6` vs `2.15`, missing sklearn/xgb) | Poor | High | **Reject** |
| **D. Dedicated CPU inference worker + Redis queue** | **Lowest** | **Exact pinned versions** | **Low (`1.5 GiB` cap, async)** | **RECOMMENDED (with B optional for sync)** |

- **Recommended Runtime Split:** Keep tabular (`S4_opt_xgboost`, `S5_A10_RF`) in Python `3.11.9`-compatible pinned container (`sklearn 1.9.1`, `xgboost 3.2.0`, `joblib 1.6.0`) and PyTorch (`S6_D01`, `S7_M03`, `S7_M05`, `S6_D05_moddrop15`) in Python `3.14`/CPU PyTorch container — or validate ONNX exports later. Mount frozen artifacts read-only and verify SHA-256 at startup.
""")

    _write("AGRIFUSION_PROPOSED_INFERENCE_API_CONTRACT.md", f"""# Proposed Future Inference API Contract (Design Only — NOT Implemented)

> **Routing Convention Verified:** OpenFarm `services/api/app/main.py` mounts **all** routers under **`PREFIX = "/v1"`** (NOT `/api/v1`).

## Proposed Endpoints
- `GET /v1/fields/{{field_id}}/ai-soil-predictions` — Fetch latest cached prediction record(s) (org/field RBAC required).
- `POST /v1/fields/{{field_id}}/ai-soil-predictions/run` — Enqueue idempotent async inference job on Redis queue `ai_soil_inference` (`202 Accepted`).
- `GET /v1/fields/{{field_id}}/ai-soil-predictions/status` — Poll job status (`queued | running | completed | failed | cancelled`).

## Required Response Fields
- `field_id`, `reference_date` (`<= latest_archive_date`), `target_name` (`ph_clean | oc_pct_clean`), `predicted_value`, `unit` (`pH units | % OC`)
- `model_id`, `model_version`, `feature_schema_version`, `extraction_timestamp_utc`, `feature_source_summary`
- `satellite_coverage` (`s1/s2/ls` counts & lookback dates), `weather_availability` (`archive_era5_land`), `missing_modalities[]`
- `ood_flag`, `ood_features[]`, `uncertainty_status` (`"NOT_CALIBRATED"` until Gate 10 passes), `reliability_warnings[]`, `lab_testing_recommended: true`
- **Privacy:** Never return raw training coordinates, `sample_uid`s, or internal stack traces.
- **Security & Ops:** Reuse existing OpenFarm auth dependencies, `SlowAPI` rate limits, `X-Org-Id` authorization, idempotency keys, cancellation support, and 60 s worker timeout.
""")

    _write("AGRIFUSION_PROPOSED_FRONTEND_INTEGRATION_PLAN.md", f"""# Proposed Future Frontend Integration Plan (NOT Implemented)

- **Target Location:** Add a separate read-only collapsible/tab section named **`AgriFusion AI Soil Intelligence`** inside the existing field page (`apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx`), **without replacing** the existing `soil-tab.tsx` (SoilGrids / WoSIS / SHC).
- **Mandatory Visual Separation:**
  - **Existing SoilGrids (external 250 m model)** — clearly labeled separate card.
  - **Custom AI-Estimated Soil pH (`[Placeholder — pending Phase 8 Gates 2–10]`)** — shows `pH units`, model ID/version, observation dates, satellite coverage.
  - **Experimental Organic Carbon (`[Placeholder — EXPERIMENTAL]`)** — explicit warning about high-OC underprediction & R² CI crossing zero.
  - **Reliability & Warnings Panel:** `missing_modalities[]`, `ood_flag`, `uncertainty_status`, "Laboratory testing recommended for fertilizer/liming decisions", and direct button to Streamlit Model Performance Dashboard (`NEXT_PUBLIC_MODEL_PERFORMANCE_URL` → `:8501`).
- **Zero fabricated demonstration numbers and zero unvalidated percentage confidence bars.**
""")

    _write("AGRIFUSION_ORIGINAL_OBJECTIVES_GAP_ANALYSIS.md", f"""# Original AgriFusion Objectives vs Actual Implementation Gap Analysis

| Research Objective | Classification | Evidence / Actual Status |
| --- | --- | --- |
| Soil pH prediction | `IMPLEMENTED_AND_EVALUATED` | `49` heads trained; confirmatory `Cohort A` `S4_opt_xgboost` MAE `0.543347`, R² `0.601907` |
| Organic carbon prediction | `EXPERIMENTAL` | `49` heads trained; all 5 confirmatory OC R² 95% CIs include zero; high-OC underprediction |
| Soil fertility (composite) | `PARTIALLY_IMPLEMENTED` | Only pH & OC modeled; N/P/K/EC/micronutrients unmodeled |
| Available Nitrogen (N) | `BLOCKED_BY_DATA` | `8,422` SHC rows exist in 10k set but deferred from Phase 6 training (needs management metadata/modeling) |
| Phosphorus (P) | `BLOCKED_BY_DATA` | Fertilizer-driven/immobile; no amendment history |
| Potassium (K) | `BLOCKED_BY_DATA` | Same as P |
| Electrical Conductivity (EC) | `PARTIALLY_IMPLEMENTED` | `9,985` SHC rows exist in 10k set; 0 trained EC models yet |
| Micronutrients (S, Zn, Fe, Cu, Mn, B) | `BLOCKED_BY_DATA` | No trained models; lab-method & fertilizer history gaps |
| Crop disease detection | `BLOCKED_BY_DATA` | `0` georeferenced India crop pathology labels; NDVI/NDWI/NDMI stress ≠ disease |
| Satellite vegetation monitoring | `IMPLEMENTED_AND_EVALUATED` | Phase 3 corrected S2 indices (NDVI/EVI/SAVI/NDWI/NDMI) live in OpenFarm |
| Multitask learning | `IMPLEMENTED_AND_EVALUATED` | `6` dual-head bundles (`M01–M05`, `M03_cap`) trained & `M03`/`M05` confirmatory evaluated |
| Temporal CNN (1D) | `IMPLEMENTED_AND_EVALUATED` | `Conv1d` over irregular S1/S2/LS time series (NOT 2D image CNN) |
| Transformer (1D Temporal) | `IMPLEMENTED_AND_EVALUATED` | Phase 6 Step 6 `D06` & hybrid `D07` evaluated on dev/retrospective sets |
| Cross-task attention | `IMPLEMENTED_AND_EVALUATED` | `M02/M04/M05` bidirectional latent-token attention (`M04` negative transfer on dev; `M05` bundles dropout+capacity) |
| Field boundary detection | `IMPLEMENTED_NOT_EVALUATED` | Upstream pretrained FTW in `ml-processor`; `0` India ground-truth polygon masks for IoU |
| Geospatial visualization | `IMPLEMENTED_AND_EVALUATED` | MapLibre GL + TiTiler COGs + Silo S3 + PostGIS live |
| Prediction uncertainty | `BLOCKED_BY_VALIDATION` | Population metric CIs done; `0` calibrated individual field-level prediction intervals |
""")

    _write("AGRIFUSION_DISEASE_AND_NUTRIENT_FUTURE_ROADMAP.md", f"""# Future Research Roadmap — Crop Disease & Unmodeled Soil Nutrients

1. **Crop Disease Detection (Blocked by Data):** Collect georeferenced, agronomist-verified multi-class Indian crop pathology field labels (crop type, disease class, severity, exact date). Do **not** label NDVI/NDMI dips as confirmed disease.
2. **Available Nitrogen (N) & Electrical Conductivity (EC):** Existing 10k dataset summaries confirm `8,422` N and `9,985` EC SHC records (protected confirmatory labels not accessed). Run separate Phase 9 modeling with strict spatial CV and salinity/fertilizer covariates.
3. **Phosphorus (P), Potassium (K) & Micronutrients (S, Zn, Fe, Cu, Mn, B):** Acquire fertilizer application history, irrigation/tillage logs, and harmonized lab-method metadata before attempting satellite-based regression.
4. **Field Boundary Segmentation (FTW):** Annotate held-out Indian smallholder field polygons to measure real IoU/Dice/boundary-F1 of upstream `ftw-tools`.
""")

    _write("AGRIFUSION_PHASE_8_DETAILED_IMPLEMENTATION_PLAN.md", f"""# Phase 8 — Detailed Phased Implementation Plan (For Authorization After Step 1)

- **Step 2 (Feature Adapter — Tier A First):** Build isolated `weather_features.py` archive-only adapter, resolve `-0.900 mm/day` ET0 bias (GEE ET0 or retraining), and add `MERIT Hydro` TWI COG reader. Verify `<=1e-5` parity on reference fixtures (no live endpoints yet).
- **Step 3 (Isolated CPU Inference Worker):** Add lightweight Docker service (`ai-inference-worker`, `mem_limit: 1.5g`) connected to Redis queue `ai_soil_inference`, pinned matching runtime, read-only model mount, SHA-256 startup verification, and frozen OOD envelope gate.
- **Step 4 (API Contract & Security):** Implement `/v1/fields/{{field_id}}/ai-soil-predictions` routes with org/field RBAC, rate limits, idempotency, cancellation, and PostgreSQL migration for `ai_soil_predictions` table (only after backup!).
- **Step 5 (Point-to-Polygon & Uncertainty Validation):** Run hybrid multi-point vs polygon comparison on independent composite field soil samples; fit conformal intervals on a **new** independent calibration split (never reusing the 948 evaluated confirmatory sites).
- **Step 6 (Frontend Panel & E2E Tests):** Add `AgriFusion AI Soil Intelligence` panel alongside existing SoilGrids tab with explicit warnings, dates, coverage, and link to Streamlit `:8501`; run full regression & browser E2E suite.
""")

    print("Generated all Phase 8 Step 1 Markdown reports and root CSV matrices in", OUT)


if __name__ == "__main__":
    main()
