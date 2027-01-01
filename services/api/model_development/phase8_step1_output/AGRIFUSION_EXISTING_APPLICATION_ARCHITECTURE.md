# AgriFusion — Existing Application Architecture (Verified Phase 8 Step 1)

- **Generated (UTC):** `2026-12-19T07:51:19.392052+00:00`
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
6. **Planned future custom integration:** Isolated CPU inference worker + schema-aligned feature adapter + `/v1/fields/{field_id}/ai-soil-predictions` endpoints (Phase 8 Step 2+).
