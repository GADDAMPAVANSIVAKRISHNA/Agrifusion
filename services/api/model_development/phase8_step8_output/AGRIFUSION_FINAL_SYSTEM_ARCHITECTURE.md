# AgriFusion — Final System Architecture

![AgriFusion Final System Architecture](diagrams/diag_01_final_system_architecture.png)

## 1. Service Topology (9 Docker Containers + Host Streamlit)
| Service | Port(s) | Role | Key Hardening / Notes |
|---|---|---|---|
| `openfarm-web-1` | `:3000` | Next.js 14 frontend + NextAuth Google OAuth + AI Soil tab | Node 20 prod build (`27/27` pages); EN/ES; rollback tag `openfarm-web-phase8-step6:latest` |
| `openfarm-api-1` | `:8000` | FastAPI backend (`81` OpenAPI paths, `6` AI Soil operations) | JWT + `X-Org-Id` RBAC, rate limits, idempotency, `live_gee_blocked=403` |
| `openfarm-db-1` | `:5432` | PostgreSQL 16 + PostGIS (Alembic `0020`) | Existing tables untouched + isolated `ai_soil_prediction_jobs` & `ai_soil_predictions` |
| `openfarm-redis-1` | `:6379` | Broker & queue (`default`/`celery`, `ml`, `ai_soil_inference`) | Worker heartbeat TTL 30s, cooperative cancel keys TTL 3600s |
| `openfarm-processor-1` | None | Celery worker (S2, S1, Landsat, weather, soil, alerts) | Existing OpenFarm ingestion preserved |
| `openfarm-ml-processor-1` | None | Celery ML worker (FTW field boundary detection) | Upstream pretrained segmentation; isolated from AgriFusion AI Soil |
| `openfarm-tiler-1` | `:8080` | TiTiler dynamic COG map tile server | Serves Sentinel-2, Sentinel-1, Landsat C2 L2 rasters |
| `openfarm-minio-1` | `:9000–9001` | `pgsty/silo` S3-compatible object storage + console | Field assets & COGs preserved |
| `openfarm-ai-soil-inference-1` | **None** | Opt-in isolated CPU AI worker (`--profile ai-inference`) | `python:3.11-slim`, `uid/gid 10001`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges`, `2 GiB` / `1.0` CPU |
| Streamlit v2.0 (host) | `:8501` | Standalone Model Performance Evaluation Dashboard | Host Python 3.14 + Streamlit 1.62.0 via `start_model_performance_dashboard.ps1` |

## 2. Option D Isolated Inference Data Flow
1. Authenticated user triggers an offline dev-fixture run in **AI Soil** tab (`apps/web/src/components/field/ai-soil-tab.tsx`).
2. `POST /v1/fields/{field_id}/ai-soil-predictions` validates JWT, `X-Org-Id`, RBAC (`owner`/`admin`/`member`), Pydantic strict schema, rate limit (`10/min`), and blocks `input_mode="live_gee_blocked"` with HTTP `403`.
3. API persists a `pending` row in `ai_soil_prediction_jobs` (org-scoped `idempotency_key`) and pushes a strict allowlist JSON envelope (no GPS, JWTs, secrets, or paths) to Redis list `ai_soil_inference`.
4. `openfarm-ai-soil-inference-1` verifies SHA-256 checksums of the mounted `:ro` frozen bundles (`8` bundles / `10` heads), loads `LRU(1)` model into RAM, applies frozen Step 2–5 preprocessing + 7-pillar reliability policy, and writes `ai_soil_predictions` (`experimental_only=true`, `production_serving_authorized=false`, `confidence_score=NULL`, `prediction_interval_lower/upper=NULL` enforced by DB `CheckConstraint`s).
5. Client polls job status or invokes `POST .../cancel` (sets `cancel_requested=true`, transitions `pending -> cancelled`, writes Redis cancel flag).
6. Existing OpenFarm services continue uninterrupted even if the opt-in worker is stopped.
