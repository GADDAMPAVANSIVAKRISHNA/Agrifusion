# AgriFusion — Final Technology Stack (Verified Versions)

## 1. Web Frontend (`apps/web`, `@openfarm/web` v0.1.0)
- **Framework:** Next.js `^14.2.0`, React `^18.3.0`, TypeScript `^5.5.0`
- **Auth & i18n:** NextAuth `^4.24.0` (Google OAuth), `next-intl` `^4.8.2` (`en`, `es`), `jose` `^5.6.0`
- **Mapping & Charts:** `maplibre-gl` `^4.7.0`, `@mapbox/mapbox-gl-draw` `^1.4.3`, `pmtiles` `^4.0.0`, `@turf/turf` `^7.3.4`, `echarts` `^5.5.0`
- **UI & State:** Tailwind CSS `^3.4.0`, Radix UI primitives, `lucide-react`, `swr` `^2.3.0`, `sonner`
- **Fonts:** Locally bundled `IBM Plex Sans` & `IBM Plex Mono` via `next/font/local` (no runtime Google Fonts fetch)

## 2. Backend API (`services/api`, `openfarm-api`)
- **Declared dependencies (`pyproject.toml`):** `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `sqlalchemy[asyncio]>=2.0.0`, `asyncpg>=0.29.0`, `psycopg2-binary>=2.9.0`, `alembic>=1.13.0`, `geoalchemy2>=0.15.0`, `pydantic[email]>=2.0.0`, `pydantic-settings>=2.0.0`, `python-jose[cryptography]>=3.3.0`, `structlog>=24.0.0`, `celery[redis]>=5.4.0`, `minio>=7.2.0`, `httpx>=0.27.0`, `shapely>=2.0.0`, `geojson>=3.0.0`, `pyproj>=3.6.0`, `redis>=5.0.0`, `pystac-client>=0.7.0`, `rasterio>=1.3.0`, `rio-cogeo>=5.0.0`, `numpy>=1.26.0`, `python-multipart>=0.0.9`, `slowapi>=0.1.9`, `owslib>=0.31.0`, `rosetta-soil>=0.3.0`, `ruff>=0.3.0`, `setuptools>=68.0`
- **Database & Storage:** PostgreSQL 16 + PostGIS (`Alembic 0020`), Redis 7, `pgsty/silo` (`pgsty/mc`), TiTiler dynamic COG server

## 3. Isolated AI Soil Inference Container (`openfarm-ai-soil-inference:latest`)
- **Base & Runtime:** `python:3.11-slim` (Python `3.11.18`), CPU-only, non-root `10001:10001`, `read_only: true`, `mem_limit: 2g`, `cpus: 1.0`
- **Verified Installed ML Stack:** `torch 2.10.0+cpu` (`cuda_available: False`), `xgboost 3.2.0`, `scikit-learn 1.9.0`, `joblib 1.5.3`, `numpy 2.4.4`, `pandas 3.0.2`, `pyarrow 23.0.1`, `redis 5.2.1`, `psycopg2-binary 2.9.10`
- **Observed Packaging Caveat:** `xgboost 3.2.0` Linux wheel transitively pulled unused `nvidia-nccl-cu12 2.32.7` (`416.6 MiB` unused dir; GPU inactive). Kept unchanged in Step 8 to preserve exact `0.0` numerical parity against Step 4.

## 4. Research Training & Evaluation Environments (Host)
- **Tabular ML (`python311_tabular`):** Python `3.11.9`, `scikit-learn 1.9.1`, `xgboost 3.2.0`, `joblib 1.6.0`, `numpy 2.4.6`
- **PyTorch DL (`python314_torch`):** Python `3.14.5`, `torch 2.15.0+cpu`, `scikit-learn 1.9.0`, `numpy 2.5.1`
- **Streamlit Evaluation Dashboard:** Host Python 3.14, Streamlit `1.62.0`, Plotly `6.9.0` (`model_evaluation/app_v2.py`)
