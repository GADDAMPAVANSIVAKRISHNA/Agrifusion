# AgriFusion — Existing Application End-to-End Data Flow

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
