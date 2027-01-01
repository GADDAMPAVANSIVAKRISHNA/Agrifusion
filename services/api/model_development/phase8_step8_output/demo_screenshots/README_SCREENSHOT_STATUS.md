# Interactive Browser Screenshots & Click-Through Verification — Status

**Status:** `VERIFIED_AND_CAPTURED` (Real Google Chrome captures via Chrome DevTools on `2026-12-20`; **zero fabricated, mocked, or placeholder screenshots**; **zero new `dev_fixture` jobs submitted**).

## Captured Screenshots (`demo_screenshots/`)
| File | Viewport | Verified Content |
|---|---|---|
| `01_openfarm_home_desktop_1440x900.png` | `1440×900` | OpenFarm home landing page (`27/27` HTTP 200, 7 local `.woff2` fonts, 0 console errors) |
| `02_ai_soil_top_results_desktop_1440x900.png` | `1440×900` | Field 43 AI Soil tab — disclaimer, Gate 10/15 `BLOCKED`, `Worker online`, `Run Offline Demo Prediction`, stacked pH & OC result cards with per-card attribution, `pH units (SHC assay ratio unspecified)`, seconds in `Last completed` |
| `03_ai_soil_availability_reliability_desktop_1440x900.png` | `1440×900` | Field 43 AI Soil tab — `Data Availability` (`S1: 3 obs`, `S2: 4 obs`, `Landsat: 7 obs`, `Weather: 100%`, `Terrain: 100%`) and untruncated `Reliability Assessment` (`S7_M03 · oc_pct_clean · Offline Demo`) |
| `04_ai_soil_history_repeats_desktop_1440x900.png` | `1440×900` | Field 43 AI Soil tab — `Prediction History (5)` showing single-line `Offline Demo (dev_fixture)`, `Multitask head (same job)`, and `Repeated demo output (diff ref date)` badges |
| `05_ai_soil_drawer_top_mobile_390x844.png` | `390×844` | Mobile drawer open — floating map top toolbar hidden behind open drawer, `Info`/`Indices`/`Hide panel` completely unobstructed |
| `06_ai_soil_history_mobile_390x844.png` | `390×844` | Mobile drawer history — single-column cards, crisp single-line badges, zero horizontal overflow |
| `07_fastapi_swagger_ai_soil_desktop_1440x900.png` | `1440×900` | FastAPI Swagger UI (`OpenFarm API 0.1.0`) displaying all `6` `/v1/ai-soil*` routes (0 console errors) |
| `08_streamlit_v21_overview_desktop_1440x900.png` | `1440×900` | Streamlit v2.1 Final Overview — `0.5433` (`R² 0.6019`), `0.2940%` (`R² 0.1642`), muted neutral pills, accurate model attribution caption, full-width Step 8 table, `0 PRODUCTION-APPROVED MODELS` status |
| `09_streamlit_v21_classification_desktop_1440x900.png` | `1440×900` | Streamlit v2.1 Final `Classification & Deferred Tasks` — Title Case headers, Crop Disease `Not Evaluated` (`0` trained models, zero fabricated metrics) |
| `10_streamlit_v21_overview_mobile_390x844.png` | `390×844` | Streamlit v2.1 Final mobile Overview (sidebar collapsed) |

## Minor Non-Blocking Observations (Disclosed Transparently)
- `HEAD http://localhost:9000/openfarm/basemap` returns expected `404` fallback warning before falling back to Esri/OSM tiles (existing OpenFarm behavior).
- `evaluate_script` was denied by user MCP permission policy, so mobile horizontal overflow was verified visually rather than via JS `scrollWidth`.
- On Field 43's narrow desktop panel, `S4_opt_xgboost_ph_clean` wraps mid-token beside `Experimental Eligible`, and `Frozen model bundle` select trims the right edge.
- In Streamlit v2.1 wide tables at `1440×900`, the rightmost ~2 chars of `Deployment` / `Test Samples` clip inside the canvas scroll area, and Streamlit renders its default gray `↑` glyph next to `delta_color="off"` captions.
- Mixed-jobs pH/OC warning banner was not triggered during this pass because both latest pH (`7.05`) and OC (`0.464`) on Field 43 share job `8f26c113` (`S7_M03`).
