"""Phase 8 Step 8 — Generate the 15 Final Markdown & CSV Project Deliverables.

Reads authoritative verified metrics directly from:
- AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json
- phase8_step6_output/AGRIFUSION_AI_WORKER_RESOURCE_BENCHMARK.csv
- phase8_step7_output/AGRIFUSION_PHASE_8_STEP_7_UPDATED_GATES.csv
- apps/web/package.json & services/api/pyproject.toml

Strictly preserves scientific honesty:
- Gate 10 (conformal intervals) & Gate 15 (independent field lab validation) remain BLOCKED.
- Gate 13 remains PARTIAL (interactive Chrome screenshots DEFERRED — DevToolsActivePort ENOENT).
- Zero fake confidence %, zero crop-disease classification metrics, zero raw GPS/secrets/JWTs.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "phase8_step8_output"
CONSOLIDATED = REPO / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json"
BENCH_CSV = Path(__file__).resolve().parent / "phase8_step6_output" / "AGRIFUSION_AI_WORKER_RESOURCE_BENCHMARK.csv"
GATES_IN = Path(__file__).resolve().parent / "phase8_step7_output" / "AGRIFUSION_PHASE_8_STEP_7_UPDATED_GATES.csv"


def _w(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text.rstrip() + "\n", encoding="utf-8")


def _fmt(v: object, digits: int = 5) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):.{digits}f}"


def main() -> None:
    data = json.loads(CONSOLIDATED.read_text(encoding="utf-8"))
    inv = data["inventory"]
    gov = data["governance"]
    rows_10h = data["corrected_historical_comparison_10_heads"]
    s8_sel = data["step8_formal_selections"]
    cls_tasks = data["classification_and_deferred_tasks"]
    limitations = data["scientific_limitations"]
    runtimes = data["runtime_environments"]

    with BENCH_CSV.open("r", encoding="utf-8", newline="") as f:
        bench_rows = list(csv.DictReader(f))

    with GATES_IN.open("r", encoding="utf-8", newline="") as f:
        gate_rows = list(csv.DictReader(f))

    web_pkg = json.loads((REPO / "apps" / "web" / "package.json").read_text(encoding="utf-8"))
    api_toml = (REPO / "services" / "api" / "pyproject.toml").read_text(encoding="utf-8")
    api_deps = re.findall(r'"([^"]+>=[^"]+)"', api_toml)

    # Update Gate CSV for Phase 8 Step 8 (keeping PASS=2, PARTIAL=11, BLOCKED=2!)
    gate_out_rows = []
    for g in gate_rows:
        row = dict(g)
        if row["gate_id"] == "Gate 1":
            row["evidence"] = (
                "All 16 historical checksum suites verified pre- and post-run "
                "(668/668 unique-per-suite; 673 raw entries; bad=0, missing=0). Frozen model weights untouched."
            )
        elif row["gate_id"] == "Gate 12":
            row["evidence"] = (
                "Step 6 live RBAC/cross-org matrix (401/400/403/404/422/409, live_gee_blocked=403) "
                "+ Step 8 live cooperative cancellation test passed (deterministic pending->cancelled HTTP 200, "
                "live enqueue->immediate cancel HTTP 202->200, Redis cancel key verified, DB CheckConstraints intact)."
            )
        elif row["gate_id"] == "Gate 14":
            row["evidence"] = (
                "Step 8 verified: 9/9 Docker services healthy, live HTTP 200 probes (:3000/:8000/:8501), "
                "live cooperative cancel test PASS, Py3.14 pytest 20 passed, Py3.11 unittest 16 OK (1 skipped: torch absent), "
                "exact PostgreSQL record preservation. Still PARTIAL: interactive Chrome click-through DEFERRED (DevToolsActivePort ENOENT)."
            )
        gate_out_rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "AGRIFUSION_FINAL_DEPLOYMENT_GATES.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(gate_out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(gate_out_rows)

    gate_counts: dict[str, int] = {}
    for g in gate_out_rows:
        gate_counts[g["status"]] = gate_counts.get(g["status"], 0) + 1

    # Reusable Markdown tables
    ten_head_md_lines = [
        "| Model ID | Target | Phase Step | Dev CV MAE | Dev Val MAE (n=1,500) | Dev Val R² | Retro Test MAE (n=1,500) | Confirmatory A MAE (n=948) | Confirmatory A RMSE | Confirmatory A R² | Confirmatory A Bias | Block-Wtd MAE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows_10h:
        ten_head_md_lines.append(
            f"| `{r['model_id']}` | `{r['target_name']}` | {r['phase_step']} | "
            f"{_fmt(r['dev_cv_mae'], 5)} | {_fmt(r['dev_val_mae_1500'], 5)} | {_fmt(r['dev_val_r2_1500'], 4)} | "
            f"{_fmt(r['retro_test_mae_1500'], 5)} | {_fmt(r['confirmatory_cohortA_mae_948'], 5)} | "
            f"{_fmt(r['confirmatory_cohortA_rmse_948'], 5)} | {_fmt(r['confirmatory_cohortA_r2_948'], 4)} | "
            f"{_fmt(r['confirmatory_cohortA_bias_948'], 5)} | {_fmt(r['confirmatory_cohortA_block_weighted_mae'], 5)} |"
        )
    ten_head_md = "\n".join(ten_head_md_lines)

    bench_md_lines = [
        "| Model ID | Target | Rows | Load (ms) | Cold 128 (ms) | Warm 128 (ms) | Throughput (rows/s) | Max Abs Diff vs Step 4 | Repeat Diff | Peak RSS (MiB) | Non-Finite |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in bench_rows:
        bench_md_lines.append(
            f"| `{b['model_id']}` | `{b['target']}` | {b['n_rows']} | {b['load_ms']} | {b['cold_128_ms']} | "
            f"{b['warm_128_ms']} | {b['throughput_rows_per_s']} | {b['max_abs_diff_vs_step4']} | "
            f"{b['repeat_diff']} | {b['rss_mb']} | {b['non_finite']} |"
        )
    bench_md = "\n".join(bench_md_lines)

    gates_md_lines = [
        "| Gate | Name | Status | Risk | Evidence Summary |",
        "|---|---|---|---|---|",
    ]
    for g in gate_out_rows:
        gates_md_lines.append(f"| {g['gate_id']} | {g['gate_name']} | **{g['status']}** | {g['risk_severity']} | {g['evidence']} |")
    gates_md = "\n".join(gates_md_lines)

    cls_md_lines = [
        "| Task | Type | Status | Trained Models | Test Samples | Accuracy / F1 / ROC-AUC | Reason |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for c in cls_tasks:
        cls_md_lines.append(
            f"| {c['task_name']} | {c['task_type']} | `{c['status']}` | {c['trained_models']} | "
            f"{c['test_samples_available']} | N/A | {c['reason']} |"
        )
    cls_md = "\n".join(cls_md_lines)

    s8_roles_lines = [
        "| Formal Role | Model ID | Target(s) | Family | Scope | Dev Val MAE | Deployment Status |",
        "|---|---|---|---|---|---:|---|",
    ]
    for _, v in s8_sel.items():
        s8_roles_lines.append(
            f"| {v['role_label']} | `{v['model_id']}` | `{v['target']}` | `{v['model_family']}` | "
            f"{v['modality_scope']} | {_fmt(v['dev_val_mae'], 5)} | `{v['deployment_readiness']}` |"
        )
    s8_roles_md = "\n".join(s8_roles_lines)

    lim_md = "\n".join(f"{i+1}. {x}" for i, x in enumerate(limitations))

    # 1. AGRIFUSION_FINAL_PROJECT_COMPLETION_REPORT.md
    _w(
        "AGRIFUSION_FINAL_PROJECT_COMPLETION_REPORT.md",
        f"""# AgriFusion — Final Project Completion Report (Phase 8 Step 8)

**Project:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture (built non-destructively on OpenFarm)
**Completion Date:** 2026-12-20
**Final Software Status:** `SOFTWARE_INTEGRATION_COMPLETE_WITH_DEFERRED_CHROME_SCREENSHOTS`
**Scientific Production Approval:** **NO (`PRODUCTION_APPROVED = false`; custom models are strictly experimental/research-only)**
**Final Step Boundary:** Phase 8 Step 8 is the **final planned software development step**. No additional phase has been started.

## 1. Executive Summary
AgriFusion extends OpenFarm into a reproducible, scientifically audited precision-agriculture research and demonstration platform integrating Indian soil surveys (5.18M SHC records, 9,456 WoSIS observations), multi-sensor satellite data (Sentinel-1, Sentinel-2, Landsat 8/9), historical climate/terrain data (ERA5-Land, Open-Meteo, Copernicus DEM, MERIT Hydro), 92 trained AI/ML model bundles (98 prediction heads), an isolated CPU-only inference microservice, an authenticated FastAPI control plane, a Next.js AI Soil dashboard tab, and a standalone Streamlit evaluation dashboard (`:8501`).

All **9 Docker services** are healthy, **16/16 historical checksum suites** pass (`668/668` unique-per-suite; `673` raw entries; `bad=0, missing=0`), PostgreSQL records remain intact (`fields=24`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`), and live API security/cancellation tests pass.

## 2. Deployment Gate Final Tally (`15` Gates)
- **`PASS`: {gate_counts.get('PASS', 0)}** — Gate 1 (Frozen Artifact Integrity), Gate 12 (API Security & Authorization).
- **`PARTIAL`: {gate_counts.get('PARTIAL', 0)}** — Gates 2–9, 11, 13, 14.
- **`BLOCKED`: {gate_counts.get('BLOCKED', 0)}** — **Gate 10** (Individual Calibrated Prediction Intervals — unavailable, `NULL`) and **Gate 15** (Prospective Independent Field-Level Soil Lab Validation).
- **`NOT_TESTED`: {gate_counts.get('NOT_TESTED', 0)}**.

{gates_md}

## 3. Project Objectives & Achievement Matrix
| Objective | Status | Verified Outcome |
|---|---|---|
| Local containerized OpenFarm deployment | Completed | 9/9 healthy Docker services; local fonts; Silo S3; Google OAuth |
| Scientific fixes (reflectance, weather, soil) | Completed | BOA scaling, NDMI split, GDD fix, AWCs, sampling zones (Phase 3) |
| India soil & multimodal dataset integration | Completed | SHC (`5,181,660`), WoSIS (`9,456`), S1, S2, LS8/9, ERA5-Land, DEM/MERIT (Phase 4) |
| Leakage-free multimodal dataset & splitting | Completed | 10,000 samples (7k/1.5k/1.5k), 50 km EPSG:7755 blocks, 126 predictors (Phase 5) |
| Systematic ML/DL benchmark & ablation | Completed | {inv['total_saved_bundles']} bundles / {inv['total_prediction_heads']} heads ({inv['ph_heads_total']} pH, {inv['oc_heads_total']} OC) (Phase 6) |
| Independent geographic confirmatory evaluation | Completed | 948-site Cohort A (permanently evaluated; never described as untouched) (Phase 7) |
| Isolated CPU inference worker & API | Completed | `openfarm-ai-soil-inference-1` (non-root, RO FS, 2 GiB cap, 0 ports) (Phase 8 S6) |
| Next.js AI Soil dashboard + Streamlit v2.0 | Completed | 7-section EN/ES AI Soil tab (`:3000`) + Model Performance (`:8501`) (Phase 8 S7) |
| Live Chrome screenshot capture | **DEFERRED** | `DevToolsActivePort ENOENT`; zero fake screenshots fabricated |
| Fresh external GEE on Field 11 / 43 | **WAITING_FOR_AUTHORIZATION** | Private field geometries not transmitted externally |
| Prospective field lab validation & conformal PIs | **BLOCKED** | Gate 10 & Gate 15 remain strictly `BLOCKED` |

## 4. Key Scientific & Governance Safeguards
- **Separate Reference vs AI Estimates:** SoilGrids (`topsoil_soc_stock_t_ha`, **t/ha**), SHC, and WoSIS are strictly separated from AI `% OC` (by weight) and AI `pH` predictions across DB, API, and UI.
- **No Fabricated Metrics:** Zero fake confidence percentages, zero fake prediction intervals (`NULL` enforced by DB `CheckConstraint`), zero crop disease accuracy/F1 scores (`0` classifiers trained).
- **pH Lab Method Caveat:** Public SHC/SLUSI CSV files lack a per-sample `1:2.5` laboratory extraction column (unlike WoSIS, which records `ph_h2o`, `ph_cacl2`, and `ph_kcl` explicitly).
- **Immutable Evaluation Status:** Confirmatory Cohort A (`n=948`) was permanently evaluated in Phase 7 Step 4; Retrospective Test (`n=1,500`) was exposed on `2026-12-17`. Neither may be described as untouched or repurposed for calibration.

## 5. Final Verification Snapshot
- **Visual Assets:** `diagrams/diag_01_final_system_architecture.{chr(123)}png,svg{chr(125)}`, `charts/chart_01_final_10head_mae_comparison.{chr(123)}png,svg{chr(125)}`.
- **Test Suites:** Host Py3.14 `pytest` (`20 passed, 10 warnings`), Host Py3.11 `unittest` (`16 OK, 1 skipped`), Step 6 `e2e_live_verify.py` (`ALL_PASSED`), Step 8 live cooperative cancel test (`PASS`, exact DB counts preserved).
- **Deferred Browser Verification:** See `demo_screenshots/README_SCREENSHOT_STATUS.md`.
""",
    )

    # 2. AGRIFUSION_FINAL_SYSTEM_ARCHITECTURE.md
    _w(
        "AGRIFUSION_FINAL_SYSTEM_ARCHITECTURE.md",
        """# AgriFusion — Final System Architecture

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
""",
    )

    # 3. AGRIFUSION_FINAL_TECHNOLOGY_STACK.md
    _w(
        "AGRIFUSION_FINAL_TECHNOLOGY_STACK.md",
        f"""# AgriFusion — Final Technology Stack (Verified Versions)

## 1. Web Frontend (`apps/web`, `@openfarm/web` v{web_pkg.get('version', '0.1.0')})
- **Framework:** Next.js `{web_pkg['dependencies']['next']}`, React `{web_pkg['dependencies']['react']}`, TypeScript `{web_pkg['devDependencies']['typescript']}`
- **Auth & i18n:** NextAuth `{web_pkg['dependencies']['next-auth']}` (Google OAuth), `next-intl` `{web_pkg['dependencies']['next-intl']}` (`en`, `es`), `jose` `{web_pkg['dependencies']['jose']}`
- **Mapping & Charts:** `maplibre-gl` `{web_pkg['dependencies']['maplibre-gl']}`, `@mapbox/mapbox-gl-draw` `{web_pkg['dependencies']['@mapbox/mapbox-gl-draw']}`, `pmtiles` `{web_pkg['dependencies']['pmtiles']}`, `@turf/turf` `{web_pkg['dependencies']['@turf/turf']}`, `echarts` `{web_pkg['dependencies']['echarts']}`
- **UI & State:** Tailwind CSS `{web_pkg['devDependencies']['tailwindcss']}`, Radix UI primitives, `lucide-react`, `swr` `{web_pkg['dependencies']['swr']}`, `sonner`
- **Fonts:** Locally bundled `IBM Plex Sans` & `IBM Plex Mono` via `next/font/local` (no runtime Google Fonts fetch)

## 2. Backend API (`services/api`, `openfarm-api`)
- **Declared dependencies (`pyproject.toml`):** {', '.join(f'`{d}`' for d in api_deps)}
- **Database & Storage:** PostgreSQL 16 + PostGIS (`Alembic 0020`), Redis 7, `pgsty/silo` (`pgsty/mc`), TiTiler dynamic COG server

## 3. Isolated AI Soil Inference Container (`openfarm-ai-soil-inference:latest`)
- **Base & Runtime:** `python:3.11-slim` (Python `3.11.18`), CPU-only, non-root `10001:10001`, `read_only: true`, `mem_limit: 2g`, `cpus: 1.0`
- **Verified Installed ML Stack:** `torch 2.10.0+cpu` (`cuda_available: False`), `xgboost 3.2.0`, `scikit-learn 1.9.0`, `joblib 1.5.3`, `numpy 2.4.4`, `pandas 3.0.2`, `pyarrow 23.0.1`, `redis 5.2.1`, `psycopg2-binary 2.9.10`
- **Observed Packaging Caveat:** `xgboost 3.2.0` Linux wheel transitively pulled unused `nvidia-nccl-cu12 2.32.7` (`416.6 MiB` unused dir; GPU inactive). Kept unchanged in Step 8 to preserve exact `0.0` numerical parity against Step 4.

## 4. Research Training & Evaluation Environments (Host)
- **Tabular ML (`python311_tabular`):** Python `{runtimes['python311_tabular']['python']}`, `scikit-learn {runtimes['python311_tabular']['sklearn']}`, `xgboost {runtimes['python311_tabular']['xgboost']}`, `joblib {runtimes['python311_tabular']['joblib']}`, `numpy {runtimes['python311_tabular']['numpy']}`
- **PyTorch DL (`python314_torch`):** Python `{runtimes['python314_torch']['python']}`, `torch {runtimes['python314_torch']['torch']}`, `scikit-learn {runtimes['python314_torch']['sklearn']}`, `numpy {runtimes['python314_torch']['numpy']}`
- **Streamlit Evaluation Dashboard:** Host Python 3.14, Streamlit `1.62.0`, Plotly `6.9.0` (`model_evaluation/app_v2.py`)
""",
    )

    # 4. AGRIFUSION_FINAL_DATASET_SUMMARY.md
    _w(
        "AGRIFUSION_FINAL_DATASET_SUMMARY.md",
        """# AgriFusion — Final Dataset Summary & Provenance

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
""",
    )

    # 5. AGRIFUSION_FINAL_ALGORITHMS_AND_MODEL_RESULTS.md
    _w(
        "AGRIFUSION_FINAL_ALGORITHMS_AND_MODEL_RESULTS.md",
        f"""# AgriFusion — Final Algorithms, Inventory & Model Results

![Authoritative 10-Head MAE Comparison](charts/chart_01_final_10head_mae_comparison.png)

## 1. Exact Trained Model Inventory (Verified from `AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json`)
- **Total Saved Bundles:** **`{inv['total_saved_bundles']}`** (`{inv['single_target_bundles']}` single-target + `{inv['dual_head_multitask_bundles']}` dual-head multitask)
- **Total Prediction Heads:** **`{inv['total_prediction_heads']}`** (`{inv['ph_heads_total']}` pH + `{inv['oc_heads_total']}` OC)
- **Selected for Confirmatory Benchmark & Option D Worker:** **`{inv['confirmatory_selected_bundles']}`** bundles / **`{inv['confirmatory_evaluated_heads']}`** prediction heads
- **Breakdown by Phase 6 Step:** Step 1 Baseline (`8`), Step 2 Untuned RF (`2`), Step 3 Untuned XGB (`2`), Step 4 Optimized (`4`), Step 5 Ablation (`52`), Step 6 Temporal DL (`18`), Step 7 Multitask DL (`6`).

## 2. Phase 6 Step 8 Formal Model Selections (Selected on Dev Evidence Only)
{s8_roles_md}

## 3. Authoritative 10-Head Regression Comparison (`Dev CV` vs `Dev Val` vs `Retro Test` vs `Confirmatory Cohort A`)
{ten_head_md}

> **Note:** `R²` is the dimensionless coefficient of determination (**not** classification accuracy; can be negative). Cohort A (`n=948`) is permanently evaluated and must never be described as untouched.

## 4. Non-Evaluated & Out-of-Scope Tasks (Zero Fabricated Metrics)
{cls_md}

## 5. Key Scientific Findings (Summary)
- **Best Dev pH Model:** `S4_opt_xgboost_ph_clean` (Dev Val MAE `0.51865`, Confirmatory A MAE `0.54335`, R² positive across splits).
- **Best Dev OC Research Model:** `S6_D01_oc_pct_clean` (44 static weather+terrain features, 5,441 params, 37 KB; Dev Val MAE `0.24355`, Confirmatory A MAE `0.29875`).
- **OC Dispersion Collapse & Tail Bias:** All 5 OC heads' confirmatory R² 95% CIs include zero; `std(pred)/std(obs)` collapses to `0.3497–0.4885` with severe underprediction of High-OC soils (`>=1.00%` bias `-0.8027` to `-0.8814`).
- **Unclipped Ridge Safety Finding:** `S1_ridge_oc_pct_clean` emitted `2` physically impossible negative OC values on Cohort A (both `|z|>5` OOD) and flipped `119/128` rows `< 0% OC` under `drop_landsat_thermal` stress in Step 5 — therefore **suppressed** (`RESEARCH_ONLY_SUPPRESSED`) in the AI Soil UI by default.
- **Hypothesis Testing:** `0/4` primary and `0/4` secondary Holm-adjusted paired tests rejected H0; non-significance does **not** prove equivalence.
""",
    )

    # 6. AGRIFUSION_FINAL_APPLICATION_TEST_REPORT.md
    _w(
        "AGRIFUSION_FINAL_APPLICATION_TEST_REPORT.md",
        """# AgriFusion — Final Application Test & Verification Report

## 1. Automated Test Suites Executed
| Suite | Environment | Result | Notes |
|---|---|---|---|
| Step 4 + Step 5 + Step 6 `pytest` | Host Python 3.14 | **`20 passed, 10 warnings in 18.98s`** | Harmless joblib / NumPy 2.5 `array.shape` deprecation warnings |
| Step 4 + Step 5 `unittest` | Host Python 3.11 | **`Ran 16 tests in 1.651s — OK (skipped=1)`** | 1 skipped (`torch` intentionally absent in host Py3.11) |
| Worker `--selftest` (Step 6) | `openfarm-ai-soil-inference-1` | **`10/10 heads PASS`** | `max_abs_diff = 4.768e-07`, `repeat_diff = 0.0`, `non_finite = 0` |
| Live E2E API/Redis/Worker/DB (Step 6) | `openfarm-api-1` | **`ALL_PASSED`** | 6 live Redis jobs, auth `401/400/403/404/422/409`, `live_gee_blocked=403`, invalid payload `job_rejected` |
| Live Cooperative Cancellation (Step 8) | `openfarm-api-1` | **`PASS`** | Deterministic `pending -> cancelled` (HTTP `200`, Redis cancel key set, idempotent repeat) + live enqueue `202` -> immediate cancel `200` (`final_status_after_2s="cancelled"`) |
| Frontend ESLint (Step 7) | Node 20 isolated build | **`0 errors, 0 warnings`** | `next lint` clean |
| Frontend TypeScript (Step 7) | Node 20 isolated build | **`0 errors`** | `tsc --noEmit` clean |
| Frontend Production Build (Step 7) | `openfarm-web:latest` (9.93 MB ctx) | **`27/27 static pages, exit 0`** | Field page First Load JS: `382 kB -> 384 kB` |
| Historical Checksum Verification (Step 8) | Python SHA-256 verifier | **`16/16 suites PASS (668/668 unique; 673 raw)`** | `bad=0`, `missing=0` |

## 2. Live Infrastructure & Endpoint Verification (Step 8)
- **Docker Compose (`9/9` services running & healthy):** `openfarm-api-1`, `openfarm-db-1`, `openfarm-minio-1`, `openfarm-ml-processor-1`, `openfarm-processor-1`, `openfarm-redis-1`, `openfarm-tiler-1`, `openfarm-web-1`, `openfarm-ai-soil-inference-1`.
- **PostgreSQL Exact Record Preservation:** `orgs=1`, `farms=3`, `fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `shc_village_aggregates=374,146`, `shc_district_summaries=2,861`, `wosis_sites=142`, `wosis_profiles=221`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`, `ai_soil_prediction_jobs=0`, `ai_soil_predictions=0`.
- **Live HTTP Health:** `:3000/en` (`200`), `:8000/healthz` (`200`), `:8000/openapi.json` (`200`, `81` paths), `:8501/_stcore/health` (`200`).

## 3. Deferred Testing (Transparently Disclosed)
- **Interactive Chrome Click-Through & Screenshots:** `DEFERRED` because `DevToolsActivePort` was unavailable (`ENOENT`) and `playwright` is not installed (`playwright_installed: False`). See `demo_screenshots/README_SCREENSHOT_STATUS.md`.
- **Fresh External GEE Field 11/43 Extraction:** `WAITING_FOR_AUTHORIZATION` (private geometries not sent externally).
- **Prospective Blind Field Soil Lab Validation:** `BLOCKED` (Gate 15).
""",
    )

    # 7. AGRIFUSION_FINAL_SECURITY_AUDIT.md
    _w(
        "AGRIFUSION_FINAL_SECURITY_AUDIT.md",
        """# AgriFusion — Final Security & Privacy Audit

## 1. Verified Security Controls
| Control Domain | Status | Verified Evidence |
|---|---|---|
| Authentication & Org Scoping | **PASS** | Missing/forged JWT → `401`; missing `X-Org-Id` → `400`; wrong org → `403`; cross-org GET/POST → `404` |
| Role-Based Access Control (RBAC) | **PASS** | Viewer `POST` → `403`; Viewer `GET` → `200`; `owner`/`admin`/`member` authorized |
| Input Validation & DoS Limits | **PASS** | Invalid `model_id`, invalid `input_mode`, or extra fields → `422`; `slowapi` rate limit `10/min` on POST; idempotency conflict → `409` |
| External Data Privacy Protection | **PASS** | `input_mode="live_gee_blocked"` hard-rejected with HTTP `403` (`GEE_EXTRACTION_AUTHORIZATION_REQUIRED`); Redis envelopes carry zero GPS, JWTs, secrets, or filesystem paths |
| Database Integrity Constraints | **PASS** | Alembic `0020` adds 4 `CheckConstraint`s forcing `experimental_only=true`, `production_serving_authorized=false`, `confidence_score IS NULL`, and prediction interval bounds `IS NULL` |
| Container Isolation (`ai-soil-inference`) | **PASS** | Non-root `10001:10001`, `read_only: true` (`EROFS 30`), `cap_drop: [ALL]`, `no-new-privileges: true`, zero exposed ports, `mem_limit: 2g`, `cpus: 1.0` |
| Mount Least Privilege | **PASS** | Frozen artifacts mounted `:ro`; **zero** `.env`, **zero** `data/`, **zero** `phase7_step4_output/` confirmatory labels mounted into worker |
| Artifact Tamper Protection | **PASS** | Pre-load SHA-256 verification rejects mutated model weights/preprocessors; `16/16` suites verified |
| Secret Hygiene | **PASS** | Zero `.env` secrets, OAuth credentials, JWT signing keys, or private field coordinates printed or committed in Step 8 reports |

## 2. Hardening Follow-Ups (Deferred — Non-Blocking for Research Demo)
1. **Unused CUDA Wheel Directory:** `xgboost 3.2.0` Linux wheel transitively installed `nvidia-nccl-cu12 2.32.7` (`416.6 MiB` unused dir; `cuda_available: False`). Pin/strip only if a future regression-verified rebuild re-confirms `0.0` exact numerical parity.
2. **Minor `scikit-learn` Patch Warning:** Worker `1.9.0` vs training `1.9.1` emits `InconsistentVersionWarning` (verified `0.0` exact diff). Align wheel version only in a future authorized parity-checked rebuild.
3. **Host `.dockerignore` Recommendation:** Frontend root lacked `.dockerignore` (uploading >824 MB during naive builds); Step 7 used a clean staged `9.93 MB` context. Adding a repo-root `.dockerignore` is recommended before future CI/CD automation.
4. **TLS / Reverse Proxy:** Local demonstration binds `localhost` HTTP (`:3000`, `:8000`, `:8501`). Any multi-user internet deployment requires HTTPS termination, secure cookie flags, centralized secret rotation, and network segmentation.
""",
    )

    # 8. AGRIFUSION_FINAL_PERFORMANCE_REPORT.md
    _w(
        "AGRIFUSION_FINAL_PERFORMANCE_REPORT.md",
        f"""# AgriFusion — Final Runtime Performance & Resource Benchmark Report

## 1. Live HTTP Endpoint Latency Probes (Step 8, 3 Consecutive Requests, `ms`)
| Endpoint | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) |
|---|---:|---:|---:|---:|
| `http://localhost:3000/en` (Next.js SSR) | `479.24` | `262.74` | `158.51` | `262.74` |
| `http://localhost:8000/healthz` (FastAPI) | `29.08` | `23.11` | `21.90` | `23.11` |
| `http://localhost:8000/openapi.json` (`81` paths) | `105.48` | `20.02` | `22.69` | `22.69` |
| `http://localhost:8501/_stcore/health` (Streamlit) | `2063.85` | `2045.95` | `2046.51` | `2046.51` |

> Streamlit's ~2.05 s latency reflects Windows `localhost` IPv6-to-IPv4 fallback timeout in Python `urllib` rather than CPU saturation.

## 2. Isolated AI Worker Container Benchmarks (`openfarm-ai-soil-inference-1`, `mem_limit: 2048 MiB`, `1.0` CPU)
- **Import Overhead (`torch + xgboost + sklearn`):** `13.136 s` (one-time container startup).
- **Worker Boot + Registry + SHA-256 Startup:** `5.22 s`.
- **Single-Row Cold vs Warm (`S6_D01_ph_clean`):** Cold load `4,071.081 ms` (total `4,285.814 ms`); warm `38.307 ms`.
- **Live E2E Peak RSS (Step 6):** `548.80 MiB` (`26.8%` of the `2,048 MiB` hard cap — **~1.5 GiB headroom**).
- **Batch (`n=128` dev fixtures) Per-Model Benchmarks (`AGRIFUSION_AI_WORKER_RESOURCE_BENCHMARK.csv`):**

{bench_md}
""",
    )

    # 9. AGRIFUSION_FINAL_USER_MANUAL.md
    _w(
        "AGRIFUSION_FINAL_USER_MANUAL.md",
        """# AgriFusion — Final User Manual

## 1. Signing In & Exploring Fields
1. Open `http://localhost:3000/en` (switch language between English `EN` and Spanish `ES` anytime).
2. Click **Sign in** and complete Google OAuth authentication.
3. Select a farm and click a field (e.g., **Field 43**, `4.47 ha`) to view existing OpenFarm tabs: Overview, Satellite Imagery (NDVI, EVI, SAVI, NDWI, NDMI), Radar (Sentinel-1), Landsat, Historical Weather & 7-Day Forecast, Soil (SoilGrids + WoSIS/SHC), and the new **AI Soil** tab.

## 2. Using the Experimental AI Soil Tab
1. Read the top **Experimental Research Disclaimer** banner (`Gate 10` prediction intervals and `Gate 15` field lab validation are **BLOCKED**).
2. Confirm worker availability badge (`Online` when `openfarm-ai-soil-inference-1` is started).
3. Choose an allowlisted frozen model (e.g., `S4_opt_xgboost_ph_clean` for pH, `S6_D01_oc_pct_clean` for OC, or `S7_M03` for multitask pH+OC) and click **Run Offline Dev-Fixture Prediction**.
   - Note: Live private-field GEE extraction (`live_gee_blocked`) is intentionally disabled (`HTTP 403`) until explicitly authorized.
4. Review the 7 dashboard sections:
   - **Disclaimer & Gate Status** (`experimental_only`, `NULL` intervals).
   - **Run Controls & Cancel Button** (supports cooperative cancellation of pending/running jobs).
   - **Prediction Cards** (note `S1_ridge_oc_pct_clean` and uncalibrated RF fallbacks may show `RESEARCH_ONLY_SUPPRESSED` where flagged).
   - **5-Modality Availability Matrix** (S1, S2, Landsat, ERA5-Land, Terrain).
   - **5 Reliability Tiers** (`EXPERIMENTAL_ELIGIBLE`, `EXPERIMENTAL_CAUTION`, `EXPERIMENTAL_LOW_RELIABILITY`, `RESEARCH_ONLY_SUPPRESSED`, `WITHHELD_UNRELIABLE`).
   - **Separate Reference Cards:** SoilGrids (`t/ha` SOC stock — **not** `% OC`), SHC, and WoSIS nearby observations.
   - **Filterable Job & Prediction History** + **Model Performance** link to `http://localhost:8501`.

## 3. Reading the Model Performance Dashboard (`:8501`)
- Use the Streamlit v2.0 dashboard to inspect all `92` trained bundles (`98` heads), compare Dev Val / Retro Test / Confirmatory Cohort A (`n=948`) `MAE`, `RMSE`, `R²`, and `Bias`, and confirm **Crop Disease Detection** is honestly listed as `Not Evaluated (0 trained models)`.

## 4. Important Interpretation Warning
Never substitute experimental AI predictions for certified laboratory soil testing when making fertilizer, lime, or agronomic investment decisions.
""",
    )

    # 10. AGRIFUSION_FINAL_INSTALLATION_AND_STARTUP_GUIDE.md
    _w(
        "AGRIFUSION_FINAL_INSTALLATION_AND_STARTUP_GUIDE.md",
        """# AgriFusion — Final Installation & Startup Guide (Windows PowerShell)

## 1. Prerequisites
- Windows 10/11 with **Docker Desktop** (Linux containers engine, >=6.7 GiB RAM allocated).
- Repository directory: `C:\\OpenFarm\\OpenFarm` with an existing configured `.env` (never commit or share `.env`).
- Host Python 3.14 (`C:\\Users\\Pavan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe`) with `streamlit 1.62.0` & `plotly 6.9.0` for the Model Performance dashboard.
- Optional host Python 3.11 (`C:\\Users\\Pavan\\AppData\\Local\\Programs\\Python\\Python311\\python.exe`) for tabular research verification.

## 2. Start the Core 8 Services + Opt-In Isolated AI Worker (`9` Total)
```powershell
Set-Location C:\\OpenFarm\\OpenFarm
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference up -d
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference ps
```
> **Important:** Do **not** pass `--remove-orphans` if starting the core 8 services without `-f docker-compose.ai-inference.yml --profile ai-inference`.

## 3. Start the Core 8 Services Only (Without AI Worker)
```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```
The Next.js **AI Soil** tab and FastAPI backend continue operating normally and show the worker badge as offline.

## 4. Start the Streamlit Model Performance Dashboard (`:8501`)
```powershell
.\\start_model_performance_dashboard.ps1
```
(Optional flag: `-LegacyV1` opens the preserved v1 `model_evaluation/app.py`.)

## 5. Access URLs
- **Web App:** `http://localhost:3000/en`
- **FastAPI Docs:** `http://localhost:8000/docs` (Health: `/healthz`)
- **Silo (MinIO) Console:** `http://localhost:9001`
- **TiTiler:** `http://localhost:8080`
- **Streamlit Model Performance v2.0:** `http://localhost:8501`

## 6. Clean Shutdown (Preserving All Database Volumes & Data)
```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference stop
```
Never run `down -v` — that deletes PostgreSQL volumes and all imported SHC/WoSIS/field data.
""",
    )

    # 11. AGRIFUSION_FINAL_REPRODUCIBILITY_GUIDE.md
    _w(
        "AGRIFUSION_FINAL_REPRODUCIBILITY_GUIDE.md",
        """# AgriFusion — Final Reproducibility & Integrity Guide

## 1. Frozen Artifacts & SHA-256 Checksum Suites
AgriFusion seals every research and engineering phase with SHA-256 manifests (`16` historical suites = **`668/668` unique-per-suite; `673` raw entries; `bad=0, missing=0`**, plus Step 8's own `AGRIFUSION_PHASE_8_STEP_8_CHECKSUMS.json`):
- Phase 6 Step 8 (`AGRIFUSION_FINAL_MODEL_CHECKSUMS.json`, `37`)
- Phase 7 Steps 1–6 (`26`, `44`, `56`, `66`, `71`, `70`) + Step 4 Private Predictions (`28`)
- Phase 8 Steps 1–7 (`34`, `46`, `51`, `47`, `42`, `19`, `11`)
- Selected 8 Model Bundles unique files (`20` unique files; `25` raw entries counting `5` dual-head shared references)

## 2. Reproducing Key Verification Checks (Read-Only, Zero Retraining)
```powershell
# 1. Host Python 3.14 regression tests (Step 4, Step 5, Step 6)
python -m pytest services/api/model_development/phase8_step4_output/tests services/api/model_development/phase8_step5_output/tests services/api/model_development/phase8_step6_output/tests

# 2. Host Python 3.11 tabular regression tests
C:\\Users\\Pavan\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m unittest discover -s services/api/model_development/phase8_step4_output/tests -p "test_*.py"

# 3. AI worker container numerical parity self-test (no DB writes)
docker exec openfarm-ai-soil-inference-1 python /app/worker.py --selftest

# 4. Regenerate Step 8 architecture diagram & 10-head MAE chart
python services/api/model_development/phase8_step8_visuals.py
```

## 3. Data Split & Seed Guarantees
- **Random Seed:** `42` across all Phase 5/6 splitting, baseline, tree, and primary DL runs (`101`, `202` for seed-stability controls).
- **Spatial Blocking:** `50 km` grid in **EPSG:7755** (`India NSF LCC`).
- **Immutability Rule:** `Dev_Train_7000` / `Dev_Val_1500` drive selection; `Retro_Test_1500` (`2026-12-17`) and `Confirmatory Cohort A` (`n=948`, Phase 7 Step 4) are **permanently evaluated** historical benchmarks.

## 4. Rollback Safety
- Previous `openfarm-web` Docker image is retained locally as `openfarm-web-phase8-step6:latest`.
- Original `model_evaluation/app.py` (v1) remains preserved untouched alongside `app_v2.py`.
""",
    )

    # 12. AGRIFUSION_FINAL_ACADEMIC_DEMONSTRATION_GUIDE.md
    _w(
        "AGRIFUSION_FINAL_ACADEMIC_DEMONSTRATION_GUIDE.md",
        """# AgriFusion — Academic Demonstration & Viva Walkthrough Guide

## Suggested 10-Minute Live Demonstration Sequence
1. **System Health & Architecture (1 min):** Show `diagrams/diag_01_final_system_architecture.png` and run `docker compose ... ps` displaying `9/9` healthy services (highlighting `openfarm-ai-soil-inference-1` with **zero exposed ports** and `2 GiB` cap).
2. **Existing OpenFarm Capabilities (2 min):** Open `http://localhost:3000/en`, sign in with Google OAuth, open **Field 43**, and walk through Sentinel-2 indices (NDVI/EVI/SAVI/NDWI/NDMI), Sentinel-1 Radar, Landsat 8/9, Weather (7-day + historical), and Soil (SoilGrids + SHC + WoSIS).
3. **New AI Soil Tab (2.5 min):** Switch to **AI Soil** tab. Point out:
   - Prominent **Experimental Only / Gate 10 & Gate 15 BLOCKED** banner.
   - Run an offline dev-fixture job (`S4_opt_xgboost_ph_clean` or `S7_M03`).
   - Show separate **SoilGrids (`t/ha`)** vs **AI (`% OC`)** cards, 5-modality status matrix, suppressed `S1_ridge` notice, and `Unavailable (Gate 10)` intervals (zero fake `%` confidence).
4. **Security & Scientific Governance (1.5 min):** Open `http://localhost:8000/docs` showing the `6` `/v1/ai-soil*` routes (`live_gee_blocked=403`, JWT + `X-Org-Id` RBAC) and note the `4` PostgreSQL `CheckConstraint`s preventing unapproved/fake confidence writes.
5. **Model Performance Dashboard v2.0 (2 min):** Open `http://localhost:8501`, display `92` trained bundles (`98` heads), show `charts/chart_01_final_10head_mae_comparison.png`, discuss **pH vs OC performance**, **High-OC underprediction bias**, **positive Moran's I**, and honestly show **Crop Disease = Not Evaluated (`0` classifiers)**.
6. **Integrity Proof & Q&A (1 min):** Cite `16/16` SHA-256 suites (`668/668` unique; `673` raw), `0` tampered artifacts, and clearly explain why **Gate 10 & Gate 15** remain intentionally `BLOCKED`.

## High-Probability Viva Questions & Honest Answers
- **Q: Why is the system not production-approved?** — Because no untouched calibration set exists for conformal intervals (Gate 10), no blind prospective field-level lab validation exists (Gate 15), and training/live radiometric pipelines still diverge (`sigma0` vs `gamma0`, GEE vs Open-Meteo ET0 `-0.900 mm/day`, MERIT Hydro vs D8 TWI).
- **Q: Why is R² low for Organic Carbon?** — Soil OC depends heavily on unmeasured farm management (tillage, FYM/compost, residue burning, crop rotation) and subsurface variation; `pred_std/obs_std` collapses to `0.35–0.49` with strong High-OC underprediction.
- **Q: What is your crop disease accuracy?** — **Not Evaluated (`0` trained classifiers, `0` georeferenced Indian pathology labels).** NDVI/NDMI proxies cannot distinguish disease from drought or nutrient stress.
""",
    )

    # 13. AGRIFUSION_FINAL_RESEARCH_LIMITATIONS_AND_FUTURE_SCOPE.md
    _w(
        "AGRIFUSION_FINAL_RESEARCH_LIMITATIONS_AND_FUTURE_SCOPE.md",
        f"""# AgriFusion — Final Research Limitations & Future Scope

## 1. Documented Scientific & Data Limitations (`AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json`)
{lim_md}

## 2. Additional Findings Identified During Phase 8 Step 8 Audit
14. **SHC pH Laboratory Method Provenance:** Public SHC/SLUSI CSVs lack a per-sample `1:2.5 soil:water` extraction method column (assumed from conventional DAC&FW SOP), whereas ISRIC WoSIS explicitly tags `ph_h2o`, `ph_cacl2`, and `ph_kcl` ratios (`1:1`, `1:2`, `1:2.5`). Mixing pH methods without explicit lab metadata introduces systematic measurement variance.
15. **Container Image Footprint & Patch Warning:** `openfarm-ai-soil-inference:latest` includes an unused `416.6 MiB` `nvidia-nccl-cu12 2.32.7` directory pulled transitively by `xgboost 3.2.0` (`cuda_available: False`), and `scikit-learn 1.9.0` emits an `InconsistentVersionWarning` loading `1.9.1` pickles (`0.0` exact diff).
16. **Deferred Interactive Browser Verification:** Chrome remote debugging (`DevToolsActivePort`) was unavailable during Steps 7–8; automated desktop/mobile screenshot verification remains `DEFERRED` (`demo_screenshots/README_SCREENSHOT_STATUS.md`).

## 3. Prioritized Future Research Roadmap (Requires Separate Authorization)
1. **Prospective Field Soil Sampling Campaign (Unblocks Gate 15 & Gate 10):** Collect blind multi-point composite soil cores (recorded lab protocol: `1:2.5` pH, Walkley-Black / dry combustion SOC, bulk density for stock conversion) across smallholder Indian fields (e.g., Andhra Pradesh pilot) to form **strictly separate** calibration (conformal PI) and blind test sets.
2. **Radiometric & Covariate Pipeline Alignment (Unblocks Gates 3–5):** Either harmonize live ingestion with GEE `S1_GRD_FLOAT` / `ERA5-Land` / `MERIT Hydro`, or retrain models directly on Planetary Computer RTC `gamma0`, Open-Meteo ET0, and open-source terrain features.
3. **Additional Soil Targets & Management Metadata:** Train and benchmark Available Nitrogen (`N`), Electrical Conductivity (`EC`), and harmonized P/K/micronutrient models once fertilizer/management covariates and lab method tags are available.
4. **Georeferenced Crop Disease Pathology Dataset:** Build or partner for labeled, geolocated Indian multi-class crop pathology imagery before claiming any disease-classification capability.
5. **Hardened Production Operations:** Add `.dockerignore`, strip unused CUDA wheels with regression parity verification, pin `scikit-learn==1.9.1`, enable HTTPS reverse proxy, and complete Chrome/Playwright E2E visual testing.
""",
    )

    # 14. PHASE_8_STEP_8_FINAL_HANDOVER.md
    _w(
        "PHASE_8_STEP_8_FINAL_HANDOVER.md",
        f"""# Phase 8 Step 8 — Final Project Handover

**Date:** 2026-12-20
**Status:** `FINAL_PLANNED_STEP_COMPLETE` (**No new phase started — STOP here**).

## 1. Deliverables Produced (`services/api/model_development/phase8_step8_output/`)
All **17** required final deliverables plus visual assets and screenshot status notice:
1. `AGRIFUSION_FINAL_PROJECT_COMPLETION_REPORT.md`
2. `AGRIFUSION_FINAL_SYSTEM_ARCHITECTURE.md`
3. `AGRIFUSION_FINAL_TECHNOLOGY_STACK.md`
4. `AGRIFUSION_FINAL_DATASET_SUMMARY.md`
5. `AGRIFUSION_FINAL_ALGORITHMS_AND_MODEL_RESULTS.md`
6. `AGRIFUSION_FINAL_APPLICATION_TEST_REPORT.md`
7. `AGRIFUSION_FINAL_SECURITY_AUDIT.md`
8. `AGRIFUSION_FINAL_PERFORMANCE_REPORT.md`
9. `AGRIFUSION_FINAL_DEPLOYMENT_GATES.csv` (`PASS={gate_counts.get('PASS',0)}`, `PARTIAL={gate_counts.get('PARTIAL',0)}`, `BLOCKED={gate_counts.get('BLOCKED',0)}`)
10. `AGRIFUSION_FINAL_USER_MANUAL.md`
11. `AGRIFUSION_FINAL_INSTALLATION_AND_STARTUP_GUIDE.md`
12. `AGRIFUSION_FINAL_REPRODUCIBILITY_GUIDE.md`
13. `AGRIFUSION_FINAL_ACADEMIC_DEMONSTRATION_GUIDE.md`
14. `AGRIFUSION_FINAL_RESEARCH_LIMITATIONS_AND_FUTURE_SCOPE.md`
15. `AGRIFUSION_FINAL_PROJECT_ARTIFACT_MANIFEST.json` (generated by `seal_and_verify_step8.py`)
16. `AGRIFUSION_PHASE_8_STEP_8_CHECKSUMS.json` (generated & verified by `seal_and_verify_step8.py`)
17. `PHASE_8_STEP_8_FINAL_HANDOVER.md`
- Visuals: `diagrams/diag_01_final_system_architecture.{chr(123)}png,svg{chr(125)}`, `charts/chart_01_final_10head_mae_comparison.{chr(123)}png,svg{chr(125)}`.
- Screenshots: `demo_screenshots/README_SCREENSHOT_STATUS.md` (honestly `DEFERRED`).

## 2. Preserved Non-Negotiables
- Zero model retraining/weight modification; zero test/confirmatory target leakage.
- Zero sealed artifact changes across Phases 6–8 Step 7 (`16/16` suites verified `bad=0, missing=0`).
- Zero database/volume resets (`fields=24`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`).
- Zero fabricated predictions, screenshots, confidence %, or crop disease scores.
- Gate 10 & Gate 15 remain strictly **`BLOCKED`**; fresh Field 11/43 GEE remains **`WAITING_FOR_AUTHORIZATION`**.

## 3. Immediate Next Action (Human / User-Driven)
When ready for visual demo captures, enable Chrome remote debugging (`chrome://inspect/#remote-debugging`) and follow `demo_screenshots/README_SCREENSHOT_STATUS.md`, or walk through `AGRIFUSION_FINAL_ACADEMIC_DEMONSTRATION_GUIDE.md` directly on `localhost:3000` and `localhost:8501`.
""",
    )

    print(f"GENERATED 15 FINAL STEP 8 REPORTS/CSV IN {OUT}")
    print("GATE COUNTS:", gate_counts)


if __name__ == "__main__":
    main()
