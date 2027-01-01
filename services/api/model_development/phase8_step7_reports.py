"""Phase 8 Step 7 — Author remaining Markdown reports & updated 15 deployment gates CSV."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
STEP6_OUT = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step6_output"
OUT_DIR = REPO_ROOT / "services" / "api" / "model_development" / "phase8_step7_output"


def _w(name: str, text: str) -> None:
    (OUT_DIR / name).write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    s6_gates = pd.read_csv(STEP6_OUT / "AGRIFUSION_PHASE_8_STEP_6_UPDATED_GATES.csv")
    gates = s6_gates.copy()
    updates = {
        "Gate 1": ("PASS", "All 15 historical checksum suites verified (657/657 unique-per-suite; 662 raw entries) + model weights untouched."),
        "Gate 10": ("BLOCKED", "NO untouched real calibration pool exists. Frontend explicitly displays Calibrated Prediction Interval: Unavailable (Gate 10 BLOCKED) and zero fabricated % confidence."),
        "Gate 13": ("PARTIAL", "AI Soil tab implemented with all 7 sections (disclaimer, controls, results w/ suppressed Ridge/RF, 5-modality availability, 5 reliability tiers, separate SoilGrids/SHC/WoSIS cards, filterable history, EN/ES i18n, Streamlit link). next lint (0 warnings/errors), tsc --noEmit (0 errors), isolated Node 20 production build (27/27 pages, exit 0), and web container rebuild healthy. Still PARTIAL: interactive Chrome desktop/mobile screenshots DEFERRED (DevToolsActivePort ENOENT)."),
        "Gate 14": ("PARTIAL", "Live E2E API/Redis/Worker/DB verified in Step 6, frontend lint/TS/Node 20 build passed, 9/9 Docker services healthy, DB counts preserved, Streamlit :8501 healthy. Still PARTIAL pending interactive browser click-through & screenshot capture."),
        "Gate 15": ("BLOCKED", "Zero prospective independent field-level soil laboratory validation samples collected; UI/integration checks are NOT scientific validation."),
    }
    for idx, row in gates.iterrows():
        gid = row["gate_id"]
        if gid in updates:
            gates.at[idx, "status"] = updates[gid][0]
            gates.at[idx, "evidence"] = updates[gid][1]
    gates.to_csv(OUT_DIR / "AGRIFUSION_PHASE_8_STEP_7_UPDATED_GATES.csv", index=False)
    gate_cnts = dict(Counter(gates["status"]))

    _w("PHASE_8_STEP_7_FRONTEND_INTEGRATION_REPORT.md", f"""
# Phase 8 Step 7 — Frontend AI Soil Prediction Dashboard Integration Report

**Status:** `COMPLETED_WITH_DEFERRED_BROWSER_SCREENSHOTS` (Stages 7A–7F completed except live Chrome screenshots — **DEFERRED** because Chrome remote debugging `DevToolsActivePort` was unavailable; **Phase 8 Step 8 NOT started**).

## 1. Files Created & Modified
- **Created:** `apps/web/src/components/field/ai-soil-tab.tsx` (7-section responsive, accessible, dynamically imported `ssr: false` dashboard tab).
- **Modified:**
  - `apps/web/src/lib/api.ts` (added strict TypeScript types + `aiSoilApi` covering all 6 `/v1/ai-soil*` routes + `getWosisNearby`).
  - `apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx` (registered `ai-soil` tab beside existing `soil` tab; all 9 existing tabs preserved).
  - `apps/web/messages/en.json` & `apps/web/messages/es.json` (added `fieldDetail.tabAiSoil`: `"AI Soil"` / `"Suelo IA"`).
- **Zero changes** to backend APIs, database schema, Docker Compose files, trained models, or sealed Phase 6–8 Step 6 artifacts.

## 2. Build, Runtime & Safety Verification
- **ESLint:** `✔ No ESLint warnings or errors`.
- **TypeScript:** `tsc --noEmit` → `0` errors.
- **Node 20 Production Build (`openfarm-web:latest` from staged 9.93 MB context):** **`27/27` static pages, exit code `0`** (`First Load JS` on field page: `382 kB → 384 kB`). Rollback image tagged as `openfarm-web-phase8-step6:latest`.
- **Static Safety Audit:** `console.log: False`, `PRODUCTION_APPROVED: False`, mandatory disclaimer present, `NOT carbon stock` clarification present, `Unavailable (Gate 10)` interval label present, `SoilGrids` references `topsoil_soc_stock_t_ha` (`t/ha != % OC`).
- **Live Stack:** `9/9` Docker services `healthy`; HTTP `200` on `:3000`, `:8000/healthz`, `:8501/_stcore/health`.
- **Database Preservation:** `fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`.
- **Updated Deployment Gates (`15`):** `{gate_cnts}`.
""")

    _w("AGRIFUSION_FRONTEND_VISUAL_TEST_REPORT.md", """
# Interactive Browser & Visual Verification Report (Phase 8 Step 7)

## Status: `DEFERRED` (Honest Blocker — No Fake Screenshots)
- **Attempted Tool:** Dedicated `browser` subagent (`AgriFusion UI Verifier`, conversation `6bad4031-0541-4f74-b5a8-94122c22be2b`) targeting `http://localhost:3000`.
- **Exact Error:** `Could not connect to Chrome. Cause: Could not find DevToolsActivePort for chrome at C:\\Users\\Pavan\\AppData\\Local\\Google\\Chrome\\User Data\\DevToolsActivePort (ENOENT)`.
- **HTTP `200` checks were NOT substituted for visual browser verification.**

## Responsive Design Implementation Verified in Source & Build
- Mobile-first single-column grids (`grid-cols-1 sm:grid-cols-2`) inside the existing floating field drawer (`w-[var(--panel-w)]`).
- Wrapped `<TabsList variant="underline" className="shrink-0 flex-wrap gap-x-4 px-4">` prevents hidden scrolled tabs.
- Accessible focus rings (`focus:ring-2 focus:ring-primary`), `<Label htmlFor>` associations, semantic `aria-labelledby`, `aria-busy`, `aria-hidden="true"` on decorative icons, and semantic high-contrast status tokens (`bg-success-subtle`, `bg-warning-subtle`, `bg-danger-subtle`).

## How to Complete Deferred Desktop & Mobile Screenshots
1. Open Chrome and enable remote debugging at `chrome://inspect/#remote-debugging`.
2. Sign in to `http://localhost:3000` with Google OAuth.
3. Ask me to resume browser verification to capture desktop (`1440x900`), tablet (`768x1024`), and mobile (`390x844`) screenshots of the **AI Soil** tab and upgrade Gate 13.
""")

    _w("AGRIFUSION_FRONTEND_FUNCTIONAL_TEST_REPORT.md", """
# Frontend Functional & Regression Test Report (Phase 8 Step 7)

## Executed & Passed
1. **ESLint (`next lint`):** `✔ No ESLint warnings or errors`.
2. **TypeScript (`tsc --noEmit`):** `0` errors (caught and fixed `currentRole` lookup via `user.orgs` and explicit `ModStatus` typing).
3. **Isolated Linux Node 20 Production Build (`openfarm-web:latest`):** `27/27` static pages generated, exit code `0`.
4. **Static Component Safety Audit:** `console.log: False`, `PRODUCTION_APPROVED: False`, disclaimer present, `NOT carbon stock` present, `Unavailable (Gate 10)` present.
5. **Backing Live API & Worker Verification (Phase 8 Step 6, unchanged backend):** `ALL_PASSED` across auth (`401/400/403`), viewer (`403/200`), cross-org (`404`), `live_gee_blocked (403)`, `422` validation, `409` idempotency conflict, suppressed Ridge/RF, narrow-field `EXPERIMENTAL_CAUTION`, and 6 live worker jobs.
6. **Live Services & Streamlit:** `9/9` Docker services `healthy`; HTTP `200` on `:3000`, `:8000/healthz`, `:8501/_stcore/health`.
7. **Database Preservation:** All counts unchanged (`fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`).
8. **Historical Checksums (`15` suites):** `657/657` unique-per-suite (`662` raw entries, `0` bad, `0` missing).

## Deferred / Blocked (Honest Accounting)
- **Interactive Chrome click-through & desktop/mobile screenshots:** `DEFERRED` (`DevToolsActivePort ENOENT` — Chrome remote debugging not enabled).
- **Gate 10 (Conformal prediction intervals):** `BLOCKED` (no untouched real calibration pool).
- **Gate 15 (Prospective field-level lab validation):** `BLOCKED`.
- **Fresh Field 11/43 GEE extraction:** `WAITING_FOR_AUTHORIZATION`.
""")

    _w("PHASE_8_STEP_7_PROGRESS_HANDOVER.md", f"""
# Phase 8 Step 7 — Progress Handover

**Status:** `COMPLETED_WITH_DEFERRED_BROWSER_SCREENSHOTS` (Phase 8 Step 8 NOT started)
- [x] Stage 7A–7D: Built [ai-soil-tab.tsx](../../../../apps/web/src/components/field/ai-soil-tab.tsx) with all 7 sections, transparency banner, suppressed Ridge/RF handling, null calibrated intervals, separate SoilGrids/SHC/WoSIS cards, and Streamlit Model Performance link (`MAE/RMSE/R²`).
- [x] Stage 7B: Typed `aiSoilApi` helpers in `apps/web/src/lib/api.ts`, EN/ES `tabAiSoil` translations, wired tab in `[fieldId]/page.tsx`.
- [x] Stage 7E–7F: `next lint` (0 errors/warnings), `tsc --noEmit` (0 errors), isolated Node 20 build (`27/27` pages, exit `0`), `openfarm-web-1` rebuilt & healthy (`9/9` services `healthy`), `657/657` historical checksums verified, DB preserved.
- [ ] **Deferred:** Interactive Chrome screenshots (`1440×900`, `768×1024`, `390×844`) — waiting for Chrome remote debugging (`chrome://inspect/#remote-debugging`) + Google OAuth sign-in.
- **Updated Gates (`15`):** `{gate_cnts}`.
- **Rollback:** `docker tag openfarm-web-phase8-step6:latest openfarm-web:latest; docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --no-build web`.
""")

    print("WROTE 4 REMAINING MARKDOWN REPORTS + UPDATED GATES CSV:", gate_cnts)


if __name__ == "__main__":
    main()
