# Proposed Future Frontend Integration Plan (NOT Implemented)

- **Target Location:** Add a separate read-only collapsible/tab section named **`AgriFusion AI Soil Intelligence`** inside the existing field page (`apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx`), **without replacing** the existing `soil-tab.tsx` (SoilGrids / WoSIS / SHC).
- **Mandatory Visual Separation:**
  - **Existing SoilGrids (external 250 m model)** — clearly labeled separate card.
  - **Custom AI-Estimated Soil pH (`[Placeholder — pending Phase 8 Gates 2–10]`)** — shows `pH units`, model ID/version, observation dates, satellite coverage.
  - **Experimental Organic Carbon (`[Placeholder — EXPERIMENTAL]`)** — explicit warning about high-OC underprediction & R² CI crossing zero.
  - **Reliability & Warnings Panel:** `missing_modalities[]`, `ood_flag`, `uncertainty_status`, "Laboratory testing recommended for fertilizer/liming decisions", and direct button to Streamlit Model Performance Dashboard (`NEXT_PUBLIC_MODEL_PERFORMANCE_URL` → `:8501`).
- **Zero fabricated demonstration numbers and zero unvalidated percentage confidence bars.**
