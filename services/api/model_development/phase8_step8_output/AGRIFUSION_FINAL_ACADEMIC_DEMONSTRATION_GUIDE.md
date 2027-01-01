# AgriFusion — Academic Demonstration & Viva Walkthrough Guide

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
