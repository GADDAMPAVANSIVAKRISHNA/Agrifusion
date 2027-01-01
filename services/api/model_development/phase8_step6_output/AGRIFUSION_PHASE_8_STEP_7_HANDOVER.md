# Handover to Phase 8 Step 7 (Do NOT Auto-Start)

## Ready from Phase 8 Steps 1–6
- `ai-soil-inference` isolated CPU container (`2 GiB`, `1 CPU`, non-root `10001:10001`, read-only mounts, profile `ai-inference`).
- Alembic `0020` isolated tables (`ai_soil_prediction_jobs`, `ai_soil_predictions`) with DB `CheckConstraint`s.
- 6 authenticated `/v1/ai-soil*` & `/v1/fields/{field_id}/ai-soil-*` routes verified live.

## Recommended Next Scope (Phase 8 Step 7 — Require Explicit User Approval)
1. Frontend experimental AI Soil UI tab strictly separated from SoilGrids, WoSIS, and SHC (zero fake `% confidence`, clear `EXPERIMENTAL` banners, display withheld/suppressed reasons honestly).
2. Harden `services/ai_soil_inference/requirements.txt`: bump `scikit-learn==1.9.1` (removes unpickle warning) and switch to CPU-only XGBoost wheel (removes unused `nvidia-nccl-cu12`).
3. Keep Gate 10 & Gate 15 `BLOCKED` until independent prospective spatially blocked field samples exist.
4. Keep fresh Field 11/43 GEE extraction behind explicit user authorization.
