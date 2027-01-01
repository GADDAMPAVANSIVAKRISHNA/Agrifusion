# Isolated AI Prediction Storage Report (Alembic `0020`)

- **Migration:** `services/api/alembic/versions/0020_add_ai_soil_predictions.py` (`0019 → 0020`, strictly non-destructive).
- **New Tables:** `ai_soil_prediction_jobs` & `ai_soil_predictions` (foreign keys to `orgs`, `fields`, `users`; `ON DELETE CASCADE` on `field_id`/`job_id`).
- **Strict Separation:** Zero rows written to or altered in `soil_profiles`, `soil_field_summary`, `shc_samples`, `wosis_observations`, `wosis_ml_horizons`, or `fields`.
- **Database-Enforced Scientific Guardrails (`CheckConstraint`s verified live):**
  - `experimental_only = true`
  - `production_serving_authorized = false`
  - `calibrated_confidence_pct IS NULL`
  - `calibrated_prediction_interval_json IS NULL`
- **Verified Post-Test Counts:** `fields=24`, `soil_profiles=2`, `soil_field_summary=2`, `shc_samples=5,181,660`, `wosis_observations=9,456`, `wosis_ml_horizons=1,192`.
