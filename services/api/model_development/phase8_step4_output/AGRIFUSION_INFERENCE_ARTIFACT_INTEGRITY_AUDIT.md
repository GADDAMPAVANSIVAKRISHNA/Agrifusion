# Model Artifact Integrity Audit

- **Pre-Run Checksums (`12` suites):** `554/554` verified (`0` bad, `0` missing).
- **Per-Load Validation:** Every artifact verified via canonical path resolution, symlink rejection, extension allowlist (`.pt`, `.json`, `.joblib`), and SHA-256 check prior to deserialization.
- **Post-Inference Re-Verification:** All `8/8` bundles bitwise identical (`post_inference_hashes_unchanged = True`).
- **Duplicate References in Sealed `AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json` (`5` entries):**
- `S6_D01_oc_pct_clean`: `services/api/model_development/phase6_step6_output/models/D01_oc_pct_clean_s42/preprocessor_meta.json` (`selected_preprocessor_recommended_soil_oc_model`)
- `S7_M03`: `services/api/model_development/phase6_step7_output/models/M03_s42/preprocessor_meta.json` (`selected_preprocessor_recommended_unified_multitask_model`)
- `S6_D01_ph_clean`: `services/api/model_development/phase6_step6_output/models/D01_ph_clean_s42/preprocessor_meta.json` (`selected_preprocessor_recommended_lightweight_baseline_ph`)
- `S7_M05`: `services/api/model_development/phase6_step7_output/models/M05_s42/preprocessor_meta.json` (`selected_preprocessor_recommended_missing_modality_fallback_multitask`)
- `S6_D05_moddrop15_ph_clean`: `services/api/model_development/phase6_step6_output/models/D05_ph_clean_moddrop15_s42/preprocessor_meta.json` (`selected_preprocessor_recommended_missing_modality_fallback_single`)
*(Expected artifact-manifest overlap where a single file serves as both bundle metadata and preprocessor reference; original sealed manifest preserved untouched.)*
