# AgriFusion Confirmatory Target & Measurement Compatibility Report

- **Approved Targets:** `ph_clean` and `oc_pct_clean` ONLY (`target` column availability verified at `100%` without inspecting confirmatory target value distributions for selection!).
- **Protected Label Segregation:** Raw and cleaned target columns (`ph_clean`, `oc_pct_clean`, `soc_g_kg_standardized`) are **excluded** from `AGRIFUSION_CONFIRMATORY_CANDIDATE_MANIFEST.parquet` and `AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet`, and isolated strictly inside `services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet`.

| Target Column | Source Pool | Units & Scale Verification | Physical Bounds & Assumptions | Methodological Limitations Preserved |
| :--- | :--- | :--- | :--- | :--- |
| **`ph_clean`** | `shc_slusi_gps` (`2023-24`, `2024-25`) | **Dimensionless logarithmic `-log10[H+]`** (`[2.5, 11.5]`), matching Phase 6 training `ph_clean` exactly. | Standard assumed depth `0.0–15.0 cm` (`standard_shc_surface_0_15cm_assumed`). Never mixed with WoSIS CaCl2/KCl assays (`0` WoSIS rows pooled). | Soil:water suspension ratio (`1:2` vs `1:2.5`) is not recorded per SLUSI row across Indian State Soil Testing Labs. |
| **`oc_pct_clean`** | `shc_slusi_gps` (`2023-24`, `2024-25`) | **Percent Organic Carbon (`%`, `(0, 15.0]`)**, NOT Soil Organic Matter (`SOM`) and NOT confused with `g/kg` (`soc_g_kg_standardized = oc_pct * 10.0` saved separately only for audit clarity). | Standard assumed depth `0.0–15.0 cm`; strict positive rule rejects `0.0` portal missingness placeholders cleanly. | Typically Walkley-Black titration across STLs (uncorrected vs dry-combustion); zero cross-lab external reference post-2017 exists. |
