# Future Research Roadmap — Crop Disease & Unmodeled Soil Nutrients

1. **Crop Disease Detection (Blocked by Data):** Collect georeferenced, agronomist-verified multi-class Indian crop pathology field labels (crop type, disease class, severity, exact date). Do **not** label NDVI/NDMI dips as confirmed disease.
2. **Available Nitrogen (N) & Electrical Conductivity (EC):** Existing 10k dataset summaries confirm `8,422` N and `9,985` EC SHC records (protected confirmatory labels not accessed). Run separate Phase 9 modeling with strict spatial CV and salinity/fertilizer covariates.
3. **Phosphorus (P), Potassium (K) & Micronutrients (S, Zn, Fe, Cu, Mn, B):** Acquire fertilizer application history, irrigation/tillage logs, and harmonized lab-method metadata before attempting satellite-based regression.
4. **Field Boundary Segmentation (FTW):** Annotate held-out Indian smallholder field polygons to measure real IoU/Dice/boundary-F1 of upstream `ftw-tools`.
