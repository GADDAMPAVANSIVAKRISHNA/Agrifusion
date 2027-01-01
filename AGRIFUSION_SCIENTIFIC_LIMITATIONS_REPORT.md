# AgriFusion Scientific Limitations & Honest Boundaries Report

A rigorous final-year thesis and research engineering deliverable must state not only what succeeded, but where signal saturates, where negative results occurred, and which hypotheses were rejected or remain infeasible without new ground data.

## 1. Fundamental Earth-Observation & Soil-Science Ceilings

1. **Moderate Soil pH Variance Explained (`R² ~0.43–0.53`) & Modest Soil OC Ceiling (`R² ~0.13–0.20`):**
   - Macro-scale rainfall, temperature, aridity, and topographic position predict regional acid-vs-alkaline pH gradients well, but within-block field variance (`±0.4–0.6 pH` units) depends strongly on localized parent rock, liming, irrigation water salinity, and manure history unobserved from space.
   - Topsoil Organic Carbon (`0–15 cm`) exhibits right-skewed distribution (`mean ~0.53%`, `std ~0.36%`) dominated in agricultural plots by cropping residues, tillage, and FYM/compost applications. With canopy cover present across most growing-season scenes and inherent SHC lab variation (`±0.10–0.15%`), point-scale R² plateaus near `0.17–0.20` on spatially isolated `50 km` validation blocks.

2. **Negative Transfer & Attention Collapse in Cross-Task Attention (`M04` / `M02`):**
   - Contrary to initial expectation that joint attention between Soil pH and Organic Carbon would mutually sharpen predictions, cross-task attention degraded pH significantly (`-4.56%` in `M04`, Holm-corrected `p=0.02997`, bias `-0.21160` pH) and inflated OC bias in `M02` (`-0.06500` pp). Shared backbone parameters (`M03`) succeeded cleanly (`+1.15%` pH, `+0.08%` OC) without unstable cross-task gating.

3. **Huber Loss Downward Quantile Bias on Skewed Soil Targets:**
   - Huber regression improves median/MAE robustness (`0.240–0.245%` OC) at the explicit cost of compressing predictions toward the lower-middle density (`pred_std = 0.14%` vs `true_std = 0.364%`). Users reading MAE alone risk mistaking median compression for physical upper-tail sensitivity; reporting `R²`, `RMSE`, `mean_bias`, and `pred_std` alongside `MAE` is mandatory.

## 2. Dataset & Spatial Support Limitations

4. **Point-Level Training vs Polygon-Level Agricultural Inference:**
   - The `10,000`-row dataset extracts covariates on `20 m` (S1/S2) and `30 m` (Landsat/DEM) circular buffers centered on SHC GPS points (`±0–15 cm` horizon). Small agricultural plots (`0.37–4.59 ha` on AgriFusion Test Farm) contain border mixed pixels and sub-resolution thermal footprints (`Field 11 = 0.98 ha` spans `~1` native `100 m` Landsat TIRS pixel).

5. **SHC Spatial Clumping & Sampling Temporal Uncertainty:**
   - Even after deduplicating `57,003` clones and choosing unique location-group points across `1,156` blocks (`seed=42`), individual SHC sample timestamps represent grab-sample campaigns rather than multi-year longitudinal soil chronosequences.

## 3. Unbuilt / Out-of-Scope Modules (Explicitly Not Fabricated)

6. **Zero Crop Disease Classification Labels in OpenFarm / India Public Datasets:**
   - As verified in `model_evaluation/results/classification_results.csv`, **0 trained crop disease classifiers** exist because zero verified georeferenced India pathology field labels are available in OpenFarm/SHC/WoSIS. Vegetation moisture/greenness anomalies (`NDVI/NDMI/NDWI`) reflect non-specific stress (water deficit, phenology, harvest, weeds), never confirmed pathology.
7. **Available N, P, K, EC, and Micronutrients Deferred:**
   - Rapidly labile/fertilized macronutrients (`P`, `K`, `N`, micronutrients) were scientifically deferred in Phase 5 readiness audits; `0` trained models exist for these properties (`Not Evaluated`).
8. **Pretrained FTW Field Segmentation Benchmark Absent for India:**
   - `ml-processor` runs upstream pretrained FTW (`ftw-tools`) for interactive boundary delineation (`Feature Working`), but zero annotated Indian validation polygons exist inside the repo to report regional IoU/F1.

## 4. Test-Set Single-Exposure Caveat

9. **Retrospective Test Status (`2026-12-17`):**
   - Although zero retraining or selection leakage touched the `1,500`-row `test` partition, final academic defensibility benefits strongly from running Phase 7 confirmatory inference on untouched records drawn from the **`73` completely un-sampled `50 km` SHC spatial blocks** reserved in `canonical_shc_cleaned`.
