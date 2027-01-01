# AgriFusion Phase 6 — Step 5: Multimodal Feature Ablation & Baseline Comparison Report

**Completion Date:** 2026-12-12  
**Status:** Complete; all `16` modality configurations (`A01`–`A16`) evaluated across `ph_clean` & `oc_pct_clean` × `Random Forest` & `XGBoost`; **`1,500`-row independent test partition remains strictly locked (`0` test predictions/metrics generated)**.

---

## 1. Executive Summary & Honest Key Answers

- **Matrix & Compute Executed:** `64` `(target × algorithm × configuration)` matrix cells fulfilled via **`52` unique newly trained models** (`260` new 5-fold spatial CV fits + `52` new full `7,000`-row fits = `312` new model fits), **`4` frozen Step 4 `A11` reference models** verified untouched, and **`8` hash-deduplicated alias cells** (`A15 -> A09` [`92` cols], `A16 -> A08` [`116` cols]). New compute runtime: `4844.06s` (`80.73 min`).
- **Summary for `ph_clean` (`pH units`):**
  - `random_forest`: Best single modality = **`A04`** (`Historical weather only`, MAE `0.532414`, R² `0.411579`); Best reduced combination = **`A13`** (`Full multimodal fusion excluding Sentinel-2`, MAE `0.518851`, R² `0.435490`); Full fusion `A11` MAE = **`0.521346`** (`+2.08%` vs best single; `-0.48%` vs best reduced). Overall lowest validation MAE = **`A13`** (`0.518851`).
  - `xgboost`: Best single modality = **`A04`** (`Historical weather only`, MAE `0.532999`, R² `0.404897`); Best reduced combination = **`A12`** (`Full multimodal fusion excluding Sentinel-1`, MAE `0.519318`, R² `0.435504`); Full fusion `A11` MAE = **`0.518648`** (`+2.69%` vs best single; `+0.13%` vs best reduced). Overall lowest validation MAE = **`A11`** (`0.518648`).
- **Summary for `oc_pct_clean` (`percentage points`):**
  - `random_forest`: Best single modality = **`A04`** (`Historical weather only`, MAE `0.257379`, R² `0.152960`); Best reduced combination = **`A10`** (`Historical weather plus terrain`, MAE `0.256061`, R² `0.172543`); Full fusion `A11` MAE = **`0.259780`** (`-0.93%` vs best single; `-1.45%` vs best reduced). Overall lowest validation MAE = **`A10`** (`0.256061`).
  - `xgboost`: Best single modality = **`A04`** (`Historical weather only`, MAE `0.259397`, R² `0.132404`); Best reduced combination = **`A12`** (`Full multimodal fusion excluding Sentinel-1`, MAE `0.256846`, R² `0.159576`); Full fusion `A11` MAE = **`0.257636`** (`+0.68%` vs best single; `-0.31%` vs best reduced). Overall lowest validation MAE = **`A12`** (`0.256846`).

> **Critical Scientific Finding:** Conditional predictive importance (`A12`–`A16` LOMO and paired block-bootstrap intervals across `233` `50 km` spatial blocks) must NOT be interpreted as causal soil physics, and where `95%` spatial block-bootstrap intervals cross zero, neither full multimodal fusion nor any single reduced subset is claimed statistically superior.

---

## 2. Complete Validation & Spatial CV Summary (`A01`–`A16`, `n=1,500` Val / `7,000` Train)

| Exp | Configuration | Preds | Mode | RF Val MAE | RF Val RMSE | RF Val R² | RF CV MAE | XGB Val MAE | XGB Val RMSE | XGB Val R² | XGB CV MAE |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A01` (pH) | Sentinel-1 only | 24 | `trained_new` | `0.767554` | `0.932705` | `-0.064629` | `0.855431` | `0.777774` | `0.955410` | `-0.117093` | `0.882349` |
| `A02` (pH) | Sentinel-2 only | 33 | `trained_new` | `0.669120` | `0.848469` | `0.118988` | `0.748485` | `0.666997` | `0.868856` | `0.076142` | `0.750326` |
| `A03` (pH) | Landsat only | 25 | `trained_new` | `0.625665` | `0.799280` | `0.218179` | `0.696122` | `0.641358` | `0.824482` | `0.168099` | `0.689949` |
| `A04` (pH) | Historical weather only | 34 | `trained_new` | `0.532414` | `0.693409` | `0.411579` | `0.534567` | `0.532999` | `0.697335` | `0.404897` | `0.535889` |
| `A05` (pH) | Terrain only | 10 | `trained_new` | `0.696029` | `0.872654` | `0.068049` | `0.772164` | `0.719941` | `0.910819` | `-0.015251` | `0.797715` |
| `A06` (pH) | Sentinel-2 plus Landsat | 58 | `trained_new` | `0.618897` | `0.790694` | `0.234886` | `0.693939` | `0.623176` | `0.802955` | `0.210973` | `0.682447` |
| `A07` (pH) | Sentinel-1 plus Sentinel-2 plus Landsat | 82 | `trained_new` | `0.618981` | `0.788440` | `0.239241` | `0.702273` | `0.614999` | `0.792752` | `0.230897` | `0.685161` |
| `A08` (pH) | All satellite modalities plus historical weather | 116 | `trained_new` | `0.536387` | `0.696213` | `0.406811` | `0.550986` | `0.541783` | `0.703422` | `0.394462` | `0.547600` |
| `A09` (pH) | All satellite modalities plus terrain | 92 | `trained_new` | `0.593564` | `0.759836` | `0.293440` | `0.674442` | `0.586565` | `0.755490` | `0.301499` | `0.660439` |
| `A10` (pH) | Historical weather plus terrain | 44 | `trained_new` | `0.520324` | `0.681604` | `0.431443` | `0.550579` | `0.524367` | `0.686249` | `0.423667` | `0.538475` |
| `A11` (pH) | Full multimodal fusion | 126 | `reused_step4_reference` | `0.521346` | `0.683360` | `0.428509` | `0.561772` | `0.518648` | `0.678400` | `0.436776` | `0.543265` |
| `A12` (pH) | Full multimodal fusion excluding Sentinel-1 | 102 | `trained_new` | `0.520148` | `0.681775` | `0.431158` | `0.558337` | `0.519318` | `0.679165` | `0.435504` | `0.542900` |
| `A13` (pH) | Full multimodal fusion excluding Sentinel-2 | 93 | `trained_new` | `0.518851` | `0.679174` | `0.435490` | `0.559569` | `0.521083` | `0.678880` | `0.435978` | `0.543727` |
| `A14` (pH) | Full multimodal fusion excluding Landsat | 101 | `trained_new` | `0.524217` | `0.686380` | `0.423448` | `0.560734` | `0.525595` | `0.690222` | `0.416975` | `0.548085` |
| `A15` (pH) | Full multimodal fusion excluding historical weather | 92 | `dedup_alias_A09` | `0.593564` | `0.759836` | `0.293440` | `0.674442` | `0.586565` | `0.755490` | `0.301499` | `0.660439` |
| `A16` (pH) | Full multimodal fusion excluding terrain | 116 | `dedup_alias_A08` | `0.536387` | `0.696213` | `0.406811` | `0.550986` | `0.541783` | `0.703422` | `0.394462` | `0.547600` |

| Exp | Configuration | Preds | Mode | RF OC MAE | RF OC RMSE | RF OC R² | RF OC CV MAE | XGB OC MAE | XGB OC RMSE | XGB OC R² | XGB OC CV MAE |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A01` (OC) | Sentinel-1 only | 24 | `trained_new` | `0.301699` | `0.434945` | `-0.001331` | `0.314559` | `0.303134` | `0.439544` | `-0.022616` | `0.317478` |
| `A02` (OC) | Sentinel-2 only | 33 | `trained_new` | `0.293341` | `0.428550` | `0.027899` | `0.305143` | `0.294680` | `0.432220` | `0.011180` | `0.305876` |
| `A03` (OC) | Landsat only | 25 | `trained_new` | `0.284794` | `0.422253` | `0.056255` | `0.296311` | `0.284145` | `0.423568` | `0.050368` | `0.297231` |
| `A04` (OC) | Historical weather only | 34 | `trained_new` | `0.257379` | `0.400035` | `0.152960` | `0.278007` | `0.259397` | `0.404860` | `0.132404` | `0.276378` |
| `A05` (OC) | Terrain only | 10 | `trained_new` | `0.276416` | `0.410175` | `0.109472` | `0.288890` | `0.276367` | `0.414252` | `0.091684` | `0.291463` |
| `A06` (OC) | Sentinel-2 plus Landsat | 58 | `trained_new` | `0.284369` | `0.421185` | `0.061024` | `0.296388` | `0.283651` | `0.423463` | `0.050842` | `0.296466` |
| `A07` (OC) | Sentinel-1 plus Sentinel-2 plus Landsat | 82 | `trained_new` | `0.283502` | `0.420095` | `0.065881` | `0.296561` | `0.283345` | `0.420967` | `0.061995` | `0.297106` |
| `A08` (OC) | All satellite modalities plus historical weather | 116 | `trained_new` | `0.262025` | `0.401138` | `0.148284` | `0.280250` | `0.259923` | `0.402553` | `0.142260` | `0.280716` |
| `A09` (OC) | All satellite modalities plus terrain | 92 | `trained_new` | `0.267896` | `0.403752` | `0.137147` | `0.281789` | `0.268806` | `0.405915` | `0.127874` | `0.282066` |
| `A10` (OC) | Historical weather plus terrain | 44 | `trained_new` | `0.256061` | `0.395384` | `0.172543` | `0.277044` | `0.258512` | `0.400906` | `0.149266` | `0.277547` |
| `A11` (OC) | Full multimodal fusion | 126 | `reused_step4_reference` | `0.259780` | `0.397158` | `0.165101` | `0.277903` | `0.257636` | `0.398901` | `0.157753` | `0.277313` |
| `A12` (OC) | Full multimodal fusion excluding Sentinel-1 | 102 | `trained_new` | `0.259017` | `0.396056` | `0.169726` | `0.277046` | `0.256846` | `0.398469` | `0.159576` | `0.277015` |
| `A13` (OC) | Full multimodal fusion excluding Sentinel-2 | 93 | `trained_new` | `0.258709` | `0.397045` | `0.165573` | `0.277529` | `0.257521` | `0.398366` | `0.160011` | `0.278533` |
| `A14` (OC) | Full multimodal fusion excluding Landsat | 101 | `trained_new` | `0.258948` | `0.396384` | `0.168348` | `0.277441` | `0.257698` | `0.397978` | `0.161647` | `0.277017` |
| `A15` (OC) | Full multimodal fusion excluding historical weather | 92 | `dedup_alias_A09` | `0.267896` | `0.403752` | `0.137147` | `0.281789` | `0.268806` | `0.405915` | `0.127874` | `0.282066` |
| `A16` (OC) | Full multimodal fusion excluding terrain | 116 | `dedup_alias_A08` | `0.262025` | `0.401138` | `0.148284` | `0.280250` | `0.259923` | `0.402553` | `0.142260` | `0.280716` |

---

## 3. Core Detailed Reports Index

1. **Predictor Mapping & Dictionary:** [AGRIFUSION_MODALITY_FEATURE_MAPPING.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MODALITY_FEATURE_MAPPING.json), [AGRIFUSION_MODALITY_FEATURE_DICTIONARY.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MODALITY_FEATURE_DICTIONARY.md), [AGRIFUSION_ABLATION_EXPERIMENT_CONFIG.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_EXPERIMENT_CONFIG.json)
2. **Metrics & CV Results:** [AGRIFUSION_ABLATION_METRICS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_METRICS.csv), [AGRIFUSION_ABLATION_CV_RESULTS.csv](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_CV_RESULTS.csv), [AGRIFUSION_ABLATION_MODEL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_MODEL_COMPARISON.md)
3. **Modality Findings:** [AGRIFUSION_SINGLE_MODALITY_ANALYSIS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_SINGLE_MODALITY_ANALYSIS.md), [AGRIFUSION_MULTIMODAL_FUSION_BENEFIT_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MULTIMODAL_FUSION_BENEFIT_REPORT.md), [AGRIFUSION_LEAVE_ONE_MODALITY_OUT_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_LEAVE_ONE_MODALITY_OUT_REPORT.md)
4. **Statistical, Robustness & Residuals:** [AGRIFUSION_ABLATION_STATISTICAL_COMPARISON.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_STATISTICAL_COMPARISON.md), [AGRIFUSION_MISSING_MODALITY_ROBUSTNESS_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_MISSING_MODALITY_ROBUSTNESS_REPORT.md), [AGRIFUSION_ABLATION_RESIDUAL_ANALYSIS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_RESIDUAL_ANALYSIS.md)
5. **Compatibility, Step 6 Readiness & Governance:** [AGRIFUSION_TRAINING_INFERENCE_COMPATIBILITY_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TRAINING_INFERENCE_COMPATIBILITY_REPORT.md), [AGRIFUSION_ADVANCED_MODEL_INPUT_RECOMMENDATIONS.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_INPUT_RECOMMENDATIONS.md), [AGRIFUSION_ABLATION_RESOURCE_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_RESOURCE_REPORT.md), [AGRIFUSION_ABLATION_REPRODUCIBILITY_GUIDE.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_REPRODUCIBILITY_GUIDE.md)
6. **Manifests, Checksums, Charts & Progress:** [AGRIFUSION_ABLATION_EXPERIMENT_MANIFEST.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_EXPERIMENT_MANIFEST.json), [AGRIFUSION_ABLATION_ARTIFACT_MANIFEST.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_ARTIFACT_MANIFEST.json), [PHASE_6_STEP_5_PROGRESS_HANDOVER.md](file:///c:/OpenFarm/OpenFarm/PHASE_6_STEP_5_PROGRESS_HANDOVER.md), [AGRIFUSION_ABLATION_CHECKSUMS.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_ABLATION_CHECKSUMS.json), plus `16` PNG + `16` SVG charts in `services/api/model_development/phase6_step5_output/charts/`.

## 4. Verification Status
- **Host ML Unit & Contract Tests (`Python 3.11.9`):** `42/42` passed (`0` failed, `0` skipped) spanning `test_phase5_step3..step6` + `test_phase6_step1..step5` (including [test_phase6_step5_ablation.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_phase6_step5_ablation.py)).
- **Container Backend Regression Suite (`openfarm-api-1`):** `Ran 88 tests -> OK (skipped=20)` (`68` passed, `0` failed, `0` errors; `20` host-only ML skips).
- **Frontend & Docker Application Stack:** `next lint` (`No ESLint warnings or errors`), `tsc --noEmit` (`0` errors), isolated `node:20-alpine` (`v20.20.2`) production build (`✓ Generating static pages (27/27)`), all `8/8` Docker services (`running (healthy)`), HTTP `200` on `http://localhost:3000/en`, `http://localhost:8000/healthz`, `http://localhost:8000/docs`, Field 43 & populated Field 11 live endpoints, and PostgreSQL (`shc_samples = 5,181,660`, `wosis_observations = 9,456`).
- **Independent Test Lock:** Verified `0` `*test_prediction*` or `*test_metric*` files; all `16` prior Step 1–4 models remain SHA-256 identical; Phase 6 Step 6 ready to proceed with temporal Transformer / 1D temporal CNN on audited pre-sampling sequences plus environmental & S2 spectral covariates (zero artificial 2D patches).
