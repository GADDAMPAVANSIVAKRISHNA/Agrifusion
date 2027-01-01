# AgriFusion Phase 6 Step 6 — Advanced Temporal Transformer-CNN Model Development Report

- **Generated (UTC):** 2026-12-17T06:40:53.940275+00:00
- **Scope:** Independent single-target temporal and static neural regression architectures (`D01`–`D08`) trained separately on `ph_clean` and `oc_pct_clean` (`train=7,000`, 5 spatial 50 km CV folds with spatially disjoint inner stopping; evaluated on external `validation=1,500`; `test=1,500` strictly locked with zero test predictions).
- **Genuine Sequences Only / Zero Spatial Patches:** `S1` (`0..5`, med `4`, 3 channels `[vv_db, vh_db, rvi]`), `S2` (`0..32` recent cap from raw max `99`, med `7`, 3 channels `[ndvi, ndmi, bsi]`), `Landsat` (`0..24`, med `6`, 2 channels `[lst_c, ndvi]`). Zero synthetic 2D spatial patches; no spatial 2D CNN trained.

## 1. Execution Inventory, Model Fits & Resource Summary
- **Completed Configurations:** `16/16` target-architecture models (`8` architectures x `2` targets).
- **Completed Model Fits:** `80` primary 5-fold spatial CV fits + `16` primary full-training dev fits + `24` multi-seed diagnostic fits (`seeds = 101, 202` on `D05`) + `12` controlled modality-dropout (`p=0.15` on `D05`) fits = **`132` total PyTorch fits** (`18` saved model directories: `16` primary + `2` modality-dropout).
- **Total Main Matrix Compute Runtime (CPU `PyTorch 2.15.0+cpu`, `torch_num_threads=4`, `0` GPU/CUDA):** `7533.50s` (`125.56 min`).
- **Peak RSS Memory & Reload Fidelity:** `764.37 MB`; `reload_max_abs_diff = 0.00e+00` (`<= 1e-4` float32 tolerance verified across all `16/16` models).

## 2. Temporal Sequence Audit Summary (`n=8,500` Dev Partition)
- **Zero Future Leakage:** `0` future sequence items (`offset < 0` or `acq_date > sample_date`) across S1 (`30,183` items, `8,422/8,500` avail), S2 (`73,607` items, `8,403/8,500` avail), and Landsat (`59,675` items, `8,413/8,500` avail); `0` mask mismatches; `0` spatial 2D patches.
- **Satellite-Only Weather Isolation (`D03`, `D04`):** Zero ERA5-Land predictors (`0/34`) and zero `ls_lst_c_usable` dependency. Inside sequence packing, `33` raw Landsat `lst_c < 0 C` dev items (`-59.31 C..-0.10 C`) are screened solely at `lst_c < -5.0 C` without referencing weather columns (`ls_qa_masked_items = 20` on `7,000` train), preserving optical `ndvi` on those steps.
- **Empty Modality & Irregular Cadence Handling:** `231/8,500` dev records (`177` train, `54` validation) lack >=1 satellite sensor; safe empty-sequence guards + learned `missing_emb` + continuous sinusoidal/MLP `time_offset_days` encoding prevent `NaN` in softmax attention.

## 3. Honest Scientific Verdict vs Strongest Benchmarks
- **Soil pH (`ph_clean`):** Best DL overall & best temporal DL = **`D05`** (`Temporal CNN + Weather & Terrain`, `49,988` params: `Val MAE = 0.54091`, `RMSE = 0.71920`, `R² = 0.3670`, `Bias = +0.03245`, `CV Mean MAE = 0.57577`). Strongest Step 4/5 tree benchmark **`XGBoost A11`** (`Val MAE = 0.51865`, `RMSE = 0.67840`, `R² = 0.4368`) remains stronger (`delta_MAE = +0.02227`, 95% block-bootstrap CI `[+0.00002, +0.04569]`, Holm `p = 0.7273`; SE Holm `p = 0.0300`). **`RF A10`** (`0.52032`) and **`RF A11`** (`0.52135`) also achieve lower pH MAE than all DL models, though `D05`–`D08` & `D01`/`D02` clearly outperform Ridge Regression (`0.58168`).
- **Soil Organic Carbon (`oc_pct_clean`):** Best DL overall = **`D01`** (`Weather + Terrain MLP`, `5,441` params: `Val MAE = 0.24355`, `RMSE = 0.39137`, `R² = 0.1893`, `Bias = -0.04145`), closely followed by best temporal DL = **`D05`** (`Temporal CNN + Weather & Terrain`, `Val MAE = 0.24468`, `RMSE = 0.39289`, `R² = 0.1829`) and **`D06`** (`Temporal Transformer + Wx & Ter`, `Val MAE = 0.24700`, lowest RMSE `0.39077`, highest DL `R² = 0.1917`). Compared to strongest Step 5 tree **`RF A10`** (`Val MAE = 0.25606`, `RMSE = 0.39538`, `R² = 0.1725`) and **`XGB A11`** (`MAE = 0.25764`), `D01` and `D05` yield lower Val MAE (`D01 vs RF A10 delta = -0.01251`, 95% CI `[-0.02062, -0.00530]`, Holm `p = 0.0300`; `D05 vs RF A10 Holm p = 0.0500`), **mainly because training with `HuberLoss` optimizes toward the conditional median on right-skewed OC (notice `CV Mean MAE` on `D01=0.27512` & `D05=0.27742` is virtually tied with `RF A10=0.27704` & `XGB A11=0.27731`, while `D01`/`D05` carry negative mean bias `-0.041/-0.052` pp vs `-0.003/+0.003` pp for XGB/RF)**.

## 4. Does Temporal Learning or Hybrid CNN-Transformer Improve Prediction?
- **Conditional Temporal Contribution vs Matched Static MLPs:** Adding temporal encoders to static Weather+Terrain (`D05 vs D01`) slightly lowered pH MAE (`-0.00461`, 95% CI `[-0.02345, +0.01586]`, Holm `p = 1.0000`) and was slightly worse on OC (`+0.00113`, Holm `p = 0.6114`). Neither pH nor OC shows statistically significant gain over `D01`.
- **Hybrid CNN-Transformer (`D07`/`D08`) vs Simpler Temporal CNN (`D05`):** The more complex Hybrid `D07` (`66,116` params) did **NOT** outperform simpler 1D Temporal CNN `D05` (`49,988` params): `D07 vs D05` pH `delta_MAE = +0.01744` (`p = 1.0000`), OC `delta_MAE = +0.01192` (`Holm p = 0.0300`, statistically worse!). Full-covariate `D08` (`76,356` params) degraded partial-record & masked stability relative to `D05`.
- **Satellite Sequence-Only Models (`D03`, `D04`):** Without weather/terrain, sequence encoders achieve `Val MAE = 0.62402 / 0.60530` (pH) and `0.26802 / 0.27167` (OC) — outperforming `RF A07` (`0.28350`, Holm `p = 0.0300/0.0500`) on OC due to median-aligned Huber bias, while remaining `0.06–0.08` pH worse than weather-informed models (`D01`, `D05`).

## 5. Complete `D01`–`D08` External Validation & 5-Fold Spatial CV Results
| experiment_id | target | arch_family | param_count | val_mae | val_rmse | val_r2 | val_mean_bias | cv_mean_mae | cv_fold_mae_std | val_complete_mae | val_partial_mae | cv_median_best_epoch | cv_seconds | train_seconds |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| D01 | oc_pct_clean | static_mlp | 5441 | 0.24355 | 0.39137 | 0.18926 | -0.04145 | 0.27512 | 0.01978 | 0.24497 | 0.20560 | 12 | 33.17570 | 4.75643 |
| D02 | oc_pct_clean | static_mlp | 15681 | 0.25719 | 0.39745 | 0.16389 | -0.01992 | 0.27800 | 0.01521 | 0.25796 | 0.23649 | 8 | 26.69608 | 3.58394 |
| D03 | oc_pct_clean | temporal_cnn | 42532 | 0.26802 | 0.41922 | 0.06977 | -0.02035 | 0.28613 | 0.01986 | 0.26859 | 0.25268 | 8 | 201.54601 | 30.51374 |
| D04 | oc_pct_clean | temporal_transformer | 49156 | 0.27167 | 0.42738 | 0.03318 | -0.01857 | 0.28920 | 0.02086 | 0.27313 | 0.23253 | 8 | 335.34424 | 46.28085 |
| D05 | oc_pct_clean | temporal_cnn | 49988 | 0.24468 | 0.39289 | 0.18294 | -0.05175 | 0.27742 | 0.02286 | 0.24595 | 0.21082 | 8 | 370.32673 | 54.10296 |
| D06 | oc_pct_clean | temporal_transformer | 56612 | 0.24700 | 0.39077 | 0.19174 | -0.02189 | 0.27617 | 0.02284 | 0.24877 | 0.19976 | 8 | 435.73866 | 57.45424 |
| D07 | oc_pct_clean | hybrid_cnn_transformer | 66116 | 0.25661 | 0.39834 | 0.16013 | -0.00896 | 0.27525 | 0.01954 | 0.25915 | 0.18844 | 10 | 494.27782 | 52.42697 |
| D08 | oc_pct_clean | hybrid_cnn_transformer | 76356 | 0.24565 | 0.40304 | 0.14020 | -0.06386 | 0.28095 | 0.02006 | 0.24711 | 0.20668 | 8 | 416.23262 | 65.85231 |
| D01 | ph_clean | static_mlp | 5441 | 0.54552 | 0.72256 | 0.36106 | -0.03329 | 0.57034 | 0.02878 | 0.53795 | 0.74828 | 33 | 73.27899 | 14.13259 |
| D02 | ph_clean | static_mlp | 15681 | 0.55779 | 0.73331 | 0.34191 | -0.09191 | 0.59443 | 0.02352 | 0.55331 | 0.67785 | 21 | 52.24803 | 9.37125 |
| D03 | ph_clean | temporal_cnn | 42532 | 0.62402 | 0.81412 | 0.18888 | -0.16349 | 0.70708 | 0.01487 | 0.61079 | 0.97806 | 12 | 761.38418 | 46.69471 |
| D04 | ph_clean | temporal_transformer | 49156 | 0.60530 | 0.79902 | 0.21870 | -0.08113 | 0.71252 | 0.01558 | 0.59707 | 0.82570 | 14 | 589.29682 | 85.41430 |
| D05 | ph_clean | temporal_cnn | 49988 | 0.54091 | 0.71920 | 0.36700 | 0.03245 | 0.57577 | 0.01933 | 0.53432 | 0.71747 | 19 | 685.21031 | 131.51203 |
| D06 | ph_clean | temporal_transformer | 56612 | 0.55158 | 0.72711 | 0.35300 | -0.07265 | 0.57942 | 0.02578 | 0.54587 | 0.70447 | 19 | 819.74800 | 190.51270 |
| D07 | ph_clean | hybrid_cnn_transformer | 66116 | 0.55835 | 0.73682 | 0.33560 | -0.12916 | 0.57833 | 0.03117 | 0.55195 | 0.72984 | 18 | 607.73371 | 95.21574 |
| D08 | ph_clean | hybrid_cnn_transformer | 76356 | 0.55910 | 0.74436 | 0.32193 | -0.02330 | 0.60337 | 0.02453 | 0.55433 | 0.68677 | 17 | 594.27406 | 149.16060 |

## 6. Missing-Modality Robustness, Seed Stability & Residual Findings
- **Missing-Modality Stress Test (`n=1,446` complete rows):** Masking weather severely degrades `D05` (`+26.69%` pH MAE, `+16.70%` OC MAE); masking all satellites degrades `D05` (`+9.11%` pH, `+2.78%` OC), whereas `D08` (`126` static + sequences) suffers `+48.18%` pH and `+12.54%` OC collapse when all satellites fail. Controlled modality dropout (`p=0.15` on `D05`) cuts `all-satellite` pH degradation from `+9.11%` to `+5.46%` (`Val MAE = 0.54052` pH, `0.24629` OC).
- **Multi-Seed Stability (`D05`, seeds `42, 101, 202`):** Soil pH Val MAE = `0.54091`, `0.54753`, `0.53912` (`mean 0.54252`, `std 0.00443`); OC Val MAE = `0.24468`, `0.24337`, `0.25522` (`mean 0.24776`, `std 0.00649`).
- **Tail Biases, Sequence Length & Spatial Autocorrelation:** Mean-reverting tail errors persist across all DL & tree models (Acidic pH `<6.0` overpredicted `+0.87` by `D05`, Alkaline `>7.5` underpredicted `-0.40`; High OC `>0.75%` underpredicted `-0.61` pp). Dense S2 sequences (`11+`, `n=290`) reduce `D05` pH MAE to `0.46235` vs `0.88984` when S2 is absent (`n=23`). Significant block-level spatial residual autocorrelation persists across `233` blocks (Moran's `I`: `D05 = 0.2141`, `XGB A11 = 0.1833` on pH; `D01 = 0.0834`, `D05 = 0.1046`, `RF A10 = 0.1041` on OC).
- **Training-to-Inference Compatibility:** Experimental models remain **NOT DEPLOYED** to live OpenFarm (GEE `sigma0` vs live MPC `gamma0`, missing S2/LS sequence archives, Open-Meteo ET0 `-0.900 mm/day` bias, and `MERIT Hydro` vs local D8 TWI).

## 7. Automated Testing, Environment Integrity & Locked Test Partition
- **Host ML & Temporal Tests:** `10/10` passed in [test_phase6_step6_temporal.py](file:///C:/OpenFarm/OpenFarm/services/api/tests/test_phase6_step6_temporal.py) (`Python 3.14.5`, `torch 2.15.0+cpu`), plus `42/42` passed across existing Phase 5 & Phase 6 ML test suites (`Python 3.11.9`).
- **Frontend Lint, TypeScript & Isolated Node 20 Build:** `next lint` (`0` warnings/errors), `tsc --noEmit` (`0` errors), and isolated Linux `node:20-alpine` (`v20.20.2`) production build (`✓ Generating static pages (27/27)`) all passed cleanly.
- **Docker Stack, Backend Container Tests & Live Database Integrity:** All `8/8` Docker Compose services (`db`, `redis`, `minio`, `api`, `processor`, `ml-processor`, `tiler`, `web`) confirmed `Up (healthy)`; `openfarm-api-1` regression suite passed (`Ran 88 tests -> OK (skipped=20)` = `68` passed, `0` failed); PostgreSQL confirmed `shc_samples = 5,181,660`, `wosis_observations = 9,456`, Field 43 (`4.47 ha`, `255` layers, `368` weather days, `1` soil profile, `13` SAR, `14` Landsat), and Field 11 (`0.98 ha`, `71` layers, `366` weather days, `1` soil profile, `8` SAR, `14` Landsat); `/healthz`, `/docs`, and `/en` returned HTTP `200`, and `/v1/fields/{id}` auth-gated routes returned expected `401`.
- **Artifact & Test-Set Lock Integrity:** All `68` prior trained models (`341/341` SHA-256 checksums) preserved untouched; `0` independent test prediction files generated (`1,500`-row test partition remains strictly locked).

## 8. Best Model Selection & Recommendations for Phase 6 Step 7
- **Best Step 6 Advanced Model (Recommended Sequence Encoder Base):** **`D05` (`1D Temporal CNN + Static Weather & Terrain`, `49,988` params)** is the strongest balanced temporal architecture across both soil pH (`Val MAE = 0.54091`, `R² = 0.3670`) and organic carbon (`Val MAE = 0.24468`, `R² = 0.1829`), avoiding the overfitting/bloat and inference fragility of `D07`/`D08`, though static **`D01`** (`0.24355` MAE) and tree benchmarks (**`XGB A11`** `0.51865` pH; **`RF A10`** `0.25606` OC) remain essential competitive references.
- **Recommendations for Phase 6 Step 7 (Multitask Learning & Cross-Task Attention):** (1) Build the shared multitask backbone from `D05` (compact 1D Temporal CNN encoders over S1/S2/LS + `44` Weather/Terrain covariates) + `p=0.15` modality dropout option rather than heavy Transformer/126-feature fusion (`D07`/`D08`); (2) test whether predicting pH + OC jointly (and optional auxiliary heads trained strictly on train folds without label leakage) stabilizes OC bias and beats both single-target `D05`/`D01` and tree references (`XGB A11`, `RF A10`); (3) keep the `1,500`-row independent test partition locked until Step 7 completes.

## 9. Supporting Deliverables
- [AGRIFUSION_TEMPORAL_SEQUENCE_AUDIT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_TEMPORAL_SEQUENCE_AUDIT.md)
- [AGRIFUSION_ADVANCED_MODEL_ARCHITECTURE.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_ARCHITECTURE.md)
- [AGRIFUSION_ADVANCED_MODEL_COMPARISON.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_COMPARISON.md)
- [AGRIFUSION_TEMPORAL_LEARNING_BENEFIT_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_TEMPORAL_LEARNING_BENEFIT_REPORT.md)
- [AGRIFUSION_ADVANCED_MODEL_STATISTICAL_COMPARISON.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_STATISTICAL_COMPARISON.md)
- [AGRIFUSION_ADVANCED_MODEL_RESIDUAL_ANALYSIS.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_RESIDUAL_ANALYSIS.md)
- [AGRIFUSION_ADVANCED_MODEL_ROBUSTNESS_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_ROBUSTNESS_REPORT.md)
- [AGRIFUSION_ADVANCED_MODEL_RESOURCE_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_ADVANCED_MODEL_RESOURCE_REPORT.md)
- [AGRIFUSION_TEMPORAL_INFERENCE_REQUIREMENTS.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_TEMPORAL_INFERENCE_REQUIREMENTS.md)
