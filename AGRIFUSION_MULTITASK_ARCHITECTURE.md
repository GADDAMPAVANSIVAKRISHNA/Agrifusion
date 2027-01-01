# AgriFusion Phase 6 Step 7 — Shared Multitask Architecture Specification

## 1. Scientific Scope & Approved Inputs
- **Joint Targets Predicted Simultaneously:**
  1. Soil pH (`ph_clean`, pH units).
  2. Soil Organic Carbon (`oc_pct_clean`, percentage points).
- **Approved Feature Basis (`D05` Temporal Backbone):**
  - Genuine ragged satellite sequences (`S1`: `[vv_db, vh_db, rvi]`, cap `5`; `S2`: `[ndvi, ndmi, bsi]`, cap `32`; `Landsat`: `[lst_c, ndvi]`, cap `24`, with self-contained physical floor `lst_c < -5.0 C` masked per channel) + relative `time_offset_days` Fourier encoding + mask-aware pooling with empty-modality `missing_emb`.
  - `44` approved static ERA5-Land weather (`34`) and Copernicus DEM / MERIT terrain (`10`) predictors (`48` standardized numeric + OHE input dimensions fit inside each training fold only).
- **Strict Non-Overlap / No Unapproved Labels:** Nitrogen, phosphorus, potassium, micronutrients, EC, crop disease, SoilGrids estimates, coordinates, and `primary_split == 'test'` (`1,500` rows) are excluded. Zero spatial 2D patches fabricated.

## 2. Experiment Matrix (`M01`–`M05` + Parameter-Matched Control `M03_cap`)

| ID | Architecture | Backbone | Cross-Task Attn | Modality Dropout | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `M01` | Shared Static MLP Multitask | `Wx + Ter` MLP (`64 -> 32`) | No | `0.0` | Tests shared static multitask representation vs single-target `D01`. |
| `M02` | Static MLP + Cross-Task Attention | `Wx + Ter` MLP (`64 -> 32`) | Yes (`K=4, d=32, h=4`) | `0.0` | Isolates cross-task attention effect on static covariates vs `M01`. |
| `M03` | `D05` Temporal CNN Shared Multitask | `S1/S2/LS` 1D TCNN + `Wx+Ter` | No | `0.0` | Tests temporal shared fusion vs single-target `D05`. |
| `M03_cap` | `D05` Temporal CNN Shared Multitask (Param Control) | `S1/S2/LS` 1D TCNN + `Wx+Ter` | No (Wider `mid_d=206` towers) | `0.0` | Isolates pure parameter capacity (`~88.8k`) vs cross-task attention (`88.7k`) in `M04`. |
| `M04` | `D05` Temporal CNN + Cross-Task Attention | `S1/S2/LS` 1D TCNN + `Wx+Ter` | Yes (`K=4, d=32, h=4`) | `0.0` | Full Step 7 temporal multitask + bidirectional cross-task attention. |
| `M05` | `M04` + Controlled Modality Dropout | `S1/S2/LS` 1D TCNN + `Wx+Ter` | Yes (`K=4, d=32, h=4`) | `0.15` | Evaluates robustness under missing satellite branches vs `M04` and `D05_moddrop15`. |
