# AgriFusion — Final Multitask Architecture Report (`M03` vs `M05`)

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`
- **Implementation Source:** `services/api/model_development/multitask_models.py` (`MultitaskSoilRegressor`, `BidirectionalCrossTaskAttention`) and `temporal_models.py` (`SensorSequenceEncoder`, `MaskedTemporalConvBlock`, `MaskAwarePooling`).
- **Architecture Fact:** Both `M03` and `M05` use **1D temporal sequence CNNs (`Conv1d`, kernel size 3)** over irregular pre-sampling satellite observation dates — **NOT 2D spatial satellite image CNNs**.

## 1. Structural & Resource Comparison

| Attribute | `M03` (`S7_M03`) | `M05` (`S7_M05`) |
| --- | --- | --- |
| Backbone | Shared 1D Temporal CNN + Static MLP | Shared 1D Temporal CNN + Static MLP |
| Sequence Inputs | S1 (`vv_db, vh_db, rvi`, 45d), S2 (`ndvi, ndmi, bsi`, 45d), LS (`lst_c, ndvi`, 60d) | Identical |
| Static Input | 44 raw Wx+Ter + 4 missing indicators = `48` | Identical |
| Shared Fusion Dim | `64` (`LayerNorm + GELU + Dropout 0.15`) | Identical |
| Cross-Task Attention | **OFF** (separate towers `64 -> 32 -> 32`) | **ON** (bidirectional, `K=4` latent tokens/task, `d=32`, 4 heads, towers `96 -> 32`) |
| Modality Dropout (training only) | `0.0` | `0.15` (S1/S2/LS streams) |
| Trainable Parameters | **`54,405`** | **`88,709`** (`+34,304` / `+63.05%`) |
| Model Artifact Size | **`262.5 KB`** (`268,841` bytes) | **`405.5 KB`** (`415,261` bytes) |
| Recorded CPU Batch Runtime (`n=948`) | **`150.21 ms`** (`158.44 µs`/record) | **`106.94 ms`** (`112.81 µs`/record) |
| Formal Step 8 Role | Recommended Unified Multitask Research Model | Recommended Missing-Modality Fallback Multitask Model |

## 2. Separate Physical-Head Confirmatory Results (`Cohort_A, n=948`)
- **`S7_M03` — Soil pH:** MAE `0.618444`, RMSE `0.795965`, R² `0.452730`, Bias `-0.051860`, Eq-Blk MAE `0.770252`.
- **`S7_M03` — Organic Carbon:** MAE `0.302750`, RMSE **`0.524030`**, R² **`0.219204`**, Bias `-0.077828`, Eq-Blk MAE **`0.328902`**.
- **`S7_M05` — Soil pH:** MAE `0.552206`, RMSE `0.718849`, R² `0.553637`, Bias `-0.126301`, Eq-Blk MAE `0.757910`.
- **`S7_M05` — Organic Carbon:** MAE **`0.294027`**, RMSE `0.542173`, R² `0.164203`, Bias `-0.058823`, Eq-Blk MAE `0.334727`.
- **Missing-Modality Land Sites (`n=27`, 5 blocks, exploratory):** `S7_M05` pH MAE `0.728680` vs `S7_M03` `0.829014` (`S6_D05_moddrop15_ph_clean` `0.725869`); OC `S7_M05` `0.206755` vs `S7_M03` `0.192425`.

## 3. Attribution & Speed Caveats
- Differences between `M05` and `M03` (`S2a` pH `p_holm = 0.688331`; `S2b` OC `p_holm = 0.765823`) reflect the **combined package** of bidirectional cross-task attention + modality dropout `p=0.15` + `+34,304` extra parameters — they **must not** be attributed solely to cross-task attention.
- Cross-task attention operates **strictly over learned latent tokens derived from approved input features**, never ground-truth targets across heads.
- Single-run local CPU timings (`150.21 ms` vs `106.94 ms`) do **not** establish universal inference speed superiority.
- Diagrams: [arch01_multitask_m03_temporal_cnn.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase7_step6_output/diagrams/arch01_multitask_m03_temporal_cnn.png), [arch02_multitask_m05_cross_attn_moddrop.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase7_step6_output/diagrams/arch02_multitask_m05_cross_attn_moddrop.png), [arch03_agrifusion_system_pipeline.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase7_step6_output/diagrams/arch03_agrifusion_system_pipeline.png).
