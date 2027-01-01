# AgriFusion Phase 6 Step 6 — Advanced Temporal Model Architecture Specification

## 1. Scientific Scope & Explicit Disclaimers
- **Targets Modeled:** Single-target regression trained independently for **soil pH (`ph_clean`, pH units)** and **soil organic carbon (`oc_pct_clean`, percentage points)**. No multitask heads or cross-task attention are included in Step 6.
- **No Spatial 2D Patches / No Spatial 2D CNN:** `spatial_image_patches_available = 0 / 8,500`. All temporal encoders (`D03`–`D08`) operate strictly over 1D irregular time-ordered satellite acquisition sequences at each soil sampling location (`20 m` S1/S2 point buffer, `30 m` Landsat point buffer) fused with static DEM/MERIT terrain and ERA5-Land weather windows.
- **Satellite-Only Isolation (`D03`, `D04`):** Strictly exclude all `34` ERA5-Land weather features and weather-gated `ls_lst_c_usable`. Landsat sequence `lst_c` observations are screened via a self-contained physical floor (`lst_c < -5.0 C`) without querying weather covariates.

## 2. Experiment Matrix (`D01`–`D08`)

| ID | Name | Family | Temporal Sequence Encoders | Static Input Branch | Raw Static Cols | Uses Weather |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `D01` | Static weather + terrain MLP | `static_mlp` | None | `weather + terrain` | 44 | Yes |
| `D02` | Full tabular feature MLP | `static_mlp` | None | All 5 modalities | 126 | Yes |
| `D03` | Satellite seq-only 1D Temporal CNN | `temporal_cnn` | S1 (`3ch`), S2 (`3ch`), LS (`2ch`) | None | 0 | No |
| `D04` | Satellite seq-only Temporal Transformer | `temporal_transformer` | S1 (`3ch`), S2 (`3ch`), LS (`2ch`) | None | 0 | No |
| `D05` | Temporal CNN + static weather & terrain | `temporal_cnn` | S1, S2, LS | `weather + terrain` | 44 | Yes |
| `D06` | Temporal Transformer + static weather & terrain | `temporal_transformer` | S1, S2, LS | `weather + terrain` | 44 | Yes |
| `D07` | Hybrid Temporal CNN-Transformer + static weather & terrain | `hybrid_cnn_transformer` | S1, S2, LS | `weather + terrain` | 44 | Yes |
| `D08` | Hybrid Temporal CNN-Transformer + full static covariates | `hybrid_cnn_transformer` | S1, S2, LS | All 5 modalities | 126 | Yes |

## 3. Core Architectural Components
1. **Per-Timestep Input Vector (`2*C + 1` dims per sensor):** Normalized sensor channels (z-scored strictly on training-fold `channel_mask == 1` valid observations), binary channel availability mask `[1/0]` (handling missing `lst_c` while preserving optical `ndvi`), and normalized relative acquisition age `time_offset_days / lookback_days` (`45d` S1/S2, `60d` Landsat).
2. **Continuous Time Encoding (`ContinuousTimeEncoding`):** Sinusoidal Fourier features across 4 octaves (`2^k * pi * t_rel`) plus 2-layer GELU MLP projected to `d_model = 32` and masked by `pad_mask`. Encodes actual irregular timestamps (`0..60d` before `sample_date`) rather than assuming an equal-spaced daily grid.
3. **Mask-Aware 1D Temporal Convolution (`MaskedTemporalConvBlock`):** `Conv1d(32, 32, kernel_size=3, padding=1)` operating over chronologically ordered observations (`oldest -> newest`), strictly zeroing padded steps before and after convolution + LayerNorm residual connection (`2` blocks in `D03`/`D05`, `1` block before Transformer attention in `D07`/`D08`).
4. **Safe Irregular-Time Self-Attention (`TransformerEncoder`):** Compact 1-layer Transformer encoder (`d_model=32, nhead=4, dim_feedforward=64, dropout=0.10, activation='gelu'`), reduced from 2 layers after the pre-validation CPU benchmark (`20.6s/ep -> 11.0s/ep`) and sequence audit (`median lengths 4/7/6`). Completely empty modality batches (`pad_mask` all False) unmask index `0` solely through `src_key_padding_mask` to prevent `NaN` in softmax, then zero output before `MaskAwarePooling` substitutes a learned `missing_emb` via `avail_mask`.
5. **Mask-Aware Pooling (`MaskAwarePooling`):** Concatenates valid-step masked mean pooling and masked additive attention pooling -> `Linear(64, 32) + LayerNorm + GELU`, gated by `avail_mask` against `missing_emb`.
6. **Fusion Head:** Concatenates `[S1_emb (32), S1_avail (1), S2_emb (32), S2_avail (1), LS_emb (32), LS_avail (1), Optional Static MLP Emb (32)]` -> `Linear(., 64) -> LayerNorm -> GELU -> Dropout(0.15) -> Linear(64, 32) -> GELU -> Linear(32, 1)` linear scalar regression.
