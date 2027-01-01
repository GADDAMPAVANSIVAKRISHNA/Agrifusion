# AgriFusion Phase 6 Step 5 — Recommendations for Phase 6 Step 6 (Temporal DL Architectures)

## 1. Audited Temporal Sequence Inventory (`n=8,500` Dev Samples; Test Partition Untouched)

- **Sentinel-1 Sequences:** Available on `8422/8,500` (`99.08%`), length `min=0, median=4.0, mean=3.55, max=5`, `3` channels (`vv_db, vh_db, rvi`), median revisit `~12.0 days` (up to `45d` lookback).
- **Sentinel-2 Sequences:** Available on `8403/8,500` (`98.86%`), length `min=0, median=7.0, mean=8.66, p95=20.0, max=99`, `3` channels (`ndvi, ndmi, bsi`), median interval `~5.0 days` (`45d` lookback).
- **Landsat Sequences:** Available on `8413/8,500` (`98.98%`), length `min=0, median=6.0, mean=7.02, max=24`, `2` channels (`lst_c, ndvi` — apply Stage-4 negative-LST QA quarantine inside dataloader before feeding sequences!), median interval `~8.0 days` (`60d` lookback).
- **Static & Context Modalities:** Weather summary windows (`100%` available, tabular 5 trailing windows `7/14/30/60/90d`, no raw daily sequence saved in Parquet) and DEM/MERIT terrain (`100%` available, `10` static features).
- **Genuine Spatial 2D Image Patches:** **`0 / 8,500` (`0%` unavailable)**.

## 2. Empirical Guidance From Step 5 Ablation Findings
- **pH (`ph_clean`):** Best Single=`A04` (`0.5330`), Best Reduced=`A12` (`0.5193`), Full Fusion `A11`=`0.5186`.
- **Organic Carbon (`oc_pct_clean`):** XGBoost Best Single=`A04` (`0.2594`), Best Reduced=`A12` (`0.2568`), Full `A11`=`0.2576`; RF Best Reduced=`A10` (`0.2561`).

## 3. Architecture Recommendation for Phase 6 Step 6
1. **Feasible Models (`CPU-Compatible`):** Build **1D Temporal CNN** + **Irregular-Time Attention / Temporal Transformer** operating natively on ragged observation timestamps (`time_offset_days`), attention padding masks, and sensor availability masks (`s1_availability_mask`, `s2_availability_mask`, `ls_availability_mask`), fused with **late-fusion MLP branch for static Terrain (`10` features) + ERA5-Land multi-window climate (`34` features) + latest S2 spectral bands (`B2..B12` + red-edge)** (note that S2 sequence arrays only carry 3 indices `[ndvi, ndmi, bsi]`, so omitting the 10-band static snapshot loses red-edge/SWIR reflectance!).
2. **Modality Priority:** Prioritize **Weather + Terrain + Optical (`S2` + `Landsat`)** as core fusion branches, treating **Sentinel-1 sequences** explicitly as an optional masked/ablated branch (`[vv_db, vh_db, rvi]`) rather than expecting SAR alone to carry strong soil chemistry signal.
3. **Strict Architectural Guardrails:**
   - **NO synthetic 2D spatial patches:** Never reshape tabular vectors or repeat 1D vectors into fake `H×W` grids to label a model a 'spatial 2D CNN'.
   - **Preserve locked test set & spatial folds:** Tune Step 6 strictly on `7,000` train (`5` spatial CV folds) and evaluate only on `1,500` validation until final locked test evaluation.
   - **Apply LSTM/Transformer LST QA Mask:** Mask negative Landsat sequence `lst_c < 0 & |lst_c - wx_30d_temp_mean_c| > 25` cleanly inside training-fold normalization.
