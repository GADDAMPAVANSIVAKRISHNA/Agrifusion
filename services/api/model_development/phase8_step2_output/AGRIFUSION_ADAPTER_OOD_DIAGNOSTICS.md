# Out-of-Distribution (OOD) Diagnostics Report

Module: `agrifusion_feature_adapter/ood_diagnostics.py`. Envelope file: `logs/ood_train_envelope_v1.json`.

- **Reference Split:** Strictly `primary_split == 'train'` (`n=7000`). Runtime guard rejects any non-train split. Zero confirmatory labels accessed.
- **Validation Screening (Target-Free, `n=1500`):**
  - Any OOD flag: **`151/1500` (`10.07%`)**
  - Median `max |z|`: `2.627`, p95 `max |z|`: `6.142`
- **Threshold Status:** **`provisional_dev_derived_not_calibrated_confidence`**. `calibrated_confidence_pct` is always `None` (never fabricated).

| OOD Flag | Validation Rows Flagged |
|---|---:|
| `EXCESSIVE_MISSINGNESS` | `3` |
| `EXTREME_Z_GT_5` | `137` |
| `OUTSIDE_TRAIN_ENVELOPE` | `22` |
