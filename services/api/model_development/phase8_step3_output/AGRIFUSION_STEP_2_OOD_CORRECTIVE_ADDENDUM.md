# Corrective Addendum — Phase 8 Step 2 OOD Count Reporting

**Reason for Addendum:** The Phase 8 Step 2 final chat summary contained an unfinished drafting statement (`"Flagged 345? Wait—let's check exact count in report"`). Sealed Phase 8 Step 2 files were **NOT modified**; this addendum records the independently recomputed exact counts.

## 1. Exact Verified Counts (Recomputed Target-Free on `validation`, `n=1,500`)

| Metric | Exact Value |
|---|---:|
| Training reference rows (`primary_split == 'train'`) | **`7000`** |
| Validation rows screened (`primary_split == 'validation'`) | **`1500`** |
| **Validation rows flagged with ANY OOD flag** | **`151`** |
| **Exact flagged percentage (`151 / 1500`)** | **`10.07%`** |
| Rows with **multiple** simultaneous OOD flags | **`10`** |
| Previous chat estimate `345` | **INCORRECT (discarded)** |
| `parity_summary.json` matches recomputation? | **`True`** |
| `AGRIFUSION_ADAPTER_OOD_DIAGNOSTICS.md` matches recomputation? | **`True`** |
| Validation missing % (median / max) | `0.0%` / `61.9%` |
| Validation rows `>=50%` missing (`EXCESSIVE_MISSINGNESS`) | `3` |
| Max `|z|` (median / p95) | `2.627` / `6.142` |
| Features with `>=1` `|z|>5` or range exceedance | `70` of `126` |

## 2. Exact Flag Combinations & Multi-Flag Breakdown (`sum = 151`)
| Flag Combination | Rows |
|---|---:|
| `EXCESSIVE_MISSINGNESS` | `1` |
| `EXCESSIVE_MISSINGNESS+EXTREME_Z_GT_5+OUTSIDE_TRAIN_ENVELOPE` | `1` |
| `EXCESSIVE_MISSINGNESS+OUTSIDE_TRAIN_ENVELOPE` | `1` |
| `EXTREME_Z_GT_5` | `128` |
| `EXTREME_Z_GT_5+OUTSIDE_TRAIN_ENVELOPE` | `8` |
| `OUTSIDE_TRAIN_ENVELOPE` | `12` |

Individual flag totals: `EXTREME_Z_GT_5 = 137`, `OUTSIDE_TRAIN_ENVELOPE = 22`, `EXCESSIVE_MISSINGNESS = 3` (`137 + 22 + 3 = 162`; excess `11 = 8 + 1 + 2×1` across `10` multi-flag rows).

## 3. Per-Modality Rows With Value-Level OOD Flag (`|z|>5` or range/physical violation)
| Modality | Validation Rows Flagged |
|---|---:|
| `landsat` | `29` |
| `sentinel1` | `56` |
| `sentinel2` | `40` |
| `terrain` | `9` |
| `weather` | `27` |

## 4. Top 15 Triggering Features
| Feature | Modality | `|z|>5` Count | Outside Train Min/Max | Missing Count |
|---|---|---:|---:|---:|
| `s1_days_before_ref` | `sentinel1` | `39` | `0` | `27` |
| `s2_valid_pixel_pct` | `sentinel2` | `28` | `0` | `23` |
| `ls_valid_pixel_pct` | `landsat` | `16` | `0` | `17` |
| `wx_7d_precip_sum_mm` | `weather` | `10` | `0` | `0` |
| `ls_blue_mean` | `landsat` | `5` | `0` | `17` |
| `ls_green_mean` | `landsat` | `5` | `0` | `17` |
| `s1_vv_vh_ratio_linear` | `sentinel1` | `5` | `0` | `27` |
| `ter_elevation_m` | `terrain` | `5` | `0` | `0` |
| `wx_14d_precip_sum_mm` | `weather` | `5` | `0` | `0` |
| `ls_red_mean` | `landsat` | `4` | `0` | `17` |
| `s1_vh_db_std_45d` | `sentinel1` | `4` | `0` | `27` |
| `s1_vh_temporal_std_db` | `sentinel1` | `4` | `0` | `27` |
| `s2_b2_blue` | `sentinel2` | `4` | `0` | `23` |
| `s2_b3_green` | `sentinel2` | `4` | `0` | `23` |
| `s2_ci_rededge` | `sentinel2` | `4` | `0` | `23` |

## 5. Applied Thresholds, Missingness & Geographic Extrapolation Audit
- **Thresholds (`provisional_dev_derived_not_calibrated_confidence`):** `|z| > 5.0` vs train-only mean/SD (`n=7,000`), train-only min/max envelope, physical bounds (`contracts.py`), excessive missingness `>= 50.0%`.
- **Missing-Value Behavior:** Missing values are counted in `missing_count`/`missing_pct` and **skipped** from z-score/range comparisons (never imputed before OOD screening).
- **Geographic Extrapolation Disclosure:** The Step 2 offline runner passed a hardcoded `in_india_bbox=True` to `evaluate_ood_sample()`. Independent verification here checked actual validation coordinates against India bbox `[6.4–37.6°N, 68.0–97.6°E]` and confirmed **`0/1500` validation rows lie outside the bbox**. Therefore, reported counts (`151/1500`, `10.07%`) remain **exact and unaffected**; future runners should pass actual `validate_location()` flags instead of hardcoding `True`.
