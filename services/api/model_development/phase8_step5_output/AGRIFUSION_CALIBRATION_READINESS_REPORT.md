# Conformal Calibration Readiness Report (Gate 10 Strictly `BLOCKED`)

## 1. Real Calibration Status
- **Status:** **`CALIBRATION_UNAVAILABLE_BLOCKED`**
- **Gate 10:** **`BLOCKED`**
- **Reasons:**
  1. Phase 6 retrospective test set (`n=1,500`) was exposed on `2026-12-17`.
  2. Phase 7 confirmatory cohort (`n=948`, `59` blocks) is permanently evaluated and MUST NOT be repurposed.
  3. Zero prospective independent field-level laboratory dataset exists yet.

## 2. Synthetic Software Framework Verification (`SYNTHETIC_FRAMEWORK_TEST_ONLY`)
*(Verifies code correctness ONLY — `real_data_used = False`!)*
- Split conformal (`alpha=0.10`, `n_cal=400`, `n_eval=400`): `q90 = 0.8021`, empirical coverage = **`0.9`** (gap `0.0`).
- Block-exchangeable conservative conformal (`40` blocks × `10`): `q90 = 0.9197`, empirical coverage = **`0.9325`** (gap `0.0325`).

## 3. Prospective Sample-Size Power Table (`90%` Nominal Coverage, `5` Samples/Block)
| Target Cov | Precision | Assumed ICC | IID `n` | Design Effect | **Clustered `n`** | **Independent Blocks** |
|---:|---:|---:|---:|---:|---:|---:|
| `0.9` | `±0.03` | `0.05` | `385.0` | `1.2` | **`462.0`** | **`93.0`** |
| `0.9` | `±0.03` | `0.15` | `385.0` | `1.6` | **`616.0`** | **`124.0`** |
| `0.9` | `±0.03` | `0.3` | `385.0` | `2.2` | **`848.0`** | **`170.0`** |
| `0.9` | `±0.05` | `0.05` | `139.0` | `1.2` | **`167.0`** | **`34.0`** |
| `0.9` | `±0.05` | `0.15` | `139.0` | `1.6` | **`223.0`** | **`45.0`** |
| `0.9` | `±0.05` | `0.3` | `139.0` | `2.2` | **`306.0`** | **`62.0`** |

*(See full grid across 80% / 90% / 95% coverage in `AGRIFUSION_CALIBRATION_POWER_TABLE.csv`.)*
