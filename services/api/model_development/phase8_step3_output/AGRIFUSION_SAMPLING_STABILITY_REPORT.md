# Sampling Density & Geometric Stability Report

**Scope Clarification:** Because fresh field-specific GEE extraction for Field 11 and Field 43 is **`WAITING_FOR_AUTHORIZATION`**, this report documents **measured geometric sampling stability** (`k ∈ {1,3,5,9,16,25}`, `min_spacing = 20 m`) rather than fabricated spectral-feature stability curves. Full CSV: `AGRIFUSION_SPATIAL_SAMPLING_COMPARISON.csv`, `AGRIFUSION_BUFFER_CONTAINMENT_ANALYSIS.csv`.

## Buffer Containment Snapshot (Unclipped Original Research Buffers)
| Field | Strategy | S1/S2 (20 m) Inside % (`Full`) | LS (30 m) Inside % (`Full`) | Terrain (45 m) Inside % (`Full`) |
|---|---|---:|---:|---:|
| `Field_11_populated` | `A_centroid` | `95.30%` (`0/1`) | `96.28%` (`0/1`) | `87.54%` (`0/1`) |
| `Field_11_populated` | **`B_max_interior_point`** | **`100.00%` (`1/1`)** | `99.61%` (`0/1`) | `75.68%` (`0/1`) |
| `Field_11_populated` | `C_distributed_k5` | `54.50%` (`1/5`) | `53.91%` (`0/5`) | `47.36%` (`0/5`) |
| `Field_43_populated` | `A_centroid` | `80.32%` (`0/1`) | `82.43%` (`0/1`) | `84.30%` (`0/1`) |
| `Field_43_populated` | **`B_max_interior_point`** | **`100.00%` (`1/1`)** | **`100.00%` (`1/1`)** | **`100.00%` (`1/1`)** |
| `Field_43_populated` | `C_distributed_k5` | `58.51%` (`1/5`) | `54.31%` (`1/5`) | `49.45%` (`1/5`) |
| `Field_43_populated` | `E_hybrid_adaptive` (`k=3`) | `57.24%` (`1/3`) | `55.03%` (`1/3`) | `51.20%` (`1/3`) |

- **Convergence & Ground-Truth Disclaimer:** Increasing `k` increases spatial coverage but pushes secondary points closer to boundaries/holes (see `charts/fig_07_sampling_density_vs_clearance.png`). **No conclusion about soil prediction accuracy** can be drawn without independent field-level ground truth.
