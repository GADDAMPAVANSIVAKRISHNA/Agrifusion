# AgriFusion Confirmatory Spatial Isolation & Distance Buffer Audit

- **Metric Projection:** `EPSG:7755` (`WGS 84 / India NSF LCC`, conformal 2SP; NOT equal-area — used consistently with Phase 5–6 blocking).
- **Block Overlap Verification (`Final n=948`):**
  - Shared `50 km` `EPSG:7755` blocks vs `train`/`validation`/`retrospective test`: **`0`** (`59` disjoint confirmatory blocks vs `1,156` Phase 5–6 blocks).
  - Shared `25 km` `EPSG:7755` blocks vs Phase 5–6: **`0`** (`80` disjoint `25 km` blocks).
  - Shared `0.1°` ERA5-Land rounded weather grid cells vs Phase 5–6: **`0`** (enforced strictly because ERA5-Land climate covariates drive the majority of soil pH/OC predictive signal).
  - Shared `100 km` parent grid cells: `799` / `948` sites share a coarse `100 km` cell edge with Phase 5–6 (expected since Phase 5–6 `1,156` blocks cover almost all agricultural districts across India, leaving `73` disjoint `50 km` cells).

## 1. Geodesic Nearest-Neighbor Distance to Nearest Phase 5-6 Observation (`10,000` Research Points)

| Pool Stage | n | Min (km) | P01 (km) | P05 (km) | P10 (km) | P25 (km) | Median (km) | P75 (km) | P90 (km) | P95 (km) | P99 (km) | Max (km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strict Before Buffer (`1,881`)** | 1,881 | 0.49 | 3.821 | 7.932 | 10.359 | 16.029 | 22.862 | 41.475 | 50.196 | 58.794 | 270.814 | 402.392 |
| **Final Confirmatory (`948`)** | **948** | **10.015** | **10.135** | **11.025** | **12.161** | **16.039** | **22.656** | **29.981** | **53.918** | **259.013** | **402.034** | **402.392** |

## 2. Distance Threshold Audit (`Strict 1,881 Pool` Prior to Deduplication)

| Threshold (km) | < Threshold Rows | < Threshold Locs | < Threshold Blocks | >= Threshold Rows | >= Threshold Locs | >= Threshold Blocks | >= Threshold States |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 1 | 1 | 1 | 1880 | 1090 | 66 | 20 |
| 5 | 32 | 25 | 8 | 1849 | 1066 | 62 | 20 |
| 10 | 161 | 135 | 17 | 1720 | 956 | 59 | 20 |
| 25 | 1060 | 769 | 33 | 821 | 322 | 42 | 14 |
| 50 | 1542 | 964 | 45 | 339 | 127 | 25 | 10 |

### Scientific Justification for Pre-Registered `>= 10.0 km` Buffer + Disjoint `0.1°` ERA5-Land Cell
Without a distance buffer, **`1`** strict site lies just **`0.490 km`** (`490 m`) across a `50 km` grid boundary from a Phase 5–6 point, `32` rows lie `< 5 km`, and `58` unique locations fall inside the **exact same `0.1°` (`~11.1 km`) ERA5-Land weather cell** as a training sample. Applying the performance-blind rule **`nn_geodesic_km >= 10.0` AND `era5_cell_overlap == False`** eliminates all `58` overlapping weather-cell points and `161` boundary straddlers while retaining **`948`** unique sites across **`59`** blocks and all **`20`** states (`>= 59` clusters preserves paired spatial block-bootstrap validity).
