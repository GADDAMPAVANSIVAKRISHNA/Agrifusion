# Five Isolated Spatial Sampling Methods & Synthetic Robustness Suite

Package: `agrifusion_spatial_validation/sampling_methods.py`. Contract: `AGRIFUSION_SPATIAL_SAMPLING_CONTRACT.json`.

- **Method A (Geometric Centroid):** Rejected as interior location when outside polygon or inside a hole. Failed on **`5/10`** synthetic shapes and landed `1.665 m` from an edge on `Field_43_populated`.
- **Method B (Representative / Max-Interior Point):** Evaluates Shapely `representative_point()` vs high-resolution max-inscribed-circle (`polylabel`) point. Always strictly inside (excluding holes) and maximizes buffer containment (`100%` on Field 43 across all 4 buffers; `100%` S1/S2 on Field 11).
- **Method C (Distributed Interior Sampling, `k ∈ {1,3,5,9,16,25}`, `min_spacing=20 m`):** Deterministic farthest-point sampling strictly inside polygon minus holes; stops honestly when spacing prevents reaching `k`.
- **Method D (Whole-Field Polygon Aggregation):** Not interchangeable with point-based nonlinear indices (`mean(NDVI(b)) ≠ NDVI(mean(b))`). Synthetic Jensen's inequality illustration: `mean(NDVI) = 0.446078` vs `NDVI(mean bands) = 0.553191` (`|Δ| = 0.107113`).
- **Method E (Hybrid Adaptive, Rule-Based — NO Predictions):** Selected `k=1` on `Field_11_populated` (`100%` S1/S2) and `k=3` on `Field_43_populated` (`57.24%` S1/S2 mean because secondary points lacked a clearance floor — documented honestly!).

## Synthetic Geometry Robustness Results (`10` Local Shapes — Never Sent Externally)
| Synthetic Fixture | Raw Valid | Copy Repaired | Centroid Inside | Max-Int Clr | C(`k=5`) | Hybrid `k` |
|---|---:|---:|---:|---:|---:|---:|
| `SYN_01_small_square` | `True` | `False` | `True` | `40.00 m` | `5/5` | `3` |
| `SYN_02_large_rectangle` | `True` | `False` | `True` | `125.00 m` | `5/5` | `9` |
| `SYN_03_highly_elongated` | `True` | `False` | `True` | `20.00 m` | `5/5` | `3` |
| `SYN_04_concave_u` | `True` | `False` | `False` | `46.61 m` | `5/5` | `5` |
| `SYN_05_l_shaped` | `True` | `False` | `False` | `35.14 m` | `5/5` | `5` |
| `SYN_06_polygon_with_hole` | `True` | `False` | `False` | `41.00 m` | `5/5` | `5` |
| `SYN_07_multipolygon_gap` | `True` | `False` | `False` | `50.00 m` | `5/5` | `5` |
| `SYN_08_narrow_strip` | `True` | `False` | `True` | `10.00 m` | `5/5` | `3` |
| `SYN_09_very_small_parcel` | `True` | `False` | `True` | `15.00 m` | `5/5` | `1` |
| `SYN_10_invalid_self_intersect` | `False` | `True` | `False` | `20.71 m` | `5/5` | `1` |
