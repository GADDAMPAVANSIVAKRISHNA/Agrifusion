# Agricultural Field Geometry Audit (Read-Only, Projected UTM `EPSG:32644`)

All geometries retrieved read-only from PostgreSQL `public.fields` (`SRID 4326`) and projected to local metric `EPSG:32644` (WGS 84 / UTM Zone 44N) for physical distances/areas. Raw WGS84 coordinates are kept strictly in `cache_private/`.

| Metric | `Field_11_populated` | `Field_11_empty_dup` *(excl. dup)* | `Field_43_populated` |
|---|---:|---:|---:|
| Geometry Type / Parts | `MultiPolygon` (`1`) | `MultiPolygon` (`1`) | `MultiPolygon` (`1`) |
| Valid / Self-Intersections | `True` / `False` | `True` / `False` | `True` / `False` |
| Interior Holes | **`2`** | `0` | **`5`** |
| Vertices (excl. closing) / Dups | `16` / `0` | `5` / `0` | `34` / `0` |
| Area UTM / PostGIS (ha) | **`0.977875`** / `0.977821` | `0.440647` / `0.440624` | **`4.47293`** / `4.472711` |
| Area UTM vs PostGIS diff | `0.00553%` | `0.00533%` | `0.0049%` |
| Perimeter UTM / PostGIS (m) | `541.662` / `541.647` | `257.79` / `257.783` | `1817.39` / `1817.345` |
| MRR Max Length × Width (m) | `135.916` × `107.673` | `84.92` × `66.087` | `316.979` × `301.647` |
| Effective Width `2A/P` (m) | `36.106` | `34.187` | `49.224` |
| Compactness (Polsby-Popper) | **`0.4188`** | `0.8332` | **`0.1702`** |
| Convex Hull Solidity | `0.8351` | `1.0` | `0.6243` |
| Centroid Inside / Dist to Edge | `True` / **`10.495 m`** | `True` / `30.768 m` | `True` / **`1.665 m`** |
| Shapely `representative_point()` clr | `5.998 m` | `28.949 m` | `24.735 m` |
| Max-Interior Point Clearance (m) | **`29.336 m`** | `31.474 m` | **`53.978 m`** |
| Full Buffer Fit: 20m / 30m / 45m | `True` / `False` / `False` | `True` / `True` / `False` | `True` / `True` / `True` |

- Previously reported approximate figures (`Field 11 ~0.9778 ha`, `Field 43 ~4.4727 ha`, `compactness ~0.170`) are **independently verified** (`0.977821 ha` / `4.472711 ha` / `0.1702`), AND this audit exposes a critical previously undocumented property: **`Field 11` has `2` interior holes and `Field 43` has `5` interior holes** (likely trees/bunds/structures excluded during boundary detection), placing Field 43's centroid only `1.665 m` from an edge!
- Normalized local figures: `charts/fig_01_field11_normalized_geometry.png`, `charts/fig_02_field43_normalized_geometry.png`.
