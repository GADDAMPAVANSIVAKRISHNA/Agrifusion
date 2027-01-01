# Point-to-Polygon Geographical Compatibility & Validation Plan (Gate 7)

## 1. Inspected Live Field Geometries (Read-Only PostGIS, Zero GPS Exposed)
| Field | Area (ha) | Geometry | Vertices | Perimeter (m) | Compactness | S2 20 m Px Est | LS 30 m Px Est | LS TIRS 100 m Px Est | Valid |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Field 11` (populated) | `0.9778` | `ST_MultiPolygon` | `19` | `541.6` | `0.419` | `24.4` | `10.9` | **`0.98`** | `t` |
| `Field 11` (empty dup) | `0.4406` | `ST_MultiPolygon` | `6` | `257.8` | `0.833` | `11.0` | `4.9` | **`0.44`** | `t` |
| `Field 43` (populated) | `4.4727` | `ST_MultiPolygon` | `40` | `1817.3` | `0.170` | `111.8` | `49.7` | **`4.47`** | `t` |

*Note how elongated/irregular `Field 43` is (`compactness = 0.170`) and how `Field 11` contains `<1` native Landsat thermal pixel.*

## 2. Comparison of Five Candidate Spatial Extraction Strategies
| Approach | Training Support Match | Cost / Latency | Small/Irregular Field Risk | Recommendation |
| --- | --- | --- | --- | --- |
| **A. Field centroid extraction** | High (point) | Lowest | High (centroid can fall outside concave polygons like Field 43!) | Reject for irregular fields |
| **B. Representative interior point** | High (point) | Low | Medium (misses within-field variation) | Acceptable minimal baseline |
| **C. Multi-point interior grid (3–5 pts)** | High (point) | Medium (3–5×) | Low (captures spread & flags heterogeneity) | **Recommended for Phase 8 validation** |
| **D. Whole-field polygon zonal mean** | Low (smoothing shifts std/extremes) | Low | Medium (mixed edge pixels) | Compare vs C during validation |
| **E. Hybrid (interior grid + coverage/heterogeneity check)** | High | Medium | Lowest | **Recommended target production design** |

*Mandatory Gate 7 Rule:* Do **not** claim point-to-polygon compatibility from feature similarity alone — independent field-level composite soil samples are required.
