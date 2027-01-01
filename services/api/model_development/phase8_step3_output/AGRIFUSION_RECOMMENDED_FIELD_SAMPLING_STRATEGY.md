# Provisional Recommended Field Sampling Strategy (Unvalidated Without Ground Truth)

Full comparison matrix: `AGRIFUSION_SPATIAL_RELIABILITY_MATRIX.csv`. Diagram: `diagrams/diag_01_recommended_spatial_extraction_arch.{png,svg}`.

| Field Archetype | Provisional Engineering Strategy | Critical Safeguard |
|---|---|---|
| Small fields (e.g., ~<1.5 ha, provisional) | **Method B (max-interior / polylabel point)** | Flag `INSUFFICIENT_NATIVE_PIXEL_SUPPORT` if `<1.5` native Landsat TIRS pixels; warn `<45 m` terrain buffer |
| Medium fields (provisional) | **Method B** + optional **clearanced Method C** (`k=3–5`) | **Require secondary point clearance >= buffer radius** (prevents the `0.41 m` edge leakage observed on naive `Method E`!) |
| Large regular fields (provisional) | **Clearanced Method C / E (`k=5–9`)** | Fetch `11.1 km` ERA5-Land weather **once per field**, not `k` times |
| Narrow fields (`max_interior_clearance < 20 m`) | **Method B only** + `FIELD_TOO_NARROW` flag | Warn `BOUNDARY_CONTAMINATION_RISK`; do NOT silently clip buffer |
| Irregular / holed polygons | **Polylabel-seeded Method B/E** | **Never trust geometric centroid (`Method A`)** — exited `5/10` synthetic shapes and sat `1.67 m` from edge on Field 43 |
| Incomplete satellite coverage | Emit explicit `missing_modality` category | Never zero-fill or silently swap live PC/Element84 features |

**Scientific Caution:** Two fields (`Field 11` and `Field 43`) **cannot** establish universal field-size thresholds or prove predictive superiority. Prospective field-level soil sampling is mandatory before operational claims.
