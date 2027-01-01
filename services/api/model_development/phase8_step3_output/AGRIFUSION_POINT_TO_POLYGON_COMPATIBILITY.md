# Point-to-Polygon Compatibility Assessment

- **Offline Geometry Audit:** **COMPLETED** (`Field_11_populated`, `Field_11_empty_dup`, `Field_43_populated`, plus `10` synthetic shapes).
- **Live DB Feature Heterogeneity (Exploratory Only):** **COMPLETED** (`AGRIFUSION_SPATIAL_FEATURE_HETEROGENEITY.csv`; explicitly incompatible with GEE research models because S1 uses PC RTC `gamma0` + Lee 3×3, Terrain uses Element84 D8 proxy, S2 omits raw bands, and `weather_daily` mixes IFS forecast depths).
- **Field-Specific Fresh Research Feature Extraction (Methods A–E):** **`WAITING_FOR_AUTHORIZATION`** — Field 11 and Field 43 coordinates/boundaries were **NOT** transmitted to GEE or any external provider.
- **Boundary Clipping Warning:** Original circular research buffers (`20/20/30/45 m`) are reported unclipped. Silently clipping a 20 m or 45 m buffer to fit a field hides neighbor contamination and alters spatial support relative to training.
- **Exact Authorization Needed to Complete Feature-Level Point-vs-Polygon:** Explicit owner confirmation permitting read-only GEE (`agrifusion-513805`) extraction for `Field_11_populated` and `Field_43_populated` interior sampling points (`<= 10` total points, `<= 4` RPCs) under non-commercial terms.
