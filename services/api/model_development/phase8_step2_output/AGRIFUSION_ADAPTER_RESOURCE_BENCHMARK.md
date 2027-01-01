# Adapter-Only Resource Benchmark

**Zero predictive model weights loaded.** Benchmarks measure adapter-only processing overhead.

| Workload | Runtime | Wall Time | Peak / End RSS | Delta RSS |
|---|---|---:|---:|---:|
| CLI contract load (`verify-schema` / `benchmark-resources`) | Py3.14 | `45.9 ms` | `0.49 MiB` tracemalloc peak | — |
| Offline `n=160` recon (wx raw + sat/ter + seq + 5 Py3.14 preps) | Py3.14 | `10.965 s` (`5.556 s` recon, `0.129 s` seq, `0.59 s` prep) | `574.29 MiB` | `+237.31 MiB` |
| Tabular `n=48` × `3` preprocessors | Py3.11 | `0.896 s` | `176.59 MiB` | `+14.77 MiB` |
| Fresh GEE Pilot (`n=5`, `2` RPCs) | Py3.14 + GEE | `24.475 s` (SAT `11.425 s`, WX `3.692 s`) | `137.39 MiB` | `+45.44 MiB` |
| Fresh GEE Expand (`n=15`, `2` RPCs) | Py3.14 + GEE | `34.127 s` (SAT `17.897 s`, WX `5.813 s`) | `140.63 MiB` | `+48.94 MiB` |

- **Existing Read-Only Research Caches:** ERA5 `339.25 MiB`, SAT+DEM `90.44 MiB`, Open-Meteo `34.21 MiB`.
- **Fresh Dev Adapter Cache (`n=20`):** `0.961 MiB`.
- **1.5 GiB Budget Assessment:** Feature processing alone fits well within `1,536 MiB` (max observed adapter-only RSS **`574.3 MiB`**). However, **this does NOT verify `1.5 GiB` is sufficient for full model serving** (adding `torch`, `xgboost`, `sklearn`, and loaded model artifacts must be benchmarked in a later worker step).
