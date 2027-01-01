# Controlled Fresh GEE Extraction Parity Report (Level 3)

- **GEE Project:** `agrifusion-513805` (existing authenticated non-commercial environment; zero billing enabled, zero credentials logged).
- **Budget Enforcement:** Hard cap `<= 20` unique authorized dev locations (disjoint from `n=160` cached fixtures; zero `test`, zero `confirmatory`, zero targets).
- **Stages Executed:**
  - **Pilot (`n=5`):** `sat_dem`=`1` RPC (`11.425 s`), `era5`=`1` RPC (`3.692 s`), total `24.475 s`, RSS `137.39 MiB`.
  - **Expand (`n=15`):** `sat_dem`=`1` RPC (`17.897 s`), `era5`=`1` RPC (`5.813 s`), total `34.127 s`, RSS `140.63 MiB`.
- **Total:** **`n=20` unique dev locations**, **`18` states/UTs**, **`4` GEE RPCs** (`2` SAT+DEM + `2` ERA5).
- **Cumulative Level 3 Result:**
  - **`126/126` `FRESH_EXTRACTION_PARITY`** (`S1=24/24`, `S2=33/33`, `LS=25/25`, `Wx=34/34`, `Ter=10/10`).
  - **Exact Sequence JSON Match:** S1 `20/20`, S2 `20/20`, LS `20/20`.
  - **Max Non-Categorical Difference:** `1e-06` (`s2_ndmi_temporal_mean` max_abs_diff=`1e-06`).
- **Privacy:** Raw coordinates, `sample_uid` values, and cached raw payloads remain solely in `cache_private/` and are excluded from all public reports/CSVs/JSONs.
- **Limitation:** `n=20` proves point-level extraction reproducibility — it does **not** prove operational nationwide latency, quota headroom, or polygon-level scientific accuracy.
