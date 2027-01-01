# AgriFusion Extraction Scalability Plan (Phase 5 — Step 1)

**Prepared:** 2026-12-10  
**Target Environment:** Local Windows laptop + Docker Compose (`16` logical CPUs allocated to container runtime, `6.699 GiB` WSL2/Docker total container memory limit, idle container baseline `~1.03 GiB` leaving `~5.67 GiB` headroom).

## 1. Empirical Pilot Benchmarks (Baseline Measurements)

| Measured Workload | Sample Size | Workers | Measured Wall Time | Measured Rate | Failure / Throttle Observations | Output Size |
|---|---:|---:|---:|---:|---|---|
| Phase 4 full multimodal point extraction (`v0.1.0`) | 300 points (`207` S2/S1/LS/Wx eligible, `93` terrain-only/excl) | 4 | `506.66 s` (`8.44 min`) | `~1.69 s/row` (`~2.45 s/eligible row`) | `20` S1 COG HTTP 403/read errors (`6.7%`); `0` total failures | `111.7 KB` Parquet Zstd (`372 B/row`), `1.17 MB` JSONL (`3.89 KB/row`) |
| Phase 5 weather provenance revalidation (`v0.2.0`) | 300 points (`207` Open-Meteo calls) | 4 | `281.07 s` (`4.68 min`) | `~1.36 s/eligible row` | `3` Open-Meteo `429`/empty rate-limits (`1.45%`), recovered cleanly in `~8 s` sequential retry | `170.3 KB` Parquet Zstd (`568 B/row`) |

**Key architectural bottleneck identified:** Every point currently triggers **individual per-coordinate external network calls**:
- Up to `3` separate Planetary Computer STAC `/search` queries (`S1`, `S2`, `Landsat`) + COG HTTP range reads (`rasterio` `/vsicurl/`)
- `1` Open-Meteo Archive HTTP GET (with in-memory `0.1 deg` grid cache only — unpersisted across runs)
- `1` Copernicus DEM GLO-30 COG tile read (with in-memory `0.0001 deg` cache only)

Because `~42%` of eligible SHC rows share repeated exact coordinates and points within rural villages cluster within `<11 km` (same ERA5-Land `0.1 deg` cell and same `100 km` S2 tile / `185 km` Landsat path-row / `1 deg` DEM tile), naive uncached point-by-point loops waste >70% of wall time and trigger Open-Meteo `429` throttling.

## 2. Unoptimized vs Cache/Batch-Optimized Projections

Using measured Phase 4 (`2.45 s/eligible row` serial-equivalent network wait across 4 threads) and conservative 2.5x–4x spatial/temporal grid-cache & STAC scene-reuse gains once spatial clustering (`0.1 deg` weather tile cache + persistent Redis/disk scene-index cache + Copernicus DEM `1 deg` local tile cache) is enabled in Phase 5 Step 2:

| Target Scale | Naive Current Architecture (`workers=4`, per-point HTTP) | Optimized Grid-Batched Pipeline (`workers=8`, persistent cache, tile-grouped STAC) | Estimated Zstd Parquet Size (`~600 B/row`) | Checkpoint JSONL Disk | Peak Container RAM (`api`/worker) | Key Bottleneck / Limit |
|---:|---:|---:|---:|---:|---:|---|
| **1,000** records | ~28–40 min | **~8–14 min** | ~0.6 MB | ~4.2 MB | ~350–450 MB | Open-Meteo burst `429`s (~200–400 unique 0.1 deg cells) |
| **5,000** records | ~2.3–3.4 hr | **~35–60 min** | ~3.0 MB | ~21 MB | ~550–800 MB | Open-Meteo daily free tier (`10,000` req/day) if not spatially grouped |
| **10,000** records | ~4.7–6.8 hr | **~1.2–2.0 hr** | ~6.0 MB | ~42 MB | ~750 MB–1.2 GB | Planetary Computer SAS token expiry (`~1 hr`), S1/Landsat COG socket reuse |
| **50,000** records | ~23–34 hr *(unsafe without batching)* | **~6–10 hr** *(multi-chunk over 2–3 days if using free Open-Meteo)* | ~30 MB | ~210 MB | ~1.2–1.8 GB *(with chunk flush)* | **Open-Meteo non-commercial free quota (`10,000 calls/day`)** & residential broadband stability |

**Important honest caveat on 50,000 records:** Public Open-Meteo Archive non-commercial free access enforces daily/minute request budgets (`~10,000 calls/day`, burst limits per minute). On `50,000` points, **if** you request one call per coordinate, you will exhaust Open-Meteo's daily quota in a single pass. However, ERA5-Land is on an `~11.1 km` (`0.1°`) grid! Grouping points first by `(floor(lat*10)/10, floor(lon*10)/10)` and pre-fetching 1-year regional daily weather grids into PostgreSQL/Redis reduces `50,000` points across India (~30,000 `0.1°` cells, or ~4,000–6,000 stratified sample cells) by **4x–8x** AND keeps daily API usage well under free rate limits.

## 3. Resource & Hardware Feasibility on Current Laptop

- **CPU (`16` logical cores):** Network I/O bound rather than CPU bound. Keeping `max_workers = 4..8` avoids socket exhaustion and keeps laptop thermals low; higher thread counts increase HTTP `429` errors from Open-Meteo and Azure Blob `403/503` transient timeouts.
- **RAM (`6.699 GiB` WSL2 cap):** At idle, 8 containers consume `~1.03 GiB`. Streaming chunked extraction (`500 rows/chunk` appended to JSONL -> chunked `pyarrow` Parquet shards) caps peak worker RAM at **`<1.5 GiB`**, leaving `>4 GiB` headroom without risking OOM kills in WSL2.
- **GPU:** **Not required** for tabular satellite/weather/terrain extraction (`rasterio`, `numpy`, `pyarrow` run purely on CPU). GPU would only matter later if training deep computer-vision leaf-disease CNNs/ViTs or multi-patch spatio-temporal neural nets.
- **Storage:** Even `50,000` records need only `~30 MB` Zstd Parquet + `~210 MB` JSONL checkpoints + `<5 GB` persistent COG/DEM/ERA5 local cache — easily handled on local disk.

## 4. Recommended Scalable Extraction Architecture (Before Expanding Beyond 300 Rows)

1. **Pre-deduplicate coordinates BEFORE extraction:** Collapse the `42%` repeated exact-coordinate SHC points first (`group by (ROUND(lat, 6), ROUND(lon, 6), cycle_consistent_sample_date)`), extracting remote features ONCE per unique site-date pair and joining back by key.
2. **Spatial & Grid-Tile Grouping:**
   - **Weather:** Bucket requests by `(round(lat, 1), round(lon, 1), date_min..date_max)` cached in SQLite/Postgres or disk JSON so `N` farms within the same `11 km` cell share `1` API call with token-bucket pacing (`<= 1 req/sec` or batch Open-Meteo multi-point URLs up to 50–100 coords/request!).
   - **Copernicus DEM GLO-30:** Download/cache local `1° × 1°` COG tiles once per tile footprint (India spans ~400 land `1°` tiles, `<8 GB` total or `<1 GB` for pilot states) so terrain extraction becomes local disk I/O (`<5 ms/point`).
   - **STAC Satellite Scenes (S1/S2/Landsat):** Query Planetary Computer `/search` once per `0.5° × 0.5°` spatial tile × target date range, reuse signed SAS tokens on a `50 min` refresh timer, and open each Cloud-Optimized GeoTIFF with shared `rasterio.Env(GDAL_HTTP_MULTIRANGE="YES", VSI_CACHE=TRUE)` while extracting all matching soil sample windows inside that scene footprint before moving on!
3. **Chunked Checkpointing & Resumability:** Write atomic chunked JSONL (`flush` every `25` rows, shard every `1,000` rows), record transient errors explicitly (`status_or_reason` sanitized), and support deterministic `--resume` + `--retry-failed` flags as verified in our 3-row Open-Meteo recovery pass.
