# AgriFusion Spatial Grouping & Candidate Sampling Report (Phase 5 — Step 2)

**Date:** 2026-12-10  
**Projected Metric CRS:** `EPSG:7755` (WGS 84 / India NSF Lambert Conformal Conic, metric coordinates in metres)  
**Source Provenance:** [`dataset_provenance_manifest.json`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/dataset_provenance_manifest.json)

## 1. Transition from Approximate Degrees to Equal-Distance Metric Blocks

Phase 4 flagged that provisional `0.1°` / `0.5°` degree-square grid IDs vary in East–West metric width across latitudes (`8° N` Tamil Nadu vs `34° N` J&K/Ladakh). Phase 5 Step 2 replaces degree approximations with true projected metric coordinates in **`EPSG:7755`**:

- `spatial_block_25km_id`: `25 km × 25 km` grid (`ind7755_25km_<easting//25000>_<northing//25000>`)
- `spatial_block_50km_id`: `50 km × 50 km` grid (`ind7755_50km_<easting//50000>_<northing//50000>`)
- `spatial_block_100km_id`: `100 km × 100 km` grid (`ind7755_100km_<easting//100000>_<northing//100000>`)

Across the **time-dependent SHC pool**, observations span **`1,231` distinct `50 km` metric blocks** across India and **`2,071,450` distinct `location_group_id`s** (grouped at rounded 4-decimal `~11 m` coordinates to keep co-located farmers, village-camp hubs, and repeated visits strictly in one fold). WoSIS horizons remain grouped by **`wosis_profile_id`** (`221` profiles).

## 2. Regional Coverage & Concentration Across 33 Indian States/UTs

Exact counts from the canonical cleaned state Parquet shards (`5,124,657` canonical rows after removing `57,003` exact clones):

- **States with zero time-dependent eligible rows (`2023-24`/`2024-25` exact dates missing/absent):** `Kerala` (`2,274` canonical rows, `0` timedep), `Manipur` (`220` canonical rows, `0` timedep), `The Dadra And Nagar Haveli And Daman And Diu` (`208` canonical rows, `0` timedep). These 3 territories have legacy cycle rows (`2015-21`) only and **cannot** enter dynamic satellite training.
- **Very sparse time-dependent states:** `Ladakh` (`2` timedep rows across `1` unique location), `Telangana` (`348` rows / `81` unique locations), `Andaman & Nicobar Islands` (`559` rows / `378` locations), `Arunachal Pradesh` (`2,254` rows / `1,628` locations), `Puducherry` (`2,472` rows / `908` locations).
- **Highest concentration states (disproportionate point density vs area):**
  - `Uttar Pradesh`: `806,044` canonical (`695,814` timedep -> `268,769` unique location groups, `136` `50 km` blocks -> `~5,116` rows per block!)
  - `Madhya Pradesh`: `499,826` canonical (`459,627` timedep -> only `95,471` unique locations! Average `~4.8` samples sharing each location group — strong village-centroid clustering!)
  - `Assam`: `323,701` canonical (`313,012` timedep -> `51,545` unique locations across only `32` `50 km` blocks -> `~9,781` rows per block!)
  - `Tamil Nadu`: `351,509` canonical (`330,644` timedep -> `145,891` unique locations, `75` blocks)
  - `Rajasthan`: `340,621` canonical (`321,867` timedep -> `176,137` unique locations, `160` blocks)
  - `Maharashtra`: `350,101` canonical (`250,156` timedep -> `120,798` unique locations, `155` blocks)
  - `Karnataka`: `267,259` canonical (`221,416` timedep -> `212,850` unique locations — very low centroid duplication!)

## 3. Reproducible Candidate Sampling Manifests (`1,000`, `5,000`, `10,000`)

Generated deterministic candidate extraction lists (`seed = 42`) in [`services/api/data/soil_cleaned/v1.0.0/candidates/`](file:///c:/OpenFarm/OpenFarm/services/api/data/soil_cleaned/v1.0.0/candidates/) enforcing **1 sample per `location_group_id`**, prioritizing non-conflicting site-date observations (`dup_class != 'same_site_date_conflicting_lab'`), and balancing state quotas by `0.65 × unique_50km_blocks + 0.35 × sqrt(unique_locations)` (min floor `5` per state) with round-robin cycling across `50 km` metric blocks.

**Important methodological lesson verified during Step 2:** An initial `sqrt(N)`-only state quota with a `15`-sample floor over-weighted small acidic/humic hill & Northeast states, inflating candidate median OC by **`+27.66%`** and pulling median pH down **`-8.90%`**. Switching to the `50 km`-block hybrid allocation preserved full **30-state coverage** while cutting distributional distortion sharply:

| Candidate Pool | Selected Rows | Unique States | Unique `50 km` Metric Blocks | Unique Location Groups | pH Median Shift vs National Stride | OC Median Shift vs National Stride | Avail-N Median Shift | EC Median Shift | Parquet Size & SHA-256 Prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1,000`** | 1,000 | 30 | 895 / 1,231 | 1,000 | **0.00%** (`7.30` vs `7.30`) | **+2.13%** (`0.48%` vs `0.47%`) | **+0.46%** | -15.08% | `87,217 B` (`caf288ae...`) |
| **`5,000`** | 5,000 | 30 | 1,156 / 1,231 | 5,000 | **-0.82%** | **+4.26%** | **+1.21%** | -12.15% | `324,860 B` (`a3d35b63...`) |
| **`10,000`** | 10,000 | 30 | 1,156 / 1,231 | 10,000 | **-0.82%** | **+6.38%** | **+1.37%** | -12.15% | `604,289 B` (`5b14115d...`) |

**Documented implication:** The `-12% to -15%` downward median shift in **EC** (`~0.29` vs `~0.34 dS/m`) reflects spatial balancing across humid eastern/coastal and semi-arid/irrigated western plains; EC models must therefore still evaluate per-agroclimatic-region error rather than assuming unweighted national representativeness. Notice **zero satellite extraction has been started** for these `1k`/`5k`/`10k` candidate lists.
