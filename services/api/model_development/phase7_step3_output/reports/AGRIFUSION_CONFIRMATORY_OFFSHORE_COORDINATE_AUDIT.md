# AgriFusion Confirmatory Offshore GPS Quality Audit (Section 11)

> **Strict Protocol Discipline:** Audited using ONLY label-free metadata, Step 2 features, and read-only GEE spatial water/boundary masks. Original GPS coordinates were NOT moved or deleted, leaving Cohort A (`n=948`) 100% intact.

## `shc_slusi_gps:28_750_shc_2023-24.2798` — Andhra Pradesh / Bapatla
- **Recorded WGS84 (lat, lon):** `(15.186752, 80.734992)` (upstream tier: `high_ge4dec_sub_15m`; `dist_to_district_centroid_km = 90.59 km` passed `< 250 km` Phase 5 filter).
- **Independent Marine Proof:** Distance east of `USDOS/LSIB_SIMPLE/2017` Indian mainland = **`57.871 km`** into the Bay of Bengal; **Copernicus GLO-30 `WBM = 1` (`ocean_water_body`)**, `DEM = 0.0 m`; **MODIS `MOD44W = 1` (water)**; **MERIT Hydro = `{'elv': None, 'upa': None, 'wat': None}`** (forcing synthetic unmask fallback `ter_twi_mean = 9.8` via `ln((0.0081*1e6/90)/0.005) = ln(18000) = 9.798 -> 9.80`); **GAUL Level 2 at point = `[]`**; **ERA5-Land = `era5_land_ocean_masked_gt25km_offshore`**.
- **Observed Marine Signals:** `s2_ndvi = -0.1448`, `s2_ndwi = 0.2607`, `s1_vv_db_mean = -15.7823 dB`, `ls_lst_c_mean_raw = 31.733 C` (sea-surface temperature!).
- **Coordinate Hypothesis Check:** Lat/lon transposition `(lon, lat)` falls in the Arctic Ocean (`>80 N`), ruling out a simple axis swap. Shifting longitude `1.0°` west (`[15.186752, 79.734992]`) places both onto land (`DEM = 51.56 m`, `WBM = 0`) inside parent districts **`['Prakasam (parent of Bapatla)']`** — consistent with an upstream degree-digit offset — though NOT relocated without raw field verification.

## `shc_slusi_gps:33_730_shc_2023-24.438` — Tamil Nadu / Chengalpattu
- **Recorded WGS84 (lat, lon):** `(12.806442, 80.662722)` (upstream tier: `high_ge4dec_sub_15m`; `dist_to_district_centroid_km = 80.07 km` passed `< 250 km` Phase 5 filter).
- **Independent Marine Proof:** Distance east of `USDOS/LSIB_SIMPLE/2017` Indian mainland = **`44.203 km`** into the Bay of Bengal; **Copernicus GLO-30 `WBM = 1` (`ocean_water_body`)**, `DEM = 0.0 m`; **MODIS `MOD44W = 1` (water)**; **MERIT Hydro = `{'elv': None, 'upa': None, 'wat': None}`** (forcing synthetic unmask fallback `ter_twi_mean = 9.8` via `ln((0.0081*1e6/90)/0.005) = ln(18000) = 9.798 -> 9.80`); **GAUL Level 2 at point = `[]`**; **ERA5-Land = `era5_land_ocean_masked_gt25km_offshore`**.
- **Observed Marine Signals:** `s2_ndvi = 0.0181`, `s2_ndwi = -0.0038`, `s1_vv_db_mean = -13.7645 dB`, `ls_lst_c_mean_raw = 30.479 C` (sea-surface temperature!).
- **Coordinate Hypothesis Check:** Lat/lon transposition `(lon, lat)` falls in the Arctic Ocean (`>80 N`), ruling out a simple axis swap. Shifting longitude `1.0°` west (`[12.806442, 79.662722]`) places both onto land (`DEM = 88.01 m`, `WBM = 0`) inside parent districts **`['Kancheepuram (parent of Chengalpattu)']`** — consistent with an upstream degree-digit offset — though NOT relocated without raw field verification.

**Decision:** Retained in **Cohort A (`n=948`)** with `is_offshore_ocean_point=True`, and excluded strictly in pre-evaluation sensitivity **Cohort C (`n=946`)**.
