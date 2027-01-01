# Sentinel-1 SAR Deployment Compatibility Audit (`24` Predictors)

- **Training Source:** Google Earth Engine `COPERNICUS/S1_GRD_FLOAT` — **`sigma0` (σ⁰)** linear power, **20 m point buffer**, single dominant `orbit_state` + `relative_orbit`, 45-day lookback, **no spatial speckle filter**.
- **Live Source:** Microsoft Planetary Computer `sentinel-1-rtc` (`services/api/app/core/sar_processing.py`, `tasks/sar.py`) — **`gamma0` (γ⁰) terrain-flattened**, **3×3 Lee speckle filter (ENL=4.4)**, whole-polygon zonal mean, single-scene snapshots in `public.sar_observations`.
- **Key Mismatch:** `sigma0` ≠ `gamma0` over sloped terrain; Lee smoothing alters variance/texture vs unsmoothed training. Do **not** assume `gamma0` converts accurately to `sigma0` without full incidence-angle/terrain geometry & processing provenance.
- **Missing Live Features:** 45-day rolling `std`, `rvi_mean_45d`, `scene_count_45d`, and temporal sequence `min/max/median/std` stats.
- **Safest Phase 8 Step 2 Recommendation:** Bypass S1 initially (deploy **Tier A** Wx+Ter static models or **SAR-free `S5_A12`** optical+Wx+Ter in research review), OR query GEE `S1_GRD_FLOAT` `sigma0` inside the isolated adapter — never feed live `gamma0` into `sigma0`-trained models.
