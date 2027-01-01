# Landsat 8 & 9 Deployment Compatibility Audit (`25` Predictors)

- **Training Source:** GEE `LC08/LC09 C2 T1_L2`, 30 m point buffer, 60-day lookback, 6 SR bands + 6 indices + `ls_lst_c_usable` cross-weather quarantine rule (`|LST - air| > 25 C & LST < 0 C`) + `ST_QA` + 60d sequence stats.
- **Live Source:** Planetary Computer `landsat-c2-l2` (`core/landsat_processing.py`, `tasks/landsat.py`, `public.landsat_observations`) — identical USGS C2 scaling (`0.0000275*DN - 0.2`, `0.00341802*DN + 149 - 273.15`) and `QA_PIXEL`/`QA_RADSAT` masking.
- **Gaps:** Missing `ls_lst_c_usable` cross-weather quarantine (`TRANSFORM_REQUIRED`), missing 60-day sequence stats (`MISSING`), and thermal mixed-pixel noise on small fields (`Field 11` = `0.9778 ha` ≈ `0.98` native 100 m TIRS pixels). Never invent missing LST values.
