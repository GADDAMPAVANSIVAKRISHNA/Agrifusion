# AgriFusion Confirmatory Feature & Temporal Provenance Report

## 1. Documented Source Meaning of SLUSI `sample_date` (Section 5 Audit)
- On official Indian DAC Soil Health Cards (`soilhealth.dac.gov.in`, verified via `google-research-datasets/india-soil-health-card` `container/card_info_parser.py` L163 & `extractor/shc_html_extractor.py`), the printed card field maps to **`'Date of Sample Collection'`** (`YYYY-MM-DD`, separate from card validity).
- However, in the published Bharat Atlas / SLUSI GeoJSON/Parquet snapshot (`SLUSI_SHC.parquet`, CC0-1.0), timestamps are exported in a single column `date` formatted as `M/D/YY, 12:00 AM` (`12:00 AM` dummy time-of-day) **without** hour-level collection timestamps and **without** per-lab verification distinguishing true soil-auger collection dates from batch portal registration dates.
- **Empirical Campaign-Date Clustering Observed:** Multiple unseen blocks exhibit concentrated single-day logging within one district (top clusters: `Meghalaya/South Garo Hills (2024-03-18): 78; Meghalaya/South Garo Hills (2024-03-19): 49; Gujarat/Kachchh (2024-07-24): 37; Mizoram/Siaha (2024-05-30): 28; West Bengal/Kalimpong (2024-05-27): 27`), indicating STL campaign/portal registration batch dates on parts of the cohort.
- **Frozen Alignment Decision:** Preserved all `948` records intact (zero synthetic shifts, zero deletions) and enforced the exact frozen Phase 5 inclusive window (`obs_date <= sample_date`: `45d` S1/S2, `60d` Landsat, `[ref-89, ref]` `90d` ERA5-Land) so training and confirmatory feature semantics stay 100% aligned, while explicitly flagging `offset_days == 0` same-day acquisitions (`S1`: `151`, `S2`: `161`, `LS`: `107` items).

## 2. Exact Sensor Provenance & Software Versions
- **Sentinel-1 SAR:** GEE `COPERNICUS/S1_GRD_FLOAT` (Copernicus Open License, `sigma0` linear power -> dB, `20 m` buffer, dominant orbit).
- **Sentinel-2 Optical:** GEE `COPERNICUS/S2_SR_HARMONIZED` (Copernicus Open License, scale `0.0001`, NO double-offset, `SCL` cloud/shadow mask > `25%`).
- **Landsat 8 & 9:** GEE `LANDSAT/LC08/C02/T1_L2` + `LC09/C02/T1_L2` (USGS Public Domain, `0.0000275*DN - 0.2`, `0.00341802*DN + 149 - 273.15`, `~100 m` native TIRS).
- **Historical Weather:** GEE `ECMWF/ERA5_LAND/DAILY_AGGR` (`~0.1°`, Copernicus C3S Open License, FAO-56 Penman-Monteith ET0, NO forecasts mixed, `0.1°` cells `100%` disjoint from Phase 5–6).
- **Terrain:** GEE `COPERNICUS/DEM/GLO30_2024_1` (`30 m`, Copernicus DEM License) + `MERIT/Hydro/v1_0_1` (`~90 m`, CC BY-NC 4.0 / ODbL academic).
- **Software Stack:** Python `3.14.5`, `pandas 3.0.5`, `numpy 2.5.1`, `pyarrow 25.0.1`.
