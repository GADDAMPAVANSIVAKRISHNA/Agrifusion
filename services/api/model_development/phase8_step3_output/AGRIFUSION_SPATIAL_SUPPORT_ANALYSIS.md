# Spatial Resolution & Physical Support Analysis

Exact satellite raster grid phase is unavailable without fresh field imagery; intersecting/contained pixel counts are averaged over `4×4 = 16` regular phase shifts (`grid_alignment_known = False`). Full table: `AGRIFUSION_NATIVE_PIXEL_SUPPORT.csv`.

| Modality | Native Res | Proc Res | Area Eq Px (F11 / F43) | Fully Contained Est (F11 / F43) | Risk (F11 / F43) |
|---|---:|---:|---:|---:|---|
| `Sentinel-1 GRD IW (sigma0)` | `10 m` | `10 m` | `97.79` / `447.3` | `63.38` / `335.56` | `MODERATE` / `MODERATE` |
| `Sentinel-2 10 m bands (B2,B3,B4,B8)` | `10 m` | `20 m` | `97.79` / `447.3` | `63.38` / `335.56` | `MODERATE` / `MODERATE` |
| `Sentinel-2 20 m bands (B5-B7,B8A,B11,B12,SCL)` | `20 m` | `20 m` | `24.45` / `111.8` | `7.94` / `57.75` | `HIGH_BOUNDARY_CONTAMINATION` / `MODERATE` |
| `Landsat 8/9 Optical SR (B2-B7)` | `30 m` | `30 m` | `10.87` / `49.7` | `1.06` / `15.56` | `HIGH_BOUNDARY_CONTAMINATION` / `HIGH_BOUNDARY_CONTAMINATION` |
| `Landsat 8/9 Thermal TIRS (ST_B10)` | `100 m` | `30 m` | `0.9779` / `4.473` | `0.00` / `0.00` | `HIGH_MIXED_PIXEL` / `HIGH_MIXED_PIXEL` |
| `ERA5-Land Daily Weather` | `11132 m` | `11132 m` | `7.9e-05` / `0.000361` | `0.00` / `0.00` | `EXTREME_COARSE_GRID` / `EXTREME_COARSE_GRID` |
| `Copernicus DEM GLO-30` | `30 m` | `30 m` | `10.87` / `49.7` | `1.06` / `15.56` | `HIGH_BOUNDARY_CONTAMINATION` / `HIGH_BOUNDARY_CONTAMINATION` |
| `MERIT Hydro v1.0.1 (upa -> TWI)` | `90 m` | `30 m` | `1.207` / `5.522` | `0.00` / `0.00` | `HIGH_MIXED_PIXEL` / `HIGH_MIXED_PIXEL` |

- **Coarse-Grid Sharing:** Every distributed point inside Field 11 and Field 43 shares the **identical** `11.1 km` ERA5-Land weather cell (fetch ONCE per field — never treat repeated points as independent weather observations!).
- **Landsat Thermal (`ST_B10`):** Native TIRS resolution is **`~100 m`**, cubic-resampled to `30 m`. Field 11 spans `<1` native TIRS pixel (`0.98` area-equiv; live DB avg `0.918`, `14/14` warnings). Field 43 spans `~4.47` area-equiv (live DB avg `3.371`, `7/14` warnings). Never treat resampled `30 m` thermal grids as independent `30 m` measurements.
