# AgriFusion Soil Unit Standardization Specification (Phase 5 — Step 2)

**Standard version:** `1.0.0`  
**Scope:** Reusable unit standardization across India Soil Health Card (`shc_samples`, `CC0-1.0`) and ISRIC WoSIS India (`wosis_ml_horizons`, per-dataset licenses). Implemented in [`soil_standardization.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_standardization.py).

## 1. Scientific Principles & Prohibited Conversions

1. **Preserve original columns alongside standardized columns:** Every cleaned dataset retains the original value and unit (`unit_original`) in addition to standardized values (`unit_standardized`).
2. **Never merge chemically distinct assays or extraction methods:**
   - **Soil pH** (`dimensionless`, $-\log_{10}[H^+]$): Kept strictly separate across `shc_ph` (STL method unrecorded per point), `wosis_ph_h2o` (distinguishing `1:1`, `1:2`, `1:2.5`), `wosis_ph_cacl2`, and `wosis_ph_kcl`.
   - **Nitrogen:** `SHC avail_n_kg_ha` (plant-available / alkaline KMnO4 N in `kg/ha`) MUST **NEVER** be merged with `WoSIS total_n_g_kg` (Kjeldahl / total organic+mineral N in `g/kg`).
   - **Phosphorus:** `SHC avail_p_kg_ha` (Olsen/Bray extractable P in `kg/ha`) MUST **NEVER** be merged with `WoSIS phosphorus_retention` (`%` P sorption).
   - **Electrical Conductivity (EC, `dS/m`):** Already stored in `dS/m` (`1 dS/m = 1 mS/cm = 1 mmho/cm`), but extraction ratios (`1:2`, `1:2.5`, saturated paste) differ by >2× and are NEVER silently pooled without verified conversion calibration.
3. **Never equate Soil Organic Matter (SOM) with Soil Organic Carbon (SOC):** All carbon fields represent **Organic Carbon (OC/SOC)** directly; the empirical van Bemmelen factor (`1.724`, which varies between `1.4` and `2.5` across Indian soils and horizons) is never assumed or applied.
4. **Never convert `kg/ha` to `mg/kg` without measured depth AND bulk density:** Converting areal mass load (`kg/ha`) to mass concentration (`mg/kg`) requires:
   $$\text{Concentration (mg/kg)} = \frac{\text{Load (kg/ha)}}{\text{Bulk Density (g/cm}^3\text{)} \times \text{Depth (cm)} \times 0.1}$$
   `convert_kg_ha_to_mg_kg()` strictly raises `ValueError` unless BOTH verified `depth_cm > 0` and measured `bulk_density_g_cm3` (`0.3..2.65 g/cm^3`) are provided. Because SHC rows lack per-point depth and fine-earth bulk density, `avail_n_kg_ha`, `avail_p_kg_ha`, and `avail_k_kg_ha` remain canonically in **`kg/ha`**.

## 2. Exact Verified Conversions Applied

| Soil Property | Source & Native Unit | Standardized Unit | Exact Conversion Formula / Rule | Notes |
|---|---|---|---|---|
| **Soil pH** | SHC (`pH`), WoSIS (`pH`) | `pH scale` (dimensionless) | Identity (`1:1`), keep reagents/ratios separate | No numeric linear scaling; valid bounds `[2.5, 11.5]`. |
| **Organic Carbon (SHC)** | SHC `oc_pct` (`%`) | `soc_g_kg` (`g/kg`) + retain `oc_pct` (`%`) | `soc_g_kg = oc_pct * 10.0` (exact mass ratio: `1 g / 100 g = 10 g / 1000 g`) | Preserves Walkley-Black analytical caveats; not SOM. |
| **Organic Carbon (WoSIS)** | WoSIS `soc_g_kg` (`g/kg`) | `oc_pct` (`%`) + retain `soc_g_kg` (`g/kg`) | `oc_pct = soc_g_kg / 10.0` | Retains `soc_method` (`Walkley-Black 1.3 recovery`, `wet-chemistry`, etc.). |
| **Available N, P, K (SHC)** | SHC (`kg/ha`) | `kg/ha` (retained) | Conversion to `mg/kg` **blocked** without verified BD & depth | Zero (`<=0`) placeholders strictly masked (`736,746` raw N cells). |
| **Total Nitrogen (WoSIS)** | WoSIS `nitrogen_g_kg` (`g/kg`) | `g/kg` (retained) | Identity (`1 g/kg = 0.1%`); never pooled with SHC `kg/ha` | Retains `nitrogen_method` (`Kjeldahl` vs `Total N <2mm`). |
| **Electrical Conductivity** | SHC & WoSIS (`dS/m`) | `dS/m` (`1 dS/m = 1 mS/cm`) | Identity; ratios `1:2`, `1:2.5`, and `sat_paste` kept separate | Exact `0.0 dS/m` allowed (`[0.0, 100.0] dS/m`). |
| **Micronutrients & S (`S, Zn, Fe, Cu, Mn, B`)** | SHC (`ppm`) | `mg/kg` (`ppm == mg/kg`) | Exact `1.0x` mass concentration identity in dry soil (`1 ppm = 1 mg/kg`) | Retains raw `ppm` meaning cleanly; non-positive placeholders rejected. |
| **Soil Depth** | WoSIS (`cm`), SHC (`assumed`) | `depth_top_cm`, `depth_bottom_cm` (`cm`) | Identity (`cm`); SHC tagged `standard_shc_surface_0_15cm_assumed` | No synthetic sub-horizon depths generated. |
