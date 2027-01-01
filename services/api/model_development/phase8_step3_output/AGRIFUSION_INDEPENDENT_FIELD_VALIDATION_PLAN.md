# Independent Field-Level Validation Plan (Future Prospective Protocol)

1. **Soil Sampling Design:** Composite topsoil cores (`0–15 cm` or `0–20 cm` matching SHC topsoil horizon) taken at `>= 5` spatially distributed interior GPS points (DGPS/RTK `<= 2 m` accuracy) per field, recorded separately from composite field mean to quantify true within-field variance vs mixed-pixel error.
2. **Sampling Date Alignment:** Record exact UTC/IST sampling date and sample strictly against `obs_date <= sampling_date` (or `operational_strict` `obs_date < sampling_date` once archive lag elapses).
3. **Laboratory Methods:** Accredited ISO/NABL laboratory using consistent protocols matching SHC/WoSIS conventions:
   - **Soil pH:** `1:2.5` soil:water potentiometric suspension (distinguish from `1:1` or `CaCl2`!).
   - **Organic Carbon (%):** Walkley-Black wet oxidation (or documented dry combustion conversion factor — never silently mix!).
4. **Strict Separation & Zero Leakage:** Hold prospective field samples completely separate from existing `10,000` SHC dev rows and the permanently evaluated `948` confirmatory cohort. Allocate disjoint **calibration pool** (for conformal prediction intervals — Gate 10) vs **final blind test pool** (Gate 15), grouped by farm/village spatial block!
5. **Sample-Size Planning (Precision Basis):** For estimating field-level RMSE/MAE precision of soil pH to within `±0.10 pH` half-width (95% CI, assuming σ ≈ `0.50–0.70 pH` residual error), target **n ≈ 100–200 independent spatially blocked fields** (with `3–5` composite sub-samples on a `20–30`-field heterogeneity subset to directly test Method B vs C vs D!).
6. **Prohibited Substitutions:** Nearby SHC points, WoSIS regional profiles, and SoilGrids `250 m` estimates are **NOT** field-specific laboratory ground truth.
