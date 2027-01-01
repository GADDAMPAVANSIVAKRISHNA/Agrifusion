# Phase 8 Step 3 — Point-to-Polygon Spatial Support, Sampling & Date Shift Report

**Status:** `COMPLETED_OFFLINE` (Field 11/43 fresh external GEE extraction = **`WAITING_FOR_AUTHORIZATION`**; **0** external RPCs performed; **0** model predictions; **0** live app/DB/Docker changes).
**Package:** `agrifusion_spatial_validation/` (isolated, zero production coupling).
**Output Directory:** `services/api/model_development/phase8_step3_output/`.

## 1. Executive Highlights

| Check | Exact Verified Result |
|---|---|
| Historical + Step 2 Checksums | **`503/503`** verified (`457` historical + `46` Step 2; `0` bad, `0` missing) |
| Corrected Step 2 OOD Count | **`151/1500` (`10.07%`)** — NOT `345`; `10` multi-flag rows; JSON & MD consistent |
| `Field_11_populated` (UTM EPSG:32644) | **`0.977875 ha`**, perim `541.662 m`, compactness `0.4188`, **`2` holes**, centroid clr `10.495 m`, max-int clr **`29.336 m`** (`<30 m` LS buf!) |
| `Field_43_populated` (UTM EPSG:32644) | **`4.47293 ha`**, perim `1817.39 m`, compactness `0.1702`, **`5` holes**, centroid clr **`1.665 m`** (`80.32%` S1/S2!), max-int clr **`53.978 m`** (`100%` all 4 bufs!) |
| `Field_11_empty_dup` (excluded dup) | `0.440647 ha`, perim `257.79 m`, `0` holes, `0` live obs (documented separately) |
| Synthetic Geometry Fixtures | `10` shapes: `1` isolated-copy repair (`SYN_10` bowtie), `5/10` centroid outside polygon / inside hole |
| External Fresh GEE Field Calls | **`0`** (`WAITING_FOR_AUTHORIZATION` — no Field 11/43 coords transmitted externally) |
| Date Shift (`n=160` matched + `n=8,500` Day-0) | Weather 90d coverage: `A=90.0`, `B=89.0`, `C=89.24` (`39/160` cached D-90); OOD unchanged `13/160` across A/B/C |
| Updated Deployment Gates (`15`) | `PASS=1`, `PARTIAL=8`, `BLOCKED=2`, `NOT_TESTED=4` |

## 2. Key Scientific Findings
1. **Geometric Centroids Are Risky on Real Holed/Indented Fields:** Field 43's centroid sits only **`1.665 m`** from an interior hole/boundary (`80.32%` S1/S2 buffer inside), whereas the maximum-interior-distance point (`Method B`) sits **`53.978 m`** inside (`100.00%` full containment across S1/S2/LS/Terrain).
2. **Naive Secondary Distributed Points Trigger Severe Edge Leakage:** On Field 43, `Method E` (`k=3`, `min_spacing=40 m` without an explicit clearance floor) placed secondary points `0.41 m` from a hole/edge, dropping mean S1/S2 inside-field containment to **`57.24%`**! Future hybrid sampling **must enforce minimum boundary clearance >= buffer radius** before placing extra points.
3. **Terrain 45 m Research Buffer Cannot Fit Inside Field 11:** Field 11's max inscribed circle radius is **`29.336 m`** (`<30 m` Landsat, `<45 m` Terrain). Best Terrain containment at any point is **`75.68%`**, and Landsat 100 m native TIRS spans only **`~0.98` pixel equivalents** (`14/14` live scenes warn `small_field_thermal_warning=true`).
4. **Operational Date Shift Reveals Cache & Day-0 Constraints:** Across all `8,500` dev rows, dropping Day-0 removes observations in `1,110` S1 rows (`18` lose entire S1), `1,044` S2 rows (`2` lose entire S2), and `756` LS rows (`3` lose entire LS). Historical publication timestamps are unavailable (`OPERATIONAL_DATE_UNVERIFIED`).
