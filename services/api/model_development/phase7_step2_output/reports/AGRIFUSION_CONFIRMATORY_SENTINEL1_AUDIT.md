# AgriFusion Confirmatory Sentinel-1 SAR Audit

- **Collection:** `COPERNICUS/S1_GRD_FLOAT` (unsmoothed linear power `sigma0`, `20 m` point buffer, `45d` lookback `obs_date <= sample_date`, single dominant `orbitProperties_pass` + `relativeOrbitNumber_start`).
- **Available Sites:** `935 / 948` (`98.63%`).
- **Status / Failure Breakdown:** `{"available": 935, "no_s1_overpasses_in_45d": 13}` (same-orbit filtering + physically empty passes; `0` RPC failures).
- **Orbit Pass Split (available):** `{'DESCENDING': 590, 'ASCENDING': 345}`.
- **45d Scene Counts:** mean `3.532` (min `1`, median `4.0`, max `4` among available sites; `3302` total sequence steps).
- **Physical Value Ranges (valid):** `VV dB = [-23.800, 5.097]`, `VH dB = [-32.955, 0.059]`, `RVI = [0.060, 1.927]`.
- **Convention Guarantee:** Strictly `sigma0` (NEVER substituted with live MPC RTC `gamma0` or `3x3` Lee speckle filtering); ratios/RVI computed in linear power domain before dB transform.
