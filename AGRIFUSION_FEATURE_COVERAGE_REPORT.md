# AgriFusion Phase 5 Step 3: Multimodal Feature Coverage Report

**Generated:** 2026-12-10T18:01:05.151292+00:00  
**Datasets Audited:** Stage A (`1,000`), Stage B (`5,000`), Stage C (`10,000`) — strictly nested (`Stage A ⊂ Stage B ⊂ Stage C`), zero repeated locations (`10,000` unique `location_group_id` across `30` states and `1,156` `EPSG:7755` 50 km conformal blocks).

---

## 1. Overall Stage-by-Stage Modality Coverage

| Stage | Rows | Complete (All 5) | Partial (4/5 or 3/5) | Failed All | Sentinel-1 SAR | Sentinel-2 Optical | Landsat 8/9 C2 L2 | ERA5-Land Weather | DEM + MERIT Terrain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage A (`1,000`) | 1,000 | 971 (97.10%) | 29 (2.90%) | 0 | 989 (98.90%) | 989 (98.90%) | 989 (98.90%) | 1,000 (100.00%) | 1,000 (100.00%) |
| Stage B (`5,000`) | 5,000 | 4,854 (97.08%) | 146 (2.92%) | 0 | 4,957 (99.14%) | 4,931 (98.62%) | 4,947 (98.94%) | 5,000 (100.00%) | 5,000 (100.00%) |
| Stage C (`10,000`) | 10,000 | 9,713 (97.13%) | 287 (2.87%) | 0 | 9,903 (99.03%) | 9,879 (98.79%) | 9,895 (98.95%) | 10,000 (100.00%) | 10,000 (100.00%) |

---

## 2. Target-Specific Valid Sample Counts Across Extracted Stages

| Cleaned SHC Target | Stage A (`1,000`) | Stage B (`5,000`) | Stage C (`10,000`) | Readiness Gate (Step 4 Pending) |
| :--- | ---: | ---: | ---: | :--- |
| Soil pH (`ph_clean`) | 1,000 | 5,000 | 10,000 | Primary (Conditionally suitable) |
| Soil Organic Carbon (`oc_pct_clean`, %) | 1,000 | 5,000 | 10,000 | Primary (Conditionally suitable) |
| Soil Organic Carbon (`soc_g_kg_standardized`, g/kg) | 1,000 | 5,000 | 10,000 | Primary (Conditionally suitable) |
| Available Nitrogen (`avail_n_kg_ha_clean`, kg/ha) | 835 | 4,208 | 8,422 | Secondary (Conditionally suitable) |
| Electrical Conductivity (`ec_ds_m_clean`, dS/m) | 996 | 4,990 | 9,985 | Secondary (Conditionally suitable) |
| Available Phosphorus (`avail_p_kg_ha_clean`, kg/ha) | 991 | 4,961 | 9,919 | Requires additional data |
| Available Potassium (`avail_k_kg_ha_clean`, kg/ha) | 994 | 4,965 | 9,924 | Requires additional data |

---

## 3. Seasonal & Soil Target-Quartile Coverage (Stage C: `10,000` Samples)

### 3.1 By Indian Agricultural Season
| Season | Samples | S1 Avail % | S2 Avail % | Landsat Avail % | Weather % | Terrain % | Complete (All 5) % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kharif (Jun-Oct) | 3,015 | 98.64% | 96.78% | 97.45% | 100.00% | 100.00% | 94.03% |
| Rabi (Nov-Mar) | 4,743 | 98.86% | 99.49% | 99.41% | 100.00% | 100.00% | 97.79% |
| Zaid (Apr-May) | 2,242 | 99.91% | 100.00% | 100.00% | 100.00% | 100.00% | 99.91% |

### 3.2 By Soil pH and Organic Carbon Quartiles
| Stratum | Samples | S1 Avail % | S2 Avail % | Landsat Avail % | Complete (All 5) % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `pH_Q1_low` | 2,579 | 99.26% | 98.45% | 98.76% | 96.94% |
| `pH_Q2` | 2,429 | 98.89% | 98.93% | 99.09% | 97.16% |
| `pH_Q3` | 2,706 | 98.78% | 99.00% | 98.93% | 97.01% |
| `pH_Q4_high` | 2,286 | 99.21% | 98.78% | 99.04% | 97.46% |
| `OC_Q1_low` | 2,585 | 99.50% | 98.38% | 98.88% | 97.14% |
| `OC_Q2` | 2,579 | 98.84% | 99.03% | 98.99% | 97.21% |
| `OC_Q3` | 2,392 | 98.95% | 98.91% | 99.12% | 97.28% |
| `OC_Q4_high` | 2,444 | 98.81% | 98.85% | 98.81% | 96.89% |

---

## 4. State-by-State Modality Coverage (Stage C: `10,000` Samples Across `30` States)

| State / UT | Samples | S1 % | S2 % | Landsat % | Weather % | Terrain % | Complete (All 5) % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Andaman And Nicobar Islands | 50 | 100.00% | 90.00% | 96.00% | 100.00% | 100.00% | 90.00% |
| Andhra Pradesh | 601 | 100.00% | 98.00% | 99.50% | 100.00% | 100.00% | 97.67% |
| Arunachal Pradesh | 170 | 98.82% | 100.00% | 100.00% | 100.00% | 100.00% | 98.82% |
| Assam | 202 | 100.00% | 99.01% | 99.01% | 100.00% | 100.00% | 98.02% |
| Bihar | 485 | 100.00% | 99.79% | 100.00% | 100.00% | 100.00% | 99.79% |
| Chhattisgarh | 489 | 99.39% | 98.36% | 100.00% | 100.00% | 100.00% | 97.75% |
| Goa | 65 | 96.92% | 95.38% | 98.46% | 100.00% | 100.00% | 93.85% |
| Gujarat | 592 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Haryana | 364 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Himachal Pradesh | 149 | 99.33% | 100.00% | 100.00% | 100.00% | 100.00% | 99.33% |
| Jammu And Kashmir | 192 | 97.92% | 100.00% | 100.00% | 100.00% | 100.00% | 97.92% |
| Jharkhand | 336 | 100.00% | 99.40% | 98.81% | 100.00% | 100.00% | 98.21% |
| Karnataka | 706 | 97.45% | 98.87% | 98.02% | 100.00% | 100.00% | 94.90% |
| Ladakh | 1 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Madhya Pradesh | 869 | 97.12% | 98.50% | 98.16% | 100.00% | 100.00% | 94.25% |
| Maharashtra | 924 | 97.08% | 97.62% | 98.27% | 100.00% | 100.00% | 95.13% |
| Meghalaya | 117 | 98.29% | 100.00% | 100.00% | 100.00% | 100.00% | 98.29% |
| Mizoram | 112 | 98.21% | 100.00% | 99.11% | 100.00% | 100.00% | 97.32% |
| Nagaland | 115 | 100.00% | 93.91% | 92.17% | 100.00% | 100.00% | 87.83% |
| Odisha | 149 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Puducherry | 33 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Punjab | 151 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Rajasthan | 956 | 99.90% | 100.00% | 100.00% | 100.00% | 100.00% | 99.90% |
| Sikkim | 59 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Tamil Nadu | 513 | 100.00% | 93.96% | 97.47% | 100.00% | 100.00% | 91.62% |
| Telangana | 30 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Tripura | 101 | 100.00% | 100.00% | 98.02% | 100.00% | 100.00% | 98.02% |
| Uttar Pradesh | 820 | 99.02% | 99.51% | 97.56% | 100.00% | 100.00% | 96.10% |
| Uttarakhand | 179 | 98.88% | 100.00% | 100.00% | 100.00% | 100.00% | 98.88% |
| West Bengal | 470 | 100.00% | 99.36% | 99.57% | 100.00% | 100.00% | 98.94% |

---

## 5. Missingness Root-Cause & Data Quality Notes

- **Zero Extraction / API Errors:** Every partial record in Stage A (`29`), Stage B (`146`), and Stage C (`287`) is caused exclusively by physical observation gaps within the strict pre-sampling lookback windows (`s2_reason:no_clear_s2_scenes_gt25pct_valid_in_45d`: `121`, `ls_reason:no_clear_landsat_scenes_gt25pct_valid_in_60d`: `105`, `s1_reason:no_same_orbit_s1_scenes_in_45d`: `97`), concentrated in Kharif monsoon months (`June–October`: `94.03%` complete vs Zaid `99.91%`).
- **Target Quartile Balance:** Completeness stays nearly invariant across pH quartiles (`96.94%–97.46%`) and OC quartiles (`96.89%–97.28%`), indicating missingness does not systematically censor extreme acidic/alkaline or high/low carbon soils.
- **Landsat Thermal Cold-Outlier Note (`10 / 9,885` warm-season rows):** While `2` Jammu & Kashmir winter high-altitude scenes (`-0.67°C`, `-1.64°C`) match cold air temperatures, `10` rows (`0.10%`, mostly Assam May–June & Tamil Nadu January) exhibit `ls_lst_c_mean < 0°C` down to `-59.3°C` despite clear `QA_PIXEL` bits and warm `wx_30d_temp_mean_c` (`+25.8°C..+32.8°C`). These stem from unflagged thin cloud-edge / ASTER emissivity artifacts on `ST_B10` and are preserved untouched as raw sensor values with explicit advisory to apply `|LST - Tair_mean| <= 25°C` masking during Step 4 preprocessing (fitted on training folds).
- **Cross-Source ERA5-Land Validation (`843` Stage A samples):** Comparing `open_meteo_era5_land_archive` vs `gee_ecmwf_era5_land_daily_aggr` + FAO-56 ET0 yielded `r = 0.990` (30d mean temp, MAE `0.60°C`), `r = 0.994` (90d GDD), `r = 0.985` (30d VPD, MAE `0.146 kPa`), `r = 0.979` (30d 0–7 cm soil temp), and `r = 0.941` (30d 0–7 cm soil moisture, MAE `0.027 m³/m³`).
