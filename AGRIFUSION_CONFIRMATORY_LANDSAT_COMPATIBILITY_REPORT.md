# AgriFusion Confirmatory Landsat Thermal & Sequence Compatibility Report (Section 13)

## Exact Reconciliation of 946 / 947 / 16 Landsat Numbers

| Partition of 948 Confirmatory Sites | Count | Reflectance (`mod_landsat_c2_l2`) | Usable Tabular LST (`ls_lst_c_usable`) | Sequence Items (`ls_temporal_seq_json`) | Scientific Explanation |
|---|---:|:---:|:---:|:---:|---|
| **1. Valid SR + Valid Usable LST** | `931` | True | Finite | `>= 1` | Standard land observations (`930` onshore/islands + `1` offshore water point `33_730`) |
| **2. Valid SR + Missing `ST_B10`** | `15` | True | Missing | `>= 1` (`lst_c=null`) | **All 15 in Nicobars (`35_603_*`):** USGS C2 L2 `ST_B10` surface temperature product is `NoData` over small remote oceanic atolls despite clear reflectance (`NDVI = 0.68–0.86`). |
| **3. Missing SR + Valid `ST_B10` Sequence** | `1` | False | Finite | `4` (`ndvi=null`) | **`28_750_shc_2023-24.2798` (Bay of Bengal):** latest optical SR bands masked/null (`ls_ndvi_mean=NaN`), while 4 ocean scenes retained sea-surface `ST_B10 = 31.733 C`. Explains why `947` sites have sequence items while `946` have reflectance availability! |
| **4. Complete Cloud Gap** | `1` | False | Missing | `0` | **`23_422_shc_2023-24.4272` (Rajgarh, MP):** `0` clear scenes across 60d window. |

- **Terrestrial Agriculturally Valid `ls_lst_c_usable`:** **`930 / 948`** (excluding `28_750` `31.733 C` and `33_730` `30.479 C` ocean SST readings).
- **Partial-Channel Sequence Handling:** `9` steps have LST without NDVI (`ndvi` mask `0.0`); `107` steps have NDVI without LST; `2` steps with `lst_c < -5.0 C` (Himachal winter) had `lst_c` masked via self-contained physical floor while keeping valid optical NDVI.
- **Thermal QA Uncertainty Note:** One Nicobars site (`shc_slusi_gps:35_603_shc_2023-24.174`) reached `ls_st_qa_k_mean = 31.553 K` (high SST/coastal atmospheric water-vapor uncertainty).
