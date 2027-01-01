# Offline Cached Parity Report (Level 1, Level 2, Level 4, Level 5)

- **Fixtures:** `n=160` authorized dev fixtures across `28` states, strictly disjoint from the `n=20` fresh GEE locations (`0` overlap).
- **Edge-Case Coverage in `n=160`:** Missing S1=`26`, Missing S2=`27`, Missing LS=`24`, Missing `ls_lst_c_usable`=`34`, Long S2 (`>32`)=`15`, Short S2 (`1–2`)=`32`.
- **L2 Result (`AGRIFUSION_ADAPTER_TABULAR_126_PARITY.csv`):** `126/126` `CACHED_NUMERICAL_PARITY` (`wx_cache_hits=160/160`, `sat_cache_hits=160/160`).
- **Methodological Honesty:**
  - **Weather (`34/34`):** Re-aggregated from **raw daily** ERA5-Land SQLite records.
  - **Terrain (`10/10`) & Satellite (`82/82`):** Re-derived from cached post-reduced `gee_sat_dem` dicts + raw-band index & sequence-summary recomputation (NOT raw raster pixels). True upstream pixel-to-feature parity is separately established in `AGRIFUSION_ADAPTER_FRESH_EXTRACTION_REPORT.md`.
- **L4 Preprocessing Parity (`AGRIFUSION_ADAPTER_PREPROCESSING_PARITY.csv`, `n=48` dev validation rows):** `8/8` models passed (`max_abs_diff = 0.0`) inside `no_fit_no_predict_firewall()` (Py3.14: `5/5`, Py3.11: `3/3`; zero `.pt` weights loaded).
- **L5 Temporal Sequence Parity (`AGRIFUSION_ADAPTER_TEMPORAL_PARITY.csv`):** `s1`, `s2`, `ls` all exact match on values (`atol=1e-6`), `channel_mask`, `pad_mask`, `time_offsets`, `avail_mask`, `lengths`.
