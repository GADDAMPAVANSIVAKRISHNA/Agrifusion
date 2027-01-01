# Frozen Preprocessing Integration

Verified exact transformed dimensions from authoritative code/artifacts:
- `S4_opt_xgboost_ph_clean`: `126` raw → **`130`** `float32` (native NaN preserved)
- `S1_ridge_oc_pct_clean`: `126` raw → **`208`** `float32` (Step 4 worker) / `float64` (adapter check)
- `S5_A10_random_forest_oc_pct_clean`: `44` raw → **`48`** `float32`
- `S6_D01_ph_clean`, `S6_D01_oc_pct_clean`: `44` raw → **`48`** `float32`
- `S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean`: `44` static → **`48`** `float32` + sequences `s1: (5, 7)`, `s2: (32, 7)`, `ls: (24, 5)`

Zero model fitting (`fit`, `fit_transform`, or `partial_fit`) invoked anywhere in inference or preprocessing.
