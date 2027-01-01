# AgriFusion Random Forest interpretability report

## Methods

Two analyses are reported:

1. Impurity-based feature importance from fitted trees.
2. Permutation importance on validation MAE, with three repetitions.

Impurity importance is biased toward continuous/high-cardinality features and can be inflated by correlated predictors. Permutation importance is more directly validation-oriented but remains sensitive to correlated features.

## pH

Top impurity features:

1. `ter_tri_m`
2. `wx_30d_rh_mean_pct`
3. `wx_30d_wind_max_mean_kmh`
4. `wx_precip_30d_minus_90d_mm`
5. `wx_temp_30d_minus_90d_c`

Top permutation features:

1. `wx_30d_rh_mean_pct`
2. `wx_temp_30d_minus_90d_c`
3. `wx_90d_precip_sum_mm`
4. `ter_elevation_m`
5. `wx_30d_soil_moisture_0_7cm`

## Organic carbon

Top impurity features:

1. `ter_elevation_m`
2. `ter_tri_m`
3. `ter_slope_deg`
4. `wx_90d_soil_moisture_28_100cm`
5. `wx_30d_solar_rad_mean_mj_m2`

Top permutation features:

1. `ter_tri_m`
2. `ter_slope_deg`
3. `ter_elevation_m`
4. `wx_90d_soil_moisture_28_100cm`
5. `wx_90d_soil_moisture_7_28cm`

## Modality interpretation

Grouped importance was exported to the feature-importance CSV. No modality ablation or causal claim is made from importance values alone.
