# Leakage-safe AgriFusion training dataset strategy

This is a future Phase 5 protocol only. No model was trained and no train/validation/test assignment was produced in this audit.

## 1. Freeze one label definition per model

1. Define one target, unit, source family, assay/extraction method, depth range, eligible date precision, and accepted quality flags before feature extraction.
2. Keep SHC available N/P/K (kg/ha) separate from WoSIS total N (g/kg), P retention (%), method-specific pH, and method-specific EC. Convert SOC units only when the measurement basis is compatible; never merge based on name alone.
3. Use only independently measured labels. SoilGrids is modeled and is not ground truth. If a SoilGrids prediction of the same target is proposed as an input, first establish whether the labeled observation contributed to that model; otherwise exclude it from the primary evaluation.
4. Exclude village aggregates from the point-label table. They have no GPS and may share survey lineage with SLUSI point records. If studied, build a separate aggregate-level dataset and split it by larger administrative/geographic groups.
5. Exclude absent or scientifically incompatible labels: WoSIS P retention is not available P, WoSIS has no exchangeable K, and no disease labels are currently integrated.

## 2. Establish independent groups before splitting

Create groups before any row-level split, normalization, or feature selection:

- All horizons/layers from one WoSIS profile share one `wosis_profile_id` group.
- Repeated SHC cycles/samples at the same farm/site must share a location group. The pilot's rounded-coordinate group is only a provisional key. Prefer stable upstream survey/location IDs plus a geodesic distance cluster with a documented tolerance.
- Also group duplicate/near-duplicate points across source IDs and map all points to a projected, metric spatial grid. Do not rely on the current 0.1/0.5-degree ID as a fixed 10/50 km block: longitude width changes with latitude and cell edges can split neighboring samples.
- For repeated field/cell feature extraction, group by source coordinate and acquisition footprint; all observations from one site must stay together.
- Keep any matching SHC village/year aggregates outside point-level folds.

## 3. Split design

Use a nested evaluation and publish the exact group IDs and random seed:

1. **Independent geography holdout:** reserve one or more complete states/agroclimatic regions (or a contiguous, buffered spatial region) as an untouched final test. Choose regions before fitting anything. When data volume permits, use at least two distinct held-out regions for sensitivity analysis.
2. **Spatial-block validation within development geography:** assign contiguous, projected equal-area spatial blocks (initial candidate width at least 50 km, tuned to the spatial autocorrelation scale) wholly to train or validation. Apply a buffer between split regions; never split adjacent blocks if the buffer is smaller than the estimated correlation range.
3. **Temporal validation:** for targets with sufficiently reliable exact dates, train on earlier cycles/years and validate on a later cycle. Keep the final temporal/geographic holdout separate from model selection. Year-only or ambiguous dates cannot support a subannual satellite match and should be excluded from such target-feature pairs.
4. **Group integrity check:** assert that `profile_or_survey_group_id`, coordinate clusters, and spatial blocks do not cross folds. Report near-neighbor distances across fold boundaries, not only exact coordinate duplicates.
5. If a valid geographic split leaves insufficient target coverage, report the target as not currently evaluable rather than falling back to a random row split.

Seed all deterministic grouping/sampling code (recommended fixed seed `42`) and record library versions, configuration hash, source snapshot identifiers, and block definitions. Publish a manifest mapping each immutable `sample_uid` to exactly one fold without exposing secrets.

## 4. Leakage-safe features and preprocessing

- Enforce `feature_acquisition_date <= exact_sampling_date`. For SHC, first require the reported date year to fall within its survey-cycle year range; mismatched or unparseable cycles are not temporal cutoffs. Historical weather windows must end no later than the sample date; omit forecast rows. With year-only dates, do not choose a convenient day from that year—exclude subannual imagery/weather or use only explicitly year-aggregated features with a separately justified protocol.
- For pre-launch WoSIS samples, do not substitute modern Sentinel/Landsat/ERA5 values. Terrain may be used as a static covariate with its own product/version and spatial-support caveat.
- Drop the target measurement and any direct transform of it from inputs. Exclude target-derived status classes, lab categories, same-sample summaries, and any model-generated target estimate that embeds the test label.
- Keep modality-specific units and bands separate until a documented sensor harmonization step is evaluated. Do not interpolate a missing sensor into a measured value.
- Preserve nulls and availability flags. Fit imputation, scaling, feature selection, PCA, harmonization parameters, and any other learned preprocessing only on the training partition; apply the frozen transforms to validation/test.
- Fit normalization per target/source where necessary, record fitted statistics, and never calculate global means/quantiles before splitting.
- For repeated features from one location, use only a time window available by the prediction/measurement date; deduplicate same scene/near-identical overlapping rasters.

## 5. Target quality and imbalance

Make a target-specific eligible table after split assignment. Store the reason each label is included/excluded: date precision, source, method, unit, depth, uncertainty, outlier/placeholder flags, coordinate quality, and duplicate/group policy.

For continuous targets, report sample counts, unique groups/blocks, spatial distribution, target distribution, missingness, and assay strata per fold. Avoid balancing by copying points. If reweighting is later tested, estimate weights on training data only and assess calibration/error by held-out geography and source.

For disease classification (only after verified field labels are acquired), define disease-negative controls and severity consistently; split by farm/site/date and spatial block before augmentation. Use class weights or group-aware sampling on training data only. Do not derive disease labels from NDVI/NDMI or other remote-sensing indices.

## 6. Reproducibility checks before model fitting

Validate one row per immutable source sample/horizon; no duplicate IDs; no train/test profile, coordinate-cluster, spatial-block, or temporal-window overlap; no future features; no target columns in the input matrix; training-only preprocessing; consistent source licensing; target-specific null handling; and a deterministic manifest/checksum. Record random seeds for selectors, models, and any stochastic preprocessing.
