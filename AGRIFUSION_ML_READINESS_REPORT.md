# AgriFusion AI/ML readiness assessment

**Audit date:** 2026-12-10  
**Scope:** Dataset suitability assessment only. No model was trained, tuned, or evaluated.

## Executive decision

The integrations make the platform technically multimodal, but they do **not** establish satellite-based soil prediction performance. No target is unconditionally approved for model training today. SHC has millions of stored values, but those counts are repeated survey records, not independent samples; exact coordinate repeats, unknown assay/depth metadata, missing dates, and nonuniform uncertainty must be resolved first. The expanded pilot completed 300 rows (200 SHC and 100 WoSIS); it measures data availability and eligibility, not model accuracy or generalization.

Counts below are active database label rows and are not counts of independent locations or final training examples. SHC eligible counts mean the stored `ml_base_eligible` flag plus a present target; they do not prove geospatial, temporal, assay, or satellite eligibility. The SHC table has 5,181,660 rows, 3,285,643 exact coordinate pairs, 699,784 missing dates, 78 dates from 2020–2022 assigned to the 2023–24 cycle, one future 2027 date (also outside that cycle), and 2,333,276 rows in repeated-coordinate groups. The audit now rejects cycle-mismatched/unknown SHC dates as temporal cutoffs; the source-reported date remains visible for audit. The WoSIS dataset has 1,192 horizons (216 spatially eligible), only 43 circa-100 m profiles, and sampling years 1963–2014.

## Target-by-target classification

| Target | Stored labels / usable-count evidence | Classification | Evidence and conditions |
|---|---:|---|---|
| Soil pH | SHC: 5,160,419 values; 4,452,391 base-eligible rows. WoSIS: 896 pH-H2O, 278 pH-CaCl2, and 262 pH-KCl observation rows (methods must remain distinct). | **Conditionally suitable** | Ample nominal labels and plausible environmental/spectral association. Do not pool pH reagents or claim predictive validity from record count. SHC pH method/depth/coordinate accuracy are not verified; require exact date, location-group, source-specific split and independent regional test. |
| Soil organic carbon | SHC OC: 5,156,937 values; 4,452,391 base-eligible. WoSIS: 1,102 SOC rows across 201 profiles, stored in g/kg with method distinctions. | **Conditionally suitable** | Strongest candidate for a source-specific baseline after assay/unit/depth filtering, duplicate grouping and location/date checks. SHC `%` and WoSIS `g/kg` are not pooled automatically; Walkley–Black and other methods vary. |
| Nitrogen | SHC available N: 4,301,363 values; 3,776,286 base-eligible. WoSIS total N: 231 rows across 47 profiles. | **Conditionally suitable (SHC available-N target only)** | Create a standalone SHC available-N target; do not combine it with WoSIS total N. High zero/outlier/missingness and management/fertilizer confounding require robust filtering, management covariates, and grouped spatial testing. The 231 WoSIS total-N values are too sparse and incompatible as additional labels. |
| Phosphorus | SHC available P: 5,147,729 values; 4,428,088 base-eligible. WoSIS phosphorus retention: 62 rows / 7 profiles. | **Requires additional data** | WoSIS P retention measures sorption, not plant-available Olsen/Bray P. SHC P is management-sensitive; reported village-level median within-village CV is 0.542 in the audited Andhra Pradesh subset. The extractant/method is not retained per point. Add assay and fertilizer/management history, then evaluate on spatially independent farms. |
| Potassium | SHC available K: 5,157,125 values; 4,434,313 base-eligible. WoSIS exchangeable K: **0** imported rows. | **Requires additional data** | High within-village SHC variation (reported median CV 0.384 in the same audited subset) and strong fertilizer-management effects limit satellite-only prediction. Record extractant/lab method and management; keep P/K as source-specific targets and do not infer them from broad nutrient availability counts. |
| Electrical conductivity | SHC: 5,159,186 values; 4,450,058 base-eligible. WoSIS: 137 (1:2), 311 (1:2.5), 296 (saturated paste) measurement rows. | **Conditionally suitable** | Keep extraction methods separate; salinity and surface conditions may be detectable in some settings but no cross-validated satellite predictability has been demonstrated. Exact method, climate/irrigation context and spatial holdout are required. |
| Sulphur | SHC: 4,867,088 values; 4,278,334 base-eligible. WoSIS equivalent: **0**. | **Requires additional data** | No WoSIS cross-source validation and SHC point assay details are insufficient. Acquire verified, method-tagged labels plus management/soil context before claiming satellite sensitivity. |
| Zinc | SHC: 5,021,921 values; 4,401,418 base-eligible. WoSIS equivalent: **0**. | **Requires additional data** | Not a direct optical target; high within-soil management and availability variation, and no method/coordinate validation by sample. Requires field/lab reference expansion. |
| Iron | SHC: 5,000,827 values; 4,404,671 base-eligible. WoSIS equivalent: **0**. | **Requires additional data** | Spectral associations can reflect soil color/mineralogy, not plant-available Fe; method/plant-availability distinctions and independent lab validation are missing. |
| Copper | SHC: 4,959,535 values; 4,359,430 base-eligible. WoSIS equivalent: **0**. | **Requires additional data** | Trace nutrient availability is management- and chemistry-sensitive; available-row count is not evidence that satellite pixels resolve it. Add method-tagged independent samples. |
| Manganese | SHC: 4,997,662 values; 4,403,737 base-eligible. WoSIS equivalent: **0**. | **Requires additional data** | Indirect spectral/environmental relationships are not enough to validate a plant-available target. Requires method-specific, spatially independent field data. |
| Boron | SHC: 4,292,940 values; 3,770,341 base-eligible. WoSIS equivalent: **0**. | **Requires additional data** | Largest SHC flagged-zero/outlier count among several targets (737,664 in source audit); the record count is not a clean usable independent-label count. Requires improved lab/provenance and independent validation. |
| Other fertility properties (texture, CEC, bulk density, water retention, carbonate) | WoSIS property rows range from 8 ECEC to 1,102 SOC; SoilGrids contains 12 modeled field-layer records. | **Requires additional data** | WoSIS counts are sparse and include highly uncertain locations/legacy dates. SoilGrids is modeled and cannot serve as independent truth. Texture closure/method and spatial support must be verified per target. |
| Crop disease risk | Verified georeferenced field disease labels in current repository/database: **0**. PlantDoc: 2,598 image records; PlantVillage: 54,306 leaf images (image tasks, not satellite labels). | **Currently unsuitable** | No field GPS/date/crop/severity/ground-verified disease labels are integrated. Do not synthesize labels from NDVI/NDMI/SAR/thermal features. See [crop disease assessment](./AGRIFUSION_CROP_DISEASE_DATASET_ASSESSMENT.md). |

No target currently meets the **Ready for baseline model development** bar because no target-specific spatial/temporal holdout has been evaluated and SHC assay/depth/location metadata remain incomplete. pH, OC, SHC available-N and EC are conditional candidates, not promises of useful prediction.

## Expanded 300-record pilot

The resumable pilot contains 200 SHC points and 100 WoSIS horizons. SHC coverage spans 30 states and cycle counts are 14 from 2017–19 (all date-missing audit rows), 114 from 2023–24, and 72 from 2024–25. The 100 WoSIS horizons cover depths from 0 to 305 cm; positional uncertainty is 60 circa-100 m, 5 at 1–10 km, and 35 over 10 km.

| Pilot result | Count | Share / interpretation |
|---|---:|---|
| Complete (all five environmental modalities plus soil label) | 117 | 39.0% |
| Partial modality availability | 90 | 30.0% |
| Excluded / terrain-only / imprecise / pre-satellite | 93 | 31.0% |
| Failed across all external modalities | 0 | Individual modality read failures still occurred. |
| SHC cycle/date-eligible rows | 186 | 14 missing-date SHC audit rows are not temporally eligible. |
| WoSIS rows eligible after date and spatial rules | 0 | All 60 circa-100 m WoSIS pilot rows had year-only dates; the 21 exact-day rows had 1–10 km or >10 km positional uncertainty. |
| Future satellite acquisitions after label date | 0 | Checked for Sentinel-1, Sentinel-2, and Landsat. Historical weather requests are upper-bounded by the eligible sample date; weather future/forecast exclusion is covered by extractor logic and regression tests, but per-day weather source dates are not retained in the flattened pilot. |
| S1 raster-read errors | 20 | 19 raster-read failures and one HTTP 403; not total-row failures. |

| Modality | Available | Missing |
|---|---:|---:|
| Sentinel-1 | 159 / 300 | 47.00% |
| Sentinel-2 NDVI point feature | 141 / 300 | 53.00% |
| Landsat | 157 / 300 | 47.67% |
| Historical weather windows | 207 / 300 | 31.00% |
| Terrain | 296 / 300 | 1.33% |

SHC pilot target availability is shown as **present / date-eligible / date-eligible with at least one satellite modality**. These are pilot counts, not final trainable counts:

| SHC target | Present | Eligible | Eligible + satellite |
|---|---:|---:|---:|
| pH | 200 | 186 | 180 |
| Organic carbon (%) | 200 | 186 | 180 |
| Available N (kg/ha) | 177 | 163 | 157 |
| Available P (kg/ha) | 190 | 176 | 170 |
| Available K (kg/ha) | 189 | 175 | 169 |
| EC (dS/m) | 200 | 186 | 180 |
| Sulphur (ppm) | 160 | 146 | 143 |
| Zinc (ppm) | 181 | 167 | 161 |
| Iron (ppm) | 183 | 169 | 163 |
| Copper (ppm) | 177 | 163 | 157 |
| Manganese (ppm) | 174 | 160 | 154 |
| Boron (ppm) | 132 | 132 | 127 |

WoSIS pilot measurements present: SOC 68, pH-H2O 44, total N 7, clay 44, and CEC 83. After combining exact-day eligibility with positional eligibility, each has **0 usable rows**. Do not combine these zero eligible counts with the larger SHC available-nutrient counts.

The 300-row run took 506.66 seconds in its final resumable extraction pass; it reused checkpointed rows from an interrupted larger trial. A final checkpoint canonicalization pass took 6.75 seconds, revalidated all 300 unique rows, and extracted no new remote features. Modality missing percentages overlap and must not be summed as unique excluded records. The validated Parquet and per-row provenance are accompanied by a manifest in the pilot directory.

## Cross-source and statistical cautions

- The SHC manifest reports raw outlier/zero cells: N 736,746; P 29,820; K 22,938; OC 21,645; pH 17,244; EC 2,445; S 223,375; Zn 98,366; Fe 105,212; Cu 143,868; Mn 106,261; B 737,664. The ETL masks target-specific invalid cells, but remaining eligible rows still need assay/location review.
- SHC available N/P/K are source-specific available/extractable measures. WoSIS total N, P retention and missing exchangeable K are chemically different or unavailable; never merge based on nutrient name.
- More than two million SHC rows occur at repeated exact coordinates. Repeated cycles and samples must be grouped, and near-duplicates across source IDs must also be clustered.
- SHC cycle/date cross-check found 78 2020–2022 dates assigned to 2023–24 and one future 2027 date. All 733,193 dated 2024–25 records and the 2023/2024 dates in 2023–24 fall within their reported cycle-year ranges. Only cycle-consistent exact dates may be used for subannual satellite/weather matching.
- SHC village-year rows are aggregated counts, have no GPS, and may share lineage with points. Do not include them as independent point labels.
- WoSIS dates are mostly historical and imprecise. The strict eligibility helper rejects year-only/missing dates and future dates; exact old dates can still be before a sensor launch.
- SoilGrids is a modeled 250 m prediction surface. Its modeled pH/SOC/N or physical-property estimates are not new measured labels; overlap with its training observations must be considered before using same-target predictions as features.
- NDVI, SAR indices, LST, terrain, and reanalysis are covariates/proxies. Feature presence alone does not demonstrate that they predict a soil assay.

## Phase 5 gate recommendations

1. Treat the 300-row pilot as an availability screen only; expand it only after optimizing request batching and caching, and publish target counts after assay, depth, coordinate, duplicate-group and feature-mask criteria.
2. Obtain SHC measurement method/depth/coordinate-accuracy metadata and check the one invalid coordinate and one future date.
3. Keep source/method-specific pH, OC, EC and available-N targets; acquire method-tagged P/K and micronutrient reference observations with management history.
4. Build the independent geographic/spatial/temporal splits before any fit or preprocessing, following [AGRIFUSION_DATA_SPLITTING_STRATEGY.md](./AGRIFUSION_DATA_SPLITTING_STRATEGY.md).
5. Collect verified field disease observations before any satellite disease-risk model is attempted.
