# Operational-Strict Date Shift Evaluation (Scenarios A / B / C)

Matched authorized development sample: **`n=160` dev fixtures** (weather raw daily from `agrifusion_era5_cache.sqlite`) + **all `n=8,500` dev rows** for satellite Day-0 incidence. Zero external calls, zero `test`/`confirmatory`/target access. Full table: `AGRIFUSION_OPERATIONAL_DATE_SENSITIVITY.csv`.

## 1. Scenario Definitions
- **Scenario A (`legacy_research`):** Weather `[D-89, D]` (90d inclusive), Sat `[D-45, D]` / `[D-60, D]`.
- **Scenario B (Day-0 dropped, shortened):** Weather `[D-89, D-1]` (**89d** — NEVER silently substituted for 90d!), Sat `[D-45, D-1]` / `[D-60, D-1]`.
- **Scenario C (Strict shifted full-length):** Weather `[D-90, D-1]` (**90d**), Sat `[D-46, D-1]` / `[D-61, D-1]` *(note: day `-46`/`-61` is NOT stored in cached sequence JSONs, so Scenario C satellite shifting requires fresh GEE extraction — never fabricated).*

## 2. Weather 90d Coverage & Key Feature Sensitivity (`n=160` Matched)
- **Mean 90d Coverage Days:** `A = 90.0`, `B = 89.0`, `C = 89.24` (`C` full 90d available in **`39/160`** cached grids; remaining `121/160` only cached back to `D-89`).
- **OOD Flagged Rows (`n=160`):** `A = 13`, `B = 13`, `C = 13` (no flip from weather shift alone).

| Feature | `B − A` (Shortened 89d) | `C − A` (Shifted 90d) |
|---|---|---|
| `wx_7d_temp_mean_c` | `mean|Δ|=0.17621`, `max|Δ|=0.761`, `99.38%` changed | `mean|Δ|=0.27983`, `max|Δ|=1.338`, `100.0%` changed |
| `wx_7d_precip_sum_mm` | `mean|Δ|=4.97281`, `max|Δ|=70.14`, `64.38%` changed | `mean|Δ|=4.98212`, `max|Δ|=69.3`, `73.75%` changed |
| `wx_30d_temp_mean_c` | `mean|Δ|=0.066`, `max|Δ|=0.247`, `99.38%` changed | `mean|Δ|=0.11446`, `max|Δ|=0.398`, `98.75%` changed |
| `wx_30d_precip_sum_mm` | `mean|Δ|=4.97206`, `max|Δ|=70.14`, `61.25%` changed | `mean|Δ|=4.69431`, `max|Δ|=70.13`, `75.0%` changed |
| `wx_30d_et0_sum_mm` | `mean|Δ|=4.03306`, `max|Δ|=10.68`, `100.0%` changed | `mean|Δ|=1.32463`, `max|Δ|=5.04`, `100.0%` changed |
| `wx_90d_temp_mean_c` | `mean|Δ|=0.04341`, `max|Δ|=0.136`, `99.38%` changed | `mean|Δ|=0.04758`, `max|Δ|=0.179`, `99.38%` changed |
| `wx_90d_precip_sum_mm` | `mean|Δ|=4.9725`, `max|Δ|=70.13`, `62.5%` changed | `mean|Δ|=5.01906`, `max|Δ|=70.13`, `65.0%` changed |
| `wx_90d_et0_sum_mm` | `mean|Δ|=4.03369`, `max|Δ|=10.67`, `100.0%` changed | `mean|Δ|=3.50294`, `max|Δ|=10.67`, `100.0%` changed |

## 3. Satellite Day-0 Incidence Across ALL `8,500` Dev Rows
- **Sentinel-1:** `1110` rows (`13.06%`) contain Day-0 obs; **`18`** rows lose the entire S1 modality if Day-0 is excluded.
- **Sentinel-2:** `1044` rows (`12.28%`) contain Day-0 obs; **`2`** rows lose the entire S2 modality if Day-0 is excluded.
- **Landsat 8/9:** `756` rows (`8.89%`) contain Day-0 obs; **`3`** rows lose the entire LS modality if Day-0 is excluded.
- **Publication Timestamp Gap:** Archive metadata lacks historical *as-of* ingest timestamps (`as_of_publication_timestamp_available = False`); therefore observation-date sensitivity is quantified, while proven historical as-of operational availability remains unverified.
