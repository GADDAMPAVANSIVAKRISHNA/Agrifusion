"""Phase 8 Step 1 — Read-Only Compatibility & Deployment Gate Matrix Builder.

Strictly read-only audit script:
- ZERO model inference or training (never imports torch/xgboost/sklearn/joblib).
- ZERO external API/satellite/weather calls.
- ZERO database writes or protected confirmatory label reads.
- ZERO edits outside `services/api/model_development/phase8_step1_output/`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(r"C:\OpenFarm\OpenFarm")
OUT_DIR = ROOT / "services" / "api" / "model_development" / "phase8_step1_output"
MAT_DIR = OUT_DIR / "matrices"

VALID_STATUSES = {
    "EXACT_MATCH",
    "PARTIAL_MATCH",
    "TRANSFORM_REQUIRED",
    "SOURCE_MISMATCH",
    "TEMPORAL_MISMATCH",
    "SPATIAL_MISMATCH",
    "MISSING",
    "NOT_VERIFIED",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_predictor(name: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Classify each of the 126 approved predictors strictly from verified source code audit."""
    mod = meta["modality"]
    sub = meta.get("sub_group", "")
    tw = meta.get("temporal_window", "")
    units = meta.get("units", "")
    src = meta.get("source_dataset", "")
    formula = meta.get("engineering_method", "")
    miss = meta.get("missing_value_handling", "")
    phys = meta.get("physical_meaning", "")

    # Default fields
    spatial_res = "unknown"
    spatial_method = "20-30 m point buffer"
    live_equiv = "None"
    live_code = "None"
    live_db = "None"
    num_compat = "No"
    sem_compat = "No"
    status = "MISSING"
    flags: list[str] = []
    correction = ""
    risk = "HIGH"
    val_req = ""

    if mod == "sentinel1":
        spatial_res = "10 m GRD IW"
        spatial_method = "20 m point buffer, single dominant orbit, unsmoothed sigma0 linear power"
        flags.append("sigma0_vs_gamma0_and_lee_filter")
        flags.append("point_buffer_vs_polygon")
        live_code = "services/api/app/core/sar_processing.py; services/api/app/tasks/sar.py"
        live_db = "public.sar_observations"
        if any(k in name for k in ("45d", "scene_count", "temporal", "std", "min", "max", "median", "iqr", "range", "slope", "trend", "delta")):
            status = "MISSING"
            live_equiv = "Not stored (single-scene snapshot only)"
            correction = "Compute 45-day lookback rolling stats & scene counts over aligned sigma0 (or retrain on gamma0) observations."
            val_req = "Parity test against GEE S1_GRD_FLOAT 45d series on >=20 points."
        else:
            status = "SOURCE_MISMATCH"
            live_equiv = "Planetary Computer sentinel-1-rtc gamma0 + 3x3 Lee filter polygon zonal mean"
            correction = "Do NOT feed gamma0 Lee-filtered SAR into sigma0-trained models; either fetch GEE S1_GRD_FLOAT sigma0 or retrain on PC RTC gamma0."
            val_req = "Paired radiometric bias/RMSE audit (sigma0 vs gamma0) across flat and sloped terrain."
        num_compat = "Incompatible (sigma0 vs gamma0 + Lee smoothing)"
        sem_compat = "Partial (same polarization/RVI concept, different backscatter convention)"
        risk = "CRITICAL"

    elif mod == "sentinel2":
        spatial_res = "10 m / 20 m optical"
        spatial_method = "20 m point buffer, SCL {0,1,3,8,9,10} cloud mask"
        flags.append("point_buffer_vs_polygon")
        live_code = "services/api/app/tasks/pipeline.py; services/api/app/tasks/indices.py"
        live_db = "public.raster_layers; public.field_stats"
        # Check whether it's one of the 5 live COG indices (latest mean only)
        live_5 = ("s2_ndvi_mean", "s2_evi_mean", "s2_savi_mean", "s2_ndwi_mean", "s2_ndmi_mean")
        if name in live_5:
            status = "SPATIAL_MISMATCH"
            live_equiv = f"Live polygon zonal mean COG ({name.split('_')[1].upper()})"
            num_compat = "Close formula (PB>=04.00 scaling verified Phase 3), polygon vs 20 m buffer"
            sem_compat = "Yes (same spectral index)"
            correction = "Validate 20 m point-buffer vs field-polygon zonal mean and align SCL cloud mask threshold."
            risk = "MEDIUM"
            val_req = "Point-vs-polygon zonal comparison across Field 11 & Field 43 + 20 validation points."
        elif "45d" in name or "count" in name or "std" in name or "min" in name or "max" in name or "median" in name or "delta" in name or "trend" in name or "temporal" in name:
            status = "MISSING"
            live_equiv = "Not persisted as 45-day summary stats"
            num_compat = "Not computed live"
            sem_compat = "Partial"
            correction = "Extend pipeline/db to aggregate 45-day clear-pixel temporal summary stats matching training lookback."
            risk = "HIGH"
            val_req = "Verify identical lookback cutoff (<= ref_date) and SCL mask against GEE S2_SR_HARMONIZED."
        else:
            status = "MISSING"
            live_equiv = "Raw band / red-edge / BSI zonal mean not persisted (only 5 COG indices saved)"
            num_compat = "Not persisted live"
            sem_compat = "Missing in live DB"
            correction = "Extend S2 worker (`tasks/pipeline.py`) to persist zonal means of B2..B12, NDRE1/2, CI_rededge, and BSI."
            risk = "HIGH"
            val_req = "Compare live Element84 S2 L2A PB04+ reflectance vs GEE S2_SR_HARMONIZED within 1e-3."

    elif mod == "landsat":
        spatial_res = "30 m optical / ~100 m TIRS thermal"
        spatial_method = "30 m point buffer, QA_PIXEL bits 0..5 + QA_RADSAT"
        flags.append("point_buffer_vs_polygon")
        live_code = "services/api/app/core/landsat_processing.py; services/api/app/tasks/landsat.py"
        live_db = "public.landsat_observations"
        if name == "ls_lst_c_usable":
            status = "TRANSFORM_REQUIRED"
            flags.append("cross_weather_qa_dependency")
            live_equiv = "Raw polygon zonal LST (no cross-weather |LST - air| > 25C & LST < 0C quarantine)"
            num_compat = "Partial (same USGS C2 scale/offset, missing quarantine rule)"
            sem_compat = "Partial"
            correction = "Implement exact cross-weather LST physical quarantine rule using ERA5-Land 30d mean air temp."
            risk = "HIGH"
            val_req = "Verify identical quarantine flags on negative/cold-cloud LST outliers."
        elif any(k in name for k in ("60d", "count", "temporal", "std", "min", "max", "median", "delta", "trend", "range")):
            status = "MISSING"
            live_equiv = "Not stored as 60-day sequence/summary statistics"
            num_compat = "Not computed live"
            sem_compat = "Partial"
            correction = "Aggregate 60-day Landsat C2 L2 chronological observations with QA_PIXEL + QA_RADSAT masking."
            risk = "HIGH"
            val_req = "Verify 60d cutoff & observation count parity vs GEE LC08/LC09."
        elif name in ("ls_ndvi_mean", "ls_bsi_mean", "ls_ndmi_mean", "ls_savi_mean", "ls_evi_mean", "ls_ndwi_mean"):
            status = "SPATIAL_MISMATCH"
            live_equiv = "Live Planetary Computer landsat-c2-l2 polygon zonal mean"
            num_compat = "Same USGS C2 scaling (0.0000275*DN - 0.2), polygon vs 30 m point buffer"
            sem_compat = "Yes"
            correction = "Validate polygon vs 30 m point buffer (especially thermal mixed-pixel noise on <1 ha fields)."
            risk = "MEDIUM"
            val_req = "Paired comparison vs GEE LC08/LC09 C2 L2."
        else:
            status = "PARTIAL_MATCH"
            live_equiv = "Planetary Computer landsat-c2-l2 band (not all raw bands persisted in DB table)"
            num_compat = "Same USGS C2 L2 scaling; persistence/support differs"
            sem_compat = "Yes (matching optical band / QA semantics)"
            correction = "Persist required raw SR band & ST_QA zonal means in inference feature payload."
            risk = "MEDIUM"
            val_req = "Confirm live SR band scaling and polygon vs 30 m point buffer tolerance."

    elif mod == "weather":
        spatial_res = "~11.1 km (0.1 deg ERA5-Land)"
        spatial_method = "ERA5-Land grid cell covering sampling point"
        live_code = "services/api/app/core/weather_features.py (archive) — DO NOT use tasks/weather.py (IFS forecast alias hazard)"
        live_db = "Not cached in training schema (live calls open_meteo_era5_land_archive); weather_daily table uses mixed IFS depths"
        flags.append("latency_5d_archive_lag")
        if "et0" in name.lower():
            status = "SOURCE_MISMATCH"
            flags.append("et0_bias_minus_0_900_mm_day")
            live_equiv = "open_meteo_era5_land_archive FAO-56 ET0 (systematic -0.900 mm/day bias vs GEE)"
            num_compat = "Biased (MAE 0.973 mm/day vs GEE ERA5-Land)"
            sem_compat = "Yes (FAO-56 reference ET0)"
            correction = "Do NOT apply arbitrary constants; either fetch GEE ERA5-Land ET0, retrain on Open-Meteo ET0, or isolate ET0 sensitivity before serving."
            risk = "HIGH"
            val_req = "Paired GEE vs Open-Meteo ET0 check across Indian agroclimatic zones."
        elif "soil_moist" in name.lower() or "sm_" in name.lower():
            status = "TRANSFORM_REQUIRED"
            flags.append("ifs_depth_alias_hazard_in_weather_daily")
            live_equiv = "weather_features.py ERA5-Land 0-7/7-28/28-100 cm (safe); weather_daily aliases IFS 0-1 cm (UNSAFE)"
            num_compat = "High fidelity via weather_features.py (-0.0062 m3/m3); incompatible via weather_daily"
            sem_compat = "Yes via weather_features.py; NO via weather_daily"
            correction = "Route inference EXCLUSIVELY through weather_features.py (archive ERA5-Land), never weather_daily."
            risk = "HIGH"
            val_req = "Schema test enforcing archive-only depth labels 0-7/7-28/28-100 cm."
        else:
            status = "PARTIAL_MATCH"
            live_equiv = "open_meteo_era5_land_archive via weather_features.py (Temp bias -0.067 C, VPD +0.079 kPa)"
            num_compat = "High fidelity (archive-only; exclude forecast days)"
            sem_compat = "Yes"
            correction = "Enforce strict archive cutoff (reference_date <= latest_archive_date, ~5-7d lag) and UTC/IST date alignment."
            risk = "MEDIUM"
            val_req = "Compare 7/14/30/60/90d aggregates vs GEE ERA5-Land on >=25 Indian locations."

    elif mod == "terrain":
        spatial_res = "30 m Copernicus DEM (~90 m MERIT Hydro for TWI)"
        spatial_method = "Point pixel extraction (training) vs polygon zonal mean (live)"
        live_code = "services/api/app/core/terrain_features.py"
        live_db = "public.field_terrain"
        if "twi" in name.lower() or "flow" in name.lower() or "drain" in name.lower():
            status = "SOURCE_MISMATCH"
            flags.append("merit_hydro_vs_local_3km_d8")
            live_equiv = "Local 3x3 km Priority-Flood D8 TWI proxy (NO MERIT Hydro)"
            num_compat = "Divergent hydrography proxy (different catchment truncation & resolution)"
            sem_compat = "Partial (both represent wetness index, physically different computation)"
            correction = "Serve global MERIT/Hydro/v1_0_1 raster COG or retrain models on identical 3x3 km D8 TWI."
            risk = "HIGH"
            val_req = "Direct numerical distribution comparison of MERIT TWI vs 3x3 km D8 TWI."
        else:
            status = "SPATIAL_MISMATCH"
            flags.append("point_buffer_vs_polygon")
            live_equiv = "Element84 cop-dem-glo-30 polygon zonal mean (UTM projected)"
            num_compat = "High on 30 m grid (same DEM family, Horn slope/aspect/TRI); polygon smoothing vs point pixel"
            sem_compat = "Yes"
            correction = "Validate polygon mean vs point pixel over sloped and flat fields."
            risk = "LOW"
            val_req = "Point-vs-polygon terrain summary check on Field 11 & Field 43."

    assert status in VALID_STATUSES
    return {
        "research_feature_name": name,
        "modality": mod,
        "sub_group": sub,
        "research_source": src,
        "research_formula": formula,
        "physical_meaning": phys,
        "units": units,
        "scaling": "See research_formula (harmonized reflectance/dB/C/SI)",
        "spatial_resolution": spatial_res,
        "spatial_extraction_method": spatial_method,
        "temporal_lookback_window": tw,
        "temporal_aggregation": sub,
        "qa_method": "SCL/QA_PIXEL/QA_RADSAT + physical plausibility screening" if mod in ("sentinel2", "landsat") else ("Orbit & linear-power ratio check" if mod == "sentinel1" else "Reanalysis QC / DEM void check"),
        "training_missing_value_handling": miss,
        "live_application_equivalent": live_equiv,
        "live_source_code_location": live_code,
        "live_database_location": live_db,
        "numerical_compatibility": num_compat,
        "semantic_compatibility": sem_compat,
        "primary_status": status,
        "overlap_flags": ";".join(flags),
        "required_correction": correction,
        "deployment_risk": risk,
        "validation_requirement": val_req,
    }


def build_model_serving_matrix() -> pd.DataFrame:
    reg8 = json.loads((ROOT / "AGRIFUSION_FINAL_MODEL_REGISTRY.json").read_text(encoding="utf-8"))
    ex = json.loads((ROOT / "AGRIFUSION_CONFIRMATORY_EXECUTION_MANIFEST.json").read_text(encoding="utf-8"))
    cons = json.loads((ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json").read_text(encoding="utf-8"))
    prim = pd.DataFrame(cons["confirmatory_primary_cohort_a"])
    mt_meta = cons["multitask_architecture_metadata"]
    hashes = ex["frozen_model_and_preprocessor_hashes"]
    rt_envs = ex["runtime_environments"]

    rows = []
    for role_key, info in reg8["selections"].items():
        mid = str(info["model_id"])
        rt_key = str(info["runtime_env"])
        rt_info = rt_envs[rt_key]
        h_list = hashes[mid]
        total_bytes = sum(int((ROOT / it["path"]).stat().st_size) for it in h_list)
        primary_art = str(info["artifact_path"])
        primary_sha = ""
        for it in h_list:
            if it["path"].replace("\\", "/") == primary_art.replace("\\", "/") or Path(it["path"]).name.endswith(("model.json", "model.joblib", "model.pt")):
                primary_sha = it["sha256"]
                break
        if not primary_sha and h_list:
            primary_sha = h_list[0]["sha256"]

        # Confirmatory metrics summary (separate heads if multitask)
        m_sub = prim[prim["model_id"] == mid]
        conf_note = " | ".join(
            f"{r['target_name']}: MAE={r['mae']:.6f}, RMSE={r['rmse']:.6f}, R2={r['r2']:.6f}"
            for _, r in m_sub.sort_values("target_name").iterrows()
        )
        is_mt = mid in ("S7_M03", "S7_M05")
        is_seq = mid in ("S7_M03", "S7_M05", "S6_D05_moddrop15_ph_clean")
        in_dim = (
            "126 raw -> 130/208 preprocessed" if "126" in str(info.get("modality_scope", ""))
            else ("S1(7d,45d)+S2(7d,45d)+LS(5d,60d) + 44 static -> 48" if is_seq else "44 static -> 48 (+4 miss flags)")
        )
        seq_req = "Yes (S1 45d, S2 45d, LS 60d + pad/avail masks)" if is_seq else "No (tabular static only)"
        rec_batch_ms = (
            mt_meta["M03"]["recorded_confirmatory_batch_ms_n948"] if mid == "S7_M03"
            else (mt_meta["M05"]["recorded_confirmatory_batch_ms_n948"] if mid == "S7_M05" else "See step4_execution_log (CPU)")
        )
        rows.append({
            "model_id": mid,
            "role_key": role_key,
            "role_label": info.get("role_label"),
            "architecture": info.get("model_family"),
            "targets": info.get("target"),
            "artifact_path": primary_art,
            "preprocessor_path": str(info.get("preprocessor_path") or "embedded_in_pipeline"),
            "primary_sha256": primary_sha,
            "bundle_file_count": len(h_list),
            "bundle_total_bytes": total_bytes,
            "bundle_total_kb": round(total_bytes / 1024.0, 1),
            "param_count": info.get("param_count"),
            "model_format": "XGBoost JSON" if "xgboost" in str(info.get("model_family")) else ("joblib pickle (trusted local only)" if rt_key == "python311_tabular" else "PyTorch state_dict (.pt) + meta JSON"),
            "required_python_version": rt_info["python"],
            "required_packages": json.dumps(rt_info),
            "input_dimensions": in_dim,
            "expected_dtype": "float32 (torch) / float64->float32 (sklearn/xgb)",
            "sequence_required": seq_req,
            "missing_value_handling": "Native NaN branch (XGB) / train-fold median+indicator (RF,Ridge,MLP,CNN)",
            "output_units": "pH units" if info.get("target") == "ph_clean" else ("% OC" if info.get("target") == "oc_pct_clean" else "pH units & % OC (separate heads)"),
            "recorded_batch_ms_n948": rec_batch_ms,
            "cpu_gpu_requirement": "CPU-only (no GPU needed)",
            "memory_footprint_est": "Low (<250 MB resident per worker; unmeasured without new inference)",
            "confirmatory_cohort_a_summary": conf_note,
            "deployment_readiness": "BLOCKED (Phase 8 Gates 2–10 pending)",
            "compatibility_tier": (
                "Tier A (Wx+Ter static only — fastest adapter path)" if mid in ("S6_D01_oc_pct_clean", "S5_A10_random_forest_oc_pct_clean", "S6_D01_ph_clean")
                else ("Tier C (Full 126 tabular — S1/S2/LS blockers)" if mid in ("S4_opt_xgboost_ph_clean", "S1_ridge_oc_pct_clean")
                      else "Tier D (1D Temporal Sequences + static — full sequence store needed)")
            ),
            "key_limitation": (
                "S1_ridge produced 2 unclipped negative OC predictions under |z|>5 OOD extrapolation" if mid == "S1_ridge_oc_pct_clean"
                else ("Experimental OC (R2 95% CI crosses 0; high-OC underprediction)" if "oc_pct_clean" in str(info.get("target")) else "No calibrated field-level prediction intervals; point-to-polygon unvalidated")
            ),
        })
    return pd.DataFrame(rows)


def build_deployment_gates() -> pd.DataFrame:
    gates = [
        ("Gate 1", "Frozen model artifact integrity", "PASS", "LOW", "Phase 6–7 integrity", "All 9 historical checksum suites passed (incl. 25/25 selected model/preprocessor hashes, 70/70 Step 6, 71/71 Step 5).", "Maintain read-only artifact mount & SHA-256 verification on service startup.", "Startup hash check rejects mutated artifacts."),
        ("Gate 2", "Exact feature schema and preprocessing parity", "BLOCKED", "CRITICAL", "Phase 7 Blocker #1 (Schema Parity)", "0/126 live predictors are EXACT_MATCH; static 44 features have weather ET0 bias & MERIT TWI proxy divergence; preprocessor requires exact column order.", "Implement versioned inference feature adapter matching AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json & frozen preprocessors.", "100% column order, dtype & numerical parity <=1e-5 on reference fixtures."),
        ("Gate 3", "Satellite source compatibility", "BLOCKED", "CRITICAL", "Phase 7 Blocker #1 (Schema Parity)", "Live S1 uses PC RTC gamma0 + 3x3 Lee filter vs training GEE sigma0 unsmoothed; live S2 persists only 5 COG indices (missing raw bands/red-edge/BSI/45d stats); live LS lacks 60d seq & quarantine rule.", "Either align GEE extraction adapter or retrain models on live PC/Element84 conventions in future authorized cycle.", "Zero unvalidated radiometric convention mixing (sigma0 != gamma0)."),
        ("Gate 4", "Weather source compatibility", "PARTIAL", "HIGH", "Phase 7 Blocker #1 (Schema Parity)", "weather_features.py uses open_meteo_era5_land_archive (Temp -0.067 C, VPD +0.079 kPa), but tasks/weather.py aliases IFS depths & FAO ET0 has -0.900 mm/day bias vs GEE.", "Route inference solely via weather_features.py (archive-only); resolve ET0 bias scientifically (GEE ET0 or retrain).", "Archive-only enforcement + ET0 bias audit resolved + zero forecast mixing."),
        ("Gate 5", "Terrain compatibility", "PARTIAL", "HIGH", "Phase 7 Blocker #1 (Schema Parity)", "Copernicus DEM elev/slope/aspect/TRI align closely (polygon vs point smoothing), but live 3x3 km D8 TWI proxy diverges from training MERIT/Hydro/v1_0_1 TWI.", "Serve MERIT Hydro TWI raster tile or calibrate/retrain on D8 TWI.", "MERIT Hydro parity verified or documented model retraining completed."),
        ("Gate 6", "Temporal availability and historical cutoff validation", "PARTIAL", "HIGH", "Phase 7 Blocker #1 (Schema Parity)", "Archive ERA5-Land lags ~5–7 days; 312/946 land sites retained Day-0 spectral summaries in 126-pred models; zero future observations verified in research.", "Enforce reference_date <= latest_archive_date & obs_date < reference_date (strict pre-Day-0 option).", "Automated tests reject future timestamps and forecast-date mixing."),
        ("Gate 7", "Point-to-polygon scientific validation", "BLOCKED", "CRITICAL", "Phase 7 Blocker #2 (Spatial Support)", "Models trained on 20–30 m point buffers; live fields (Field 11: 0.98 ha, Field 43: 4.47 ha) are irregular MultiPolygons (~1–4.5 TIRS pixels).", "Execute independent ground-truth validation comparing centroid vs multi-point grid vs polygon zonal inference.", "Documented error/variance bound on independent field-level soil samples."),
        ("Gate 8", "Missing-modality handling", "PARTIAL", "MEDIUM", "Phase 7 Blocker #1 (Schema Parity)", "S7_M05 & S6_D05_moddrop15 handle real missing-satellite land sites (n=27) cleanly; XGBoost uses native NaN branch; RF/Ridge/D01 need exact imputation indicators.", "Expose missing_modalities[] & reliability warnings in API response; block unclipped S1_ridge extrapolation.", "Zero NaN/crash across all single- and multi-sensor outage tests."),
        ("Gate 9", "Out-of-distribution detection", "PARTIAL", "HIGH", "Phase 7 Blocker #3 (Uncertainty)", "Confirmatory audit flagged 180/946 |z|>5 sites and 2 unclipped negative S1_ridge OC predictions; no live OOD gate wired into API yet.", "Ship frozen training-envelope min/max & |z|>5 detector with safe abstain/warn response.", "OOD inputs explicitly return high-uncertainty/unsupported warning, never silent extrapolation."),
        ("Gate 10", "Individual prediction uncertainty", "BLOCKED", "CRITICAL", "Phase 7 Blocker #3 (Uncertainty)", "No frozen development-only calibrated conformal/quantile prediction-interval model exists; bootstrap CIs measure population metrics only.", "Collect/reserve independent calibration dataset (never reuse 948 confirmatory labels) & fit conformal intervals.", "Empirically validated prediction-interval coverage on independent holdout."),
        ("Gate 11", "Secure model serving architecture", "NOT_TESTED", "HIGH", "Operational Readiness", "Current openfarm-api lacks sklearn/xgboost/torch; ml-processor lacks sklearn/xgboost and pins torch 2.6 vs host 2.15.", "Design isolated CPU inference worker/microservice with SHA-256 verification and memory limits (6.7 GiB Docker host).", "Service passes isolation, startup hash, timeout, and memory-cap tests."),
        ("Gate 12", "API security and authorization", "NOT_TESTED", "HIGH", "Operational Readiness", "Proposed /v1/fields/{field_id}/ai-soil-predictions endpoints not yet implemented; existing routers enforce org/field ownership auth.", "Reuse OpenFarm auth dependencies, rate limiting, strict Pydantic schemas, and idempotent job IDs.", "Cross-org/unauthenticated requests strictly return 401/403."),
        ("Gate 13", "Frontend scientific presentation", "NOT_TESTED", "MEDIUM", "Operational Readiness", "Proposed AgriFusion AI Soil Intelligence panel not implemented; existing SoilGrids tab intact.", "Show SoilGrids, AI pH, Experimental OC, dates, coverage, warnings & lab-testing advice separately.", "UI review confirms zero fake confidence %, zero SoilGrids conflation."),
        ("Gate 14", "End-to-end regression testing", "NOT_TESTED", "HIGH", "Operational Readiness", "Existing Phase 6–7 & OpenFarm tests pass, but live inference integration does not exist yet.", "Add contract, timeout, fallback, and zero-regression tests once Phase 8 Step 2+ begins.", "All new + existing API, DB, worker & web tests pass."),
        ("Gate 15", "Independent field-level validation", "BLOCKED", "CRITICAL", "Phase 7 Blocker #2 & #3", "948 confirmatory sites are permanently evaluated; zero fresh independent polygon-level Indian field soil lab benchmark exists.", "Conduct prospective field sampling across target farmer fields before operational agronomic claims.", "Prospective blind field-level error meets agronomic screening tolerance."),
    ]
    return pd.DataFrame(gates, columns=[
        "gate_id", "gate_name", "status", "risk_severity", "maps_to_phase7_blocker",
        "evidence", "remaining_work", "acceptance_criteria",
    ])


def main() -> None:
    MAT_DIR.mkdir(parents=True, exist_ok=True)
    ps = json.loads((ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json").read_text(encoding="utf-8"))
    mm = json.loads((ROOT / "AGRIFUSION_MODALITY_FEATURE_MAPPING.json").read_text(encoding="utf-8"))
    approved_order: list[str] = ps["approved_predictors"]
    preds_meta: dict[str, dict[str, Any]] = mm["predictors"]

    assert len(approved_order) == 126
    assert len(set(approved_order)) == 126
    assert set(approved_order) == set(preds_meta.keys())

    rows_126 = [classify_predictor(name, preds_meta[name]) for name in approved_order]
    df_126 = pd.DataFrame(rows_126)
    df_126.to_csv(MAT_DIR / "AGRIFUSION_LIVE_126_FEATURE_COMPATIBILITY_MATRIX.csv", index=False)

    df_44 = df_126[df_126["modality"].isin(["weather", "terrain"])].reset_index(drop=True)
    assert len(df_44) == 44, f"Expected 44 static weather+terrain predictors, got {len(df_44)}"
    df_44.to_csv(MAT_DIR / "AGRIFUSION_LIVE_44_STATIC_FEATURE_COMPATIBILITY_MATRIX.csv", index=False)

    df_models = build_model_serving_matrix()
    assert len(df_models) == 8
    df_models.to_csv(MAT_DIR / "AGRIFUSION_MODEL_SERVING_COMPATIBILITY_MATRIX.csv", index=False)

    df_gates = build_deployment_gates()
    assert len(df_gates) == 15
    df_gates.to_csv(MAT_DIR / "AGRIFUSION_PHASE_8_DEPLOYMENT_GATES.csv", index=False)

    summary = {
        "total_126": len(df_126),
        "total_44_static": len(df_44),
        "by_modality": dict(Counter(df_126["modality"])),
        "status_counts_126": dict(Counter(df_126["primary_status"])),
        "status_counts_44_static": dict(Counter(df_44["primary_status"])),
        "models_count": len(df_models),
        "gates_count": len(df_gates),
        "gate_status_counts": dict(Counter(df_gates["status"])),
    }
    (OUT_DIR / "logs" / "compatibility_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
