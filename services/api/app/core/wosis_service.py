"""ISRIC WoSIS India database ingestion and reusable data-access service.

Keeps measured ISRIC WoSIS regional observations strictly isolated from
field-level SoilGrids 250 m estimates (`soil_profiles` / `soil_field_summary`)
and provides spatial-proximity reference lookups and null-preserving AI/ML
horizon feature queries.
"""

from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path
from typing import Any

from geoalchemy2 import Geography
from sqlalchemy import cast, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, selectinload

from app.core.wosis_etl import PROPERTY_SPECS
from app.models.tables import (
    WosisMlHorizon,
    WosisObservation,
    WosisProfile,
    WosisSite,
)

DEFAULT_WOSIS_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "wosis_india"

REGIONAL_REFERENCE_DISCLAIMER = (
    "Regional ISRIC WoSIS laboratory profile observation (reference ground truth only). "
    "NOT a direct sample of this farm field and kept separate from SoilGrids 250 m estimates."
)


def _opt_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = val.strip()
    return s if s != "" else None


def _opt_int(val: str | None) -> int | None:
    s = _opt_str(val)
    return int(float(s)) if s is not None else None


def _opt_float(val: str | None) -> float | None:
    s = _opt_str(val)
    return float(s) if s is not None else None


def _opt_bool(val: str | None) -> bool | None:
    s = _opt_str(val)
    if s is None:
        return None
    return s.lower() in ("true", "1", "yes")


def _point_expr(lon: float, lat: float):
    return func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326)


def ingest_wosis_india(
    session: Session,
    data_dir: Path | str | None = None,
) -> dict[str, int]:
    """Idempotently load cleaned WoSIS India CSV files into PostGIS tables."""
    root = Path(data_dir) if data_dir else DEFAULT_WOSIS_DATA_DIR
    sites_csv = root / "wosis_india_sites_clean.csv"
    profiles_csv = root / "wosis_india_profiles_clean.csv"
    obs_csv = root / "wosis_india_observations_clean.csv"
    ml_csv = root / "wosis_india_ml_horizons.csv"

    for req in (sites_csv, profiles_csv, obs_csv, ml_csv):
        if not req.exists():
            raise FileNotFoundError(f"Required cleaned WoSIS file missing: {req}")

    # 1. Upsert Sites
    with open(sites_csv, "r", encoding="utf-8", newline="") as fh:
        site_rows = list(csv.DictReader(fh))

    for r in site_rows:
        lon = float(r["longitude"])
        lat = float(r["latitude"])
        stmt = (
            pg_insert(WosisSite)
            .values(
                wosis_site_id=int(r["wosis_site_id"]),
                latitude=lat,
                longitude=lon,
                geom=_point_expr(lon, lat),
                positional_uncertainty_label=r["positional_uncertainty_label"],
                uncertainty_min_m=_opt_int(r.get("uncertainty_min_m")),
                uncertainty_max_m=_opt_int(r.get("uncertainty_max_m")),
                is_location_uncertain=bool(_opt_bool(r.get("is_location_uncertain"))),
                country_name=r.get("country_name") or "India",
                region=_opt_str(r.get("region")),
                continent=_opt_str(r.get("continent")),
            )
            .on_conflict_do_update(
                index_elements=["wosis_site_id"],
                set_={
                    "latitude": lat,
                    "longitude": lon,
                    "geom": _point_expr(lon, lat),
                    "positional_uncertainty_label": r["positional_uncertainty_label"],
                    "uncertainty_min_m": _opt_int(r.get("uncertainty_min_m")),
                    "uncertainty_max_m": _opt_int(r.get("uncertainty_max_m")),
                    "is_location_uncertain": bool(_opt_bool(r.get("is_location_uncertain"))),
                },
            )
        )
        session.execute(stmt)
    session.flush()

    site_uuid_map = dict(
        session.execute(select(WosisSite.wosis_site_id, WosisSite.id)).all()
    )

    # 2. Upsert Profiles
    with open(profiles_csv, "r", encoding="utf-8", newline="") as fh:
        profile_rows = list(csv.DictReader(fh))

    for r in profile_rows:
        wsid = int(r["wosis_site_id"])
        site_uuid = site_uuid_map[wsid]
        lon = float(r["longitude"])
        lat = float(r["latitude"])
        meta = json.loads(r["metadata_json"]) if _opt_str(r.get("metadata_json")) else None
        vals = {
            "wosis_profile_id": int(r["wosis_profile_id"]),
            "profile_code": _opt_str(r.get("profile_code")),
            "site_id": site_uuid,
            "wosis_site_id": wsid,
            "dataset_code": r["dataset_code"],
            "sampling_year": _opt_int(r.get("sampling_year")),
            "sampling_month": _opt_int(r.get("sampling_month")),
            "sampling_day": _opt_int(r.get("sampling_day")),
            "sampling_date_str": _opt_str(r.get("sampling_date_str")),
            "latitude": lat,
            "longitude": lon,
            "geom": _point_expr(lon, lat),
            "positional_uncertainty_label": r["positional_uncertainty_label"],
            "is_location_uncertain": bool(_opt_bool(r.get("is_location_uncertain"))),
            "wrb_reference_soil_group": _opt_str(r.get("wrb_reference_soil_group")),
            "wrb_publication_year": _opt_int(r.get("wrb_publication_year")),
            "fao_major_group": _opt_str(r.get("fao_major_group")),
            "fao_soil_unit": _opt_str(r.get("fao_soil_unit")),
            "usda_order_name": _opt_str(r.get("usda_order_name")),
            "usda_suborder": _opt_str(r.get("usda_suborder")),
            "usda_great_group": _opt_str(r.get("usda_great_group")),
            "usda_subgroup": _opt_str(r.get("usda_subgroup")),
            "primary_licence": _opt_str(r.get("primary_licence")),
            "metadata_json": meta,
        }
        update_cols = {k: v for k, v in vals.items() if k != "wosis_profile_id"}
        session.execute(
            pg_insert(WosisProfile)
            .values(**vals)
            .on_conflict_do_update(
                index_elements=["wosis_profile_id"],
                set_=update_cols,
            )
        )
    session.flush()

    # 3. Upsert Observations (in batches for throughput)
    with open(obs_csv, "r", encoding="utf-8", newline="") as fh:
        obs_rows = list(csv.DictReader(fh))

    obs_batch: list[dict[str, Any]] = []
    for r in obs_rows:
        obs_batch.append(
            {
                "wosis_profile_id": int(r["wosis_profile_id"]),
                "wosis_layer_id": int(r["wosis_layer_id"]),
                "layer_name": _opt_str(r.get("layer_name")),
                "upper_depth_cm": float(r["upper_depth_cm"]),
                "lower_depth_cm": float(r["lower_depth_cm"]),
                "organic_surface": bool(_opt_bool(r.get("organic_surface"))),
                "property_code": r["property_code"],
                "property_group": r["property_group"],
                "value_avg": float(r["value_avg"]),
                "raw_values_json": json.loads(r["raw_values_json"])
                if _opt_str(r.get("raw_values_json"))
                else None,
                "replicate_count": int(r["replicate_count"]),
                "unit": r["unit"],
                "method_summary": r["method_summary"],
                "method_options_raw": _opt_str(r.get("method_options_raw")),
                "dataset_id": r["dataset_id"],
                "observation_date_str": _opt_str(r.get("observation_date_str")),
                "licence": _opt_str(r.get("licence")),
                "source_file": r["source_file"],
            }
        )

    for i in range(0, len(obs_batch), 500):
        chunk = obs_batch[i : i + 500]
        stmt = pg_insert(WosisObservation).values(chunk)
        stmt = stmt.on_conflict_do_update(
            constraint="uq_wosis_obs_layer_prop",
            set_={
                "value_avg": stmt.excluded.value_avg,
                "raw_values_json": stmt.excluded.raw_values_json,
                "replicate_count": stmt.excluded.replicate_count,
                "method_summary": stmt.excluded.method_summary,
                "method_options_raw": stmt.excluded.method_options_raw,
                "licence": stmt.excluded.licence,
            },
        )
        session.execute(stmt)

    # 4. Upsert ML Horizons (wide null-preserving records)
    with open(ml_csv, "r", encoding="utf-8", newline="") as fh:
        ml_rows = list(csv.DictReader(fh))

    float_cols = (
        "ph_h2o",
        "ph_cacl2",
        "ph_kcl",
        "soc_g_kg",
        "nitrogen_g_kg",
        "phosphorus_retention_pct",
        "caco3_g_kg",
        "cec_cmol_kg",
        "ecec_cmol_kg",
        "ec_1_2_ds_m",
        "ec_1_2_5_ds_m",
        "ec_sat_paste_ds_m",
        "clay_pct",
        "silt_pct",
        "sand_pct",
        "texture_sum_pct",
        "bd_fine_oven_dry_kg_dm3",
        "bd_fine_33kpa_kg_dm3",
        "bd_whole_oven_dry_kg_dm3",
        "wc_33kpa_vol_pct",
        "wc_1500kpa_vol_pct",
        "awc_measured_vol_pct",
        "wc_33kpa_grav_pct",
        "wc_1500kpa_grav_pct",
    )
    str_cols = (
        "ph_h2o_method",
        "ph_cacl2_method",
        "ph_kcl_method",
        "soc_method",
        "nitrogen_method",
        "caco3_method",
        "cec_method",
        "texture_method",
        "texture_class_usda",
        "bd_fine_method",
        "water_ret_vol_method",
    )

    ml_batch: list[dict[str, Any]] = []
    for r in ml_rows:
        lon = float(r["longitude"])
        lat = float(r["latitude"])
        rec: dict[str, Any] = {
            "wosis_layer_id": int(r["wosis_layer_id"]),
            "wosis_profile_id": int(r["wosis_profile_id"]),
            "wosis_site_id": int(r["wosis_site_id"]),
            "profile_code": _opt_str(r.get("profile_code")),
            "dataset_code": r["dataset_code"],
            "layer_name": _opt_str(r.get("layer_name")),
            "upper_depth_cm": float(r["upper_depth_cm"]),
            "lower_depth_cm": float(r["lower_depth_cm"]),
            "midpoint_depth_cm": float(r["midpoint_depth_cm"]),
            "thickness_cm": float(r["thickness_cm"]),
            "organic_surface": bool(_opt_bool(r.get("organic_surface"))),
            "latitude": lat,
            "longitude": lon,
            "geom": _point_expr(lon, lat),
            "positional_uncertainty_label": r["positional_uncertainty_label"],
            "is_location_uncertain": bool(_opt_bool(r.get("is_location_uncertain"))),
            "ml_spatial_eligible": bool(_opt_bool(r.get("ml_spatial_eligible"))),
            "sampling_year": _opt_int(r.get("sampling_year")),
            "sampling_date_str": _opt_str(r.get("sampling_date_str")),
            "wrb_reference_soil_group": _opt_str(r.get("wrb_reference_soil_group")),
            "usda_order_name": _opt_str(r.get("usda_order_name")),
            "primary_licence": _opt_str(r.get("primary_licence")),
            "texture_closure_ok": _opt_bool(r.get("texture_closure_ok")),
            "has_ph": bool(_opt_bool(r.get("has_ph"))),
            "has_soc": bool(_opt_bool(r.get("has_soc"))),
            "has_nitrogen": bool(_opt_bool(r.get("has_nitrogen"))),
            "has_texture": bool(_opt_bool(r.get("has_texture"))),
            "has_water_retention": bool(_opt_bool(r.get("has_water_retention"))),
            "measured_property_count": int(r["measured_property_count"]),
            "available_properties_json": json.loads(r["available_properties_json"])
            if _opt_str(r.get("available_properties_json"))
            else None,
        }
        for col in float_cols:
            rec[col] = _opt_float(r.get(col))
        for col in str_cols:
            rec[col] = _opt_str(r.get(col))
        ml_batch.append(rec)

    for i in range(0, len(ml_batch), 300):
        chunk = ml_batch[i : i + 300]
        stmt = pg_insert(WosisMlHorizon).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=["wosis_layer_id"],
            set_={
                k: getattr(stmt.excluded, k)
                for k in chunk[0].keys()
                if k != "wosis_layer_id"
            },
        )
        session.execute(stmt)

    session.commit()
    return {
        "sites": len(site_rows),
        "profiles": len(profile_rows),
        "observations": len(obs_batch),
        "ml_horizons": len(ml_batch),
    }


async def get_wosis_summary_stats(db: AsyncSession) -> dict[str, Any]:
    """Return summary counts, property coverage, uncertainty distribution, and provenance."""
    sites_cnt = int((await db.execute(select(func.count(WosisSite.id)))).scalar() or 0)
    profiles_cnt = int((await db.execute(select(func.count(WosisProfile.id)))).scalar() or 0)
    obs_cnt = int((await db.execute(select(func.count(WosisObservation.id)))).scalar() or 0)
    ml_cnt = int((await db.execute(select(func.count(WosisMlHorizon.id)))).scalar() or 0)
    ml_eligible_cnt = int(
        (
            await db.execute(
                select(func.count(WosisMlHorizon.id)).where(
                    WosisMlHorizon.ml_spatial_eligible.is_(True)
                )
            )
        ).scalar()
        or 0
    )
    uncertain_profiles = int(
        (
            await db.execute(
                select(func.count(WosisProfile.id)).where(
                    WosisProfile.is_location_uncertain.is_(True)
                )
            )
        ).scalar()
        or 0
    )

    bounds_row = (
        await db.execute(
            select(
                func.min(WosisSite.latitude),
                func.max(WosisSite.latitude),
                func.min(WosisSite.longitude),
                func.max(WosisSite.longitude),
            )
        )
    ).one()

    year_row = (
        await db.execute(
            select(
                func.min(WosisProfile.sampling_year),
                func.max(WosisProfile.sampling_year),
                func.count(WosisProfile.sampling_year),
            )
        )
    ).one()

    prop_rows = (
        await db.execute(
            select(
                WosisObservation.property_code,
                WosisObservation.property_group,
                WosisObservation.unit,
                func.count(WosisObservation.id),
                func.count(func.distinct(WosisObservation.wosis_profile_id)),
                func.min(WosisObservation.value_avg),
                func.max(WosisObservation.value_avg),
                func.avg(WosisObservation.value_avg),
            )
            .group_by(
                WosisObservation.property_code,
                WosisObservation.property_group,
                WosisObservation.unit,
            )
            .order_by(func.count(WosisObservation.id).desc())
        )
    ).all()

    label_by_code = {s.property_code: s.label for s in PROPERTY_SPECS}
    properties = [
        {
            "property_code": r[0],
            "label": label_by_code.get(r[0], r[0]),
            "property_group": r[1],
            "unit": r[2],
            "observation_count": int(r[3]),
            "profile_count": int(r[4]),
            "min_value": round(float(r[5]), 4) if r[5] is not None else None,
            "max_value": round(float(r[6]), 4) if r[6] is not None else None,
            "mean_value": round(float(r[7]), 4) if r[7] is not None else None,
        }
        for r in prop_rows
    ]

    ds_rows = (
        await db.execute(
            select(WosisProfile.dataset_code, func.count(WosisProfile.id))
            .group_by(WosisProfile.dataset_code)
            .order_by(func.count(WosisProfile.id).desc())
        )
    ).all()
    pu_rows = (
        await db.execute(
            select(
                WosisProfile.positional_uncertainty_label, func.count(WosisProfile.id)
            )
            .group_by(WosisProfile.positional_uncertainty_label)
            .order_by(func.count(WosisProfile.id).desc())
        )
    ).all()

    return {
        "total_sites": sites_cnt,
        "total_profiles": profiles_cnt,
        "total_observations": obs_cnt,
        "total_ml_horizons": ml_cnt,
        "ml_spatial_eligible_horizons": ml_eligible_cnt,
        "uncertain_location_profiles": uncertain_profiles,
        "spatial_bounds": {
            "lat_min": float(bounds_row[0]) if bounds_row[0] is not None else None,
            "lat_max": float(bounds_row[1]) if bounds_row[1] is not None else None,
            "lon_min": float(bounds_row[2]) if bounds_row[2] is not None else None,
            "lon_max": float(bounds_row[3]) if bounds_row[3] is not None else None,
        },
        "temporal_coverage": {
            "year_min": int(year_row[0]) if year_row[0] is not None else None,
            "year_max": int(year_row[1]) if year_row[1] is not None else None,
            "profiles_with_year": int(year_row[2]) if year_row[2] is not None else 0,
        },
        "datasets": {r[0]: int(r[1]) for r in ds_rows},
        "positional_uncertainty": {r[0]: int(r[1]) for r in pu_rows},
        "missing_properties_note": (
            "Exchangeable Potassium (K) and plant-available Phosphorus (Olsen/Bray P) "
            "are NOT included in the collected ISRIC WoSIS India layers (only P-retention % "
            "exists on 7 US-NCSS profiles). Unmeasured values remain NULL and are never zero-imputed."
        ),
        "properties": properties,
    }


async def find_nearby_wosis_profiles(
    db: AsyncSession,
    *,
    latitude: float,
    longitude: float,
    radius_km: float = 250.0,
    spatial_eligible_only: bool = False,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return nearest regional WoSIS profiles using spherical PostGIS geography distance."""
    target_pt = cast(func.ST_SetSRID(func.ST_MakePoint(longitude, latitude), 4326), Geography)
    dist_km_expr = (func.ST_Distance(cast(WosisProfile.geom, Geography), target_pt) / 1000.0).label(
        "distance_km"
    )

    stmt = select(WosisProfile, dist_km_expr).where(
        func.ST_DWithin(
            cast(WosisProfile.geom, Geography),
            target_pt,
            radius_km * 1000.0,
        )
    )
    if spatial_eligible_only:
        stmt = stmt.where(WosisProfile.is_location_uncertain.is_(False))
    stmt = stmt.order_by(dist_km_expr.asc()).limit(limit)

    rows = (await db.execute(stmt)).all()
    if not rows:
        return []

    profile_ids = [r[0].wosis_profile_id for r in rows]
    horizons_res = (
        await db.execute(
            select(WosisMlHorizon)
            .where(WosisMlHorizon.wosis_profile_id.in_(profile_ids))
            .order_by(WosisMlHorizon.wosis_profile_id, WosisMlHorizon.upper_depth_cm)
        )
    ).scalars().all()

    by_pid: dict[int, list[WosisMlHorizon]] = {}
    for h in horizons_res:
        by_pid.setdefault(h.wosis_profile_id, []).append(h)

    out: list[dict[str, Any]] = []
    for prof, dist_km in rows:
        p_horizons = by_pid.get(prof.wosis_profile_id, [])
        topsoil = next((h for h in p_horizons if h.upper_depth_cm < 30), None)
        out.append(
            {
                "wosis_profile_id": prof.wosis_profile_id,
                "profile_code": prof.profile_code,
                "dataset_code": prof.dataset_code,
                "latitude": prof.latitude,
                "longitude": prof.longitude,
                "distance_km": round(float(dist_km), 2),
                "positional_uncertainty_label": prof.positional_uncertainty_label,
                "is_location_uncertain": prof.is_location_uncertain,
                "sampling_date_str": prof.sampling_date_str,
                "wrb_reference_soil_group": prof.wrb_reference_soil_group,
                "usda_order_name": prof.usda_order_name,
                "primary_licence": prof.primary_licence,
                "horizon_count": len(p_horizons),
                "topsoil_preview": {
                    "upper_depth_cm": topsoil.upper_depth_cm,
                    "lower_depth_cm": topsoil.lower_depth_cm,
                    "ph_h2o": topsoil.ph_h2o,
                    "soc_g_kg": topsoil.soc_g_kg,
                    "nitrogen_g_kg": topsoil.nitrogen_g_kg,
                    "clay_pct": topsoil.clay_pct,
                    "silt_pct": topsoil.silt_pct,
                    "sand_pct": topsoil.sand_pct,
                    "cec_cmol_kg": topsoil.cec_cmol_kg,
                    "texture_class_usda": topsoil.texture_class_usda,
                }
                if topsoil
                else None,
                "is_regional_reference": True,
                "reference_note": REGIONAL_REFERENCE_DISCLAIMER,
            }
        )
    return out


if __name__ == "__main__":
    from app.core.database_sync import SyncSession

    with SyncSession() as session:
        counts = ingest_wosis_india(session)
        print("WoSIS India ingestion complete:", json.dumps(counts))
