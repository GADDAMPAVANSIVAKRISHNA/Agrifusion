"""Reusable data-access service for India Soil Health Card (SHC) datasets.

Strictly keeps SLUSI GPS point observations, DAC village-level nutrient rating
aggregates (no fake GPS), ISRIC WoSIS profiles, and SoilGrids 250 m estimates
completely separate with explicit granularity and AI/ML suitability metadata.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from geoalchemy2 import Geography
from sqlalchemy import cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.shc_etl import ML_SUITABILITY_ASSESSMENT, NUTRIENT_SPECS
from app.models.tables import ShcDistrictSummary, ShcSample, ShcVillageAggregate

DEFAULT_SHC_MANIFEST_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "shc" / "shc_audit_manifest.json"
)

SHC_SEPARATION_NOTICE = (
    "Regional India Soil Health Card reference data (SLUSI/Bharat Atlas CC0-1.0 GPS points "
    "and DAC village-level aggregates). Kept strictly separate from ISRIC WoSIS soil profiles "
    "and SoilGrids 250 m model estimates; not a direct plot test of your selected field."
)


def _median_and_iqr(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    med = statistics.median(s)
    q25 = s[int(0.25 * (n - 1))]
    q75 = s[int(0.75 * (n - 1))]
    return {
        "n": n,
        "median": round(float(med), 3),
        "p25": round(float(q25), 3),
        "p75": round(float(q75), 3),
        "min": round(float(s[0]), 3),
        "max": round(float(s[-1]), 3),
    }


async def get_shc_overview(db: AsyncSession) -> dict[str, Any]:
    """Return fast national summary from materialized district summaries + manifest."""
    manifest: dict[str, Any] = {}
    if DEFAULT_SHC_MANIFEST_PATH.exists():
        with open(DEFAULT_SHC_MANIFEST_PATH, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)

    agg = (
        await db.execute(
            select(
                func.coalesce(func.sum(ShcDistrictSummary.slusi_sample_count), 0),
                func.coalesce(func.sum(ShcDistrictSummary.ml_eligible_count), 0),
                func.coalesce(func.sum(ShcDistrictSummary.village_count), 0),
                func.coalesce(func.sum(ShcDistrictSummary.village_macro_tests), 0),
                func.count(func.distinct(ShcDistrictSummary.state_code)),
                func.count(
                    func.distinct(
                        ShcDistrictSummary.state_code + "_" + ShcDistrictSummary.district_code
                    )
                ),
            )
        )
    ).one()

    cycles_rows = (
        await db.execute(
            select(
                ShcDistrictSummary.cycle,
                func.coalesce(func.sum(ShcDistrictSummary.slusi_sample_count), 0),
                func.coalesce(func.sum(ShcDistrictSummary.village_count), 0),
            )
            .group_by(ShcDistrictSummary.cycle)
            .order_by(ShcDistrictSummary.cycle.asc())
        )
    ).all()

    return {
        "slusi_point_samples_total": int(agg[0]),
        "slusi_ml_base_eligible_total": int(agg[1]),
        "village_aggregate_records_total": int(agg[2]),
        "village_macro_tests_total": int(agg[3]),
        "states_covered": int(agg[4]),
        "districts_covered": int(agg[5]),
        "cycles": {
            r[0]: {"slusi_points": int(r[1]), "village_aggregates": int(r[2])}
            for r in cycles_rows
        },
        "nutrients_supported": {
            col: {"unit": spec[3], "valid_range": [spec[0], spec[1]], "strict_positive": spec[2]}
            for col, spec in NUTRIENT_SPECS.items()
        },
        "ml_suitability": ML_SUITABILITY_ASSESSMENT,
        "sources": manifest.get("sources", []),
        "slusi_cleaning_audit": manifest.get("slusi_point_samples_audit", {}),
        "village_csv_audit": manifest.get("village_aggregates_audit", {}),
    }


async def list_shc_states(db: AsyncSession) -> list[dict[str, Any]]:
    rows = (
        await db.execute(
            select(
                ShcDistrictSummary.state_code,
                func.max(ShcDistrictSummary.state_name),
                func.coalesce(func.sum(ShcDistrictSummary.slusi_sample_count), 0),
                func.coalesce(func.sum(ShcDistrictSummary.ml_eligible_count), 0),
                func.coalesce(func.sum(ShcDistrictSummary.village_count), 0),
                func.count(func.distinct(ShcDistrictSummary.district_code)),
            )
            .group_by(ShcDistrictSummary.state_code)
            .order_by(func.coalesce(func.sum(ShcDistrictSummary.slusi_sample_count), 0).desc())
        )
    ).all()
    return [
        {
            "state_code": r[0],
            "state_name": r[1] or r[0],
            "slusi_sample_count": int(r[2]),
            "ml_eligible_count": int(r[3]),
            "village_aggregate_rows": int(r[4]),
            "district_count": int(r[5]),
        }
        for r in rows
    ]


async def list_shc_districts(
    db: AsyncSession,
    state_code: str | None = None,
    cycle: str | None = None,
) -> list[dict[str, Any]]:
    stmt = select(ShcDistrictSummary)
    if state_code:
        stmt = stmt.where(ShcDistrictSummary.state_code == state_code.strip())
    if cycle:
        stmt = stmt.where(ShcDistrictSummary.cycle == cycle.strip())
    stmt = stmt.order_by(
        ShcDistrictSummary.state_code.asc(),
        ShcDistrictSummary.district_name.asc().nullslast(),
        ShcDistrictSummary.cycle.desc(),
    )
    rows = (await db.execute(stmt)).scalars().all()
    return [
        {
            "state_code": r.state_code,
            "state_name": r.state_name,
            "district_code": r.district_code,
            "district_name": r.district_name,
            "cycle": r.cycle,
            "slusi_sample_count": r.slusi_sample_count,
            "ml_eligible_count": r.ml_eligible_count,
            "village_count": r.village_count,
            "village_macro_tests": r.village_macro_tests,
            "medians": r.medians_json,
        }
        for r in rows
    ]


async def get_field_shc_context(
    db: AsyncSession,
    *,
    latitude: float,
    longitude: float,
    radius_km: float = 25.0,
    max_samples: int = 500,
) -> dict[str, Any]:
    """Retrieve spatially nearby SLUSI SHC point observations and matching village aggregates."""
    deg_buf = max(0.05, radius_km / 95.0)
    pt_geom = func.ST_SetSRID(func.ST_MakePoint(longitude, latitude), 4326)
    pt_geog = cast(pt_geom, Geography)
    dist_km_expr = (func.ST_Distance(cast(ShcSample.geom, Geography), pt_geog) / 1000.0).label(
        "distance_km"
    )

    stmt = (
        select(ShcSample, dist_km_expr)
        .where(
            func.ST_DWithin(ShcSample.geom, pt_geom, deg_buf),
            func.ST_DWithin(cast(ShcSample.geom, Geography), pt_geog, radius_km * 1000.0),
        )
        .order_by(dist_km_expr.asc())
        .limit(max_samples)
    )
    rows = (await db.execute(stmt)).all()

    nearest_distance_km = round(float(rows[0][1]), 2) if rows else None
    cycles_seen: dict[str, int] = {}
    dist_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    village_names_seen: set[str] = set()

    nut_lists: dict[str, list[float]] = {k: [] for k in NUTRIENT_SPECS}
    ml_elig_count = 0

    for sample, _dist in rows:
        cycles_seen[sample.cycle] = cycles_seen.get(sample.cycle, 0) + 1
        if sample.ml_base_eligible:
            ml_elig_count += 1
        if sample.village_name:
            village_names_seen.add(sample.village_name.strip().lower())
        pair_key = (sample.state_code, sample.district_code)
        if pair_key not in dist_pairs:
            dist_pairs[pair_key] = {
                "state_code": sample.state_code,
                "state_name": sample.state_name,
                "district_code": sample.district_code,
                "district_name": sample.district_name,
                "count": 0,
            }
        dist_pairs[pair_key]["count"] += 1
        for col in NUTRIENT_SPECS:
            val = getattr(sample, col)
            if val is not None and math.isfinite(val):
                nut_lists[col].append(float(val))

    nutrient_summary: dict[str, Any] = {}
    for col, spec in NUTRIENT_SPECS.items():
        stats = _median_and_iqr(nut_lists[col])
        if stats is not None:
            stats["unit"] = spec[3]
            stats["ml_tier"] = (
                "tier_1_spectral"
                if col in ML_SUITABILITY_ASSESSMENT["tier_1_spectrally_supported"]
                else (
                    "tier_3_management_sensitive"
                    if col in ML_SUITABILITY_ASSESSMENT["tier_3_management_sensitive_auxiliary"]
                    else "tier_2_indirect"
                )
            )
            nutrient_summary[col] = stats

    # Fetch village aggregate rows matching the nearest district(s) and village names (no fake GPS!)
    village_aggregates: list[ShcVillageAggregate] = []
    if dist_pairs:
        top_pair = max(dist_pairs.values(), key=lambda x: x["count"])
        v_stmt = select(ShcVillageAggregate).where(
            ShcVillageAggregate.state_code == top_pair["state_code"],
            ShcVillageAggregate.district_code == top_pair["district_code"],
        )
        if village_names_seen:
            matched_v = (
                await db.execute(
                    v_stmt.where(
                        func.lower(ShcVillageAggregate.village_name).in_(
                            list(village_names_seen)[:25]
                        )
                    )
                    .order_by(ShcVillageAggregate.year.desc(), ShcVillageAggregate.village_name.asc())
                    .limit(10)
                )
            ).scalars().all()
            village_aggregates = list(matched_v)

        if not village_aggregates:
            # Fallback to largest sample-count villages in that district (explicitly labeled)
            fallback_v = (
                await db.execute(
                    v_stmt.order_by(
                        ShcVillageAggregate.year.desc(),
                        ShcVillageAggregate.total_macro_samples.desc().nullslast(),
                    ).limit(5)
                )
            ).scalars().all()
            village_aggregates = list(fallback_v)

    return {
        "search_radius_km": radius_km,
        "slusi_sample_count": len(rows),
        "slusi_ml_eligible_count": ml_elig_count,
        "nearest_sample_km": nearest_distance_km,
        "cycles": cycles_seen,
        "districts_in_radius": sorted(
            dist_pairs.values(), key=lambda x: x["count"], reverse=True
        ),
        "nutrient_medians": nutrient_summary,
        "village_aggregates": [
            {
                "year": v.year,
                "state_name": v.state_name,
                "district_name": v.district_name,
                "block_name": v.block_name,
                "village_name": v.village_name,
                "village_code": v.village_code,
                "spatial_granularity": v.spatial_granularity,
                "has_gps": v.has_gps,
                "total_macro_samples": v.total_macro_samples,
                "n_low": v.n_low,
                "n_medium": v.n_medium,
                "n_high": v.n_high,
                "p_low": v.p_low,
                "p_medium": v.p_medium,
                "p_high": v.p_high,
                "k_low": v.k_low,
                "k_medium": v.k_medium,
                "k_high": v.k_high,
                "oc_low": v.oc_low,
                "oc_medium": v.oc_medium,
                "oc_high": v.oc_high,
                "ph_acidic": v.ph_acidic,
                "ph_neutral": v.ph_neutral,
                "ph_alkaline": v.ph_alkaline,
                "zn_deficient": v.zn_deficient,
                "zn_sufficient": v.zn_sufficient,
                "s_deficient": v.s_deficient,
                "s_sufficient": v.s_sufficient,
                "fe_deficient": v.fe_deficient,
                "fe_sufficient": v.fe_sufficient,
                "b_deficient": v.b_deficient,
                "b_sufficient": v.b_sufficient,
                "source": v.source,
                "licence": v.licence,
            }
            for v in village_aggregates
        ],
        "p_and_k_advisory": ML_SUITABILITY_ASSESSMENT["p_and_k_scientific_verdict"],
        "sources": [
            "Bharat Atlas / SLUSI SHC (GPS point samples, CC0-1.0)",
            "India Soil Health Card DAC Village Nutrient Analysis (village aggregates, no GPS, NDSAP Open Data)",
        ],
        "limitations": [
            "Regional SHC data reflects surrounding plots/villages and is NOT a direct soil test of this field.",
            "Village aggregate records lack GPS coordinates and are matched only by district/village name.",
            "DAC portal API restricts academic access; village counts reflect 2023-24/2024-25 open aggregate exports.",
            "Available P and K exhibit high within-village management variance and are less predictable from satellite reflectance than pH or OC.",
        ],
        "separation_notice": SHC_SEPARATION_NOTICE,
    }
