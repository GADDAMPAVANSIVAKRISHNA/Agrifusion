"""Ten clearly labeled synthetic engineering geometry fixtures (Stage 3B).

Purely local metric coordinates (meters). NEVER transmitted to external APIs and
NEVER presented as independent agricultural ground-truth validation.
"""

from __future__ import annotations

from typing import Any

from shapely.geometry import MultiPolygon, Polygon


def build_synthetic_fixtures() -> list[tuple[str, Any, str]]:
    """Return list of (alias, shapely_geom_local_meters, description)."""
    small_sq = Polygon([(0, 0), (80, 0), (80, 80), (0, 80)])  # 0.64 ha
    large_rect = Polygon([(0, 0), (400, 0), (400, 250), (0, 250)])  # 10.0 ha
    elongated = Polygon([(0, 0), (500, 0), (500, 40), (0, 40)])  # 2.0 ha, 12.5:1
    concave = Polygon([(0, 0), (200, 0), (200, 150), (140, 150), (100, 35), (60, 150), (0, 150)])  # U/V concave
    l_shaped = Polygon([(0, 0), (200, 0), (200, 60), (60, 60), (60, 200), (0, 200)])
    with_hole = Polygon(
        [(0, 0), (200, 0), (200, 200), (0, 200)],
        [[(70, 70), (130, 70), (130, 130), (70, 130)]],  # 60x60 central hole swallows centroid!
    )
    multi_poly = MultiPolygon([
        Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]),
        Polygon([(150, 0), (250, 0), (250, 100), (150, 100)]),
    ])  # Centroid sits in gap between polygons!
    narrow_strip = Polygon([(0, 0), (300, 0), (300, 20), (0, 20)])  # 0.6 ha, width 20 m < 2*20m buffer!
    tiny_parcel = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)])  # 0.09 ha
    invalid_bowtie = Polygon([(0, 0), (100, 100), (100, 0), (0, 100)])  # self-intersecting!

    return [
        ("SYN_01_small_square", small_sq, "Synthetic 80x80 m square (0.64 ha)"),
        ("SYN_02_large_rectangle", large_rect, "Synthetic 400x250 m rectangle (10.0 ha)"),
        ("SYN_03_highly_elongated", elongated, "Synthetic 500x40 m strip (2.0 ha, 12.5:1)"),
        ("SYN_04_concave_u", concave, "Synthetic concave U-shape (centroid near/outside valley)"),
        ("SYN_05_l_shaped", l_shaped, "Synthetic L-shaped parcel (centroid outside body)"),
        ("SYN_06_polygon_with_hole", with_hole, "Synthetic 200x200 m square with 60x60 m central hole"),
        ("SYN_07_multipolygon_gap", multi_poly, "Synthetic two-parcel multipolygon (centroid in gap)"),
        ("SYN_08_narrow_strip", narrow_strip, "Synthetic 300x20 m narrow strip (buffer exceeds width)"),
        ("SYN_09_very_small_parcel", tiny_parcel, "Synthetic 30x30 m tiny parcel (0.09 ha)"),
        ("SYN_10_invalid_self_intersect", invalid_bowtie, "Synthetic self-intersecting bowtie (isolated copy repair)"),
    ]
