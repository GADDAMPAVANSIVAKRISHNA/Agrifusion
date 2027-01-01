"""Soil intelligence - derived analytics computed from soil + weather data.

Contains computation functions for:
- Sampling zone recommendations (within-field variability)
- Crop suitability assessment
- Nutrient-risk zone classification
- Carbon sequestration potential estimation
- Weather × soil stress indicators
- Soil-based alert evaluation
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


# ── Crop Requirement Profiles ────────────────────────────────────────


@dataclass(frozen=True)
class CropRequirements:
    """Optimal soil conditions for a crop."""

    name: str
    ph_min: float
    ph_max: float
    min_awc_mm: float  # rootzone AWC minimum
    preferred_textures: list[str]
    drainage_tolerance: list[str]  # acceptable drainage classes
    min_soc_g_kg: float  # minimum topsoil SOC
    max_clay_pct: float = 100.0
    min_clay_pct: float = 0.0
    # ── Weather-aware fields (v2) ──
    min_cec_cmol_kg: float = 5.0  # minimum CEC for nutrient supply
    min_annual_rainfall_mm: float = 400.0
    max_annual_rainfall_mm: float = 2500.0
    min_temp_c: float = 10.0  # minimum mean growing-season temperature
    max_temp_c: float = 35.0  # maximum mean growing-season temperature
    drought_tolerance: float = 0.3  # 0 = no tolerance, 1 = full
    flood_tolerance: float = 0.2  # 0 = no tolerance, 1 = full


CROP_PROFILES: dict[str, CropRequirements] = {
    # ── Cereals & Staple Grains ──────────────────────────────────────
    "wheat": CropRequirements(
        name="Wheat",
        ph_min=6.0,
        ph_max=7.5,
        min_awc_mm=100,
        preferred_textures=["loam", "silt loam", "clay loam", "silty clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=450,
        max_annual_rainfall_mm=1800,
        min_temp_c=5.0,
        max_temp_c=30.0,
        drought_tolerance=0.4,
        flood_tolerance=0.2,
    ),
    "corn": CropRequirements(
        name="Corn / Maize",
        ph_min=5.8,
        ph_max=7.0,
        min_awc_mm=120,
        preferred_textures=["loam", "silt loam", "silty clay loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=10.0,
        max_temp_c=35.0,
        drought_tolerance=0.3,
        flood_tolerance=0.15,
    ),
    "rice": CropRequirements(
        name="Rice",
        ph_min=5.0,
        ph_max=6.5,
        min_awc_mm=60,
        preferred_textures=["clay", "silty clay", "clay loam", "silty clay loam"],
        drainage_tolerance=[
            "poorly drained",
            "very poorly drained",
            "somewhat poorly drained",
            "moderately well drained",
        ],
        min_soc_g_kg=8.0,
        min_clay_pct=20.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=1200,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.1,
        flood_tolerance=0.9,
    ),
    "barley": CropRequirements(
        name="Barley",
        ph_min=6.0,
        ph_max=8.0,
        min_awc_mm=80,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=6.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=350,
        max_annual_rainfall_mm=1500,
        min_temp_c=5.0,
        max_temp_c=28.0,
        drought_tolerance=0.5,
        flood_tolerance=0.15,
    ),
    "sorghum": CropRequirements(
        name="Sorghum",
        ph_min=5.5,
        ph_max=7.5,
        min_awc_mm=60,
        preferred_textures=["loam", "clay loam", "sandy loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "moderately well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1200,
        min_temp_c=20.0,
        max_temp_c=40.0,
        drought_tolerance=0.8,
        flood_tolerance=0.15,
    ),
    "millet": CropRequirements(
        name="Millet",
        ph_min=5.5,
        ph_max=7.5,
        min_awc_mm=40,
        preferred_textures=["sandy loam", "loam", "loamy sand"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=3.0,
        min_cec_cmol_kg=3.0,
        min_annual_rainfall_mm=300,
        max_annual_rainfall_mm=800,
        min_temp_c=25.0,
        max_temp_c=40.0,
        drought_tolerance=0.9,
        flood_tolerance=0.1,
    ),
    "oats": CropRequirements(
        name="Oats",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=6.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1500,
        min_temp_c=5.0,
        max_temp_c=25.0,
        drought_tolerance=0.4,
        flood_tolerance=0.2,
    ),
    "rye": CropRequirements(
        name="Rye",
        ph_min=5.0,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "moderately well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=6.0,
        min_annual_rainfall_mm=350,
        max_annual_rainfall_mm=1200,
        min_temp_c=2.0,
        max_temp_c=25.0,
        drought_tolerance=0.5,
        flood_tolerance=0.15,
    ),
    "quinoa": CropRequirements(
        name="Quinoa",
        ph_min=6.0,
        ph_max=8.5,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=["well drained", "somewhat excessively drained"],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=300,
        max_annual_rainfall_mm=1000,
        min_temp_c=8.0,
        max_temp_c=28.0,
        drought_tolerance=0.6,
        flood_tolerance=0.1,
    ),
    # ── Legumes & Oilseeds ───────────────────────────────────────────
    "soybean": CropRequirements(
        name="Soybean",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=100,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=15.0,
        max_temp_c=32.0,
        drought_tolerance=0.3,
        flood_tolerance=0.2,
    ),
    "groundnut": CropRequirements(
        name="Groundnut / Peanut",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "loamy sand"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        max_clay_pct=30.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1200,
        min_temp_c=20.0,
        max_temp_c=38.0,
        drought_tolerance=0.5,
        flood_tolerance=0.1,
    ),
    "chickpea": CropRequirements(
        name="Chickpea",
        ph_min=6.0,
        ph_max=8.0,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "clay loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=6.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1000,
        min_temp_c=10.0,
        max_temp_c=32.0,
        drought_tolerance=0.6,
        flood_tolerance=0.1,
    ),
    "lentil": CropRequirements(
        name="Lentil",
        ph_min=6.0,
        ph_max=8.0,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=6.0,
        min_annual_rainfall_mm=300,
        max_annual_rainfall_mm=1000,
        min_temp_c=8.0,
        max_temp_c=28.0,
        drought_tolerance=0.5,
        flood_tolerance=0.1,
    ),
    "sunflower": CropRequirements(
        name="Sunflower",
        ph_min=6.0,
        ph_max=7.5,
        min_awc_mm=80,
        preferred_textures=["loam", "clay loam", "silt loam", "sandy loam"],
        drainage_tolerance=[
            "well drained",
            "moderately well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=6.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1200,
        min_temp_c=12.0,
        max_temp_c=35.0,
        drought_tolerance=0.6,
        flood_tolerance=0.1,
    ),
    "rapeseed": CropRequirements(
        name="Rapeseed / Canola",
        ph_min=5.5,
        ph_max=7.5,
        min_awc_mm=80,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=6.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1500,
        min_temp_c=5.0,
        max_temp_c=28.0,
        drought_tolerance=0.35,
        flood_tolerance=0.15,
    ),
    "sesame": CropRequirements(
        name="Sesame",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=50,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=4.0,
        min_cec_cmol_kg=4.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1000,
        min_temp_c=20.0,
        max_temp_c=40.0,
        drought_tolerance=0.7,
        flood_tolerance=0.05,
    ),
    # ── Industrial & Fibre Crops ─────────────────────────────────────
    "cotton": CropRequirements(
        name="Cotton",
        ph_min=5.8,
        ph_max=7.5,
        min_awc_mm=80,
        preferred_textures=["loam", "sandy loam", "silt loam", "sandy clay loam"],
        drainage_tolerance=[
            "well drained",
            "moderately well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=20.0,
        max_temp_c=38.0,
        drought_tolerance=0.5,
        flood_tolerance=0.1,
    ),
    "sugarcane": CropRequirements(
        name="Sugarcane",
        ph_min=5.5,
        ph_max=7.5,
        min_awc_mm=120,
        preferred_textures=["loam", "clay loam", "silt loam", "silty clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=1200,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=38.0,
        drought_tolerance=0.2,
        flood_tolerance=0.4,
    ),
    "sugar_beet": CropRequirements(
        name="Sugar Beet",
        ph_min=6.5,
        ph_max=8.0,
        min_awc_mm=100,
        preferred_textures=["loam", "silt loam", "silty clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1200,
        min_temp_c=5.0,
        max_temp_c=25.0,
        drought_tolerance=0.3,
        flood_tolerance=0.15,
    ),
    "tobacco": CropRequirements(
        name="Tobacco",
        ph_min=5.5,
        ph_max=6.5,
        min_awc_mm=80,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=1500,
        min_temp_c=15.0,
        max_temp_c=35.0,
        drought_tolerance=0.3,
        flood_tolerance=0.1,
    ),
    "jute": CropRequirements(
        name="Jute",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam", "silty clay loam"],
        drainage_tolerance=[
            "moderately well drained",
            "somewhat poorly drained",
        ],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=1200,
        max_annual_rainfall_mm=2500,
        min_temp_c=24.0,
        max_temp_c=38.0,
        drought_tolerance=0.15,
        flood_tolerance=0.6,
    ),
    # ── Forage & Cover Crops ─────────────────────────────────────────
    "alfalfa": CropRequirements(
        name="Alfalfa / Lucerne",
        ph_min=6.5,
        ph_max=7.5,
        min_awc_mm=100,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1500,
        min_temp_c=5.0,
        max_temp_c=32.0,
        drought_tolerance=0.6,
        flood_tolerance=0.15,
    ),
    "clover": CropRequirements(
        name="Clover",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=[
            "well drained",
            "moderately well drained",
            "somewhat poorly drained",
        ],
        min_soc_g_kg=6.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=5.0,
        max_temp_c=28.0,
        drought_tolerance=0.3,
        flood_tolerance=0.4,
    ),
    # ── Root & Tuber Crops ───────────────────────────────────────────
    "potato": CropRequirements(
        name="Potato",
        ph_min=5.0,
        ph_max=6.5,
        min_awc_mm=80,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=8.0,
        max_clay_pct=35.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=8.0,
        max_temp_c=25.0,
        drought_tolerance=0.25,
        flood_tolerance=0.1,
    ),
    "cassava": CropRequirements(
        name="Cassava",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "sandy clay loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=5.0,
        max_clay_pct=40.0,
        min_cec_cmol_kg=4.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=2000,
        min_temp_c=22.0,
        max_temp_c=38.0,
        drought_tolerance=0.7,
        flood_tolerance=0.1,
    ),
    "sweet_potato": CropRequirements(
        name="Sweet Potato",
        ph_min=5.5,
        ph_max=6.5,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=5.0,
        max_clay_pct=35.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=750,
        max_annual_rainfall_mm=1800,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.5,
        flood_tolerance=0.15,
    ),
    "yam": CropRequirements(
        name="Yam",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        max_clay_pct=40.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=1000,
        max_annual_rainfall_mm=2500,
        min_temp_c=22.0,
        max_temp_c=35.0,
        drought_tolerance=0.3,
        flood_tolerance=0.2,
    ),
    "carrot": CropRequirements(
        name="Carrot",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=8.0,
        max_clay_pct=30.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1200,
        min_temp_c=8.0,
        max_temp_c=28.0,
        drought_tolerance=0.25,
        flood_tolerance=0.1,
    ),
    "onion": CropRequirements(
        name="Onion",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1200,
        min_temp_c=10.0,
        max_temp_c=30.0,
        drought_tolerance=0.3,
        flood_tolerance=0.1,
    ),
    "garlic": CropRequirements(
        name="Garlic",
        ph_min=6.0,
        ph_max=7.5,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1000,
        min_temp_c=8.0,
        max_temp_c=28.0,
        drought_tolerance=0.35,
        flood_tolerance=0.1,
    ),
    # ── Vegetables ───────────────────────────────────────────────────
    "tomato": CropRequirements(
        name="Tomato",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "sandy loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=15.0,
        max_temp_c=35.0,
        drought_tolerance=0.25,
        flood_tolerance=0.1,
    ),
    "pepper": CropRequirements(
        name="Pepper / Capsicum",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "sandy loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=1500,
        min_temp_c=18.0,
        max_temp_c=35.0,
        drought_tolerance=0.2,
        flood_tolerance=0.1,
    ),
    "eggplant": CropRequirements(
        name="Eggplant / Brinjal",
        ph_min=5.5,
        ph_max=6.8,
        min_awc_mm=80,
        preferred_textures=["loam", "sandy loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=18.0,
        max_temp_c=35.0,
        drought_tolerance=0.25,
        flood_tolerance=0.1,
    ),
    "cucumber": CropRequirements(
        name="Cucumber",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "sandy loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=1500,
        min_temp_c=18.0,
        max_temp_c=35.0,
        drought_tolerance=0.2,
        flood_tolerance=0.1,
    ),
    "okra": CropRequirements(
        name="Okra",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["loam", "sandy loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=1800,
        min_temp_c=22.0,
        max_temp_c=38.0,
        drought_tolerance=0.35,
        flood_tolerance=0.15,
    ),
    "cabbage": CropRequirements(
        name="Cabbage",
        ph_min=6.0,
        ph_max=7.5,
        min_awc_mm=80,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=8.0,
        max_temp_c=25.0,
        drought_tolerance=0.2,
        flood_tolerance=0.15,
    ),
    "lettuce": CropRequirements(
        name="Lettuce",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1200,
        min_temp_c=5.0,
        max_temp_c=25.0,
        drought_tolerance=0.15,
        flood_tolerance=0.1,
    ),
    "spinach": CropRequirements(
        name="Spinach",
        ph_min=6.5,
        ph_max=7.5,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1200,
        min_temp_c=5.0,
        max_temp_c=25.0,
        drought_tolerance=0.15,
        flood_tolerance=0.15,
    ),
    "pea": CropRequirements(
        name="Pea",
        ph_min=6.0,
        ph_max=7.5,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=6.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1200,
        min_temp_c=5.0,
        max_temp_c=25.0,
        drought_tolerance=0.3,
        flood_tolerance=0.15,
    ),
    "bean": CropRequirements(
        name="Bean (Common)",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["loam", "silt loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1200,
        min_temp_c=15.0,
        max_temp_c=30.0,
        drought_tolerance=0.3,
        flood_tolerance=0.1,
    ),
    "watermelon": CropRequirements(
        name="Watermelon",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=20.0,
        max_temp_c=38.0,
        drought_tolerance=0.4,
        flood_tolerance=0.1,
    ),
    "pumpkin": CropRequirements(
        name="Pumpkin / Squash",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "silt loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=500,
        max_annual_rainfall_mm=1500,
        min_temp_c=18.0,
        max_temp_c=35.0,
        drought_tolerance=0.25,
        flood_tolerance=0.15,
    ),
    # ── Fruits ───────────────────────────────────────────────────────
    "banana": CropRequirements(
        name="Banana / Plantain",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam", "silty clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=12.0,
        min_cec_cmol_kg=15.0,
        min_annual_rainfall_mm=1200,
        max_annual_rainfall_mm=3000,
        min_temp_c=22.0,
        max_temp_c=35.0,
        drought_tolerance=0.15,
        flood_tolerance=0.3,
    ),
    "mango": CropRequirements(
        name="Mango",
        ph_min=5.5,
        ph_max=7.5,
        min_awc_mm=60,
        preferred_textures=["loam", "sandy loam", "silt loam", "sandy clay loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=6.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=2500,
        min_temp_c=22.0,
        max_temp_c=40.0,
        drought_tolerance=0.6,
        flood_tolerance=0.1,
    ),
    "citrus": CropRequirements(
        name="Citrus (Orange / Lemon)",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=2000,
        min_temp_c=15.0,
        max_temp_c=38.0,
        drought_tolerance=0.4,
        flood_tolerance=0.1,
    ),
    "grape": CropRequirements(
        name="Grape (Vineyard)",
        ph_min=5.5,
        ph_max=7.5,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "silt loam", "loamy sand"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=400,
        max_annual_rainfall_mm=1200,
        min_temp_c=10.0,
        max_temp_c=35.0,
        drought_tolerance=0.6,
        flood_tolerance=0.05,
    ),
    "apple": CropRequirements(
        name="Apple",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "silt loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=1500,
        min_temp_c=5.0,
        max_temp_c=25.0,
        drought_tolerance=0.3,
        flood_tolerance=0.1,
    ),
    "avocado": CropRequirements(
        name="Avocado",
        ph_min=5.0,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=8.0,
        max_clay_pct=40.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=800,
        max_annual_rainfall_mm=2000,
        min_temp_c=15.0,
        max_temp_c=33.0,
        drought_tolerance=0.3,
        flood_tolerance=0.05,
    ),
    "papaya": CropRequirements(
        name="Papaya",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=8.0,
        max_clay_pct=35.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=1000,
        max_annual_rainfall_mm=2500,
        min_temp_c=22.0,
        max_temp_c=38.0,
        drought_tolerance=0.2,
        flood_tolerance=0.1,
    ),
    "pineapple": CropRequirements(
        name="Pineapple",
        ph_min=4.5,
        ph_max=6.0,
        min_awc_mm=40,
        preferred_textures=["sandy loam", "loam", "loamy sand"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        max_clay_pct=30.0,
        min_cec_cmol_kg=4.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=2500,
        min_temp_c=20.0,
        max_temp_c=38.0,
        drought_tolerance=0.6,
        flood_tolerance=0.05,
    ),
    "strawberry": CropRequirements(
        name="Strawberry",
        ph_min=5.5,
        ph_max=6.8,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=600,
        max_annual_rainfall_mm=1500,
        min_temp_c=8.0,
        max_temp_c=28.0,
        drought_tolerance=0.2,
        flood_tolerance=0.1,
    ),
    "olive": CropRequirements(
        name="Olive",
        ph_min=6.0,
        ph_max=8.5,
        min_awc_mm=40,
        preferred_textures=["loam", "sandy loam", "clay loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=4.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=300,
        max_annual_rainfall_mm=1000,
        min_temp_c=10.0,
        max_temp_c=38.0,
        drought_tolerance=0.8,
        flood_tolerance=0.05,
    ),
    "date_palm": CropRequirements(
        name="Date Palm",
        ph_min=7.0,
        ph_max=8.5,
        min_awc_mm=40,
        preferred_textures=["sandy loam", "loam", "loamy sand"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=3.0,
        min_cec_cmol_kg=3.0,
        min_annual_rainfall_mm=50,
        max_annual_rainfall_mm=300,
        min_temp_c=20.0,
        max_temp_c=45.0,
        drought_tolerance=0.95,
        flood_tolerance=0.05,
    ),
    "coconut": CropRequirements(
        name="Coconut",
        ph_min=5.0,
        ph_max=7.5,
        min_awc_mm=60,
        preferred_textures=["sandy loam", "loam", "loamy sand", "sandy clay loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
            "moderately well drained",
        ],
        min_soc_g_kg=5.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=1000,
        max_annual_rainfall_mm=3000,
        min_temp_c=22.0,
        max_temp_c=38.0,
        drought_tolerance=0.5,
        flood_tolerance=0.3,
    ),
    # ── Plantation & Beverage Crops ──────────────────────────────────
    "coffee": CropRequirements(
        name="Coffee",
        ph_min=5.0,
        ph_max=6.5,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=15.0,
        min_cec_cmol_kg=15.0,
        min_annual_rainfall_mm=1200,
        max_annual_rainfall_mm=2000,
        min_temp_c=15.0,
        max_temp_c=28.0,
        drought_tolerance=0.2,
        flood_tolerance=0.1,
    ),
    "cocoa": CropRequirements(
        name="Cocoa",
        ph_min=5.0,
        ph_max=7.0,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam", "silty clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=15.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=2500,
        min_temp_c=20.0,
        max_temp_c=32.0,
        drought_tolerance=0.1,
        flood_tolerance=0.15,
    ),
    "tea": CropRequirements(
        name="Tea",
        ph_min=4.5,
        ph_max=6.0,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=12.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=15.0,
        max_temp_c=28.0,
        drought_tolerance=0.15,
        flood_tolerance=0.15,
    ),
    "oil_palm": CropRequirements(
        name="Oil Palm",
        ph_min=4.0,
        ph_max=6.5,
        min_awc_mm=80,
        preferred_textures=["clay", "clay loam", "loam", "silty clay loam"],
        drainage_tolerance=[
            "well drained",
            "moderately well drained",
            "somewhat poorly drained",
        ],
        min_soc_g_kg=8.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=24.0,
        max_temp_c=35.0,
        drought_tolerance=0.15,
        flood_tolerance=0.3,
    ),
    "rubber": CropRequirements(
        name="Rubber",
        ph_min=4.5,
        ph_max=6.5,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam", "silty clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=1800,
        max_annual_rainfall_mm=3000,
        min_temp_c=22.0,
        max_temp_c=35.0,
        drought_tolerance=0.2,
        flood_tolerance=0.2,
    ),
    # ── Spices ───────────────────────────────────────────────────────
    "ginger": CropRequirements(
        name="Ginger",
        ph_min=5.5,
        ph_max=6.5,
        min_awc_mm=80,
        preferred_textures=["loam", "sandy loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=12.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.1,
        flood_tolerance=0.1,
    ),
    "turmeric": CropRequirements(
        name="Turmeric",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=80,
        preferred_textures=["loam", "sandy loam", "silt loam", "clay loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=2500,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.15,
        flood_tolerance=0.1,
    ),
    "black_pepper": CropRequirements(
        name="Black Pepper",
        ph_min=5.5,
        ph_max=6.5,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=15.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.1,
        flood_tolerance=0.1,
    ),
    "cardamom": CropRequirements(
        name="Cardamom",
        ph_min=5.0,
        ph_max=6.5,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=15.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=4000,
        min_temp_c=10.0,
        max_temp_c=30.0,
        drought_tolerance=0.1,
        flood_tolerance=0.1,
    ),
    "vanilla": CropRequirements(
        name="Vanilla",
        ph_min=6.0,
        ph_max=7.0,
        min_awc_mm=100,
        preferred_textures=["loam", "silt loam", "sandy loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=15.0,
        min_cec_cmol_kg=12.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=32.0,
        drought_tolerance=0.1,
        flood_tolerance=0.1,
    ),
    "cinnamon": CropRequirements(
        name="Cinnamon",
        ph_min=5.0,
        ph_max=6.5,
        min_awc_mm=80,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=10.0,
        min_cec_cmol_kg=8.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.2,
        flood_tolerance=0.15,
    ),
    "clove": CropRequirements(
        name="Clove",
        ph_min=5.0,
        ph_max=6.5,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=12.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.15,
        flood_tolerance=0.15,
    ),
    "nutmeg": CropRequirements(
        name="Nutmeg",
        ph_min=5.5,
        ph_max=7.0,
        min_awc_mm=100,
        preferred_textures=["loam", "clay loam", "silt loam"],
        drainage_tolerance=["well drained", "moderately well drained"],
        min_soc_g_kg=12.0,
        min_cec_cmol_kg=10.0,
        min_annual_rainfall_mm=1500,
        max_annual_rainfall_mm=3000,
        min_temp_c=20.0,
        max_temp_c=35.0,
        drought_tolerance=0.15,
        flood_tolerance=0.15,
    ),
    "saffron": CropRequirements(
        name="Saffron",
        ph_min=6.0,
        ph_max=8.0,
        min_awc_mm=40,
        preferred_textures=["sandy loam", "loam", "silt loam"],
        drainage_tolerance=[
            "well drained",
            "somewhat excessively drained",
        ],
        min_soc_g_kg=5.0,
        max_clay_pct=35.0,
        min_cec_cmol_kg=5.0,
        min_annual_rainfall_mm=300,
        max_annual_rainfall_mm=800,
        min_temp_c=5.0,
        max_temp_c=30.0,
        drought_tolerance=0.6,
        flood_tolerance=0.05,
    ),
}


# ── Sampling Zone Recommendations ───────────────────────────────────


def _clamp_point_inside_field(
    lon: float,
    lat: float,
    rep_lon: float,
    rep_lat: float,
    field_geom,
) -> tuple[float, float]:
    """Ensure candidate sampling point (at 6-decimal precision) lies strictly inside ``field_geom``.

    Uses binary search toward the geometry's guaranteed interior ``representative_point()``
    and steps slightly inward from boundary edges so 6-decimal rounding never lands on the perimeter.
    """
    if field_geom is None:
        return round(lon, 6), round(lat, 6)
    from shapely.geometry import Point

    r_lon, r_lat = round(lon, 6), round(lat, 6)
    if field_geom.contains(Point(r_lon, r_lat)):
        return r_lon, r_lat

    lo, hi = 0.0, 1.0
    best_mid = 0.0
    for _ in range(20):
        mid = (lo + hi) / 2.0
        test_lon = round(rep_lon + mid * (lon - rep_lon), 6)
        test_lat = round(rep_lat + mid * (lat - rep_lat), 6)
        if field_geom.contains(Point(test_lon, test_lat)):
            best_mid = mid
            lo = mid
        else:
            hi = mid

    # Pull back slightly toward interior so points do not hug the field boundary edge
    safe_mid = best_mid * 0.85
    safe_lon = round(rep_lon + safe_mid * (lon - rep_lon), 6)
    safe_lat = round(rep_lat + safe_mid * (lat - rep_lat), 6)
    if field_geom.contains(Point(safe_lon, safe_lat)):
        return safe_lon, safe_lat

    best_lon = round(rep_lon + best_mid * (lon - rep_lon), 6)
    best_lat = round(rep_lat + best_mid * (lat - rep_lat), 6)
    if field_geom.contains(Point(best_lon, best_lat)):
        return best_lon, best_lat
    return rep_lon, rep_lat


def compute_sampling_zones(
    layers: list[dict],
    centroid_lat: float,
    centroid_lon: float,
    area_ha: float | None,
    field_geom=None,
) -> list[dict]:
    """Suggest soil sampling locations separating depth variation, model uncertainty,
    and spatial limitation.

    Single-pixel SoilGrids/POLARIS profiles have NO measured within-field spatial
    variability; prediction uncertainty (Q95 - Q05 at 0-5 cm) is reported separately
    from cross-depth profile variation so model intervals are never mislabeled as
    vertical horizon change. All suggested points are guaranteed inside ``field_geom``.
    """
    zones: list[dict] = []

    if not layers:
        return zones

    # Analyze cross-depth profile variation strictly from layer mean values
    depth_var: dict[str, float] = {}

    clay_vals = [
        lyr.get("clay_pct") for lyr in layers if lyr.get("clay_pct") is not None
    ]
    if len(clay_vals) >= 2:
        depth_var["clay"] = max(clay_vals) - min(clay_vals)

    soc_top = [
        lyr.get("soc_g_kg")
        for lyr in layers
        if lyr.get("soc_g_kg") is not None and lyr["depth_top_cm"] < 30
    ]
    soc_deep = [
        lyr.get("soc_g_kg")
        for lyr in layers
        if lyr.get("soc_g_kg") is not None and lyr["depth_top_cm"] >= 30
    ]
    if soc_top and soc_deep:
        depth_var["soc"] = abs(sum(soc_top) / len(soc_top) - sum(soc_deep) / len(soc_deep))

    ph_vals = [lyr.get("ph") for lyr in layers if lyr.get("ph") is not None]
    if len(ph_vals) >= 2:
        depth_var["ph"] = max(ph_vals) - min(ph_vals)

    # Separately track 0-5 cm prediction uncertainty (Q95 - Q05) from SoilGrids/POLARIS
    model_unc: dict[str, tuple[float, float, float]] = {}
    top_layer = layers[0] if layers else None
    if top_layer:
        for prop, q05_key, q95_key in [
            ("clay", "clay_q05", "clay_q95"),
            ("soc", "soc_q05", "soc_q95"),
            ("ph", "ph_q05", "ph_q95"),
        ]:
            q05 = top_layer.get(q05_key)
            q95 = top_layer.get(q95_key)
            if q05 is not None and q95 is not None and q95 > q05:
                model_unc[prop] = (float(q05), float(q95), float(q95) - float(q05))

    # Anchor reference point strictly inside geometry
    rep_lon, rep_lat = centroid_lon, centroid_lat
    if field_geom is not None:
        rep_pt = field_geom.representative_point()
        if not field_geom.contains(
            __import__("shapely.geometry", fromlist=["Point"]).Point(centroid_lon, centroid_lat)
        ):
            rep_lon, rep_lat = rep_pt.x, rep_pt.y

    # Offset scale proportional to field extent (bounded inside field_geom)
    r_deg = 0.0008
    if area_ha and area_ha > 0:
        # Approximate half-radius in degrees (~111 km/deg): keep well inside boundary
        approx_half_side_deg = math.sqrt(area_ha * 10_000) / (2.0 * 111_000.0)
        r_deg = max(0.0003, min(0.004, approx_half_side_deg * 0.6))

    zones.append(
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(rep_lon, 6), round(rep_lat, 6)]},
            "properties": {
                "zone_type": "reference",
                "variability_source": "baseline_reference",
                "priority": 1,
                "rationale": "Field interior reference point - baseline composite core",
            },
        }
    )

    def _add_zone(dx: float, dy: float, props: dict) -> None:
        lon, lat = _clamp_point_inside_field(
            rep_lon + dx, rep_lat + dy, rep_lon, rep_lat, field_geom
        )
        zones.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                "properties": props,
            }
        )

    # 1) Cross-depth variability vs model uncertainty for clay
    clay_depth_diff = depth_var.get("clay", 0.0)
    clay_unc = model_unc.get("clay")
    if clay_depth_diff > 8.0:
        _add_zone(
            r_deg,
            r_deg,
            {
                "zone_type": "high_clay_variability",
                "variability_source": "depth_profile",
                "priority": 2,
                "rationale": (
                    f"Depth profile clay varies by {clay_depth_diff:.1f}% across horizons - verify texture transition"
                ),
            },
        )
    elif clay_unc and clay_unc[2] > 20.0:
        _add_zone(
            r_deg,
            r_deg,
            {
                "zone_type": "high_clay_variability",
                "variability_source": "model_uncertainty",
                "priority": 2,
                "rationale": (
                    f"High SoilGrids clay uncertainty (90% PI: {clay_unc[0]:.0f}–{clay_unc[1]:.0f}%; "
                    f"depth mean variation is {clay_depth_diff:.1f}%) - lab texture check advised"
                ),
            },
        )

    # 2) Topsoil-subsoil SOC contrast vs model uncertainty
    soc_depth_diff = depth_var.get("soc", 0.0)
    soc_unc = model_unc.get("soc")
    if soc_depth_diff > 5.0:
        unc_suffix = (
            f"; 0–5 cm model 90% PI: {soc_unc[0]:.1f}–{soc_unc[1]:.1f} g/kg"
            if soc_unc
            else ""
        )
        _add_zone(
            -r_deg,
            r_deg,
            {
                "zone_type": "high_soc_variability",
                "variability_source": "depth_profile",
                "priority": 2,
                "rationale": (
                    f"Topsoil–subsoil SOC gradient of {soc_depth_diff:.1f} g/kg across depth{unc_suffix}"
                ),
            },
        )
    elif soc_unc and soc_unc[2] > 15.0:
        _add_zone(
            -r_deg,
            r_deg,
            {
                "zone_type": "high_soc_variability",
                "variability_source": "model_uncertainty",
                "priority": 2,
                "rationale": (
                    f"High SoilGrids SOC uncertainty (90% PI: {soc_unc[0]:.1f}–{soc_unc[1]:.1f} g/kg) - verify organic carbon"
                ),
            },
        )

    # 3) pH cross-depth shift vs model uncertainty
    ph_depth_diff = depth_var.get("ph", 0.0)
    ph_unc = model_unc.get("ph")
    if ph_depth_diff > 0.8:
        _add_zone(
            r_deg,
            -r_deg,
            {
                "zone_type": "ph_variability",
                "variability_source": "depth_profile",
                "priority": 2 if ph_depth_diff > 1.5 else 3,
                "rationale": (
                    f"Depth-mean pH varies by {ph_depth_diff:.1f} units ({min(ph_vals):.1f}–{max(ph_vals):.1f}) across depth - check liming needs"
                ),
            },
        )
    elif ph_unc and ph_unc[2] > 1.5:
        _add_zone(
            r_deg,
            -r_deg,
            {
                "zone_type": "ph_variability",
                "variability_source": "model_uncertainty",
                "priority": 3,
                "rationale": (
                    f"Wide SoilGrids pH prediction uncertainty (90% PI: {ph_unc[0]:.1f}–{ph_unc[1]:.1f}, "
                    f"±{ph_unc[2]/2:.1f} units; depth mean range {min(ph_vals):.1f}–{max(ph_vals):.1f}) - field pH test advised"
                ),
            },
        )

    # 4) Effective water-holding normalization per cm across depth (awc_mm / thickness)
    awc_density = [
        lyr["awc_mm"] / max(1, lyr["depth_bottom_cm"] - lyr["depth_top_cm"])
        for lyr in layers
        if lyr.get("awc_mm") is not None
    ]
    if len(awc_density) >= 2:
        mean_awc_d = sum(awc_density) / len(awc_density)
        if mean_awc_d > 0 and (max(awc_density) - min(awc_density)) / mean_awc_d > 0.25:
            _add_zone(
                -r_deg,
                -r_deg,
                {
                    "zone_type": "water_holding_variability",
                    "variability_source": "depth_profile",
                    "priority": 3,
                    "rationale": "AWC per cm varies across soil horizons - check moisture retention by depth",
                },
            )

    # Edge / spatial transect point for larger fields
    if area_ha and area_ha > 20:
        _add_zone(
            r_deg * 1.4,
            0.0,
            {
                "zone_type": "field_boundary",
                "variability_source": "spatial_coverage",
                "priority": 3,
                "rationale": "Boundary check point (within-field spatial soil data not yet measured; verify edge compaction)",
            },
        )

    return zones


# ── Crop Suitability ─────────────────────────────────────────────────


# ── Indian Crop Season & Chill Metadata ──────────────────────────────

_CROP_SEASON_MAP: dict[str, str] = {
    # Kharif (Monsoon: Jun–Oct)
    "rice": "kharif",
    "corn": "kharif",
    "sorghum": "kharif",
    "millet": "kharif",
    "soybean": "kharif",
    "groundnut": "kharif",
    "cotton": "kharif",
    "jute": "kharif",
    "sesame": "kharif",
    "okra": "kharif",
    "ginger": "kharif",
    "turmeric": "kharif",
    # Rabi (Post-monsoon / Winter: Nov–Mar)
    "wheat": "rabi",
    "barley": "rabi",
    "oats": "rabi",
    "rye": "rabi",
    "quinoa": "rabi",
    "chickpea": "rabi",
    "lentil": "rabi",
    "pea": "rabi",
    "rapeseed": "rabi",
    "sunflower": "rabi",
    "potato": "rabi",
    "onion": "rabi",
    "garlic": "rabi",
    "cabbage": "rabi",
    "lettuce": "rabi",
    "spinach": "rabi",
    "carrot": "rabi",
    # Zaid (Summer: Mar–Jun)
    "watermelon": "zaid",
    "cucumber": "zaid",
    "pumpkin": "zaid",
    # Multi-season / Annual / Perennial
    "sugarcane": "perennial",
    "banana": "perennial",
    "mango": "perennial",
    "citrus": "perennial",
    "coconut": "perennial",
    "papaya": "perennial",
    "pineapple": "perennial",
    "avocado": "perennial",
    "date_palm": "perennial",
    "coffee": "perennial",
    "cocoa": "perennial",
    "tea": "perennial",
    "oil_palm": "perennial",
    "rubber": "perennial",
    "olive": "perennial",
    "apple": "perennial",
    "grape": "perennial",
    "strawberry": "rabi",
    "black_pepper": "perennial",
    "cardamom": "perennial",
    "vanilla": "perennial",
    "cinnamon": "perennial",
    "clove": "perennial",
    "nutmeg": "perennial",
    "saffron": "rabi",
    "alfalfa": "perennial",
    "clover": "rabi",
    "cassava": "perennial",
    "sweet_potato": "kharif",
    "yam": "kharif",
    "tomato": "rabi",
    "pepper": "kharif",
    "eggplant": "kharif",
    "bean": "kharif",
    "tobacco": "rabi",
    "sugar_beet": "rabi",
}

# Temperate / Mediterranean crops requiring winter vernalization / chilling
_CHILL_REQUIRED_MAX_MIN_TEMP: dict[str, float] = {
    "olive": 9.0,  # olive flower induction needs cold winter periods (< 9-10°C)
    "apple": 7.0,
    "saffron": 8.0,
}

# Cool-season Rabi crops sensitive to sustained warm winter nights
_COOL_RABI_CROPS = {"wheat", "barley", "oats", "rye", "chickpea", "lentil", "rapeseed", "pea", "potato", "sugar_beet"}


@dataclass
class CropSuitabilityResult:
    crop: str  # machine key (e.g. "oil_palm")
    name: str  # display name (e.g. "Oil Palm")
    score: float  # 0 – 100 (preliminary screening score)
    rating: str  # excellent / good / moderate / poor
    limiting_factors: list[str] = field(default_factory=list)
    recommended_season: str = "annual"


def assess_crop_suitability(
    summary: dict,
    layers: list[dict] | None = None,
    weather_summary: dict | None = None,
    target_season: str = "all",
    irrigated: bool = True,
) -> list[CropSuitabilityResult]:
    """Preliminary rule-based crop screening with Indian Kharif/Rabi/Zaid seasonality.

    Pillars (when weather available):
        Soil Fit (40%) + Water Match (25%) + Climate Fit (20%) + Stress Resilience (15%)
    Evaluates seasonal temperature & rainfall windows when provided in ``weather_summary["seasons"]``,
    accounts for irrigation availability, and penalizes temperate chill-dependent crops in frost-free
    tropical climates. Unvalidated preliminary screening only.
    """
    if weather_summary is None:
        return []

    results: list[CropSuitabilityResult] = []

    avg_ph = summary.get("avg_ph")
    awc_mm = summary.get("rootzone_awc_mm")
    texture = summary.get("dominant_texture")
    drainage = summary.get("drainage_class")

    # Topsoil SOC, clay, CEC weighted over 0–30 cm
    topsoil_soc = None
    topsoil_clay = None
    topsoil_cec = None
    if layers:
        top = [lyr for lyr in layers if lyr["depth_top_cm"] < 30]
        if top:
            def w_sum(key):
                return (
                    sum(
                        float(layer[key]) * max(
                            1,
                            min(layer["depth_bottom_cm"], 30) - layer["depth_top_cm"],
                        )
                        for layer in top
                        if layer.get(key) is not None
                    ),
                    sum(
                        max(
                            1,
                            min(layer["depth_bottom_cm"], 30) - layer["depth_top_cm"],
                        )
                        for layer in top
                        if layer.get(key) is not None
                    ),
                )
            num, den = w_sum("soc_g_kg")
            if den > 0:
                topsoil_soc = num / den
            num, den = w_sum("clay_pct")
            if den > 0:
                topsoil_clay = num / den
            num, den = w_sum("cec_cmol_kg")
            if den > 0:
                topsoil_cec = num / den

    seasonal_weather: dict = weather_summary.get("seasons") or {}
    water_balance = weather_summary.get("water_balance_30d_mm")
    drought_idx = weather_summary.get("drought_index")
    drought_severity = weather_summary.get("drought_severity")

    for crop_key, req in CROP_PROFILES.items():
        crop_season = _CROP_SEASON_MAP.get(crop_key, "perennial")
        if target_season != "all" and crop_season != target_season and crop_season != "perennial":
            continue

        # Select season-appropriate climate metrics (fall back to annual if season unavailable)
        sw = seasonal_weather.get(crop_season) if crop_season in ("kharif", "rabi", "zaid") else None
        annual_rain = weather_summary.get("annual_rainfall_mm")
        eff_rain = (
            sw.get("rainfall_mm")
            if sw and sw.get("rainfall_mm") is not None and crop_season != "perennial"
            else annual_rain
        )
        # Estimate equivalent crop-cycle seasonal rainfall requirement (~55% of annual threshold)
        season_rain_min = (
            req.min_annual_rainfall_mm * 0.55
            if sw and crop_season in ("kharif", "rabi", "zaid")
            else req.min_annual_rainfall_mm
        )
        season_rain_max = req.max_annual_rainfall_mm

        avg_temp = sw.get("avg_temp_c") if sw and sw.get("avg_temp_c") is not None else weather_summary.get("avg_temp_c")
        min_temp = sw.get("min_temp_c") if sw and sw.get("min_temp_c") is not None else weather_summary.get("min_temp_c")
        max_temp = sw.get("max_temp_c") if sw and sw.get("max_temp_c") is not None else weather_summary.get("max_temp_c")

        limiting: list[str] = []

        # ── Pillar 1: Soil Fit (40%) ──────────────────────────────
        soil_score = 1.0

        if avg_ph is not None:
            if not (req.ph_min <= avg_ph <= req.ph_max):
                ph_dist = max(req.ph_min - avg_ph, avg_ph - req.ph_max, 0)
                soil_score *= 1.0 - min(1.0, ph_dist / 2.0) * 0.4
                if ph_dist > 0.5:
                    limiting.append(
                        f"pH {avg_ph:.1f} outside optimal {req.ph_min}–{req.ph_max}"
                    )

        if awc_mm is not None and req.min_awc_mm > 0:
            if awc_mm < req.min_awc_mm:
                ratio = awc_mm / req.min_awc_mm
                soil_score *= max(0.3, ratio)
                if ratio < 0.8:
                    limiting.append(
                        f"AWC {awc_mm:.0f}mm below {req.min_awc_mm:.0f}mm minimum"
                    )

        if texture and texture not in req.preferred_textures:
            soil_score *= 0.75
            limiting.append(f"Texture '{texture}' not preferred")

        if drainage and drainage not in req.drainage_tolerance:
            soil_score *= 0.65
            limiting.append(f"Drainage '{drainage}' not suitable")

        if topsoil_soc is not None and req.min_soc_g_kg > 0:
            if topsoil_soc < req.min_soc_g_kg:
                ratio = topsoil_soc / req.min_soc_g_kg
                soil_score *= max(0.5, ratio)
                if ratio < 0.8:
                    limiting.append(
                        f"SOC {topsoil_soc:.1f}g/kg below {req.min_soc_g_kg:.0f}g/kg"
                    )

        if topsoil_clay is not None:
            if topsoil_clay > req.max_clay_pct:
                soil_score *= 0.6
                limiting.append(
                    f"Clay {topsoil_clay:.0f}% exceeds {req.max_clay_pct:.0f}% max"
                )
            if topsoil_clay < req.min_clay_pct:
                soil_score *= 0.7
                limiting.append(
                    f"Clay {topsoil_clay:.0f}% below {req.min_clay_pct:.0f}% min"
                )

        if topsoil_cec is not None and req.min_cec_cmol_kg > 0:
            if topsoil_cec < req.min_cec_cmol_kg:
                ratio = topsoil_cec / req.min_cec_cmol_kg
                soil_score *= max(0.5, ratio)
                if ratio < 0.7:
                    limiting.append(
                        f"CEC {topsoil_cec:.1f} below {req.min_cec_cmol_kg:.0f} cmol/kg"
                    )

        # ── Pillar 2: Water Match (25%) ───────────────────────────
        water_score = 1.0

        if eff_rain is not None:
            if eff_rain < season_rain_min:
                ratio = eff_rain / season_rain_min if season_rain_min > 0 else 1.0
                if irrigated:
                    # With supplemental irrigation, low rainfall is an irrigation cost/dependency, not failure
                    water_score *= max(0.65, 0.5 + 0.5 * ratio)
                    if ratio < 0.7:
                        limiting.append(
                            f"Seasonal rainfall {eff_rain:.0f}mm below {season_rain_min:.0f}mm; requires irrigation"
                        )
                else:
                    water_score *= max(0.2, ratio)
                    if ratio < 0.7:
                        limiting.append(
                            f"Rainfed {crop_season} rainfall {eff_rain:.0f}mm below {season_rain_min:.0f}mm min"
                        )
            elif eff_rain > season_rain_max:
                excess = eff_rain / season_rain_max if season_rain_max > 0 else 1.0
                water_score *= max(0.3, 1.0 / excess)
                if excess > 1.5:
                    limiting.append(
                        f"Rainfall {eff_rain:.0f}mm exceeds {season_rain_max:.0f}mm max"
                    )

        if water_balance is not None and water_balance < -50:
            deficit_penalty = min(0.25 if irrigated else 0.4, abs(water_balance) / 500)
            water_score *= 1.0 - deficit_penalty
            if not irrigated and water_balance < -100:
                limiting.append(f"Water deficit {water_balance:.0f}mm (30-day)")

        # ── Pillar 3: Climate Fit (20%) ───────────────────────────
        climate_score = 1.0

        if avg_temp is not None:
            if avg_temp < req.min_temp_c:
                gap = req.min_temp_c - avg_temp
                climate_score *= max(0.2, 1.0 - gap / 15.0)
                if gap > 3:
                    limiting.append(
                        f"{crop_season.capitalize()} avg temp {avg_temp:.1f}°C below {req.min_temp_c:.0f}°C min"
                    )
            elif avg_temp > req.max_temp_c:
                gap = avg_temp - req.max_temp_c
                climate_score *= max(0.2, 1.0 - gap / 15.0)
                if gap > 2:
                    limiting.append(
                        f"{crop_season.capitalize()} avg temp {avg_temp:.1f}°C above {req.max_temp_c:.0f}°C max"
                    )

        # Winter chilling check for temperate perennials (prevents olive/apple scoring #1 in tropics)
        annual_min = weather_summary.get("min_temp_c")
        if crop_key in _CHILL_REQUIRED_MAX_MIN_TEMP and annual_min is not None:
            chill_limit = _CHILL_REQUIRED_MAX_MIN_TEMP[crop_key]
            if annual_min > chill_limit:
                gap = annual_min - chill_limit
                climate_score *= max(0.05, 0.35 - gap * 0.05)
                limiting.append(
                    f"Winter chill requirement not met (min temp {annual_min:.1f}°C > {chill_limit:.0f}°C)"
                )

        # Tropical winter warmth check for temperate vernalizing/cool Rabi grains
        if crop_key in _COOL_RABI_CROPS and avg_temp is not None and avg_temp > 23.0:
            climate_score *= max(0.4, 1.0 - (avg_temp - 23.0) / 10.0)
            limiting.append(
                f"Warm {crop_season} mean temp ({avg_temp:.1f}°C) shortens grain-fill duration"
            )

        if min_temp is not None and min_temp < req.min_temp_c - 5:
            frost_gap = (req.min_temp_c - 5) - min_temp
            climate_score *= max(0.3, 1.0 - frost_gap / 20.0)
            if frost_gap > 5:
                limiting.append(f"Extreme cold {min_temp:.0f}°C risks frost damage")

        if max_temp is not None and max_temp > req.max_temp_c + 5:
            heat_gap = max_temp - (req.max_temp_c + 5)
            climate_score *= max(0.3, 1.0 - heat_gap / 20.0)
            if heat_gap > 5:
                limiting.append(f"{crop_season.capitalize()} max temp {max_temp:.0f}°C risks heat stress")

        # ── Pillar 4: Stress Resilience (15%) ─────────────────────
        stress_score = 1.0

        if drought_severity is not None and drought_severity > 0 and not irrigated:
            vulnerability = 1.0 - req.drought_tolerance
            stress_score *= max(0.1, 1.0 - drought_severity * vulnerability)
            if drought_severity > 0.4 and req.drought_tolerance < 0.4:
                limiting.append(
                    f"Low drought tolerance ({req.drought_tolerance:.0%}) under rainfed deficit"
                )

        # Wet/waterlogging pressure: positive 30d moisture ratio indicates surplus rain
        if drought_idx is not None and drought_idx > 0.5:
            flood_severity = min(1.0, (drought_idx - 0.5) / 1.5)
            vulnerability = 1.0 - req.flood_tolerance
            stress_score *= max(0.1, 1.0 - flood_severity * vulnerability)
            if flood_severity > 0.3 and req.flood_tolerance < 0.3:
                limiting.append(
                    f"Low flood tolerance ({req.flood_tolerance:.0%}) under wet conditions"
                )

        # ── Weighted combination ──────────────────────────────────
        combined = (
            soil_score * 0.40
            + water_score * 0.25
            + climate_score * 0.20
            + stress_score * 0.15
        )
        # Cap total if climate pillar severely fails (e.g. missing chill requirement)
        if climate_score < 0.4:
            combined = min(combined, climate_score * 1.4)

        score_pct = round(max(0.0, min(100.0, combined * 100)), 1)
        rating = _score_to_rating(score_pct / 100.0)
        results.append(
            CropSuitabilityResult(
                crop=crop_key,
                name=req.name,
                score=score_pct,
                rating=rating,
                limiting_factors=limiting,
                recommended_season=crop_season,
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    return results


def _score_to_rating(score: float) -> str:
    if score > 0.8:
        return "excellent"
    if score > 0.6:
        return "good"
    if score > 0.4:
        return "moderate"
    return "poor"


# ── Nutrient-Risk Zone Classification ────────────────────────────────


@dataclass
class NutrientContext:
    zone_class: str  # nutrient_responsive | nutrient_retentive | nutrient_loss_risk
    confidence: float  # 0–1 rule-consistency / quality-adjusted heuristic score
    rule_score: float  # 0–1 heuristic bucket dominance (not empirical accuracy)
    input_data_quality: float | None
    factors: list[str]
    interpretation: str


def classify_nutrient_risk(
    summary: dict,
    layers: list[dict] | None = None,
    data_quality_score: float | None = None,
) -> NutrientContext:
    """Classify the field's nutrient risk zone (heuristic screening, not a lab Rx)."""
    ph = summary.get("avg_ph")
    leaching = summary.get("leaching_risk")

    # Layer-level CEC and SOC
    cec_vals: list[float] = []
    soc_vals: list[float] = []
    sand_vals: list[float] = []
    clay_vals: list[float] = []

    if layers:
        for lyr in layers:
            if lyr.get("cec_cmol_kg") is not None:
                cec_vals.append(lyr["cec_cmol_kg"])
            if lyr.get("soc_g_kg") is not None:
                soc_vals.append(lyr["soc_g_kg"])
            if lyr.get("sand_pct") is not None:
                sand_vals.append(lyr["sand_pct"])
            if lyr.get("clay_pct") is not None:
                clay_vals.append(lyr["clay_pct"])

    avg_cec = sum(cec_vals) / len(cec_vals) if cec_vals else None
    avg_soc = sum(soc_vals) / len(soc_vals) if soc_vals else None
    avg_sand = sum(sand_vals) / len(sand_vals) if sand_vals else None
    avg_clay = sum(clay_vals) / len(clay_vals) if clay_vals else None

    factors: list[str] = []
    loss_score = 0.0
    retain_score = 0.0
    responsive_score = 0.0

    # CEC-based classification
    if avg_cec is not None:
        if avg_cec < 5:
            loss_score += 0.35
            factors.append(f"Very low CEC ({avg_cec:.1f} cmol/kg)")
        elif avg_cec < 12:
            responsive_score += 0.25
            factors.append(f"Moderate CEC ({avg_cec:.1f} cmol/kg)")
        else:
            retain_score += 0.35
            factors.append(f"High CEC ({avg_cec:.1f} cmol/kg)")

    # Sand/clay-based
    if avg_sand is not None and avg_sand > 70:
        loss_score += 0.25
        factors.append(f"High sand ({avg_sand:.0f}%)")
    elif avg_clay is not None and avg_clay > 35:
        retain_score += 0.25
        factors.append(f"High clay ({avg_clay:.0f}%)")

    # SOC-based
    if avg_soc is not None:
        if avg_soc < 10:
            responsive_score += 0.2
            factors.append(f"Low SOC ({avg_soc:.1f} g/kg)")
        elif avg_soc > 25:
            retain_score += 0.15
            factors.append(f"High SOC ({avg_soc:.1f} g/kg)")

    # pH-based
    if ph is not None:
        if ph < 5.5:
            responsive_score += 0.15
            factors.append(f"Acidic pH ({ph:.1f})")
        elif ph > 7.5:
            responsive_score += 0.1
            factors.append(f"Alkaline pH ({ph:.1f})")

    # Leaching risk integration
    if leaching is not None and leaching > 0.5:
        loss_score += 0.2
        factors.append(f"High leaching risk ({leaching:.2f})")

    # Determine dominant heuristic class
    scores = {
        "nutrient_loss_risk": loss_score,
        "nutrient_retentive": retain_score,
        "nutrient_responsive": responsive_score,
    }
    zone_class = max(scores, key=scores.get)  # type: ignore[arg-type]
    rule_dominance = scores[zone_class] / max(sum(scores.values()), 0.01)

    # Do not present 100% scientific prediction confidence for rule-based heuristics
    # on modeled 250 m SoilGrids inputs: cap heuristic certainty and temper by data quality.
    dq = data_quality_score if data_quality_score is not None else summary.get("data_quality_score")
    if dq is not None:
        # Quality factor ranges [0.35, 0.90] so low SoilGrids precision visibly lowers confidence
        quality_factor = 0.35 + 0.55 * max(0.0, min(1.0, float(dq)))
        confidence = round(min(0.90, rule_dominance * quality_factor), 2)
    else:
        confidence = round(min(0.75, rule_dominance * 0.75), 2)

    interpretations = {
        "nutrient_loss_risk": (
            "Preliminary rule-based screening indicates higher leaching risk due to coarse "
            "texture and/or low CEC. Verify with field soil testing before nutrient application."
        ),
        "nutrient_retentive": (
            "Preliminary rule-based screening indicates good cation/nutrient retention from "
            "fine texture and CEC. Note: SoilGrids lacks available P/K/micronutrients—confirm with lab tests."
        ),
        "nutrient_responsive": (
            "Preliminary rule-based screening indicates moderate buffering with potential response "
            "to targeted amendments. Verify with Soil Health Card / laboratory testing."
        ),
    }

    return NutrientContext(
        zone_class=zone_class,
        confidence=confidence,
        rule_score=round(rule_dominance, 2),
        input_data_quality=round(float(dq), 3) if dq is not None else None,
        factors=factors,
        interpretation=interpretations[zone_class],
    )


# ── Carbon Sequestration Potential ───────────────────────────────────


@dataclass
class CarbonEstimate:
    current_soc_stock_t_ha: float | None
    topsoil_soc_stock_t_ha: float | None
    estimated_soc_saturation_t_ha: float | None
    saturation_pct: float | None
    sequestration_potential_t_ha: tuple[float, float] | None  # (low, high) range
    climate_zone: str | None
    status: str  # computed_topsoil_hassink | unavailable
    unavailable_reason: str | None
    disclaimer: str


def estimate_sequestration_potential(
    summary: dict,
    layers: list[dict] | None,
    annual_precip_mm: float | None = None,
    annual_temp_c: float | None = None,
    fine_silt_clay_pct: float | None = None,
) -> CarbonEstimate:
    """Compute SOC stock summary and depth-matched Hassink (1997) topsoil saturation.

    Hassink (1997) protective capacity (``4.09 + 0.37 * pct_lt_20um`` g C/kg)
    applies strictly to the fine mineral fraction (< 20 µm clay + fine silt) in
    topsoil (0–30 cm), compared strictly against 0–30 cm topsoil SOC stock.
    When ``fine_silt_clay_pct`` is unavailable (e.g. SoilGrids provides only USDA
    < 2 µm clay and 2–50 µm silt without fine-silt split or MAOM fractionation),
    saturation is reported as ``unavailable`` rather than invented.
    """
    current_soc = summary.get("total_soc_stock_t_ha")
    topsoil_soc = summary.get("topsoil_soc_stock_t_ha")
    climate_zone = _classify_climate_zone(annual_precip_mm, annual_temp_c)

    base_disclaimer = (
        "SOC stocks are modeled 250 m SoilGrids estimates (0–30 cm topsoil and 0–200 cm total). "
        "Not suitable for carbon credit verification without laboratory dry-combustion sampling."
    )

    if fine_silt_clay_pct is None or topsoil_soc is None:
        return CarbonEstimate(
            current_soc_stock_t_ha=current_soc,
            topsoil_soc_stock_t_ha=topsoil_soc,
            estimated_soc_saturation_t_ha=None,
            saturation_pct=None,
            sequestration_potential_t_ha=None,
            climate_zone=climate_zone,
            status="unavailable",
            unavailable_reason=(
                "Topsoil (<20 µm) mineral fraction, clay mineralogy (1:1 vs 2:1), and measured MAOM "
                "fractionation required for scientific SOC saturation (Hassink 1997 / Six et al. 2002) "
                "are not provided by SoilGrids 250 m."
            ),
            disclaimer=base_disclaimer,
        )

    # Compute depth-matched 0–30 cm saturation stock from measured fine-mineral % (<20 µm)
    topsoil_layers = [lyr for lyr in (layers or []) if lyr["depth_top_cm"] < 30]
    bd_vals = [
        (float(layer["bd_kg_dm3"]), min(layer["depth_bottom_cm"], 30) - layer["depth_top_cm"])
        for layer in topsoil_layers
        if layer.get("bd_kg_dm3") is not None
    ]
    cfvo_vals = [
        (float(layer["cfvo_pct"]), min(layer["depth_bottom_cm"], 30) - layer["depth_top_cm"])
        for layer in topsoil_layers
        if layer.get("cfvo_pct") is not None
    ]
    if not bd_vals:
        return CarbonEstimate(
            current_soc_stock_t_ha=current_soc,
            topsoil_soc_stock_t_ha=topsoil_soc,
            estimated_soc_saturation_t_ha=None,
            saturation_pct=None,
            sequestration_potential_t_ha=None,
            climate_zone=climate_zone,
            status="unavailable",
            unavailable_reason="Topsoil bulk density (0–30 cm) unavailable.",
            disclaimer=base_disclaimer,
        )

    avg_bd = sum(v * w for v, w in bd_vals) / sum(w for _, w in bd_vals)
    avg_cfvo = (sum(v * w for v, w in cfvo_vals) / sum(w for _, w in cfvo_vals)) if cfvo_vals else 0.0
    fine_earth = 1.0 - max(0.0, min(100.0, avg_cfvo)) / 100.0

    # Hassink (1997): g C / kg fine-earth soil in 0–30 cm topsoil
    c_sat_g_kg = 4.09 + 0.37 * max(0.0, min(100.0, float(fine_silt_clay_pct)))
    # Convert g/kg × BD (kg/dm³) × 30 cm × fine_earth × 0.1 = t C/ha (0–30 cm matched depth!)
    topsoil_sat_t_ha = round(c_sat_g_kg * avg_bd * 30.0 * fine_earth * 0.1, 1)

    saturation_pct = round(min(100.0, (topsoil_soc / topsoil_sat_t_ha) * 100.0), 1) if topsoil_sat_t_ha > 0 else None
    deficit = max(0.0, topsoil_sat_t_ha - topsoil_soc)
    seq_potential = (round(deficit * 0.3, 1), round(deficit * 0.7, 1)) if deficit > 0 else None

    return CarbonEstimate(
        current_soc_stock_t_ha=current_soc,
        topsoil_soc_stock_t_ha=topsoil_soc,
        estimated_soc_saturation_t_ha=topsoil_sat_t_ha,
        saturation_pct=saturation_pct,
        sequestration_potential_t_ha=seq_potential,
        climate_zone=climate_zone,
        status="computed_topsoil_hassink",
        unavailable_reason=None,
        disclaimer=base_disclaimer,
    )


def _classify_climate_zone(
    precip_mm: float | None,
    temp_c: float | None,
) -> str | None:
    """Broad climate zone classification from annual averages."""
    if precip_mm is None or temp_c is None:
        return None
    if temp_c > 20:
        return (
            "tropical_humid"
            if precip_mm > 1500
            else ("tropical_subhumid" if precip_mm > 800 else "tropical_arid")
        )
    if temp_c > 10:
        return (
            "temperate_humid"
            if precip_mm > 800
            else ("temperate_subhumid" if precip_mm > 400 else "temperate_arid")
        )
    return "boreal" if precip_mm > 400 else "cold_arid"


def _estimate_soc_saturation(
    texture: str | None,
    climate_zone: str | None,
    layers: list[dict] | None,
) -> float | None:
    """Estimate theoretical SOC saturation for the full 0-200cm profile.

    Based on clay-dependent protective capacity (Hassink 1997) and
    climate-dependent turnover rates.
    """
    # Get average clay % from layers
    avg_clay: float | None = None
    if layers:
        clay_vals = [
            lyr.get("clay_pct") for lyr in layers if lyr.get("clay_pct") is not None
        ]
        if clay_vals:
            avg_clay = sum(clay_vals) / len(clay_vals)

    if avg_clay is None:
        # Rough texture-based estimate
        texture_clay: dict[str, float] = {
            "sand": 5,
            "loamy sand": 8,
            "sandy loam": 12,
            "loam": 20,
            "silt loam": 18,
            "silt": 10,
            "sandy clay loam": 25,
            "clay loam": 32,
            "silty clay loam": 30,
            "sandy clay": 40,
            "silty clay": 45,
            "clay": 50,
        }
        avg_clay = texture_clay.get(texture or "", 20)

    # Hassink (1997): max C_protected ≈ 4.09 + 0.37 × clay%  (g C / kg soil, topsoil)
    # We extend to full profile with depth decay
    topsoil_max_c = 4.09 + 0.37 * avg_clay  # g C / kg soil

    # Climate adjustment factor
    climate_factors = {
        "tropical_humid": 1.3,
        "tropical_subhumid": 1.0,
        "tropical_arid": 0.6,
        "temperate_humid": 1.2,
        "temperate_subhumid": 0.9,
        "temperate_arid": 0.5,
        "boreal": 1.4,
        "cold_arid": 0.4,
    }
    c_factor = climate_factors.get(climate_zone or "", 1.0)

    # Convert topsoil C capacity to full-profile SOC stock (t/ha)
    # Assume BD ~1.3, depth distribution with ~60% in top 30cm
    # topsoil_max_c is g/kg; × BD × 30cm depth × 10 = t/ha for 0-30cm
    topsoil_stock = topsoil_max_c * 1.3 * 30 * 0.01 * c_factor
    # Full profile ≈ topsoil / 0.6 (topsoil contains ~60% of total C)
    full_profile = topsoil_stock / 0.6

    return round(full_profile, 1)


# ── Weather × Soil Stress Indicators ────────────────────────────────


@dataclass
class SoilWeatherStress:
    status: str  # drought_stress | optimal | wet_stress
    severity: float  # 0-1
    moisture_status: str  # descriptive
    awc_rootzone_mm: float | None
    water_balance_30d_mm: float | None
    factors: list[str]


def compute_soil_weather_stress(
    summary: dict,
    water_balance_30d_mm: float | None,
    drought_index: float | None = None,
    soil_moisture_top: float | None = None,
) -> SoilWeatherStress:
    """Combine soil AWC with recent weather to estimate root-zone stress."""
    awc = summary.get("rootzone_awc_mm")
    drainage = summary.get("drainage_class")

    factors: list[str] = []
    status = "optimal"
    severity = 0.0

    if awc is None or water_balance_30d_mm is None:
        return SoilWeatherStress(
            status="unknown",
            severity=0.0,
            moisture_status="Insufficient data to assess",
            awc_rootzone_mm=awc,
            water_balance_30d_mm=water_balance_30d_mm,
            factors=["Missing soil AWC or weather data"],
        )

    # Drought stress: cumulative 30-day deficit strictly exceeds rootzone AWC
    if water_balance_30d_mm < -awc:
        severity = min(1.0, abs(water_balance_30d_mm + awc) / awc) if awc > 0 else 0.5
        status = "drought_stress"
        factors.append(
            f"30-day water deficit ({water_balance_30d_mm:.0f} mm) exceeds "
            f"rootzone capacity ({awc:.0f} mm)"
        )

    # Waterlogging: water excess + poor drainage
    elif water_balance_30d_mm > awc:
        poor_drainage = drainage in (
            "poorly drained",
            "very poorly drained",
            "somewhat poorly drained",
        )
        if poor_drainage:
            severity = min(1.0, (water_balance_30d_mm - awc) / awc) if awc > 0 else 0.5
            status = "wet_stress"
            factors.append(
                f"Water surplus ({water_balance_30d_mm:.0f} mm) with "
                f"poor drainage ({drainage})"
            )
        else:
            severity = (
                min(0.4, (water_balance_30d_mm - awc) / (awc * 2)) if awc > 0 else 0.2
            )
            if severity > 0.2:
                status = "wet_stress"
                factors.append(f"Moderate water surplus ({water_balance_30d_mm:.0f} mm)")
    else:
        # Deficit/surplus is strictly WITHIN rootzone AWC capacity
        water_ratio = water_balance_30d_mm / awc if awc > 0 else 0.0
        if water_ratio < -0.5:
            severity = round(min(0.5, abs(water_ratio) * 0.5), 2)
            status = "approaching_drought"
            factors.append(
                f"Deficit ({water_balance_30d_mm:.0f} mm) is {abs(water_ratio)*100:.0f}% of rootzone AWC ({awc:.0f} mm)"
            )
        elif water_balance_30d_mm < 0:
            severity = round(min(0.25, abs(water_ratio) * 0.4), 2)
            factors.append(
                f"Mild deficit ({water_balance_30d_mm:.0f} mm) remains within rootzone AWC ({awc:.0f} mm)"
            )

    # Dimensionless 30-day atmospheric moisture balance ratio (P - ET0) / ET0 ∈ [-1.0, +inf)
    if drought_index is not None:
        if drought_index <= -0.5 and status != "wet_stress":
            factors.append(f"30d moisture ratio: {drought_index:.2f} (atmospheric deficit)")
            if status == "optimal" and awc > 0 and water_balance_30d_mm < -0.35 * awc:
                status = "approaching_drought"
                severity = max(severity, 0.3)
        elif drought_index > 0.5 and status != "drought_stress":
            factors.append(f"30d moisture ratio: +{drought_index:.2f} (surplus)")

    # Soil moisture crosscheck
    if soil_moisture_top is not None:
        if soil_moisture_top < 0.1 and status != "wet_stress":
            severity = max(severity, 0.35)
            factors.append(f"Low surface soil moisture ({soil_moisture_top:.3f} m³/m³)")
        elif soil_moisture_top > 0.4 and status != "drought_stress":
            factors.append(f"High surface soil moisture ({soil_moisture_top:.3f} m³/m³)")

    statuses = {
        "drought_stress": "Dry stress - 30-day water deficit exceeds rootzone AWC",
        "approaching_drought": "Moderate deficit - within rootzone AWC capacity",
        "optimal": "Adequate moisture conditions (within rootzone AWC)",
        "wet_stress": "Wet stress - water surplus exceeds drainage / AWC capacity",
        "unknown": "Insufficient data",
    }

    return SoilWeatherStress(
        status=status,
        severity=round(severity, 2),
        moisture_status=statuses.get(status, "Unknown"),
        awc_rootzone_mm=awc,
        water_balance_30d_mm=water_balance_30d_mm,
        factors=factors,
    )


# ── Soil Alert Evaluation ───────────────────────────────────────────

# Default thresholds for soil-based alerts
SOIL_ALERT_THRESHOLDS = {
    "soil_ph_low": {"threshold": 5.5, "severity": "medium", "direction": "below"},
    "soil_ph_very_low": {"threshold": 4.5, "severity": "high", "direction": "below"},
    "soil_soc_low": {
        "threshold": 10.0,
        "severity": "medium",
        "direction": "below",
    },  # g/kg
    "soil_soc_very_low": {"threshold": 5.0, "severity": "high", "direction": "below"},
    "soil_sand_high": {"threshold": 80.0, "severity": "medium", "direction": "above"},
    "soil_cec_low": {
        "threshold": 5.0,
        "severity": "medium",
        "direction": "below",
    },  # cmol/kg
    "soil_compaction": {
        "threshold": 0.6,
        "severity": "medium",
        "direction": "above",
    },  # risk 0-1
    "soil_waterlogging": {"threshold": 0.6, "severity": "medium", "direction": "above"},
}


@dataclass
class SoilAlertCandidate:
    rule_name: str
    severity: str
    message: str
    soil_context: dict


def evaluate_soil_alerts(
    summary: dict,
    layers: list[dict],
) -> list[SoilAlertCandidate]:
    """Evaluate soil properties against alert thresholds.

    Returns a list of alert candidates to be created.
    """
    alerts: list[SoilAlertCandidate] = []
    ph = summary.get("avg_ph")
    compaction = summary.get("compaction_risk")
    waterlogging = summary.get("waterlogging_risk")
    drainage = summary.get("drainage_class")

    # Get topsoil properties
    topsoil = [lyr for lyr in layers if lyr["depth_top_cm"] < 30]
    topsoil_soc = None
    topsoil_sand = None
    topsoil_cec = None

    if topsoil:
        soc_vals = [
            lyr.get("soc_g_kg") for lyr in topsoil if lyr.get("soc_g_kg") is not None
        ]
        if soc_vals:
            topsoil_soc = sum(soc_vals) / len(soc_vals)
        sand_vals = [
            lyr.get("sand_pct") for lyr in topsoil if lyr.get("sand_pct") is not None
        ]
        if sand_vals:
            topsoil_sand = sum(sand_vals) / len(sand_vals)
        cec_vals = [
            lyr.get("cec_cmol_kg")
            for lyr in topsoil
            if lyr.get("cec_cmol_kg") is not None
        ]
        if cec_vals:
            topsoil_cec = sum(cec_vals) / len(cec_vals)

    # pH alerts
    if ph is not None:
        if ph < 4.5:
            alerts.append(
                SoilAlertCandidate(
                    rule_name="soil_ph_very_low",
                    severity="high",
                    message=f"Very low soil pH ({ph:.1f}) - aluminum toxicity risk",
                    soil_context={"ph": ph, "threshold": 4.5},
                )
            )
        elif ph < 5.5:
            alerts.append(
                SoilAlertCandidate(
                    rule_name="soil_ph_low",
                    severity="medium",
                    message=f"Low soil pH ({ph:.1f}) - may limit nutrient availability",
                    soil_context={"ph": ph, "threshold": 5.5},
                )
            )

    # SOC alerts
    if topsoil_soc is not None:
        if topsoil_soc < 5.0:
            alerts.append(
                SoilAlertCandidate(
                    rule_name="soil_soc_very_low",
                    severity="high",
                    message=f"Very low organic carbon ({topsoil_soc:.1f} g/kg) - soil health concern",
                    soil_context={
                        "soc_g_kg": round(topsoil_soc, 1),
                        "depth": "0-30cm",
                        "threshold": 5.0,
                    },
                )
            )
        elif topsoil_soc < 10.0:
            alerts.append(
                SoilAlertCandidate(
                    rule_name="soil_soc_low",
                    severity="medium",
                    message=f"Low organic carbon ({topsoil_soc:.1f} g/kg) - consider organic amendments",
                    soil_context={
                        "soc_g_kg": round(topsoil_soc, 1),
                        "depth": "0-30cm",
                        "threshold": 10.0,
                    },
                )
            )

    # Sand alert - high leaching risk
    if topsoil_sand is not None and topsoil_sand > 80:
        alerts.append(
            SoilAlertCandidate(
                rule_name="soil_sand_high",
                severity="medium",
                message=f"High sand content ({topsoil_sand:.0f}%) - high nutrient leaching risk",
                soil_context={"sand_pct": round(topsoil_sand, 1), "threshold": 80.0},
            )
        )

    # CEC alert - low nutrient retention
    if topsoil_cec is not None and topsoil_cec < 5.0:
        alerts.append(
            SoilAlertCandidate(
                rule_name="soil_cec_low",
                severity="medium",
                message=f"Very low CEC ({topsoil_cec:.1f} cmol/kg) - poor nutrient retention",
                soil_context={"cec_cmol_kg": round(topsoil_cec, 1), "threshold": 5.0},
            )
        )

    # Compaction risk alert
    if compaction is not None and compaction > 0.6:
        alerts.append(
            SoilAlertCandidate(
                rule_name="soil_compaction",
                severity="high" if compaction > 0.8 else "medium",
                message=f"High compaction risk (score: {compaction:.2f}) - may restrict root growth",
                soil_context={"compaction_risk": compaction, "threshold": 0.6},
            )
        )

    # Waterlogging risk alert
    if waterlogging is not None and waterlogging > 0.6:
        alerts.append(
            SoilAlertCandidate(
                rule_name="soil_waterlogging",
                severity="high" if waterlogging > 0.8 else "medium",
                message=f"High waterlogging risk (score: {waterlogging:.2f})"
                + (f" with {drainage}" if drainage else ""),
                soil_context={
                    "waterlogging_risk": waterlogging,
                    "drainage_class": drainage,
                    "threshold": 0.6,
                },
            )
        )

    return alerts
