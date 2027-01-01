"""Scientific Landsat 8 & 9 Collection 2 Level-2 preprocessing, QA masking, and indices.

Authoritative USGS Collection 2 Level-2 rules:
- Optical Surface Reflectance (blue, green, red, nir08, swir16, swir22):
    SR = DN * 0.0000275 - 0.2   (for unscaled uint16 DN; Fill nodata = 0)
- Surface Temperature (lwir11 / ST_B10):
    ST_K = DN * 0.00341802 + 149.0  (unscaled uint16 DN; Fill nodata = 0)
    LST_C = ST_K - 273.15
- Surface Temperature Uncertainty (qa / ST_QA):
    ST_QA_K = int16 * 0.01  (nodata = -9999)
- Never applies scale/offset twice: checks provider metadata, GeoTIFF header
  scales/offsets, and array dtype/range before scaling.
- Preserves resolution distinction: 30 m optical bands vs ~100 m native TIRS
  thermal resolution distributed on a 30 m UTM grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# USGS Collection 2 L2 authoritative scaling constants
USGS_C2_SR_SCALE = 0.0000275
USGS_C2_SR_OFFSET = -0.2
USGS_C2_ST_SCALE = 0.00341802
USGS_C2_ST_OFFSET = 149.0
KELVIN_TO_CELSIUS_OFFSET = 273.15

LANDSAT_OPTICAL_RES_M = 30.0
LANDSAT_THERMAL_NATIVE_RES_M = 100.0
LANDSAT_THERMAL_DISTRIBUTED_RES_M = 30.0
SMALL_FIELD_MIN_INDEPENDENT_THERMAL_PX = 3.0

# TiTiler visualization registry (separate from S2 INDEX_REGISTRY)
# Tuple format: (colormap_name_or_None_for_RGB, (min, max)_or_None)
LANDSAT_DISPLAY_CONFIG: dict[str, tuple[str | None, tuple[float, float] | None]] = {
    "landsat_rgb": (None, None),  # 3-band uint8 True-Color COG
    "landsat_ndvi": ("rdylgn", (-0.2, 0.9)),
    "landsat_ndmi": ("rdbu", (-0.6, 0.6)),
    "landsat_lst": ("inferno", (15.0, 50.0)),
}

PROVIDER_LANDSAT_SPECS: dict[str, dict[str, Any]] = {
    "planetary_computer_landsat_c2_l2": {
        "name": "Microsoft Planetary Computer landsat-c2-l2 (USGS Collection 2 L2)",
        "licence": "USGS Public Domain / Proprietary Redistribution Terms",
        "native_scaled": False,
        "sr_scale": USGS_C2_SR_SCALE,
        "sr_offset": USGS_C2_SR_OFFSET,
        "st_scale": USGS_C2_ST_SCALE,
        "st_offset": USGS_C2_ST_OFFSET,
        "applied_upstream": [
            "radiometric_calibration",
            "geometric_terrain_correction_l1tp_t1",
            "lasrc_surface_reflectance_c2",
            "single_channel_surface_temperature_st_b10",
            "cfmask_qa_pixel_generation",
        ],
        "applied_downstream": [
            "qa_pixel_cloud_shadow_cirrus_snow_fill_masking",
            "qa_radsat_saturation_masking",
            "collection2_sr_and_st_scaling",
            "kelvin_to_celsius_conversion",
            "st_qa_uncertainty_extraction",
            "spectral_indices_and_bsi",
            "field_boundary_clipping",
        ],
    },
    "gee_landsat_c2_l2": {
        "name": "Google Earth Engine LANDSAT/LC08_C02_T1_L2 & LC09_C02_T1_L2",
        "licence": "USGS Public Domain",
        "native_scaled": False,
        "sr_scale": USGS_C2_SR_SCALE,
        "sr_offset": USGS_C2_SR_OFFSET,
        "st_scale": USGS_C2_ST_SCALE,
        "st_offset": USGS_C2_ST_OFFSET,
        "applied_upstream": [
            "lasrc_surface_reflectance_c2",
            "single_channel_surface_temperature_st_b10",
            "cfmask_qa_pixel_generation",
        ],
        "applied_downstream": [
            "qa_pixel_and_qa_radsat_masking",
            "collection2_sr_and_st_scaling",
        ],
    },
}

# QA_PIXEL bitmasks (USGS Landsat Collection 2):
#   Bit 0 (1): Fill
#   Bit 1 (2): Dilated Cloud
#   Bit 2 (4): Cirrus
#   Bit 3 (8): Cloud
#   Bit 4 (16): Cloud Shadow
#   Bit 5 (32): Snow
# Note: Bit 7 (Water) is intentionally kept unmasked so NDWI detects surface water.
QA_PIXEL_REJECT_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)

# QA_RADSAT bitmasks (USGS Landsat 8/9 C2):
#   Bits 0..6: Coastal, Blue, Green, Red, NIR, SWIR1, SWIR2 saturation
#   Bit 8 (256) / Bit 9 (512): Band 9 Cirrus saturation / Terrain occlusion or dropped pixel
QA_RADSAT_REJECT_MASK = 0b0000001101111111  # 0x037F


@dataclass(frozen=True)
class LandsatFeatureResult:
    ndvi_array: np.ndarray
    ndmi_array: np.ndarray
    lst_c_array: np.ndarray
    rgb_uint8_array: np.ndarray  # (3, H, W) uint8 B4/B3/B2
    clear_pixel_count: int
    total_pixel_count: int
    cloud_masked_pixel_count: int
    radsat_masked_pixel_count: int
    valid_pixel_pct: float
    independent_thermal_pixels_est: float
    resampled_intersecting_area_ha: float
    small_field_thermal_warning: bool
    st_qa_kelvin_mean: float | None
    emissivity_mean: float | None
    blue_mean: float | None
    green_mean: float | None
    red_mean: float | None
    nir_mean: float | None
    swir1_mean: float | None
    swir2_mean: float | None
    ndvi_mean: float | None
    ndvi_median: float | None
    ndvi_stddev: float | None
    evi_mean: float | None
    evi_median: float | None
    savi_mean: float | None
    savi_median: float | None
    ndwi_mean: float | None
    ndwi_median: float | None
    ndmi_mean: float | None
    ndmi_median: float | None
    bsi_mean: float | None
    bsi_median: float | None
    bsi_stddev: float | None
    lst_c_mean: float | None
    lst_c_median: float | None
    lst_c_min: float | None
    lst_c_max: float | None
    lst_c_stddev: float | None
    lst_k_mean: float | None
    thermal_stress_proxy: str | None


def resolve_landsat_scaling(
    band_kind: str,
    stac_scale: float | None = None,
    stac_offset: float | None = None,
    src_scales: tuple[float, ...] | None = None,
    src_offsets: tuple[float, ...] | None = None,
    provider: str = "planetary_computer_landsat_c2_l2",
    arr_sample: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    """Resolve authoritative Collection 2 (scale, offset, already_scaled_flag) without double-scaling.

    Returns ``(scale, offset, already_scaled)``.
    """
    if provider not in PROVIDER_LANDSAT_SPECS:
        raise ValueError(f"Unsupported Landsat provider: {provider}")
    spec = PROVIDER_LANDSAT_SPECS[provider]

    # Guard: if file header already applied non-identity GDAL scales or floats are in physical range
    if src_scales and src_offsets:
        gs, go = float(src_scales[0]), float(src_offsets[0])
        if gs != 1.0 or go != 0.0:
            # Rasterio src.read() returns raw unscaled DN unless masks=False / auto-scaled,
            # so return header scale/offset explicitly rather than blindly applying defaults.
            return gs, go, False

    if spec.get("native_scaled") is True:
        return 1.0, 0.0, True

    if arr_sample is not None and np.issubdtype(arr_sample.dtype, np.floating):
        finite = arr_sample[np.isfinite(arr_sample)]
        if finite.size > 0:
            med = float(np.median(finite))
            if band_kind == "sr" and -0.25 <= med <= 1.5:
                return 1.0, 0.0, True
            if band_kind == "st" and 180.0 <= med <= 360.0:
                return 1.0, 0.0, True

    if band_kind == "sr":
        scale = float(stac_scale) if stac_scale is not None else USGS_C2_SR_SCALE
        offset = float(stac_offset) if stac_offset is not None else USGS_C2_SR_OFFSET
        return scale, offset, False

    if band_kind == "st":
        scale = float(stac_scale) if stac_scale is not None else USGS_C2_ST_SCALE
        offset = float(stac_offset) if stac_offset is not None else USGS_C2_ST_OFFSET
        return scale, offset, False

    raise ValueError(f"Unknown band_kind: {band_kind}")


def scale_landsat_reflectance(
    raw: np.ndarray,
    scale: float = USGS_C2_SR_SCALE,
    offset: float = USGS_C2_SR_OFFSET,
    nodata: float | None = 0.0,
    already_scaled: bool = False,
) -> np.ndarray:
    """Convert raw Collection 2 SR DN to physical reflectance [0.0, 1.0] without double scaling."""
    arr = np.array(raw, dtype=np.float32, copy=True)
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    if not already_scaled:
        arr = arr * np.float32(scale) + np.float32(offset)
    arr[(arr < 0.0) | (arr > 1.0)] = np.nan
    return arr.astype(np.float32)


def scale_landsat_surface_temp(
    raw: np.ndarray,
    scale: float = USGS_C2_ST_SCALE,
    offset: float = USGS_C2_ST_OFFSET,
    nodata: float | None = 0.0,
    already_scaled_kelvin: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw Collection 2 ST_B10 DN to (LST_Celsius, LST_Kelvin)."""
    arr = np.array(raw, dtype=np.float32, copy=True)
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    if not already_scaled_kelvin:
        arr = arr * np.float32(scale) + np.float32(offset)
    # Physical terrestrial surface temperature sanity bounds: [180 K, 360 K] (-93 C to +87 C)
    arr[(arr < 180.0) | (arr > 360.0)] = np.nan
    lst_k = arr.astype(np.float32)
    lst_c = (lst_k - np.float32(KELVIN_TO_CELSIUS_OFFSET)).astype(np.float32)
    return lst_c, lst_k


def build_landsat_qa_masks(
    qa_pixel: np.ndarray | None,
    qa_radsat: np.ndarray | None = None,
    qa_nodata: int = 1,
) -> tuple[np.ndarray, int, int]:
    """Build combined boolean clear mask from USGS C2 QA_PIXEL + QA_RADSAT.

    Returns ``(clear_mask, cloud_or_fill_count, radsat_count)``.
    """
    if qa_pixel is None:
        raise ValueError("qa_pixel array is required for Landsat QA masking")

    qa_int = qa_pixel.astype(np.int64, copy=False)
    is_fill = qa_int == qa_nodata
    bad_px = is_fill | ((qa_int & QA_PIXEL_REJECT_MASK) != 0)
    cloud_count = int(np.count_nonzero(bad_px))

    radsat_bad = np.zeros_like(bad_px, dtype=bool)
    radsat_count = 0
    if qa_radsat is not None:
        rad_int = qa_radsat.astype(np.int64, copy=False)
        radsat_bad = (rad_int & QA_RADSAT_REJECT_MASK) != 0
        radsat_count = int(np.count_nonzero(radsat_bad))

    clear_mask = ~(bad_px | radsat_bad)
    return clear_mask, cloud_count, radsat_count


def compute_independent_thermal_pixels(
    clear_pixel_count: int,
    grid_res_m: float = LANDSAT_THERMAL_DISTRIBUTED_RES_M,
    native_thermal_res_m: float = LANDSAT_THERMAL_NATIVE_RES_M,
    total_pixel_count: int | None = None,
    field_area_ha: float | None = None,
) -> tuple[float, float, bool]:
    """Estimate native ~100 m TIRS pixel-area equivalents inside true field geometry.

    Distinguishes gross 30 m grid intersecting area (inflated when all_touched=True on
    small/irregular polygons) from true polygon native 100 m thermal pixel-area equivalents
    (capped at field_area_ha since 1 native 100 m pixel = 1.0 ha).

    Returns ``(native_thermal_area_equivalents, resampled_intersecting_area_ha, small_field_warning)``.
    """
    if clear_pixel_count <= 0:
        return 0.0, 0.0, True
    valid_area_m2 = float(clear_pixel_count) * (grid_res_m * grid_res_m)
    thermal_footprint_m2 = native_thermal_res_m * native_thermal_res_m
    intersecting_ha = round(valid_area_m2 / thermal_footprint_m2, 2)

    if field_area_ha is not None and field_area_ha > 0 and total_pixel_count and total_pixel_count > 0:
        clear_frac = min(1.0, float(clear_pixel_count) / float(total_pixel_count))
        native_equiv = round(min(intersecting_ha, clear_frac * float(field_area_ha)), 2)
    else:
        native_equiv = intersecting_ha

    return native_equiv, intersecting_ha, (native_equiv < SMALL_FIELD_MIN_INDEPENDENT_THERMAL_PX)


def classify_thermal_stress_proxy(
    lst_c_mean: float | None,
    ndvi_mean: float | None,
    ndmi_mean: float | None,
    valid_pixel_pct: float,
) -> str:
    """Classify uncalibrated radiometric LST-moisture surface proxy cleanly."""
    if valid_pixel_pct < 20.0 or lst_c_mean is None:
        return "insufficient_clear_pixels"
    if lst_c_mean >= 35.0 and (ndmi_mean is not None and ndmi_mean < 0.05) and (ndvi_mean is not None and ndvi_mean >= 0.2):
        return "elevated_lst_low_moisture_proxy"
    if lst_c_mean >= 35.0:
        return "warm_surface_proxy"
    if lst_c_mean < 32.0 and (ndvi_mean is not None and ndvi_mean >= 0.35):
        return "cool_vegetated_surface_proxy"
    return "moderate_surface_thermal_proxy"


def _stats_summary(arr: np.ndarray) -> tuple[float | None, float | None, float | None]:
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return None, None, None
    return round(float(np.mean(v)), 4), round(float(np.median(v)), 4), round(float(np.std(v)), 4)


def compute_landsat_features(
    blue_raw: np.ndarray,
    green_raw: np.ndarray,
    red_raw: np.ndarray,
    nir_raw: np.ndarray,
    swir1_raw: np.ndarray,
    swir2_raw: np.ndarray,
    st_raw: np.ndarray,
    qa_pixel: np.ndarray,
    qa_radsat: np.ndarray | None = None,
    st_qa_raw: np.ndarray | None = None,
    emis_raw: np.ndarray | None = None,
    field_mask: np.ndarray | None = None,
    band_meta: dict[str, dict[str, Any]] | None = None,
    provider: str = "planetary_computer_landsat_c2_l2",
    grid_res_m: float = LANDSAT_OPTICAL_RES_M,
    field_area_ha: float | None = None,
) -> LandsatFeatureResult:
    """Apply scaling, QA masking, and compute optical + thermal features inside field_mask."""
    bmeta = band_meta or {}
    inside = field_mask if field_mask is not None else np.ones(red_raw.shape, dtype=bool)
    total_px = int(np.count_nonzero(inside))

    qa_clear, cloud_in_raw, radsat_in_raw = build_landsat_qa_masks(qa_pixel, qa_radsat)
    # Report cloud & saturation pixel counts strictly inside field boundary
    cloud_masked = int(np.count_nonzero(inside & (~qa_clear)))
    radsat_masked = int(
        np.count_nonzero(inside & ((qa_radsat.astype(np.int64, copy=False) & QA_RADSAT_REJECT_MASK) != 0))
    ) if qa_radsat is not None else 0

    def _scale_sr(key: str, raw: np.ndarray) -> np.ndarray:
        m = bmeta.get(key, {})
        sc, off, done = resolve_landsat_scaling(
            "sr",
            stac_scale=m.get("scale"),
            stac_offset=m.get("offset"),
            provider=provider,
            arr_sample=raw,
        )
        out = scale_landsat_reflectance(raw, scale=sc, offset=off, nodata=m.get("nodata", 0.0), already_scaled=done)
        out[~inside | ~qa_clear] = np.nan
        return out

    blue = _scale_sr("blue", blue_raw)
    green = _scale_sr("green", green_raw)
    red = _scale_sr("red", red_raw)
    nir = _scale_sr("nir08", nir_raw)
    swir1 = _scale_sr("swir16", swir1_raw)
    swir2 = _scale_sr("swir22", swir2_raw)

    st_m = bmeta.get("lwir11", {})
    st_sc, st_off, st_done = resolve_landsat_scaling(
        "st",
        stac_scale=st_m.get("scale"),
        stac_offset=st_m.get("offset"),
        provider=provider,
        arr_sample=st_raw,
    )
    lst_c, lst_k = scale_landsat_surface_temp(
        st_raw,
        scale=st_sc,
        offset=st_off,
        nodata=st_m.get("nodata", 0.0),
        already_scaled_kelvin=st_done,
    )
    lst_c[~inside | ~qa_clear] = np.nan
    lst_k[~inside | ~qa_clear] = np.nan

    clear_valid_mask = inside & qa_clear & np.isfinite(red) & np.isfinite(nir)
    clear_px = int(np.count_nonzero(clear_valid_mask))
    valid_pct = round(100.0 * clear_px / total_px, 2) if total_px > 0 else 0.0

    # Vegetation, moisture, water, and bare soil indices
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.clip((nir - red) / (nir + red), -1.0, 1.0).astype(np.float32)

        evi_denom = nir + 6.0 * red - 7.5 * blue + 1.0
        evi = np.clip(
            np.where(np.abs(evi_denom) > 1e-4, 2.5 * (nir - red) / evi_denom, np.nan),
            -1.0,
            1.0,
        ).astype(np.float32)

        savi = np.clip(((nir - red) / (nir + red + 0.5)) * 1.5, -1.5, 1.5).astype(np.float32)
        ndwi = np.clip((green - nir) / (green + nir), -1.0, 1.0).astype(np.float32)
        ndmi = np.clip((nir - swir1) / (nir + swir1), -1.0, 1.0).astype(np.float32)

        bsi_num = (swir1 + red) - (nir + blue)
        bsi_den = (swir1 + red) + (nir + blue)
        bsi = np.clip(
            np.where(np.abs(bsi_den) > 1e-6, bsi_num / bsi_den, np.nan),
            -1.0,
            1.0,
        ).astype(np.float32)

    # 3-band True-Color uint8 array (R=red, G=green, B=blue; SR [0.02..0.32] -> [1..255], 0=nodata)
    rgb = np.zeros((3, red_raw.shape[0], red_raw.shape[1]), dtype=np.uint8)
    for ch_idx, band_arr in enumerate((red, green, blue)):
        scaled = np.clip((band_arr - 0.02) / 0.30, 0.0, 1.0) * 254.0 + 1.0
        valid_ch = np.isfinite(band_arr) & inside & qa_clear
        rgb[ch_idx] = np.where(valid_ch, np.rint(scaled), 0).astype(np.uint8)

    # ST_QA uncertainty (Kelvin) & Emissivity
    st_qa_mean: float | None = None
    if st_qa_raw is not None:
        sq_m = bmeta.get("qa", {})
        sq_scale = float(sq_m.get("scale", 0.01))
        sq_nod = sq_m.get("nodata", -9999)
        sq_arr = st_qa_raw.astype(np.float32)
        sq_valid = inside & qa_clear & (sq_arr != sq_nod) & np.isfinite(sq_arr) & (sq_arr >= 0)
        if np.any(sq_valid):
            st_qa_mean = round(float(np.mean(sq_arr[sq_valid] * sq_scale)), 3)

    emis_mean: float | None = None
    if emis_raw is not None:
        em_m = bmeta.get("emis", {})
        em_scale = float(em_m.get("scale", 0.0001))
        em_nod = em_m.get("nodata", -9999)
        em_arr = emis_raw.astype(np.float32)
        em_valid = inside & qa_clear & (em_arr != em_nod) & np.isfinite(em_arr) & (em_arr > 0)
        if np.any(em_valid):
            emis_mean = round(float(np.mean(em_arr[em_valid] * em_scale)), 4)

    ndvi_mean, ndvi_med, ndvi_sd = _stats_summary(ndvi)
    evi_mean, evi_med, _ = _stats_summary(evi)
    savi_mean, savi_med, _ = _stats_summary(savi)
    ndwi_mean, ndwi_med, _ = _stats_summary(ndwi)
    ndmi_mean, ndmi_med, _ = _stats_summary(ndmi)
    bsi_mean, bsi_med, bsi_sd = _stats_summary(bsi)

    lst_mean, lst_med, lst_sd = _stats_summary(lst_c)
    lst_v = lst_c[np.isfinite(lst_c)]
    lst_min = round(float(np.min(lst_v)), 3) if lst_v.size > 0 else None
    lst_max = round(float(np.max(lst_v)), 3) if lst_v.size > 0 else None
    lst_k_v = lst_k[np.isfinite(lst_k)]
    lst_k_mean = round(float(np.mean(lst_k_v)), 3) if lst_k_v.size > 0 else None

    ind_th_px, resampled_ha, small_th_warn = compute_independent_thermal_pixels(
        clear_px,
        grid_res_m=grid_res_m,
        total_pixel_count=total_px,
        field_area_ha=field_area_ha,
    )
    proxy = classify_thermal_stress_proxy(lst_mean, ndvi_mean, ndmi_mean, valid_pct)

    return LandsatFeatureResult(
        ndvi_array=ndvi,
        ndmi_array=ndmi,
        lst_c_array=lst_c,
        rgb_uint8_array=rgb,
        clear_pixel_count=clear_px,
        total_pixel_count=total_px,
        cloud_masked_pixel_count=cloud_masked,
        radsat_masked_pixel_count=radsat_masked,
        valid_pixel_pct=valid_pct,
        independent_thermal_pixels_est=ind_th_px,
        resampled_intersecting_area_ha=resampled_ha,
        small_field_thermal_warning=small_th_warn,
        st_qa_kelvin_mean=st_qa_mean,
        emissivity_mean=emis_mean,
        blue_mean=_stats_summary(blue)[0],
        green_mean=_stats_summary(green)[0],
        red_mean=_stats_summary(red)[0],
        nir_mean=_stats_summary(nir)[0],
        swir1_mean=_stats_summary(swir1)[0],
        swir2_mean=_stats_summary(swir2)[0],
        ndvi_mean=ndvi_mean,
        ndvi_median=ndvi_med,
        ndvi_stddev=ndvi_sd,
        evi_mean=evi_mean,
        evi_median=evi_med,
        savi_mean=savi_mean,
        savi_median=savi_med,
        ndwi_mean=ndwi_mean,
        ndwi_median=ndwi_med,
        ndmi_mean=ndmi_mean,
        ndmi_median=ndmi_med,
        bsi_mean=bsi_mean,
        bsi_median=bsi_med,
        bsi_stddev=bsi_sd,
        lst_c_mean=lst_mean,
        lst_c_median=lst_med,
        lst_c_min=lst_min,
        lst_c_max=lst_max,
        lst_c_stddev=lst_sd,
        lst_k_mean=lst_k_mean,
        thermal_stress_proxy=proxy,
    )
