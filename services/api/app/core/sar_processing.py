"""Scientific Sentinel-1 SAR preprocessing, speckle filtering, and radar indices.

Provider awareness guarantees zero double-preprocessing:
- Microsoft Planetary Computer `sentinel-1-rtc` (CC-BY-4.0): already orbit-corrected,
  thermal-noise-removed, border-noise-removed, radiometrically calibrated, and
  terrain-flattened to `gamma0` linear power (10 m float32 COG).
- Google Earth Engine `COPERNICUS/S1_GRD`: already pre-processed by S1TBX and converted
  to `sigma0` dB (must be converted back to linear power via `10**(dB/10)` before
  speckle filtering or polarimetric index calculations).

All ratios (VV/VH, VH/VV) and dual-polarization Radar Vegetation Index (RVI_dp)
are computed strictly in linear power space before converting backscatter to decibels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Colormap & rescale registry for SAR COG tiles (separate from optical INDEX_REGISTRY)
SAR_DISPLAY_CONFIG: dict[str, tuple[str, tuple[float, float]]] = {
    "vv": ("gray", (-22.0, -2.0)),
    "vh": ("gray", (-28.0, -8.0)),
    "rvi": ("ylgn", (0.0, 1.2)),
}

PROVIDER_PREPROCESSING_SPECS: dict[str, dict[str, Any]] = {
    "planetary_computer_s1_rtc": {
        "name": "Microsoft Planetary Computer sentinel-1-rtc",
        "licence": "CC-BY-4.0",
        "backscatter_convention": "gamma0",
        "native_domain": "linear_power",
        "applied_upstream": [
            "apply_orbit_file",
            "thermal_noise_removal",
            "border_noise_removal",
            "radiometric_calibration",
            "radiometric_terrain_flattening_gamma0",
            "range_doppler_terrain_correction_10m",
        ],
        "applied_downstream": [
            "valid_pixel_masking",
            "lee_speckle_filter_3x3_linear_enl_4.4",
            "linear_to_db_conversion",
            "dual_pol_rvi_and_ratios_linear",
            "field_boundary_clipping",
        ],
    },
    "gee_s1_grd": {
        "name": "Google Earth Engine COPERNICUS/S1_GRD",
        "licence": "Copernicus Sentinel Data (free/open)",
        "backscatter_convention": "sigma0",
        "native_domain": "decibel",
        "applied_upstream": [
            "apply_orbit_file",
            "grd_border_noise_removal",
            "thermal_noise_removal",
            "radiometric_calibration_sigma0",
            "terrain_correction_srtm30",
            "db_conversion",
        ],
        "applied_downstream": [
            "db_to_linear_inversion_for_indices",
            "dual_pol_rvi_and_ratios_linear",
        ],
    },
}


@dataclass(frozen=True)
class SarFeatureResult:
    vv_db_array: np.ndarray
    vh_db_array: np.ndarray
    rvi_array: np.ndarray
    vv_linear_mean: float | None
    vh_linear_mean: float | None
    vv_db_mean: float | None
    vv_db_median: float | None
    vv_db_stddev: float | None
    vh_db_mean: float | None
    vh_db_median: float | None
    vh_db_stddev: float | None
    vv_vh_ratio_linear: float | None
    vh_vv_ratio_linear: float | None
    vv_vh_diff_db: float | None
    rvi_mean: float | None
    rvi_median: float | None
    rvi_p10: float | None
    rvi_p90: float | None
    rvi_stddev: float | None
    valid_pixel_pct: float
    radar_vegetation_proxy: str | None
    radar_moisture_proxy: str | None


def db_to_linear(db_arr: np.ndarray) -> np.ndarray:
    """Convert backscatter in dB to linear power cleanly."""
    out = np.full(db_arr.shape, np.nan, dtype=np.float32)
    mask = np.isfinite(db_arr) & (db_arr >= -60.0) & (db_arr <= 20.0)
    out[mask] = np.power(10.0, db_arr[mask] / 10.0).astype(np.float32)
    return out


def linear_to_db(lin_arr: np.ndarray) -> np.ndarray:
    """Convert positive linear power backscatter to dB, preserving NaNs."""
    out = np.full(lin_arr.shape, np.nan, dtype=np.float32)
    mask = np.isfinite(lin_arr) & (lin_arr > 1e-7)
    out[mask] = (10.0 * np.log10(lin_arr[mask])).astype(np.float32)
    return out


def normalize_to_linear_power(
    arr: np.ndarray,
    provider: str = "planetary_computer_s1_rtc",
    nodata: float | None = -32768.0,
) -> np.ndarray:
    """Ensure SAR band is in clean float32 linear power without double-converting."""
    spec = PROVIDER_PREPROCESSING_SPECS.get(provider)
    if spec is None:
        raise ValueError(f"Unsupported SAR provider: {provider}")

    arr_f = np.array(arr, dtype=np.float32, copy=True)
    if nodata is not None:
        arr_f[arr_f == nodata] = np.nan
    arr_f[~np.isfinite(arr_f)] = np.nan

    if spec["native_domain"] == "decibel":
        return db_to_linear(arr_f)

    # Linear power domain (Planetary Computer RTC): exclude non-positive fill/border noise
    arr_f[arr_f <= 1e-7] = np.nan
    # Guard extreme bright corner-reflector spikes (>100 linear ~ +20 dB)
    arr_f[arr_f > 100.0] = np.nan
    return arr_f


def _nan_box_moments(arr: np.ndarray, window_size: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Compute local window mean and variance in pure NumPy ignoring NaNs."""
    pad = window_size // 2
    valid = np.isfinite(arr).astype(np.float64)
    vals = np.where(np.isfinite(arr), arr.astype(np.float64), 0.0)

    p_val = np.pad(vals, pad, mode="edge")
    p_v2 = np.pad(vals * vals, pad, mode="edge")
    p_cnt = np.pad(valid, pad, mode="constant", constant_values=0.0)

    h, w = arr.shape
    sum_1 = np.zeros((h, w), dtype=np.float64)
    sum_2 = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.float64)

    for dy in range(window_size):
        for dx in range(window_size):
            sum_1 += p_val[dy : dy + h, dx : dx + w]
            sum_2 += p_v2[dy : dy + h, dx : dx + w]
            cnt += p_cnt[dy : dy + h, dx : dx + w]

    mean = np.where(cnt > 0, sum_1 / np.maximum(cnt, 1.0), np.nan)
    ex2 = np.where(cnt > 0, sum_2 / np.maximum(cnt, 1.0), np.nan)
    var = np.maximum(0.0, ex2 - mean * mean)
    return mean, var


def lee_speckle_filter(
    arr_linear: np.ndarray,
    window_size: int = 3,
    enl: float = 4.4,
) -> np.ndarray:
    """Apply Lee local-statistics speckle filter strictly in linear power domain.

    Uses Sentinel-1 IW GRDH ENL = 4.4 (Cu = 1 / sqrt(ENL) ~= 0.4767).
    Preserves NaN mask and never smooths over nodata pixels.
    """
    if arr_linear.ndim != 2 or min(arr_linear.shape) < window_size:
        return arr_linear.copy()

    local_mean, local_var = _nan_box_moments(arr_linear, window_size=window_size)
    cu2 = 1.0 / max(enl, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ci2 = local_var / np.maximum(local_mean * local_mean, 1e-12)
        weight = np.where(ci2 > cu2, np.maximum(0.0, 1.0 - cu2 / ci2), 0.0)

    filtered = local_mean + weight * (arr_linear - local_mean)
    out = np.where(np.isfinite(arr_linear) & np.isfinite(filtered), filtered, np.nan)
    out = np.where(out > 1e-7, out, np.nan).astype(np.float32)
    return out


def compute_dual_pol_rvi(vv_linear: np.ndarray, vh_linear: np.ndarray) -> np.ndarray:
    """Dual-polarization Radar Vegetation Index (Nasirzadehdizaji / Mandal formulation).

    RVI_dp = 4 * VH / (VV + VH) computed in linear power.
    Clipped to [0.0, 2.0] for numerical stability.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = vv_linear + vh_linear
        valid = np.isfinite(vv_linear) & np.isfinite(vh_linear) & (denom > 1e-6)
        rvi = np.full(vv_linear.shape, np.nan, dtype=np.float32)
        rvi[valid] = (4.0 * vh_linear[valid] / denom[valid]).astype(np.float32)
    return np.clip(rvi, 0.0, 2.0)


def classify_sar_proxies(
    rvi_mean: float | None,
    vv_db_mean: float | None,
) -> tuple[str | None, str | None]:
    """Classify uncalibrated structural vegetation & dielectric/roughness proxies.

    Explicitly NOT labeled as direct volumetric soil moisture or crop health.
    """
    veg_proxy = None
    if rvi_mean is not None:
        if rvi_mean < 0.35:
            veg_proxy = "low_canopy_structure_proxy"
        elif rvi_mean < 0.65:
            veg_proxy = "moderate_canopy_structure_proxy"
        else:
            veg_proxy = "dense_canopy_structure_proxy"

    moist_proxy = None
    if vv_db_mean is not None:
        if vv_db_mean < -13.0:
            moist_proxy = "low_surface_backscatter_proxy"
        elif vv_db_mean <= -8.5:
            moist_proxy = "moderate_surface_backscatter_proxy"
        else:
            moist_proxy = "elevated_surface_backscatter_proxy"

    return veg_proxy, moist_proxy


def compute_sar_features(
    vv_raw: np.ndarray,
    vh_raw: np.ndarray,
    *,
    field_mask: np.ndarray | None = None,
    provider: str = "planetary_computer_s1_rtc",
    nodata: float | None = -32768.0,
    apply_speckle_filter: bool = True,
    enl: float = 4.4,
) -> SarFeatureResult:
    """Run scientifically valid SAR linear filtering, polarimetric indices, and clipping."""
    vv_lin = normalize_to_linear_power(vv_raw, provider=provider, nodata=nodata)
    vh_lin = normalize_to_linear_power(vh_raw, provider=provider, nodata=nodata)

    if apply_speckle_filter:
        vv_lin = lee_speckle_filter(vv_lin, window_size=3, enl=enl)
        vh_lin = lee_speckle_filter(vh_lin, window_size=3, enl=enl)

    # Clip strictly to field polygon mask AFTER spatial neighborhood speckle filtering
    if field_mask is not None:
        vv_lin = np.where(field_mask, vv_lin, np.nan).astype(np.float32)
        vh_lin = np.where(field_mask, vh_lin, np.nan).astype(np.float32)

    valid_joint = np.isfinite(vv_lin) & np.isfinite(vh_lin) & (vv_lin > 1e-7) & (vh_lin > 1e-7)
    vv_lin = np.where(valid_joint, vv_lin, np.nan).astype(np.float32)
    vh_lin = np.where(valid_joint, vh_lin, np.nan).astype(np.float32)

    vv_db = np.clip(linear_to_db(vv_lin), -35.0, 5.0)
    vh_db = np.clip(linear_to_db(vh_lin), -42.0, 0.0)
    rvi = compute_dual_pol_rvi(vv_lin, vh_lin)

    total_target_px = int(np.count_nonzero(field_mask)) if field_mask is not None else vv_lin.size
    valid_px = int(np.count_nonzero(valid_joint))
    valid_pct = round(100.0 * valid_px / max(total_target_px, 1), 2)

    if valid_px == 0:
        return SarFeatureResult(
            vv_db_array=vv_db,
            vh_db_array=vh_db,
            rvi_array=rvi,
            vv_linear_mean=None,
            vh_linear_mean=None,
            vv_db_mean=None,
            vv_db_median=None,
            vv_db_stddev=None,
            vh_db_mean=None,
            vh_db_median=None,
            vh_db_stddev=None,
            vv_vh_ratio_linear=None,
            vh_vv_ratio_linear=None,
            vv_vh_diff_db=None,
            rvi_mean=None,
            rvi_median=None,
            rvi_p10=None,
            rvi_p90=None,
            rvi_stddev=None,
            valid_pixel_pct=0.0,
            radar_vegetation_proxy=None,
            radar_moisture_proxy=None,
        )

    v_vv_lin = vv_lin[valid_joint]
    v_vh_lin = vh_lin[valid_joint]
    v_vv_db = vv_db[valid_joint]
    v_vh_db = vh_db[valid_joint]
    v_rvi = rvi[valid_joint]

    vv_lin_m = float(np.mean(v_vv_lin))
    vh_lin_m = float(np.mean(v_vh_lin))
    vv_vh_ratio = vv_lin_m / vh_lin_m if vh_lin_m > 1e-9 else None
    vh_vv_ratio = vh_lin_m / vv_lin_m if vv_lin_m > 1e-9 else None
    vv_vh_diff_db = (
        round(float(10.0 * np.log10(vv_vh_ratio)), 4)
        if vv_vh_ratio and vv_vh_ratio > 0
        else None
    )

    rvi_m = round(float(np.mean(v_rvi)), 4)
    vv_db_m = round(float(np.mean(v_vv_db)), 4)
    veg_p, moist_p = classify_sar_proxies(rvi_m, vv_db_m)

    return SarFeatureResult(
        vv_db_array=vv_db,
        vh_db_array=vh_db,
        rvi_array=rvi,
        vv_linear_mean=round(vv_lin_m, 6),
        vh_linear_mean=round(vh_lin_m, 6),
        vv_db_mean=vv_db_m,
        vv_db_median=round(float(np.median(v_vv_db)), 4),
        vv_db_stddev=round(float(np.std(v_vv_db)), 4),
        vh_db_mean=round(float(np.mean(v_vh_db)), 4),
        vh_db_median=round(float(np.median(v_vh_db)), 4),
        vh_db_stddev=round(float(np.std(v_vh_db)), 4),
        vv_vh_ratio_linear=round(vv_vh_ratio, 4) if vv_vh_ratio is not None else None,
        vh_vv_ratio_linear=round(vh_vv_ratio, 4) if vh_vv_ratio is not None else None,
        vv_vh_diff_db=vv_vh_diff_db,
        rvi_mean=rvi_m,
        rvi_median=round(float(np.median(v_rvi)), 4),
        rvi_p10=round(float(np.percentile(v_rvi, 10)), 4),
        rvi_p90=round(float(np.percentile(v_rvi, 90)), 4),
        rvi_stddev=round(float(np.std(v_rvi)), 4),
        valid_pixel_pct=valid_pct,
        radar_vegetation_proxy=veg_p,
        radar_moisture_proxy=moist_p,
    )
