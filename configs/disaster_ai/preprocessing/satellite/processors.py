"""Satellite preprocessing: Sentinel-1 SAR dB/speckle filtering, Sentinel-2 NDWI/NDVI, and pre/post change."""

from __future__ import annotations

import cv2
import numpy as np


def sentinel1_linear_to_db(sar_linear: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Convert linear SAR backscatter amplitude/intensity to decibels (dB)."""
    clipped = np.clip(sar_linear.astype(np.float32), floor, None)
    return 10.0 * np.log10(clipped)


def sentinel1_lee_speckle_filter(sar_db: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply local adaptive Lee-style speckle smoothing on SAR dB raster."""
    img = sar_db.astype(np.float32)
    mean = cv2.blur(img, (kernel_size, kernel_size))
    sq_mean = cv2.blur(img * img, (kernel_size, kernel_size))
    local_var = np.maximum(sq_mean - mean * mean, 0.0)
    noise_var = float(np.median(local_var))
    weight = np.where(local_var > 1e-6, local_var / (local_var + noise_var + 1e-6), 0.0)
    return mean + weight * (img - mean)


def compute_sar_water_mask(sar_db_filtered: np.ndarray, threshold_db: float = -16.0) -> np.ndarray:
    """Identify low-backscatter open-water flood candidates from filtered SAR VV dB."""
    return (sar_db_filtered <= threshold_db).astype(np.uint8)


def sentinel2_scale_reflectance(band_dn: np.ndarray, scale: float = 1e-4) -> np.ndarray:
    """Scale Sentinel-2 L2A integer DN values to surface reflectance [0, 1]."""
    return np.clip(band_dn.astype(np.float32) * scale, 0.0, 1.0)


def compute_ndwi(green_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
    """Normalized Difference Water Index: (B3 - B8) / (B3 + B8)."""
    g = green_band.astype(np.float32)
    n = nir_band.astype(np.float32)
    denom = g + n
    return np.where(np.abs(denom) > 1e-6, (g - n) / denom, 0.0)


def compute_ndvi(nir_band: np.ndarray, red_band: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index: (B8 - B4) / (B8 + B4)."""
    n = nir_band.astype(np.float32)
    r = red_band.astype(np.float32)
    denom = n + r
    return np.where(np.abs(denom) > 1e-6, (n - r) / denom, 0.0)


def compare_pre_post_flood(
    pre_water_mask: np.ndarray,
    post_water_mask: np.ndarray,
    pixel_area_sq_m: float = 100.0,
) -> dict[str, object]:
    """Compare pre-disaster and post-disaster water masks to isolate new flood expansion."""
    if pre_water_mask.shape != post_water_mask.shape:
        raise ValueError("Pre and post water masks must share identical spatial dimensions.")
    pre_b = pre_water_mask.astype(bool)
    post_b = post_water_mask.astype(bool)
    persistent_water = pre_b & post_b
    new_flood_expansion = (~pre_b) & post_b
    receded_water = pre_b & (~post_b)

    return {
        "total_pixels": int(post_b.size),
        "persistent_water_pixels": int(np.sum(persistent_water)),
        "new_flood_pixels": int(np.sum(new_flood_expansion)),
        "receded_water_pixels": int(np.sum(receded_water)),
        "new_flood_area_sq_km": round(float(np.sum(new_flood_expansion) * pixel_area_sq_m) / 1e6, 6),
        "flood_expansion_mask": new_flood_expansion.astype(np.uint8),
    }
