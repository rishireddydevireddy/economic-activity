"""Luminosity feature engineering helpers (Gini, thresholds, log transforms)."""

from __future__ import annotations

import numpy as np
from src.config import RADIANCE_THRESHOLDS


def compute_gini(values: np.ndarray) -> float:
    """Compute Gini coefficient for non-negative pixel radiance values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    arr = np.maximum(arr, 0.0)
    total = arr.sum()
    if total <= 0.0:
        return 0.0
    arr.sort()
    n = arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * total) - (n + 1.0) / n)


def extract_pixel_stats(
    pixels: np.ndarray,
    area_km2: float,
    thresholds: tuple[float, ...] = RADIANCE_THRESHOLDS,
) -> dict[str, float]:
    """Compute region-level VIIRS luminosity features from valid pixel values."""
    valid = np.asarray(pixels, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    valid = np.maximum(valid, 0.0)

    if valid.size == 0:
        result = {
            "pixel_count": 0,
            "sum_radiance": np.nan,
            "mean_radiance": np.nan,
            "std_radiance": np.nan,
            "max_radiance": np.nan,
            "p90_radiance": np.nan,
            "gini_radiance": np.nan,
            "area_km2": area_km2,
            "radiance_density": np.nan,
        }
        for thr in thresholds:
            result[f"lit_frac_gt{int(thr)}"] = np.nan
        return result

    sum_rad = float(np.sum(valid))
    result = {
        "pixel_count": int(valid.size),
        "sum_radiance": sum_rad,
        "mean_radiance": float(np.mean(valid)),
        "std_radiance": float(np.std(valid)),
        "max_radiance": float(np.max(valid)),
        "p90_radiance": float(np.percentile(valid, 90)),
        "gini_radiance": compute_gini(valid),
        "area_km2": float(area_km2),
        "radiance_density": float(sum_rad / area_km2) if area_km2 > 0 else np.nan,
    }
    for thr in thresholds:
        result[f"lit_frac_gt{int(thr)}"] = float(np.mean(valid > thr))
    return result
