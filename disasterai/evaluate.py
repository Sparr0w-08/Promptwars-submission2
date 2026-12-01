"""Evaluate georeferencing positional error against the 10 m target."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from disasterai.geo_utils import EARTH_RADIUS_M, haversine_m


def evaluate_georeferencing(
    predicted_points: list[tuple[float, float]],
    ground_truth_points: list[tuple[float, float]],
    *,
    target_error_m: float = 10.0,
) -> dict[str, Any]:
    """Compute mean, median, and max positional error in meters."""
    if not predicted_points or len(predicted_points) != len(ground_truth_points):
        raise ValueError("predicted_points and ground_truth_points must be non-empty and equal length.")

    errors = [
        haversine_m(p[0], p[1], g[0], g[1])
        for p, g in zip(predicted_points, ground_truth_points)
    ]
    mean_err = float(np.mean(errors))
    median_err = float(np.median(errors))
    max_err = float(np.max(errors))
    return {
        "sample_count": len(errors),
        "mean_error_m": round(mean_err, 3),
        "median_error_m": round(median_err, 3),
        "max_error_m": round(max_err, 3),
        "target_error_m": target_error_m,
        "meets_target": mean_err <= target_error_m,
    }


def compare_gnss_modes(
    ground_truth_points: list[tuple[float, float]],
    *,
    gps_sigma_m: float = 5.0,
    navic_sigma_m: float = 1.8,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Simulate and compare standard GPS vs NavIC+GPS georeferencing accuracy."""
    rng = np.random.default_rng(seed)
    earth_r = 6_378_137.0

    def _noisy_points(sigma_m: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for lon, lat in ground_truth_points:
            dx_m = float(rng.normal(0.0, sigma_m))
            dy_m = float(rng.normal(0.0, sigma_m))
            d_lat = math.degrees(dy_m / earth_r)
            d_lon = math.degrees(dx_m / (earth_r * math.cos(math.radians(lat))))
            pts.append((lon + d_lon, lat + d_lat))
        return pts

    gps_eval = evaluate_georeferencing(_noisy_points(gps_sigma_m), ground_truth_points)
    navic_eval = evaluate_georeferencing(_noisy_points(navic_sigma_m), ground_truth_points)

    improvement_pct = (
        round((gps_eval["mean_error_m"] - navic_eval["mean_error_m"]) / gps_eval["mean_error_m"] * 100.0, 2)
        if gps_eval["mean_error_m"] > 0
        else 0.0
    )

    result = {
        "target_error_m": 10.0,
        "gps_only": {"gnss_sigma_m": gps_sigma_m, **gps_eval},
        "navic_gps": {
            "constellation": "NavIC+GPS",
            "irnss_satellites": 7,
            "bands": ["L5", "S"],
            "gnss_sigma_m": navic_sigma_m,
            **navic_eval,
        },
        "navic_improvement_pct": improvement_pct,
    }

    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result
