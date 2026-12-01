"""Stage 3 Assessor: Deterministic spatial grouping into H3 res-9 zones and risk metrics."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from disasterai.context.osm_worldpop import _load_flood_geometries
from disasterai.geo_utils import haversine_m, point_in_polygon_geom
from disasterai.schemas import ZoneAssessment

IST_TZ = timezone(timedelta(hours=5, minutes=30))
_DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_agent_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Stage 3 YAML configuration."""
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def select_india_utm_epsg(lon: float) -> str:
    """Auto-select metric UTM EPSG zone for India based on longitude."""
    if lon < 78.0:
        return "EPSG:32643"
    if lon < 84.0:
        return "EPSG:32644"  # Chennai / Tamil Nadu / East Coast
    return "EPSG:32645"


def _latlng_to_h3_cell(lat: float, lon: float, res: int = 9, h3_module: Any | None = None) -> tuple[str, tuple[float, float]]:
    """Map (lat, lon) to an H3 res-9 cell ID and (lon, lat) center, with pure-Python fallback."""
    mod = h3_module
    if mod is None:
        try:
            import h3 as mod  # type: ignore[import-not-found]
        except ImportError:
            mod = None

    if mod is not None and hasattr(mod, "latlng_to_cell"):
        cell_id = str(mod.latlng_to_cell(lat, lon, res))
        c_lat, c_lon = mod.cell_to_latlng(cell_id)
        return cell_id, (float(c_lon), float(c_lat))

    # Deterministic ~174m H3-res-9-equivalent grid fallback
    step_deg = 0.0016
    q = int(math.floor(lon / step_deg))
    r = int(math.floor(lat / step_deg))
    c_lon = (q + 0.5) * step_deg
    c_lat = (r + 0.5) * step_deg
    return f"h3r{res}_{q}_{r}", (c_lon, c_lat)


def _extract_point_lon_lat(geom: dict[str, Any]) -> tuple[float, float] | None:
    """Extract representative (lon, lat) from a Point, Polygon, or MultiPolygon."""
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if gtype == "Point" and isinstance(coords, list) and len(coords) >= 2:
        return float(coords[0]), float(coords[1])
    if gtype == "Polygon" and isinstance(coords, list) and coords and coords[0]:
        ring = coords[0]
        return (
            sum(float(p[0]) for p in ring) / len(ring),
            sum(float(p[1]) for p in ring) / len(ring),
        )
    if gtype == "MultiPolygon" and isinstance(coords, list) and coords and coords[0] and coords[0][0]:
        ring = coords[0][0]
        return (
            sum(float(p[0]) for p in ring) / len(ring),
            sum(float(p[1]) for p in ring) / len(ring),
        )
    return None


def _estimate_flood_fraction(
    centroid: tuple[float, float],
    flood_geoms: list[dict[str, Any]],
) -> float:
    """Estimate fraction [0, 1] of a ~174m hex cell covered by flood polygons."""
    if not flood_geoms:
        return 0.0
    cx, cy = centroid
    offsets = (-0.0006, 0.0, 0.0006)
    hits = 0
    total = 0
    for dx in offsets:
        for dy in offsets:
            total += 1
            px, py = cx + dx, cy + dy
            if any(point_in_polygon_geom(px, py, fg) for fg in flood_geoms):
                hits += 1
    return hits / total


def assess_zones(
    detections_geojson: dict[str, Any],
    flood_geojson: dict[str, Any] | list[dict[str, Any]],
    facilities_geojson: dict[str, Any],
    population_cells: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    h3_module: Any | None = None,
) -> tuple[list[ZoneAssessment], dict[str, dict[str, Any]]]:
    """Group detections into H3 res-9 cells and compute deterministic zone risk metrics."""
    cfg = config or load_agent_config()
    h3_res = int(cfg.get("spatial", {}).get("h3_resolution", 9))
    fac_radius_m = float(cfg.get("spatial", {}).get("facility_radius_m", 1500.0))
    pop_radius_m = float(cfg.get("spatial", {}).get("population_radius_m", 500.0))

    flood_geoms = _load_flood_geometries(flood_geojson)
    facility_points: list[tuple[str, str, float, float]] = []
    for feat in facilities_geojson.get("features", []):
        geom = feat.get("geometry") or {}
        pt = _extract_point_lon_lat(geom)
        if pt is None:
            continue
        props = feat.get("properties") or {}
        name = str(props.get("name") or props.get("facility_type") or "Facility")
        ftype = str(props.get("facility_type") or props.get("amenity") or "facility")
        facility_points.append((name, ftype, pt[0], pt[1]))

    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "centroid": None,
            "person": 0,
            "vehicle": 0,
            "flooded_building": 0,
            "other": 0,
            "gnss_constellations": set(),
        }
    )

    for feat in detections_geojson.get("features", []):
        geom = feat.get("geometry") or {}
        pt = _extract_point_lon_lat(geom)
        if pt is None:
            continue
        lon, lat = pt
        cell_id, cell_center = _latlng_to_h3_cell(lat, lon, res=h3_res, h3_module=h3_module)
        bucket = grouped[cell_id]
        if bucket["centroid"] is None:
            bucket["centroid"] = cell_center

        props = feat.get("properties") or {}
        obj_class = str(props.get("object_class") or props.get("class") or "other").lower()
        if obj_class in {"person", "people"}:
            bucket["person"] += 1
        elif obj_class == "vehicle":
            bucket["vehicle"] += 1
        elif obj_class in {"flooded_building", "building"}:
            bucket["flooded_building"] += 1
        else:
            bucket["other"] += 1

        gnss = props.get("gnss_constellation")
        if gnss:
            bucket["gnss_constellations"].add(str(gnss))

    assessments: list[ZoneAssessment] = []
    zone_metrics: dict[str, dict[str, Any]] = {}
    h3_hex_area_m2 = 105_332.5  # Approximate H3 resolution-9 cell area

    for cell_id in sorted(grouped.keys()):
        data = grouped[cell_id]
        cx, cy = data["centroid"]
        utm_epsg = select_india_utm_epsg(cx)
        flood_fraction = _estimate_flood_fraction((cx, cy), flood_geoms)

        pop_at_risk = sum(
            float(cell.get("pop_count", 0.0))
            for cell in population_cells
            if haversine_m(cx, cy, float(cell["lon"]), float(cell["lat"])) <= pop_radius_m
        )

        vuln_facilities = [
            f"{name} ({ftype})"
            for name, ftype, fx, fy in facility_points
            if haversine_m(cx, cy, fx, fy) <= fac_radius_m
        ]

        people_cnt = int(data["person"])
        vehicle_cnt = int(data["vehicle"])
        bldg_cnt = int(data["flooded_building"])
        gnss_list = sorted(data["gnss_constellations"])

        damage_score = min(
            1.0,
            0.45 * flood_fraction + 0.30 * min(1.0, bldg_cnt / 5.0) + 0.25 * min(1.0, people_cnt / 10.0),
        )
        if damage_score >= 0.75:
            severity = "critical"
        elif damage_score >= 0.50:
            severity = "high"
        elif damage_score >= 0.25:
            severity = "moderate"
        elif damage_score > 0.0:
            severity = "low"
        else:
            severity = "none"

        evidence = [
            f"h3_res={h3_res}",
            f"utm={utm_epsg}",
            f"flood_fraction={flood_fraction:.2f}",
            f"people_detected={people_cnt}",
            f"flooded_buildings={bldg_cnt}",
        ]
        if gnss_list:
            evidence.append(f"gnss_constellation={','.join(gnss_list)}")

        assessment = ZoneAssessment(
            zone_id=cell_id,
            name=f"Zone {cell_id}",
            centroid=(cx, cy),
            flood_area_m2=round(flood_fraction * h3_hex_area_m2, 2),
            flood_coverage_pct=round(flood_fraction * 100.0, 2),
            damage_severity=severity,
            damage_score=round(damage_score, 4),
            affected_population=int(round(pop_at_risk)),
            affected_buildings=bldg_cnt,
            detected_people=people_cnt,
            detected_vehicles=vehicle_cnt,
            critical_facilities=vuln_facilities,
            road_accessibility="unknown",
            accessible_routes=[],
            priority_score=0.0,
            evidence=evidence,
        )
        assessments.append(assessment)
        zone_metrics[cell_id] = {
            "zone_id": cell_id,
            "centroid": [cx, cy],
            "utm_epsg": utm_epsg,
            "people_detected": people_cnt,
            "vehicles_detected": vehicle_cnt,
            "flooded_buildings": bldg_cnt,
            "flood_fraction": round(flood_fraction, 4),
            "population_at_risk": int(round(pop_at_risk)),
            "vulnerable_facilities": len(vuln_facilities),
            "facility_names": vuln_facilities,
            "gnss_constellation": ",".join(gnss_list) if gnss_list else None,
            "assessed_at_ist": datetime.now(IST_TZ).isoformat(),
        }

    return assessments, zone_metrics
