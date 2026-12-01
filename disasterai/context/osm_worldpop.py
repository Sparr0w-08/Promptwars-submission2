"""Stage 2: OSM road graph, critical facilities, flood-edge impassability, and WorldPop population."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from disasterai.geo_utils import point_in_polygon_geom
from disasterai.satellite.gee_flood import load_aoi_geometry

CRITICAL_FACILITY_TAGS: tuple[str, ...] = (
    "hospital",
    "clinic",
    "school",
    "shelter",
    "fire_station",
    "police",
)

_WKT_LINESTRING_RE = re.compile(r"LINESTRING\s*\(([^)]+)\)", re.IGNORECASE)


def _optional_import(name: str, injected: Any | None = None) -> Any | None:
    """Return an injected module or attempt a lazy import, returning None if absent."""
    if injected is not None:
        return injected
    try:
        return __import__(name)
    except ImportError:
        return None


def _require_import(name: str, injected: Any | None = None) -> Any:
    """Return an injected or imported module, raising a clear RuntimeError if missing."""
    mod = _optional_import(name, injected)
    if mod is None:
        raise RuntimeError(
            f"Required package '{name}' is not installed. Install it or run with --offline."
        )
    return mod


def _aoi_bounds(aoi_geometry: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return (min_lon, min_lat, max_lon, max_lat) for a Polygon or MultiPolygon."""
    ring = (
        aoi_geometry["coordinates"][0]
        if aoi_geometry.get("type") == "Polygon"
        else aoi_geometry["coordinates"][0][0]
    )
    lons = [pt[0] for pt in ring]
    lats = [pt[1] for pt in ring]
    return min(lons), min(lats), max(lons), max(lats)


_point_in_polygon_geom = point_in_polygon_geom


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if 2D line segments p1-p2 and q1-q2 intersect."""

    def orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_seg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        return min(a[0], b[0]) - 1e-12 <= c[0] <= max(a[0], b[0]) + 1e-12 and (
            min(a[1], b[1]) - 1e-12 <= c[1] <= max(a[1], b[1]) + 1e-12
        )

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-12 and on_seg(p1, p2, q1):
        return True
    if abs(o2) <= 1e-12 and on_seg(p1, p2, q2):
        return True
    if abs(o3) <= 1e-12 and on_seg(q1, q2, p1):
        return True
    if abs(o4) <= 1e-12 and on_seg(q1, q2, p2):
        return True
    return False


def _linestring_intersects_polygon(
    coords: list[tuple[float, float]],
    poly_geom: dict[str, Any],
) -> bool:
    """Pure-Python check whether a polyline intersects a GeoJSON Polygon/MultiPolygon."""
    if not coords:
        return False
    for pt in coords:
        if _point_in_polygon_geom(pt[0], pt[1], poly_geom):
            return True
    # Also check midpoint of each segment (handles segments crossing small polygons)
    for i in range(len(coords) - 1):
        mid_x = 0.5 * (coords[i][0] + coords[i + 1][0])
        mid_y = 0.5 * (coords[i][1] + coords[i + 1][1])
        if _point_in_polygon_geom(mid_x, mid_y, poly_geom):
            return True

    polys = (
        [poly_geom["coordinates"]]
        if poly_geom.get("type") == "Polygon"
        else poly_geom.get("coordinates", [])
    )
    for poly in polys:
        if not poly:
            continue
        ring = poly[0]
        for i in range(len(coords) - 1):
            p1, p2 = coords[i], coords[i + 1]
            for j in range(len(ring) - 1):
                q1 = (float(ring[j][0]), float(ring[j][1]))
                q2 = (float(ring[j + 1][0]), float(ring[j + 1][1]))
                if _segments_intersect(p1, p2, q1, q2):
                    return True
    return False


def _extract_edge_coords(
    graph: nx.Graph,
    u: Any,
    v: Any,
    data: dict[str, Any],
) -> list[tuple[float, float]]:
    """Extract [(lon, lat), ...] coordinates for a graph edge."""
    geom = data.get("geometry")
    if geom is not None:
        if hasattr(geom, "coords"):
            return [(float(c[0]), float(c[1])) for c in geom.coords]
        if isinstance(geom, dict) and "coordinates" in geom:
            return [(float(c[0]), float(c[1])) for c in geom["coordinates"]]
        if isinstance(geom, str):
            match = _WKT_LINESTRING_RE.search(geom)
            if match:
                pts: list[tuple[float, float]] = []
                for token in match.group(1).split(","):
                    parts = token.strip().split()
                    if len(parts) >= 2:
                        pts.append((float(parts[0]), float(parts[1])))
                if pts:
                    return pts

    nu = graph.nodes[u]
    nv = graph.nodes[v]
    if "x" in nu and "y" in nu and "x" in nv and "y" in nv:
        return [
            (float(nu["x"]), float(nu["y"])),
            (float(nv["x"]), float(nv["y"])),
        ]
    return []


def _load_flood_geometries(flood_source: str | Path | dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load flood Polygon/MultiPolygon geometries from a GeoJSON path, dict, or feature list."""
    if isinstance(flood_source, (str, Path)):
        path = Path(flood_source)
        if not path.is_file():
            raise FileNotFoundError(f"Flood extent GeoJSON not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = flood_source

    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        obj_type = data.get("type")
        if obj_type == "FeatureCollection":
            items = data.get("features", [])
        elif obj_type == "Feature":
            items = [data]
        elif obj_type in {"Polygon", "MultiPolygon"}:
            return [data]
        else:
            items = []
    else:
        items = []

    geoms: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        geom = item.get("geometry") if "geometry" in item else item
        if isinstance(geom, dict) and geom.get("type") in {"Polygon", "MultiPolygon"}:
            geoms.append(geom)
    return geoms


def mark_flooded_edges_impassable(
    graph: nx.MultiDiGraph | nx.DiGraph | nx.Graph,
    flood_source: str | Path | dict[str, Any] | list[dict[str, Any]],
    *,
    shapely_module: Any | None = None,
) -> tuple[nx.MultiDiGraph | nx.DiGraph | nx.Graph, int]:
    """Mark any road edge whose geometry intersects flood polygons with `impassable=True`."""
    flood_geoms = _load_flood_geometries(flood_source)
    shapely_mod = _optional_import("shapely", shapely_module)

    shapely_polys: list[Any] = []
    LineString_cls = None
    if shapely_mod is not None and hasattr(shapely_mod, "geometry"):
        shape_fn = getattr(shapely_mod.geometry, "shape", None)
        LineString_cls = getattr(shapely_mod.geometry, "LineString", None)
        if shape_fn is not None and LineString_cls is not None:
            shapely_polys = [shape_fn(g) for g in flood_geoms]

    impassable_count = 0
    is_multigraph = graph.is_multigraph()
    edge_iter = graph.edges(keys=True, data=True) if is_multigraph else graph.edges(data=True)

    for edge in edge_iter:
        if is_multigraph:
            u, v, _key, data = edge
        else:
            u, v, data = edge

        coords = _extract_edge_coords(graph, u, v, data)
        intersects = False
        if coords and flood_geoms:
            if shapely_polys and LineString_cls is not None:
                line = LineString_cls(coords)
                intersects = any(line.intersects(poly) for poly in shapely_polys)
            else:
                intersects = any(_linestring_intersects_polygon(coords, g) for g in flood_geoms)

        data["impassable"] = bool(intersects)
        if intersects:
            impassable_count += 1

    return graph, impassable_count


def fetch_osm_road_graph(
    aoi_geometry: dict[str, Any],
    *,
    osmnx_module: Any | None = None,
    shapely_module: Any | None = None,
) -> nx.MultiDiGraph:
    """Fetch the OSM drive road network for the AOI using osmnx."""
    ox = _require_import("osmnx", osmnx_module)
    shapely_mod = _require_import("shapely", shapely_module)
    aoi_shape = shapely_mod.geometry.shape(aoi_geometry)
    return ox.graph_from_polygon(aoi_shape, network_type="drive")


def fetch_osm_facilities(
    aoi_geometry: dict[str, Any],
    *,
    tags: tuple[str, ...] = CRITICAL_FACILITY_TAGS,
    osmnx_module: Any | None = None,
    shapely_module: Any | None = None,
) -> dict[str, Any]:
    """Fetch critical facilities from OSM within the AOI as a GeoJSON FeatureCollection."""
    ox = _require_import("osmnx", osmnx_module)
    shapely_mod = _require_import("shapely", shapely_module)
    aoi_shape = shapely_mod.geometry.shape(aoi_geometry)
    gdf = ox.features_from_polygon(aoi_shape, tags={"amenity": list(tags)})

    features: list[dict[str, Any]] = []
    if gdf is not None and len(gdf) > 0:
        geojson_str = gdf.to_json()
        parsed = json.loads(geojson_str)
        for feat in parsed.get("features", []):
            props = feat.get("properties") or {}
            amenity = props.get("amenity") or props.get("emergency") or "facility"
            features.append(
                {
                    "type": "Feature",
                    "geometry": feat.get("geometry"),
                    "properties": {
                        "name": props.get("name") or str(amenity),
                        "facility_type": str(amenity),
                    },
                }
            )
    return {"type": "FeatureCollection", "features": features}


def load_worldpop_geotiff(
    tiff_path: str | Path,
    *,
    aoi_geometry: dict[str, Any] | None = None,
    nodata: float = -99999.0,
    rasterio_module: Any | None = None,
) -> list[dict[str, float]]:
    """Read WorldPop 100m GeoTIFF via rasterio, masking nodata (-99999) cells."""
    rio = _require_import("rasterio", rasterio_module)
    path = Path(tiff_path)
    if not path.is_file():
        raise FileNotFoundError(f"WorldPop GeoTIFF not found: {path}")

    cells: list[dict[str, float]] = []
    with rio.open(path) as src:
        band = np.asarray(src.read(1), dtype=np.float64)
        src_nodata = getattr(src, "nodata", None)

        valid_mask = np.isfinite(band) & (band != nodata) & (band >= 0.0)
        if src_nodata is not None and np.isfinite(src_nodata):
            valid_mask &= band != float(src_nodata)

        rows, cols = np.where(valid_mask)
        for r, c in zip(rows.tolist(), cols.tolist()):
            lon, lat = src.xy(r, c)
            if aoi_geometry is not None and not _point_in_polygon_geom(float(lon), float(lat), aoi_geometry):
                continue
            cells.append(
                {
                    "lat": float(lat),
                    "lon": float(lon),
                    "pop_count": float(band[r, c]),
                }
            )
    return cells


def load_population_csv(
    csv_path: str | Path,
    *,
    aoi_geometry: dict[str, Any] | None = None,
    nodata: float = -99999.0,
) -> list[dict[str, float]]:
    """Load offline population fallback CSV with columns `lat,lon,pop_count`."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Population fallback CSV not found: {path}")

    cells: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                lat = float(row["lat"])
                lon = float(row["lon"])
                pop = float(row["pop_count"])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(pop) or pop == nodata or pop < 0.0:
                continue
            if aoi_geometry is not None and not _point_in_polygon_geom(lon, lat, aoi_geometry):
                continue
            cells.append({"lat": lat, "lon": lon, "pop_count": pop})
    return cells


def _synthesize_offline_road_graph(aoi_geometry: dict[str, Any]) -> nx.MultiDiGraph:
    """Create a deterministic 3x3 drive road grid inside the AOI for offline mode."""
    min_lon, min_lat, max_lon, max_lat = _aoi_bounds(aoi_geometry)
    lons = [min_lon + (max_lon - min_lon) * f for f in (0.2, 0.5, 0.8)]
    lats = [min_lat + (max_lat - min_lat) * f for f in (0.2, 0.5, 0.8)]

    graph = nx.MultiDiGraph()
    node_ids: dict[tuple[int, int], int] = {}
    nid = 1
    for r, lat in enumerate(lats):
        for c, lon in enumerate(lons):
            graph.add_node(nid, x=lon, y=lat)
            node_ids[(r, c)] = nid
            nid += 1

    for r in range(3):
        for c in range(3):
            u = node_ids[(r, c)]
            ux, uy = graph.nodes[u]["x"], graph.nodes[u]["y"]
            if c + 1 < 3:
                v = node_ids[(r, c + 1)]
                vx, vy = graph.nodes[v]["x"], graph.nodes[v]["y"]
                wkt = f"LINESTRING ({ux} {uy}, {vx} {vy})"
                graph.add_edge(u, v, key=0, highway="residential", geometry=wkt, length=1000.0)
                graph.add_edge(v, u, key=0, highway="residential", geometry=wkt, length=1000.0)
            if r + 1 < 3:
                v = node_ids[(r + 1, c)]
                vx, vy = graph.nodes[v]["x"], graph.nodes[v]["y"]
                wkt = f"LINESTRING ({ux} {uy}, {vx} {vy})"
                graph.add_edge(u, v, key=0, highway="secondary", geometry=wkt, length=1000.0)
                graph.add_edge(v, u, key=0, highway="secondary", geometry=wkt, length=1000.0)
    return graph


def _synthesize_offline_facilities(aoi_geometry: dict[str, Any]) -> dict[str, Any]:
    """Create representative critical facilities inside the AOI for offline mode."""
    min_lon, min_lat, max_lon, max_lat = _aoi_bounds(aoi_geometry)
    dx = max_lon - min_lon
    dy = max_lat - min_lat
    specs = [
        ("District General Hospital", "hospital", 0.25, 0.75),
        ("Community Health Clinic", "clinic", 0.75, 0.70),
        ("Government High School", "school", 0.30, 0.30),
        ("Flood Relief Shelter", "shelter", 0.70, 0.30),
        ("Central Fire Station", "fire_station", 0.50, 0.80),
        ("Area Police Station", "police", 0.50, 0.20),
    ]
    features = [
        {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [min_lon + fx * dx, min_lat + fy * dy],
            },
            "properties": {"name": name, "facility_type": ftype},
        }
        for name, ftype, fx, fy in specs
    ]
    return {"type": "FeatureCollection", "features": features}


def _synthesize_offline_population(aoi_geometry: dict[str, Any]) -> list[dict[str, float]]:
    """Create a deterministic 3x3 population grid inside the AOI when no CSV is provided."""
    min_lon, min_lat, max_lon, max_lat = _aoi_bounds(aoi_geometry)
    cells: list[dict[str, float]] = []
    for r, fy in enumerate((0.25, 0.5, 0.75)):
        for c, fx in enumerate((0.25, 0.5, 0.75)):
            cells.append(
                {
                    "lat": min_lat + fy * (max_lat - min_lat),
                    "lon": min_lon + fx * (max_lon - min_lon),
                    "pop_count": float(150 + 50 * (r + c)),
                }
            )
    return cells


def _prepare_graph_for_graphml(graph: nx.Graph) -> nx.Graph:
    """Ensure all edge attributes are GraphML-serializable primitives."""
    is_multigraph = graph.is_multigraph()
    edge_iter = graph.edges(keys=True, data=True) if is_multigraph else graph.edges(data=True)
    for edge in edge_iter:
        data = edge[3] if is_multigraph else edge[2]
        if "geometry" in data and not isinstance(data["geometry"], str):
            data["geometry"] = str(data["geometry"])
    return graph


def build_context(
    aoi_path: str | Path,
    flood_path: str | Path,
    out_dir: str | Path,
    *,
    offline: bool = False,
    worldpop_tiff: str | Path | None = None,
    population_csv: str | Path | None = None,
    osmnx_module: Any | None = None,
    shapely_module: Any | None = None,
    rasterio_module: Any | None = None,
) -> dict[str, Any]:
    """Run Stage 2 context extraction and write artifacts into `out_dir`."""
    aoi_geometry = load_aoi_geometry(aoi_path)
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if offline:
        graph = _synthesize_offline_road_graph(aoi_geometry)
        facilities = _synthesize_offline_facilities(aoi_geometry)
        if population_csv is not None:
            pop_cells = load_population_csv(population_csv, aoi_geometry=aoi_geometry)
        else:
            default_csv = Path(aoi_path).parent / "population_fallback.csv"
            if default_csv.is_file():
                pop_cells = load_population_csv(default_csv, aoi_geometry=aoi_geometry)
            else:
                pop_cells = _synthesize_offline_population(aoi_geometry)
    else:
        graph = fetch_osm_road_graph(
            aoi_geometry, osmnx_module=osmnx_module, shapely_module=shapely_module
        )
        facilities = fetch_osm_facilities(
            aoi_geometry, osmnx_module=osmnx_module, shapely_module=shapely_module
        )
        if worldpop_tiff is not None:
            pop_cells = load_worldpop_geotiff(
                worldpop_tiff,
                aoi_geometry=aoi_geometry,
                rasterio_module=rasterio_module,
            )
        elif population_csv is not None:
            pop_cells = load_population_csv(population_csv, aoi_geometry=aoi_geometry)
        else:
            pop_cells = []

    graph, impassable_count = mark_flooded_edges_impassable(
        graph, flood_path, shapely_module=shapely_module
    )
    _prepare_graph_for_graphml(graph)

    road_graph_path = output_dir / "road_graph.graphml"
    facilities_path = output_dir / "facilities.geojson"
    population_path = output_dir / "population.json"

    nx.write_graphml(graph, road_graph_path)
    facilities_path.write_text(json.dumps(facilities, indent=2), encoding="utf-8")
    population_path.write_text(json.dumps(pop_cells, indent=2), encoding="utf-8")

    return {
        "road_graph_path": str(road_graph_path),
        "facilities_path": str(facilities_path),
        "population_path": str(population_path),
        "edge_count": graph.number_of_edges(),
        "impassable_edges": impassable_count,
        "facility_count": len(facilities.get("features", [])),
        "population_cells": len(pop_cells),
        "total_population": sum(cell["pop_count"] for cell in pop_cells),
    }
