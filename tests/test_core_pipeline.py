"""Unit tests for shared geo_utils, telemetry, georef, export, and evaluate modules."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from disasterai.evaluate import compare_gnss_modes, evaluate_georeferencing
from disasterai.export import export_detections_csv, export_detections_geojson
from disasterai.geo_utils import haversine_m, point_in_polygon_geom
from disasterai.georef import georeference_pixel
from disasterai.telemetry import parse_dji_srt


class TestCorePipeline(unittest.TestCase):
    """Verify shared geospatial helpers, UAV telemetry/georef, export, and evaluation."""

    def test_geo_utils_haversine_and_pip(self) -> None:
        self.assertAlmostEqual(haversine_m(80.22, 12.97, 80.22, 12.97), 0.0, places=4)
        dist = haversine_m(80.21, 12.97, 80.22, 12.97)
        self.assertGreater(dist, 900.0)
        self.assertLess(dist, 1200.0)

        poly = {
            "type": "Polygon",
            "coordinates": [[[80.20, 12.95], [80.25, 12.95], [80.25, 13.00], [80.20, 13.00], [80.20, 12.95]]],
        }
        self.assertTrue(point_in_polygon_geom(80.22, 12.97, poly))
        self.assertFalse(point_in_polygon_geom(80.30, 12.97, poly))

    def test_srt_parse_and_georef(self) -> None:
        srt_text = (
            "1\n"
            "00:00:01,000 --> 00:00:01,100\n"
            "[latitude: 12.970000] [longitude: 80.220000] [rel_alt: 85.0] "
            "[gb_yaw: 0.0] [gb_pitch: -88.0] [gb_roll: 0.0] [focal_len: 24.0]\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            srt_path = Path(tmpdir) / "flight.srt"
            srt_path.write_text(srt_text, encoding="utf-8")
            frames = parse_dji_srt(srt_path, gnss_constellation="NavIC+GPS")

        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].gnss_constellation, "NavIC+GPS")
        lon, lat = georeference_pixel(frames[0], 320.0, 180.0)
        self.assertAlmostEqual(lon, 80.22, places=4)
        self.assertAlmostEqual(lat, 12.97, places=4)

    def test_export_and_evaluate(self) -> None:
        detections = [
            {
                "id": "d0",
                "object_class": "person",
                "confidence": 0.95,
                "lon": 80.22,
                "lat": 12.97,
                "bbox": [10, 10, 30, 40],
                "timestamp": "00:00:01,000",
                "frame_index": 1,
                "gnss_constellation": "NavIC+GPS",
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gj = export_detections_geojson(detections, tmp / "det.geojson")
            cs = export_detections_csv(detections, tmp / "det.csv")
            loaded_gj = json.loads(gj.read_text(encoding="utf-8"))
            self.assertEqual(loaded_gj["features"][0]["properties"]["object_class"], "person")
            with cs.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["gnss_constellation"], "NavIC+GPS")

        with self.assertRaises(ValueError):
            evaluate_georeferencing([], [])

        comp = compare_gnss_modes([(80.22, 12.97), (80.221, 12.971), (80.219, 12.969)])
        self.assertTrue(comp["navic_gps"]["meets_target"])
        self.assertLess(comp["navic_gps"]["mean_error_m"], comp["gps_only"]["mean_error_m"])


if __name__ == "__main__":
    unittest.main()
