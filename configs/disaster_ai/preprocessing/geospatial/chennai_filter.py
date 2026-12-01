"""Chennai city, zone, and ward-level geographical filtering using Shapely and PyProj."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pyproj import Transformer
from shapely.geometry import GeometryCollection, Point, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform, unary_union

_TO_UTM44N = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True)
_FROM_UTM44N = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True)

# Conservative Greater Chennai Corporation screening bbox (used only when polygons are absent)
CHENNAI_SCREENING_BBOX = (80.10, 12.80, 80.36, 13.26)


def area_sq_km_wgs84(geom: BaseGeometry) -> float:
    """Compute accurate planar area in km^2 by projecting WGS84 geometry to UTM 44N."""
    projected = transform(_TO_UTM44N.transform, geom)
    return float(projected.area / 1_000_000.0)


class ChennaiBoundaryFilter:
    """Filter geospatial records at Chennai City (GCC), Zone, and Ward/Neighbourhood levels."""

    def __init__(
        self,
        zones_geojson_path: Path | None = None,
        wards_geojson_path: Path | None = None,
    ) -> None:
        self.zones: list[dict[str, Any]] = []
        self.wards: list[dict[str, Any]] = []
        self.city_polygon: BaseGeometry | None = None

        if zones_geojson_path and zones_geojson_path.is_file():
            self.zones = self._load_features(zones_geojson_path)
        if wards_geojson_path and wards_geojson_path.is_file():
            self.wards = self._load_features(wards_geojson_path)

        geoms = [f["geometry"] for f in (self.zones or self.wards) if f["geometry"].is_valid]
        if geoms:
            self.city_polygon = unary_union(geoms)

    @staticmethod
    def _load_features(path: Path) -> list[dict[str, Any]]:
        data = json.loads(path.read_text(encoding="utf-8"))
        features = []
        for feat in data.get("features", []):
            raw_geom = feat.get("geometry")
            if not raw_geom:
                continue
            geom = shape(raw_geom)
            if not geom.is_valid:
                geom = geom.buffer(0)
            features.append({"properties": feat.get("properties", {}), "geometry": geom})
        return features

    @property
    def authoritative_polygon_loaded(self) -> bool:
        return self.city_polygon is not None

    def _match_zone_geometry(self, zone_name_or_no: str) -> BaseGeometry | None:
        needle = zone_name_or_no.strip().lower()
        for feat in self.zones:
            props = {str(k).lower(): str(v).lower() for k, v in feat["properties"].items()}
            if needle in props.values():
                return feat["geometry"]
            for val in props.values():
                if needle in val:
                    return feat["geometry"]
        return None

    def _match_ward_geometry(self, ward_name_or_no: str) -> BaseGeometry | None:
        needle = ward_name_or_no.strip().lower()
        for feat in self.wards:
            props = {str(k).lower(): str(v).lower() for k, v in feat["properties"].items()}
            if needle in props.values():
                return feat["geometry"]
        return None

    def contains_point(
        self,
        latitude: float,
        longitude: float,
        zone: str | None = None,
        ward: str | None = None,
    ) -> dict[str, Any]:
        """Verify whether (lat, lon) falls inside Chennai (or a selected zone/ward)."""
        pt = Point(longitude, latitude)
        if ward:
            ward_geom = self._match_ward_geometry(ward)
            if ward_geom is None:
                return {"inside": False, "scope": f"ward:{ward}", "reason": "Ward polygon not found."}
            return {
                "inside": bool(ward_geom.covers(pt)),
                "scope": f"ward:{ward}",
                "authoritative_polygon": True,
            }
        if zone:
            zone_geom = self._match_zone_geometry(zone)
            if zone_geom is None:
                return {"inside": False, "scope": f"zone:{zone}", "reason": "Zone polygon not found."}
            return {
                "inside": bool(zone_geom.covers(pt)),
                "scope": f"zone:{zone}",
                "authoritative_polygon": True,
            }

        if self.city_polygon is not None:
            return {
                "inside": bool(self.city_polygon.covers(pt)),
                "scope": "chennai_gcc",
                "authoritative_polygon": True,
            }

        min_lon, min_lat, max_lon, max_lat = CHENNAI_SCREENING_BBOX
        inside_bbox = min_lat <= latitude <= max_lat and min_lon <= longitude <= max_lon
        return {
            "inside": inside_bbox,
            "scope": "chennai_screening_bbox",
            "authoritative_polygon": False,
        }

    def filter_geojson_features(
        self,
        geojson_fc: dict[str, Any],
        zone: str | None = None,
        ward: str | None = None,
    ) -> dict[str, Any]:
        """Clip/filter a GeoJSON FeatureCollection to Chennai city, zone, or ward boundary."""
        target_geom: BaseGeometry | None = None
        if ward:
            target_geom = self._match_ward_geometry(ward)
        elif zone:
            target_geom = self._match_zone_geometry(zone)
        else:
            target_geom = self.city_polygon

        if target_geom is None:
            min_lon, min_lat, max_lon, max_lat = CHENNAI_SCREENING_BBOX
            from shapely.geometry import box

            target_geom = box(min_lon, min_lat, max_lon, max_lat)

        kept = []
        excluded_count = 0
        for feat in geojson_fc.get("features", []):
            geom = shape(feat["geometry"])
            if geom.intersects(target_geom):
                clipped = geom.intersection(target_geom)
                if not clipped.is_empty and not isinstance(clipped, GeometryCollection):
                    kept.append(
                        {
                            "type": "Feature",
                            "properties": feat.get("properties", {}),
                            "geometry": clipped.__geo_interface__,
                        }
                    )
                else:
                    kept.append(feat)
            else:
                excluded_count += 1

        return {
            "type": "FeatureCollection",
            "features": kept,
            "filter_metadata": {
                "kept_count": len(kept),
                "excluded_outside_boundary": excluded_count,
                "authoritative_polygon_used": self.authoritative_polygon_loaded,
                "zone_filter": zone,
                "ward_filter": ward,
            },
        }
