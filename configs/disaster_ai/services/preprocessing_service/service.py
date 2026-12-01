"""Preprocessing service facade for Chennai filtering, cleaning, satellite indices, and NavIC."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from disaster_ai.preprocessing.geospatial.chennai_filter import ChennaiBoundaryFilter
from disaster_ai.preprocessing.geospatial.navic_gnss import (
    inspect_rinex_header,
    parse_nmea_log,
)


class PreprocessingService:
    """Manages preprocessing runs, status tracking, and reports."""

    def __init__(
        self,
        reports_dir: Path = Path("disaster_ai/reports/preprocessing_report"),
        raw_dir: Path = Path("disaster_ai/datasets/raw"),
    ) -> None:
        self.reports_dir = reports_dir
        self.raw_dir = raw_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _chennai_filter(self) -> ChennaiBoundaryFilter:
        zones_path = self.raw_dir / "chennai_gcc_zones" / "Zones.geojson"
        wards_path = self.raw_dir / "chennai_gcc_wards" / "Wards.geojson"
        return ChennaiBoundaryFilter(
            zones_geojson_path=zones_path if zones_path.is_file() else None,
            wards_geojson_path=wards_path if wards_path.is_file() else None,
        )

    def run_chennai_geospatial_audit(
        self,
        zone: str | None = None,
        ward: str | None = None,
    ) -> dict[str, Any]:
        """Validate acquired Chennai boundary polygons & OSM coverage and save report."""
        job_id = str(uuid4())
        boundary = self._chennai_filter()
        osm_path = self.raw_dir / "chennai_osm_infrastructure" / "chennai_osm_infrastructure.json"
        osm_count = 0
        if osm_path.is_file():
            osm_data = json.loads(osm_path.read_text(encoding="utf-8"))
            osm_count = len(osm_data.get("elements", []))

        report = {
            "job_id": job_id,
            "status": "COMPLETED",
            "completed_at": datetime.now(UTC).isoformat(),
            "study_region": "Greater Chennai Corporation (Chennai, Tamil Nadu, India)",
            "authoritative_polygon_loaded": boundary.authoritative_polygon_loaded,
            "zones_loaded": len(boundary.zones),
            "wards_loaded": len(boundary.wards),
            "osm_infrastructure_elements": osm_count,
            "requested_zone_filter": zone,
            "requested_ward_filter": ward,
        }
        report_path = self.reports_dir / f"{job_id}.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def get_report(self, job_id: str) -> dict[str, Any]:
        path = self.reports_dir / f"{job_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Preprocessing report '{job_id}' not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    def parse_navic_nmea(self, nmea_text: str, reference_date: str = "2026-01-01") -> dict[str, Any]:
        """Parse NMEA-0183 log and summarize NavIC vs fallback GNSS provenance."""
        fixes = parse_nmea_log(nmea_text, reference_date=reference_date)
        sources: dict[str, int] = {}
        for fix in fixes:
            sources[fix.constellation_source] = sources.get(fix.constellation_source, 0) + 1
        return {
            "fix_count": len(fixes),
            "positioning_source_breakdown": sources,
            "fixes": [f.model_dump(mode="json") for f in fixes],
        }

    def inspect_rinex(self, rinex_text: str) -> dict[str, object]:
        """Inspect RINEX header for ISRO NavIC ('I') constellation presence."""
        return inspect_rinex_header(rinex_text)
