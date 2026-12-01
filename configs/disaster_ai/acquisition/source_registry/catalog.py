"""Authentic dataset registry distinguishing Chennai, Tamil Nadu, India, and International data."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

GeographicScopeTier = Literal[
    "CHENNAI_SPECIFIC",
    "TAMIL_NADU",
    "OTHER_INDIA",
    "INTERNATIONAL_TRAINING",
]

DownloadStatus = Literal[
    "CATALOGUED",
    "PENDING_APPROVAL",
    "DOWNLOADED",
    "EXTRACTED",
    "VALIDATED",
    "CREDENTIALS_REQUIRED",
    "FAILED",
]


class DatasetCatalogEntry(BaseModel):
    """Strict provenance and metadata schema for every dataset."""

    dataset_id: str
    dataset_name: str
    original_source: str
    official_url: str
    dataset_category: str
    disaster_type: str
    geographic_coverage: str
    scope_tier: GeographicScopeTier
    image_count: int | None = None
    image_resolution: str
    image_format: str
    annotation_format: str
    license: str
    estimated_size_mb: float = Field(ge=0.0)
    requires_registration: bool = False
    requires_approval: bool = True
    download_date: str | None = None
    download_status: DownloadStatus = "CATALOGUED"
    local_path: str | None = None
    sha256: str | None = None
    notes: str = ""


VERIFIED_SOURCE_CATALOG: dict[str, DatasetCatalogEntry] = {
    "chennai_gcc_zones": DatasetCatalogEntry(
        dataset_id="chennai_gcc_zones",
        dataset_name="Greater Chennai Corporation Administrative Zones (15 Zones)",
        original_source="DataMeet Municipal Spatial Data (derived from GCC)",
        official_url="https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Chennai/Zones.geojson",
        dataset_category="geospatial_boundary",
        disaster_type="multi_hazard",
        geographic_coverage="Chennai, Tamil Nadu, India",
        scope_tier="CHENNAI_SPECIFIC",
        image_resolution="vector_polygon",
        image_format="GeoJSON",
        annotation_format="GeoJSON FeatureCollection (EPSG:4326)",
        license="CC-BY-4.0 / Open Data",
        estimated_size_mb=1.5,
        requires_approval=False,
        notes="Authoritative Chennai zone polygons for city/zone geographical filtering.",
    ),
    "chennai_gcc_wards": DatasetCatalogEntry(
        dataset_id="chennai_gcc_wards",
        dataset_name="Greater Chennai Corporation Administrative Wards (200 Wards)",
        original_source="DataMeet Municipal Spatial Data (derived from GCC)",
        official_url="https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Chennai/Wards.geojson",
        dataset_category="geospatial_boundary",
        disaster_type="multi_hazard",
        geographic_coverage="Chennai, Tamil Nadu, India",
        scope_tier="CHENNAI_SPECIFIC",
        image_resolution="vector_polygon",
        image_format="GeoJSON",
        annotation_format="GeoJSON FeatureCollection (EPSG:4326)",
        license="CC-BY-4.0 / Open Data",
        estimated_size_mb=3.5,
        requires_approval=False,
        notes="Ward/neighbourhood level boundary polygons inside Greater Chennai Corporation.",
    ),
    "chennai_osm_infrastructure": DatasetCatalogEntry(
        dataset_id="chennai_osm_infrastructure",
        dataset_name="Chennai OpenStreetMap Hospitals, Shelters, Major Roads & Water Bodies",
        original_source="OpenStreetMap Contributors via Overpass API",
        official_url="https://overpass-api.de/api/interpreter",
        dataset_category="geospatial_infrastructure",
        disaster_type="flood_and_accessibility",
        geographic_coverage="Greater Chennai Corporation Bounding Box, Tamil Nadu, India",
        scope_tier="CHENNAI_SPECIFIC",
        image_resolution="vector_point_line_polygon",
        image_format="JSON / GeoJSON",
        annotation_format="OSM Tags (highway, amenity=hospital, amenity=shelter, natural=water)",
        license="ODbL 1.0",
        estimated_size_mb=8.0,
        requires_approval=False,
        notes="Provides Chennai critical infrastructure and road network segments.",
    ),
    "chennai_gee_sentinel": DatasetCatalogEntry(
        dataset_id="chennai_gee_sentinel",
        dataset_name="Chennai Sentinel-1 SAR & Sentinel-2 Optical Multi-Temporal Catalog",
        original_source="Copernicus / Google Earth Engine Data Catalog",
        official_url="https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD",
        dataset_category="satellite_imagery",
        disaster_type="urban_flood_and_cyclone",
        geographic_coverage="Greater Chennai Corporation, Tamil Nadu, India",
        scope_tier="CHENNAI_SPECIFIC",
        image_resolution="10m",
        image_format="GeoTIFF / GEE ImageCollection",
        annotation_format="Unlabelled EO scenes (SAR VV/VH & Optical Bands)",
        license="Copernicus Sentinel Data Terms (Free & Open)",
        estimated_size_mb=250.0,
        requires_registration=True,
        requires_approval=True,
        download_status="CREDENTIALS_REQUIRED",
        notes="Requires GEE_PROJECT_ID credentials; server-side Chennai clipping avoids bulk global downloads.",
    ),
    "chennai_bhuvan_ndem": DatasetCatalogEntry(
        dataset_id="chennai_bhuvan_ndem",
        dataset_name="ISRO Bhuvan Disaster Services & NRSC NDEM Layer Registry",
        original_source="ISRO / National Remote Sensing Centre (NRSC)",
        official_url="https://bhuvan.nrsc.gov.in",
        dataset_category="satellite_and_hazard_ogc",
        disaster_type="flood_and_cyclone",
        geographic_coverage="India / Tamil Nadu / Chennai",
        scope_tier="TAMIL_NADU",
        image_resolution="varies_by_sensor",
        image_format="OGC WMS / WFS / GeoTIFF",
        annotation_format="OGC Capabilities / Vector Hazard Polygons",
        license="NRSC/ISRO Open Data & NDEM Authorised Policy",
        estimated_size_mb=5.0,
        requires_registration=False,
        requires_approval=False,
        notes="Public Bhuvan OGC GetCapabilities accessible openly; NDEM requires official authorization.",
    ),
    "india_imd_ndma_tnsdma": DatasetCatalogEntry(
        dataset_id="india_imd_ndma_tnsdma",
        dataset_name="IMD / NDMA / TNSDMA Historical Cyclone & Rainfall Disaster Bulletins",
        original_source="India Meteorological Department / NDMA / Tamil Nadu SDMA",
        official_url="https://tnsdma.tn.gov.in",
        dataset_category="historical_disaster_records",
        disaster_type="cyclone_rainfall_flood",
        geographic_coverage="Tamil Nadu & Chennai Coast, India",
        scope_tier="TAMIL_NADU",
        image_resolution="tabular_text_bulletin",
        image_format="HTML / PDF / CSV",
        annotation_format="Event Dates, Rainfall mm, Cyclone Track & Impact Advisories",
        license="Government Open Data / Public Advisory",
        estimated_size_mb=2.0,
        requires_approval=False,
        notes="Historical context for Chennai floods (2015, 2023 Cyclone Michaung).",
    ),
    "intl_xbd_xview2": DatasetCatalogEntry(
        dataset_id="intl_xbd_xview2",
        dataset_name="xBD / xView2 Pre- & Post-Disaster Building Damage Dataset",
        original_source="Defense Innovation Unit / xView2 Challenge",
        official_url="https://xview2.org/dataset",
        dataset_category="building_damage",
        disaster_type="multi_disaster_building_damage",
        geographic_coverage="Global (19 disaster events; NOT Chennai-specific)",
        scope_tier="INTERNATIONAL_TRAINING",
        image_count=22068,
        image_resolution="0.3m - 0.8m",
        image_format="PNG / GeoTIFF",
        annotation_format="JSON Building Polygons (4 damage tiers)",
        license="CC BY-NC-SA 4.0",
        estimated_size_mb=8500.0,
        requires_registration=True,
        requires_approval=True,
        download_status="PENDING_APPROVAL",
        notes="International training benchmark only; requires user approval (~8.5+ GB) and login/registration.",
    ),
    "intl_bright_multimodal": DatasetCatalogEntry(
        dataset_id="intl_bright_multimodal",
        dataset_name="BRIGHT Multimodal Optical + SAR Building Damage Dataset",
        original_source="IEEE GRSS / Zenodo / HuggingFace BRIGHT Authors",
        official_url="https://zenodo.org/records/15095322",
        dataset_category="building_damage_multimodal",
        disaster_type="all_weather_building_damage",
        geographic_coverage="Global Multi-Event (NOT Chennai-specific)",
        scope_tier="INTERNATIONAL_TRAINING",
        image_count=4200,
        image_resolution="0.3m - 1.0m",
        image_format="GeoTIFF",
        annotation_format="Pixel Segmentation Damage Masks",
        license="CC-BY-4.0",
        estimated_size_mb=8000.0,
        requires_approval=True,
        download_status="PENDING_APPROVAL",
        notes="International multimodal Optical+SAR training benchmark; requires storage/GPU approval (~8 GB).",
    ),
    "intl_floodnet_uav": DatasetCatalogEntry(
        dataset_id="intl_floodnet_uav",
        dataset_name="FloodNet High-Resolution UAV Post-Flood Dataset",
        original_source="BinaLab / UMBC FloodNet",
        official_url="https://github.com/BinaLab/FloodNet-Supervised_v1.0",
        dataset_category="flood_and_uav",
        disaster_type="flood",
        geographic_coverage="Texas/Louisiana Post-Hurricane Harvey (NOT Chennai-specific)",
        scope_tier="INTERNATIONAL_TRAINING",
        image_count=2343,
        image_resolution="4000x3000 UAV RGB",
        image_format="JPG / PNG Masks",
        annotation_format="Semantic Segmentation + VQA",
        license="Research / Academic Use",
        estimated_size_mb=6500.0,
        requires_approval=True,
        download_status="PENDING_APPROVAL",
        notes="International UAV flood segmentation training dataset; requires storage/GPU approval (~6.5 GB).",
    ),
    "intl_rescuenet_uav": DatasetCatalogEntry(
        dataset_id="intl_rescuenet_uav",
        dataset_name="RescueNet Post-Disaster UAV Semantic Segmentation Dataset",
        original_source="BinaLab / RescueNet",
        official_url="https://github.com/BinaLab/RescueNet",
        dataset_category="uav_disaster",
        disaster_type="hurricane_building_road_damage",
        geographic_coverage="USA Hurricane Michael (NOT Chennai-specific)",
        scope_tier="INTERNATIONAL_TRAINING",
        image_count=4494,
        image_resolution="4000x3000 UAV RGB",
        image_format="JPG / PNG Masks",
        annotation_format="11-Class Semantic Segmentation Masks",
        license="Research / Academic Use",
        estimated_size_mb=10000.0,
        requires_approval=True,
        download_status="PENDING_APPROVAL",
        notes="International UAV post-disaster training benchmark; requires storage/GPU approval (~10 GB).",
    ),
    "intl_rdd2022": DatasetCatalogEntry(
        dataset_id="intl_rdd2022",
        dataset_name="RDD2022 Multi-Country Road Damage Detection Dataset",
        original_source="Sekilab / RoadDamageDataset (incl. India subset)",
        official_url="https://github.com/sekilab/RoadDamageDataset",
        dataset_category="road_damage",
        disaster_type="road_structural_damage",
        geographic_coverage="Japan, India, Czech, Norway, USA, China (Training Benchmark)",
        scope_tier="OTHER_INDIA",
        image_count=47420,
        image_resolution="street_level_rgb",
        image_format="JPG",
        annotation_format="PASCAL VOC XML / YOLO Bounding Boxes (D00, D10, D20, D40)",
        license="CC-BY-4.0",
        estimated_size_mb=5500.0,
        requires_approval=True,
        download_status="PENDING_APPROVAL",
        notes="Includes an India road damage subset; requires storage/GPU approval (~5.5 GB).",
    ),
}


def list_catalog(scope_tier: GeographicScopeTier | None = None) -> list[DatasetCatalogEntry]:
    """Return catalogued datasets, optionally filtered by geographic scope tier."""
    entries = list(VERIFIED_SOURCE_CATALOG.values())
    if scope_tier is not None:
        entries = [e for e in entries if e.scope_tier == scope_tier]
    return entries
