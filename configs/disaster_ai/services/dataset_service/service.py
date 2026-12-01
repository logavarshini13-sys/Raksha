"""Dataset service facade bridging acquisition, SQLite catalog, and Firestore metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from disaster_ai.acquisition.downloaders.pipeline import (
    DatasetAcquisitionPipeline,
    DownloadApprovalRequiredError,
)
from disaster_ai.acquisition.source_registry.catalog import (
    VERIFIED_SOURCE_CATALOG,
    DatasetCatalogEntry,
    GeographicScopeTier,
    list_catalog,
)


class DatasetService:
    """Orchestrates dataset cataloguing, size-approval estimation, and acquisition."""

    def __init__(self, pipeline: DatasetAcquisitionPipeline | None = None) -> None:
        self.pipeline = pipeline or DatasetAcquisitionPipeline()

    def get_catalog(self, scope_tier: GeographicScopeTier | None = None) -> list[dict[str, Any]]:
        """Return catalogued sources merged with actual local download status if present."""
        history = {item["dataset_id"]: item for item in self.pipeline.read_history()}
        entries: list[dict[str, Any]] = []
        for entry in list_catalog(scope_tier=scope_tier):
            merged = entry.model_dump()
            if entry.dataset_id in history:
                latest = history[entry.dataset_id]
                merged["download_date"] = latest.get("download_date")
                merged["download_status"] = latest.get("download_status", merged["download_status"])
                merged["local_path"] = latest.get("local_path")
                merged["sha256"] = latest.get("sha256")
            entries.append(merged)
        return entries

    def get_dataset_metadata(self, dataset_id: str) -> dict[str, Any]:
        """Return metadata for a specific dataset_id."""
        for item in self.get_catalog():
            if item["dataset_id"] == dataset_id:
                return item
        raise KeyError(f"Unknown dataset_id: {dataset_id}")

    def acquire_dataset(
        self,
        dataset_id: str,
        approved: bool = False,
    ) -> DatasetCatalogEntry:
        """Acquire a catalogued HTTP dataset (enforcing size-approval gate)."""
        if dataset_id == "chennai_osm_infrastructure":
            query = (
                "[out:json][timeout:15];("
                'node["amenity"="hospital"](12.95,80.18,13.15,80.31);'
                'node["amenity"~"shelter|social_facility"](12.95,80.18,13.15,80.31);'
                ");out;"
            )
            return self.pipeline.acquire_overpass_geojson(
                dataset_id="chennai_osm_infrastructure",
                overpass_query=query,
                output_filename="chennai_osm_infrastructure.json",
            )
        return self.pipeline.acquire_http_dataset(dataset_id=dataset_id, approved=approved)

    def estimate_storage(self, dataset_ids: list[str]) -> dict[str, Any]:
        return self.pipeline.estimate_storage_requirements(dataset_ids)
