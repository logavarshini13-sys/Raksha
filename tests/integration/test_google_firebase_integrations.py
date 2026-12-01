"""Integration tests for Firebase and Google Cloud modular services & endpoints."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
from httpx import AsyncClient

from app.core.config import Settings
from app.services.integrations.dataset_search_service import DatasetDiscoveryService
from app.services.integrations.exceptions import ServiceNotConfiguredError
from app.services.integrations.firebase_storage import FirebaseStorageService
from app.services.integrations.gemini_service import GeminiService
from app.services.integrations.google_maps_service import GoogleMapsService


def test_firebase_storage_structured_folders_and_sanitization() -> None:
    svc = FirebaseStorageService(Settings(app_env="test"))
    assert (
        svc.build_object_path("disaster_images", "event_2023", "../../flood photo.jpg")
        == "uploads/disaster_images/event_2023/flood_photo.jpg"
    )
    assert (
        svc.build_object_path("satellite_imagery", "scene_01", "chennai_s1.tif")
        == "satellite/chennai/scene_01/chennai_s1.tif"
    )
    assert (
        svc.build_object_path("reports", "event_2023", "situation_report.pdf")
        == "reports/event_2023/situation_report.pdf"
    )

    with pytest.raises(ValueError, match="not permitted"):
        svc.build_object_path("disaster_images", "event_2023", "payload.exe")


def test_gemini_rejects_empty_evidence_and_missing_key() -> None:
    svc = GeminiService(Settings(app_env="test", gemini_api_key="", vertex_ai_project_id=""))
    with pytest.raises(ValueError, match="Supporting evidence is required"):
        svc.interpret_assessment_evidence({})

    with pytest.raises(ServiceNotConfiguredError, match="GEMINI_API_KEY"):
        svc.interpret_dataset_metadata({"name": "Chennai Flood Archive"})


def test_google_maps_rejects_out_of_bounds_chennai_route() -> None:
    svc = GoogleMapsService(Settings(app_env="test", google_maps_api_key="dummy-test-key"))
    with pytest.raises(ValueError, match="outside active Chennai region"):
        svc.compute_road_route(12.9716, 77.5946, 13.0827, 80.2707)


def test_dataset_discovery_builds_google_url_and_parses_registry() -> None:
    svc = DatasetDiscoveryService(Settings(app_env="test"))
    url = svc.build_google_dataset_search_url("Chennai flood SAR imagery")
    assert "datasetsearch.research.google.com/search?query=Chennai+flood+SAR+imagery" in url

    fake_zenodo_payload = {
        "hits": {
            "total": 1,
            "hits": [
                {
                    "id": "12345",
                    "doi": "10.5281/zenodo.12345",
                    "links": {"self_html": "https://zenodo.org/records/12345"},
                    "metadata": {
                        "title": "BRIGHT Multimodal Building Damage Dataset",
                        "license": {"id": "cc-by-4.0"},
                        "publication_date": "2025-01-15",
                    },
                    "files": [{"size": 10485760}],
                }
            ],
        }
    }
    mock_resp = MagicMock()
    mock_resp.json.return_value = fake_zenodo_payload
    mock_resp.raise_for_status.return_value = None

    with patch.object(httpx.Client, "get", return_value=mock_resp):
        result = svc.search_zenodo_disaster_datasets("BRIGHT building damage", limit=5)

    assert result["total_hits"] == 1
    assert result["datasets"][0]["title"] == "BRIGHT Multimodal Building Damage Dataset"
    assert result["datasets"][0]["total_size_mb"] == 10.0


async def test_integrations_status_and_unconfigured_endpoints(api_client: AsyncClient) -> None:
    status_resp = await api_client.get("/api/v1/integrations/status")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["firebase_auth_firestore"]["configured"] is False
    assert status_body["google_earth_engine"]["configured"] is False
    assert status_body["google_maps_platform"]["configured"] is False
    assert status_body["gemini_api"]["configured"] is False
    assert status_body["dataset_discovery"]["configured"] is True

    maps_ctx = await api_client.get("/api/v1/integrations/maps/chennai-context")
    assert maps_ctx.status_code == 200
    assert maps_ctx.json()["region_code"] == "chennai_gcc"
    assert len(maps_ctx.json()["zones"]) == 15
    assert "api_key" not in maps_ctx.text.lower()

    # Verify Firebase token endpoint returns explicit 503 when unconfigured (no fake pass)
    fb_resp = await api_client.post(
        "/api/v1/integrations/firebase/auth/verify",
        json={"id_token": "x" * 30, "sync_profile": True},
    )
    assert fb_resp.status_code == 503
    assert fb_resp.json()["detail"]["error"] == "service_not_configured"


async def test_integrations_rbac_and_503_guards(api_client: AsyncClient) -> None:
    # Register an ANALYST and a VIEWER
    await api_client.post(
        "/api/v1/auth/register",
        json={"username": "int_viewer", "password": "ViewerStrongPass!1", "role": "VIEWER"},
    )
    await api_client.post(
        "/api/v1/auth/register",
        json={"username": "int_analyst", "password": "AnalystStrongPass!1", "role": "ANALYST"},
    )

    viewer_token = (
        await api_client.post(
            "/api/v1/auth/login",
            data={"username": "int_viewer", "password": "ViewerStrongPass!1"},
        )
    ).json()["access_token"]
    analyst_token = (
        await api_client.post(
            "/api/v1/auth/login",
            data={"username": "int_analyst", "password": "AnalystStrongPass!1"},
        )
    ).json()["access_token"]

    # VIEWER cannot invoke ANALYST GEE search
    forbidden = await api_client.post(
        "/api/v1/integrations/gee/chennai/search",
        headers={"Authorization": f"Bearer {viewer_token}"},
        json={"sensor": "sentinel-1", "start_date": "2023-12-01", "end_date": "2023-12-10"},
    )
    assert forbidden.status_code == 403

    # ANALYST receives honest 503 when GEE_PROJECT_ID is missing
    gee_unconfigured = await api_client.post(
        "/api/v1/integrations/gee/chennai/search",
        headers={"Authorization": f"Bearer {analyst_token}"},
        json={"sensor": "sentinel-1", "start_date": "2023-12-01", "end_date": "2023-12-10"},
    )
    assert gee_unconfigured.status_code == 503
    assert gee_unconfigured.json()["detail"]["service"] == "Google Earth Engine"
    assert "GEE_PROJECT_ID" in gee_unconfigured.json()["detail"]["missing"]

    # ANALYST receives honest 503 when GEMINI_API_KEY is missing
    gemini_unconfigured = await api_client.post(
        "/api/v1/integrations/gemini/interpret-metadata",
        headers={"Authorization": f"Bearer {analyst_token}"},
        json={"metadata": {"name": "Chennai Flood Map"}},
    )
    assert gemini_unconfigured.status_code == 503
    assert gemini_unconfigured.json()["detail"]["service"] == "Gemini API"
