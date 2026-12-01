"""API integration tests for health, dependencies, auth/RBAC, security headers, and Chennai region."""

from __future__ import annotations

from httpx import AsyncClient


async def test_health_and_security_headers(api_client: AsyncClient) -> None:
    resp = await api_client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["active_region_code"] == "chennai_gcc"
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"


async def test_dependencies_health_honest_reporting(api_client: AsyncClient) -> None:
    resp = await api_client.get("/api/v1/health/dependencies")
    assert resp.status_code == 200
    data = resp.json()
    assert data["database"]["status"] == "connected"
    assert data["isro_ndem"]["status"] == "authorization_required"


async def test_auth_flow_and_protected_chennai_point_validation(api_client: AsyncClient) -> None:
    # Protected endpoint rejects unauthenticated requests
    unauth = await api_client.post(
        "/api/v1/regions/validate-point",
        json={"latitude": 13.0827, "longitude": 80.2707},
    )
    assert unauth.status_code == 401

    # Register and log in as a VIEWER
    reg = await api_client.post(
        "/api/v1/auth/register",
        json={
            "username": "chennai_viewer_1",
            "password": "StrongTestPassword!99",
            "role": "VIEWER",
        },
    )
    assert reg.status_code == 201

    login = await api_client.post(
        "/api/v1/auth/login",
        data={"username": "chennai_viewer_1", "password": "StrongTestPassword!99"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    me = await api_client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["role"] == "VIEWER"

    active_region = await api_client.get("/api/v1/regions/active")
    assert active_region.status_code == 200
    assert active_region.json()["code"] == "chennai_gcc"
    assert len(active_region.json()["official_zones"]) == 15

    # Validate Chennai point vs outside point
    chennai_pt = await api_client.post(
        "/api/v1/regions/validate-point",
        headers=headers,
        json={"latitude": 13.0067, "longitude": 80.2565},  # Adyar
    )
    assert chennai_pt.status_code == 200
    assert chennai_pt.json()["within_screening_bbox"] is True

    outside_pt = await api_client.post(
        "/api/v1/regions/validate-point",
        headers=headers,
        json={"latitude": 19.0760, "longitude": 72.8777},  # Mumbai
    )
    assert outside_pt.status_code == 200
    assert outside_pt.json()["within_screening_bbox"] is False
