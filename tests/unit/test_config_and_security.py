"""Unit tests for configuration validation, password hashing, JWT, and Chennai region loader."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.core.config import Settings
from app.core.security import (
    UserRole,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.services.region_loader import (
    load_study_region,
    validate_point_in_screening_bbox,
)


def test_production_rejects_default_secret() -> None:
    with pytest.raises(ValueError, match="non-default SECRET_KEY"):
        Settings(
            app_env="production",
            secret_key="dev-only-change-before-production-minimum-32-chars",
            storage_backend="gcs",
            gcs_bucket_name="disaster-x-prod",
        )


def test_scrypt_password_hashing_and_verification() -> None:
    stored = hash_password("ChennaiFloods#2026")
    assert stored.startswith("scrypt$")
    assert verify_password("ChennaiFloods#2026", stored) is True
    assert verify_password("WrongPassword", stored) is False
    assert verify_password("ChennaiFloods#2026", "malformed") is False


def test_jwt_roundtrip_and_invalid_token() -> None:
    cfg = Settings(
        app_env="test",
        secret_key="unit-test-secret-key-minimum-32-characters",
    )
    token = create_access_token("analyst_chennai", UserRole.ANALYST, settings=cfg)
    payload = decode_access_token(token, settings=cfg)
    assert payload.sub == "analyst_chennai"
    assert payload.role == UserRole.ANALYST

    with pytest.raises(HTTPException) as exc_info:
        decode_access_token(token + "corrupt", settings=cfg)
    assert exc_info.value.status_code == 401


def test_chennai_region_loader_and_screening_bbox() -> None:
    region = load_study_region("chennai_gcc")
    assert region.city == "Chennai"
    assert region.state == "Tamil Nadu"
    assert region.crs_metric_epsg == 32644
    assert len(region.official_zones) == 15

    # Marina Beach / Central Chennai should be inside
    inside = validate_point_in_screening_bbox(region, 13.0827, 80.2707)
    assert inside.within_screening_bbox is True
    assert inside.authoritative_polygon_loaded is False

    # Bengaluru should be rejected outside Chennai screening bbox
    outside = validate_point_in_screening_bbox(region, 12.9716, 77.5946)
    assert outside.within_screening_bbox is False
