"""Study region endpoints enforcing Chennai geographic scope."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.core.security import AuthenticatedUser, UserRole, require_min_role
from app.schemas import (
    PointValidationRequest,
    PointValidationResponse,
    StudyRegionResponse,
)
from app.services.region_loader import (
    load_study_region,
    validate_point_in_screening_bbox,
)

router = APIRouter(prefix="/regions", tags=["Study Regions"])


@router.get("/active", response_model=StudyRegionResponse)
async def get_active_region(
    settings: Annotated[Settings, Depends(get_settings)],
) -> StudyRegionResponse:
    """Return active geographic study area metadata (Greater Chennai Corporation)."""
    try:
        return load_study_region(settings.active_region_code, settings.regions_config_dir)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active study region configuration not found.",
        ) from exc


@router.post("/validate-point", response_model=PointValidationResponse)
async def validate_coordinate_in_active_region(
    payload: PointValidationRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _user: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.VIEWER))],
) -> PointValidationResponse:
    """Check whether coordinates fall within the active study region boundary."""
    region = load_study_region(settings.active_region_code, settings.regions_config_dir)
    return validate_point_in_screening_bbox(region, payload.latitude, payload.longitude)
