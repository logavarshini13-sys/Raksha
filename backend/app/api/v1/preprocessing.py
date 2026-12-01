"""Phase 3 Data Engineering, Chennai Boundary Audit, and ISRO NavIC/GNSS Preprocessing APIs."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.core.security import AuthenticatedUser, UserRole, require_min_role
from disaster_ai.services.preprocessing_service.service import PreprocessingService

router = APIRouter(prefix="/preprocessing", tags=["Data Engineering & NavIC"])


class GeospatialAuditRequest(BaseModel):
    """Trigger Chennai boundary & infrastructure audit."""

    zone: str | None = None
    ward: str | None = None


class NavICParseRequest(BaseModel):
    """Parse raw NMEA-0183 receiver log distinguishing NavIC from GPS fallback."""

    nmea_log: str = Field(min_length=6)
    reference_date: str = Field(default="2026-01-01", pattern=r"^\d{4}-\d{2}-\d{2}$")


class RinexInspectRequest(BaseModel):
    """Inspect RINEX header for IRNSS/NavIC ('I') constellation."""

    rinex_header: str = Field(min_length=10)


@router.post("/chennai-audit")
def run_chennai_geospatial_audit(
    payload: GeospatialAuditRequest,
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Audit loaded Chennai GCC polygons, wards, and OSM coverage."""
    return PreprocessingService().run_chennai_geospatial_audit(
        zone=payload.zone, ward=payload.ward
    )


@router.get("/reports/{job_id}")
def get_preprocessing_report(job_id: str) -> dict[str, Any]:
    """Retrieve a saved preprocessing report by job ID."""
    try:
        return PreprocessingService().get_report(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/navic/parse-nmea")
def parse_navic_nmea_log(
    payload: NavICParseRequest,
    _viewer: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.VIEWER))],
) -> dict[str, Any]:
    """Parse NMEA-0183 log and explicitly separate ISRO NavIC fixes from GPS fallback."""
    return PreprocessingService().parse_navic_nmea(
        payload.nmea_log, reference_date=payload.reference_date
    )


@router.post("/navic/inspect-rinex")
def inspect_rinex_navic(
    payload: RinexInspectRequest,
    _viewer: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.VIEWER))],
) -> dict[str, object]:
    """Inspect RINEX 3.x+ header for NavIC ('I') constellation observables."""
    return PreprocessingService().inspect_rinex(payload.rinex_header)
