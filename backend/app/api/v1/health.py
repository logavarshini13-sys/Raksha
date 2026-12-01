"""Health and dependency diagnostic endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from importlib.util import find_spec
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas import DependenciesHealthResponse, DependencyStatus, HealthResponse

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", response_model=HealthResponse)
def get_health(
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
) -> HealthResponse:
    """Report live API and database liveness."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        active_region_code=settings.active_region_code,
        timestamp=datetime.now(UTC),
    )


@router.get("/dependencies", response_model=DependenciesHealthResponse)
def get_dependencies_health(
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
) -> DependenciesHealthResponse:
    """Report honest configuration and capability status of external & hardware dependencies."""
    try:
        db.execute(text("SELECT 1"))
        db_status = DependencyStatus(
            name="database",
            configured=True,
            status="connected",
            detail=f"Connected ({settings.database_url.split(':', 1)[0]})",
        )
    except Exception as exc:
        db_status = DependencyStatus(
            name="database",
            configured=True,
            status="error",
            detail=f"Database unreachable: {type(exc).__name__}",
        )

    gemini_configured = bool(settings.gemini_api_key or settings.vertex_ai_project_id)
    gee_configured = bool(settings.gee_project_id)
    bhuvan_configured = bool(settings.bhuvan_base_url)
    ndem_configured = bool(settings.ndem_enabled and settings.ndem_username)

    torch_installed = find_spec("torch") is not None
    onnx_installed = find_spec("onnxruntime") is not None

    return DependenciesHealthResponse(
        database=db_status,
        gemini_llm=DependencyStatus(
            name="gemini_llm",
            configured=gemini_configured,
            status="configured" if gemini_configured else "unconfigured",
            detail="API/Vertex credentials detected"
            if gemini_configured
            else "Requires GEMINI_API_KEY or VERTEX_AI_PROJECT_ID",
        ),
        google_earth_engine=DependencyStatus(
            name="google_earth_engine",
            configured=gee_configured,
            status="configured" if gee_configured else "unconfigured",
            detail="GEE project configured"
            if gee_configured
            else "Requires GEE_PROJECT_ID and service account/auth",
        ),
        isro_bhuvan=DependencyStatus(
            name="isro_bhuvan",
            configured=bhuvan_configured,
            status="endpoint_configured",
            detail=f"OGC base URL: {settings.bhuvan_base_url}",
        ),
        isro_ndem=DependencyStatus(
            name="isro_ndem",
            configured=ndem_configured,
            status="authorised" if ndem_configured else "authorization_required",
            detail="Authorised NDEM credentials active"
            if ndem_configured
            else "Restricted NRSC portal; disabled until authorised credentials are provided",
        ),
        compute_profile=DependencyStatus(
            name="compute_profile",
            configured=True,
            status=settings.inference_profile,
            detail=f"torch_installed={torch_installed}, onnxruntime_installed={onnx_installed}",
        ),
    )
