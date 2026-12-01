"""Modular FastAPI routes for Firebase and Google Cloud integrations."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.config import Settings, get_settings
from app.core.security import AuthenticatedUser, UserRole, require_min_role
from app.schemas.integrations import (
    DatasetSearchRequest,
    FirebaseRoleAssignRequest,
    FirebaseTokenVerifyRequest,
    FirestoreAssessmentSyncRequest,
    FirestoreDatasetSyncRequest,
    GEESearchRequest,
    GeminiEvidenceRequest,
    GeminiMetadataRequest,
    GoogleRouteRequest,
    IntegrationsStatusResponse,
    ServiceConfigState,
)
from app.services.integrations.dataset_search_service import DatasetDiscoveryService
from app.services.integrations.exceptions import ExternalServiceError, ServiceNotConfiguredError
from app.services.integrations.firebase_auth import FirebaseAuthService
from app.services.integrations.firebase_storage import FirebaseStorageService, StorageFolder
from app.services.integrations.firestore_service import FirestoreService
from app.services.integrations.gee_service import GoogleEarthEngineService
from app.services.integrations.gemini_service import GeminiService
from app.services.integrations.google_maps_service import GoogleMapsService

router = APIRouter(prefix="/integrations", tags=["Firebase & Google Integrations"])


def _handle_integration_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ServiceNotConfiguredError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "service_not_configured",
                "service": exc.service,
                "missing": exc.missing,
                "instructions": exc.instructions,
            },
        )
    if isinstance(exc, ExternalServiceError):
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"error": "external_service_error", "service": exc.service, "detail": exc.detail},
        )
    if isinstance(exc, ValueError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Integration error.")


@router.get("/status", response_model=IntegrationsStatusResponse)
def get_integrations_status(
    settings: Annotated[Settings, Depends(get_settings)],
) -> IntegrationsStatusResponse:
    """Report honest configuration readiness for Firebase and Google Cloud services."""
    fb_missing: list[str] = []
    if not settings.firebase_enabled:
        fb_missing.append("FIREBASE_ENABLED=true")
    if not settings.firebase_credentials_path:
        fb_missing.append("FIREBASE_CREDENTIALS_PATH")
    elif not Path(settings.firebase_credentials_path).is_file():
        fb_missing.append(f"file:{settings.firebase_credentials_path}")

    fb_storage_missing = list(fb_missing)
    if not settings.firebase_storage_bucket:
        fb_storage_missing.append("FIREBASE_STORAGE_BUCKET")

    gee_missing = [] if settings.gee_project_id else ["GEE_PROJECT_ID"]
    maps_missing = [] if settings.google_maps_api_key else ["GOOGLE_MAPS_API_KEY"]
    gemini_missing = (
        []
        if (settings.gemini_api_key or settings.vertex_ai_project_id)
        else ["GEMINI_API_KEY"]
    )

    return IntegrationsStatusResponse(
        firebase_auth_firestore=ServiceConfigState(
            service="Firebase Auth & Cloud Firestore",
            configured=len(fb_missing) == 0,
            missing_configuration=fb_missing,
            setup_note="Uses Firebase Admin SDK with service account JSON.",
        ),
        firebase_storage=ServiceConfigState(
            service="Firebase Cloud Storage",
            configured=len(fb_storage_missing) == 0,
            missing_configuration=fb_storage_missing,
            setup_note="Structured folders: uploads/disaster_images, satellite/chennai, reports.",
        ),
        google_earth_engine=ServiceConfigState(
            service="Google Earth Engine",
            configured=len(gee_missing) == 0,
            missing_configuration=gee_missing,
            setup_note="Sentinel-1 SAR & Sentinel-2 optical clipped to Chennai GCC.",
        ),
        google_maps_platform=ServiceConfigState(
            service="Google Maps Platform",
            configured=len(maps_missing) == 0,
            missing_configuration=maps_missing,
            setup_note="Server-side Geocoding & Routes API; key never exposed to React.",
        ),
        gemini_api=ServiceConfigState(
            service="Gemini API",
            configured=len(gemini_missing) == 0,
            missing_configuration=gemini_missing,
            setup_note="Grounded metadata & report interpretation via google-genai SDK.",
        ),
        dataset_discovery=ServiceConfigState(
            service="Dataset Discovery (Zenodo + Google Dataset Search Links)",
            configured=True,
            missing_configuration=[],
            setup_note="Queries live open registries and builds Google Dataset Search query URLs.",
        ),
    )


@router.post("/firebase/auth/verify")
def verify_firebase_id_token(
    payload: FirebaseTokenVerifyRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Verify a Firebase client ID token and optionally sync profile to Cloud Firestore."""
    try:
        identity = FirebaseAuthService(settings).verify_id_token(payload.id_token)
        profile_synced = False
        if payload.sync_profile:
            FirestoreService(settings).upsert_user_profile(
                identity.uid,
                {
                    "email": identity.email,
                    "email_verified": identity.email_verified,
                    "role": identity.role.value,
                },
            )
            profile_synced = True
        return {
            "uid": identity.uid,
            "email": identity.email,
            "email_verified": identity.email_verified,
            "role": identity.role.value,
            "firestore_profile_synced": profile_synced,
        }
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/firebase/auth/assign-role")
def assign_firebase_role(
    payload: FirebaseRoleAssignRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _admin: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ADMIN))],
) -> dict[str, str]:
    """Assign RBAC role claim to a Firebase user (ADMIN only)."""
    try:
        FirebaseAuthService(settings).set_user_role(payload.uid, payload.role)
        FirestoreService(settings).upsert_user_profile(payload.uid, {"role": payload.role.value})
        return {"uid": payload.uid, "role": payload.role.value, "status": "updated"}
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/firestore/datasets")
def sync_dataset_to_firestore(
    payload: FirestoreDatasetSyncRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Persist dataset metadata to Cloud Firestore."""
    try:
        return FirestoreService(settings).save_dataset_metadata(
            payload.dataset_id, payload.model_dump(exclude={"dataset_id"})
        )
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/firestore/assessments")
def sync_assessment_to_firestore(
    payload: FirestoreAssessmentSyncRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Persist disaster assessment summary to Cloud Firestore."""
    try:
        return FirestoreService(settings).save_disaster_assessment(
            payload.assessment_id, payload.model_dump(exclude={"assessment_id"})
        )
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/storage/upload")
async def upload_to_firebase_storage(
    folder: Annotated[StorageFolder, Form()],
    scope_id: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_settings)],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Upload disaster image, satellite raster, or report to structured Firebase Storage."""
    try:
        data = await file.read()
        result = FirebaseStorageService(settings).upload_bytes(
            folder=folder,
            scope_id=scope_id,
            filename=file.filename or "upload.bin",
            data=data,
            content_type=file.content_type or "application/octet-stream",
        )
        return result
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/gee/chennai/search")
def search_gee_chennai(
    payload: GEESearchRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Query Sentinel-1 or Sentinel-2 imagery clipped to Chennai via Google Earth Engine."""
    try:
        return GoogleEarthEngineService(settings).search_chennai_imagery(
            sensor=payload.sensor,
            start_date=payload.start_date,
            end_date=payload.end_date,
            max_cloud_pct=payload.max_cloud_pct,
            limit=payload.limit,
        )
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.get("/maps/chennai-context")
def get_google_maps_chennai_context(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Return safe Chennai map viewport & boundary metadata (never exposes server API keys)."""
    return GoogleMapsService(settings).get_chennai_map_context()


@router.post("/maps/route")
def compute_chennai_road_route(
    payload: GoogleRouteRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _viewer: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.VIEWER))],
) -> dict[str, Any]:
    """Compute road-network route inside Chennai via Google Maps Routes API."""
    try:
        return GoogleMapsService(settings).compute_road_route(
            payload.origin_lat, payload.origin_lon, payload.dest_lat, payload.dest_lon
        )
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/gemini/interpret-metadata")
def gemini_interpret_metadata(
    payload: GeminiMetadataRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Use Gemini API to interpret dataset metadata without fabricating fields."""
    try:
        return GeminiService(settings).interpret_dataset_metadata(payload.metadata)
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/gemini/interpret-evidence")
def gemini_interpret_evidence(
    payload: GeminiEvidenceRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Use Gemini API to interpret verified disaster assessment evidence."""
    try:
        return GeminiService(settings).interpret_assessment_evidence(payload.evidence)
    except Exception as exc:
        raise _handle_integration_error(exc) from exc


@router.post("/datasets/discover")
def discover_disaster_datasets(
    payload: DatasetSearchRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    _viewer: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.VIEWER))],
) -> dict[str, Any]:
    """Discover real disaster datasets from open registries + Google Dataset Search URLs."""
    try:
        svc = DatasetDiscoveryService(settings)
        if payload.include_gemini_summary:
            return svc.discover_with_optional_gemini_summary(payload.query, limit=payload.limit)
        return svc.search_zenodo_disaster_datasets(payload.query, limit=payload.limit)
    except Exception as exc:
        raise _handle_integration_error(exc) from exc
