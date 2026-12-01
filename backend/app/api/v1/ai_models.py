"""Phase 3 AI/ML Model Inference and Real Evaluation API Routes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.security import AuthenticatedUser, UserRole, require_min_role
from disaster_ai.models.base import ModelNotTrainedError
from disaster_ai.services.model_inference_service.service import ModelInferenceService

router = APIRouter(prefix="/ai", tags=["AI/ML Disaster Models"])


def _handle_model_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ModelNotTrainedError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "model_not_trained",
                "model": exc.model_name,
                "message": str(exc),
            },
        )
    if isinstance(exc, ValueError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference error.")


@router.post("/flood-detect")
async def infer_flood_extent(
    file: Annotated[UploadFile, File()],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Run trained flood segmentation model on uploaded image/raster."""
    try:
        data = await file.read()
        return ModelInferenceService().predict_flood(data)
    except Exception as exc:
        raise _handle_model_error(exc) from exc


@router.post("/building-damage")
async def infer_building_damage(
    pre_image: Annotated[UploadFile, File()],
    post_image: Annotated[UploadFile, File()],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Run trained pre/post Siamese building damage classifier."""
    try:
        pre_bytes = await pre_image.read()
        post_bytes = await post_image.read()
        return ModelInferenceService().predict_building_damage(pre_bytes, post_bytes)
    except Exception as exc:
        raise _handle_model_error(exc) from exc


@router.post("/road-damage")
async def infer_road_damage(
    file: Annotated[UploadFile, File()],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Run trained road damage detector on UAV/street-level road image."""
    try:
        data = await file.read()
        return ModelInferenceService().predict_road_damage(data)
    except Exception as exc:
        raise _handle_model_error(exc) from exc


@router.post("/classify-image")
async def classify_disaster_image(
    file: Annotated[UploadFile, File()],
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Run trained disaster scene image classifier."""
    try:
        data = await file.read()
        return ModelInferenceService().classify_scene(data)
    except Exception as exc:
        raise _handle_model_error(exc) from exc


@router.get("/evaluations")
def list_model_evaluations() -> dict[str, Any]:
    """Return real persisted evaluation metrics (empty list until models are trained & evaluated)."""
    evals = ModelInferenceService().list_evaluations()
    return {"count": len(evals), "evaluations": evals}
