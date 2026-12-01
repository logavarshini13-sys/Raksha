"""Phase 3 Dataset Management API routes (discovery, catalog, acquisition, metadata)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.core.security import AuthenticatedUser, UserRole, require_min_role
from disaster_ai.acquisition.downloaders.pipeline import DownloadApprovalRequiredError
from disaster_ai.acquisition.source_registry.catalog import GeographicScopeTier
from disaster_ai.services.dataset_service.service import DatasetService

router = APIRouter(prefix="/datasets", tags=["Dataset Management"])


class DatasetAcquireRequest(BaseModel):
    """Dataset download/acquisition request."""

    dataset_id: str = Field(min_length=1, max_length=128)
    approved_large_download: bool = False


class StorageEstimateRequest(BaseModel):
    """Estimate storage requirements prior to bulk acquisition."""

    dataset_ids: list[str] = Field(min_length=1)


@router.get("/catalog")
def get_dataset_catalog(
    scope_tier: GeographicScopeTier | None = Query(default=None),
) -> dict[str, Any]:
    """List verified dataset catalog entries with Chennai vs International separation."""
    items = DatasetService().get_catalog(scope_tier=scope_tier)
    return {"count": len(items), "datasets": items}


@router.get("/metadata/{dataset_id}")
def get_dataset_metadata(dataset_id: str) -> dict[str, Any]:
    """Retrieve provenance and download metadata for a specific dataset."""
    try:
        return DatasetService().get_dataset_metadata(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/storage-estimate")
def estimate_dataset_storage(payload: StorageEstimateRequest) -> dict[str, Any]:
    """Estimate download and extracted disk requirements prior to approval."""
    try:
        return DatasetService().estimate_storage(payload.dataset_ids)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/acquire")
def acquire_dataset(
    payload: DatasetAcquireRequest,
    _analyst: Annotated[AuthenticatedUser, Depends(require_min_role(UserRole.ANALYST))],
) -> dict[str, Any]:
    """Download, checksum, extract, and log a genuine dataset (enforces size approval gate)."""
    try:
        result = DatasetService().acquire_dataset(
            dataset_id=payload.dataset_id,
            approved=payload.approved_large_download,
        )
        return result.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DownloadApprovalRequiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "approval_required",
                "dataset_id": exc.dataset_id,
                "estimated_size_mb": exc.estimated_size_mb,
                "message": str(exc),
            },
        ) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Acquisition failed: {exc}",
        ) from exc


@router.get("/history")
def get_acquisition_history() -> dict[str, Any]:
    """Return recorded acquisition log entries."""
    history = DatasetService().pipeline.read_history()
    return {"count": len(history), "history": history}
