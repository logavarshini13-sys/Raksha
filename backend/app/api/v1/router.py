"""API v1 router aggregation."""

from fastapi import APIRouter

from app.api.v1 import ai_models, auth, datasets, health, integrations, preprocessing, regions

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(regions.router)
api_router.include_router(integrations.router)
api_router.include_router(datasets.router)
api_router.include_router(preprocessing.router)
api_router.include_router(ai_models.router)
