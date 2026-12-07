"""API v1 master router aggregating all feature endpoints."""

from fastapi import APIRouter

from backend.app.api.endpoints.health import router as health_router
from backend.app.api.endpoints.matching import router as matching_router
from backend.app.api.endpoints.recommend import router as recommend_router
from backend.app.api.endpoints.resumes import router as resumes_router

api_router = APIRouter()

api_router.include_router(health_router)
api_router.include_router(resumes_router)
api_router.include_router(matching_router)
api_router.include_router(recommend_router)
