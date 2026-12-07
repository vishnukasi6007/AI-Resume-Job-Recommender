"""Health check endpoint router."""

from fastapi import APIRouter
from backend.app.schemas.api import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service Health Check")
def health_check() -> HealthResponse:
    """Returns operational status and version of the API."""
    return HealthResponse(
        status="healthy",
        service="AI Resume Screening & Job Recommendation API",
        version="1.0.0",
    )
