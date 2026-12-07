"""Job Role Recommendation API endpoints."""

from typing import List
from fastapi import APIRouter, HTTPException, status

from backend.app.core.extractor import extract_profile_from_document
from backend.app.core.recommender import get_job_recommender
from backend.app.schemas.api import RecommendRequest
from backend.app.schemas.document import DocumentParseResult
from backend.app.schemas.recommendation import JobRoleDefinition, RecommendationResult

router = APIRouter(tags=["Recommendations"])


@router.post(
    "/recommend",
    response_model=RecommendationResult,
    status_code=status.HTTP_200_OK,
    summary="Recommend suitable job roles based on candidate resume profile",
)
def recommend_job_roles(payload: RecommendRequest) -> RecommendationResult:
    """Analyzes candidate skills, projects, and experience against the benchmark

    job role catalog and returns ranked recommendations with fit scores and reasoning.
    """
    recommender = get_job_recommender()

    # Determine profile
    profile = payload.profile
    if profile is None:
        if not payload.resume_text or not payload.resume_text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Either 'profile' (structured profile) or 'resume_text' must be provided.",
            )
        # Construct ad-hoc document result and extract profile
        doc = DocumentParseResult(
            file_name="resume_input",
            file_type="text",
            raw_text=payload.resume_text,
            cleaned_text=payload.resume_text,
            char_count=len(payload.resume_text),
            word_count=len(payload.resume_text.split()),
        )
        profile = extract_profile_from_document(doc)

    try:
        return recommender.recommend_roles(
            profile=profile,
            top_k=payload.top_k,
            min_score_threshold=payload.min_score_threshold,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating job recommendations: {exc}",
        ) from exc


@router.get(
    "/roles",
    response_model=List[JobRoleDefinition],
    status_code=status.HTTP_200_OK,
    summary="List all benchmark job roles available in the catalog",
)
def get_all_job_roles() -> List[JobRoleDefinition]:
    """Returns the catalog of target IT/software job roles configured in the system."""
    recommender = get_job_recommender()
    return recommender.roles
