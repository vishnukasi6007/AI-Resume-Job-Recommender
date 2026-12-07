"""Resume-Job Matching API endpoint."""

from fastapi import APIRouter, HTTPException, status

from backend.app.core.matcher import get_resume_job_matcher
from backend.app.schemas.api import MatchRequest
from backend.app.schemas.matching import JobMatchResult

router = APIRouter(tags=["Matching"])

@router.post(
    "/matching/match",
    response_model=JobMatchResult,
    status_code=status.HTTP_200_OK,
    summary="Screen and match a resume against a target job description",
)
@router.post(
    "/match",
    response_model=JobMatchResult,
    status_code=status.HTTP_200_OK,
    summary="Screen and match a resume against a target job description",
)
def match_resume_to_job(payload: MatchRequest) -> JobMatchResult:
    """Calculates multi-factor ATS match score, identifies matched and missing skills,

    evaluates experience/education fit, and returns explainable strengths and gaps.
    """
    matcher = get_resume_job_matcher()

    # Determine resume representation
    resume_source = payload.resume if payload.resume is not None else payload.resume_text
    if not resume_source:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either 'resume' (structured profile) or 'resume_text' (raw string) must be supplied.",
        )

    # Validate JD
    jd_source = payload.job_description
    if isinstance(jd_source, str) and not jd_source.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job description cannot be empty.",
        )

    try:
        return matcher.match(
            resume=resume_source,
            job_description=jd_source,
            weights_config=payload.weights,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error matching resume to job description: {exc}",
        ) from exc
