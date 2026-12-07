"""Resume parsing and extraction API endpoints."""

from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.app.core.extractor import extract_profile_from_document
from backend.app.core.parser import (
    CorruptDocumentError,
    DocumentParsingError,
    EmptyDocumentError,
    UnsupportedFileFormatError,
    parse_document,
)
from backend.app.schemas.api import ResumeUploadResponse
from backend.app.schemas.document import DocumentParseResult

router = APIRouter(prefix="/resumes", tags=["Resumes"])

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload, parse, and extract structured information from a resume",
)
async def upload_resume(file: UploadFile = File(...)) -> ResumeUploadResponse:
    """Accepts a PDF or DOCX resume, parses layout-aware text, and extracts

    candidate details, categorized skills, education, experience, and projects.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided in upload payload.",
        )

    file_ext = Path(file.filename).suffix.lower()

    if file_ext == ".doc":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Legacy .doc format is not supported. Please upload a modern .pdf or .docx file.",
        )

    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Only .pdf and .docx files are accepted.",
        )

    # Read binary contents
    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file stream: {exc}",
        ) from exc

    if not contents or len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty. Please provide a valid resume with readable text.",
        )

    # Parse document and extract profile
    try:
        doc_result = parse_document(file_source=contents, file_name=file.filename)
        profile = extract_profile_from_document(doc_result)
    except UnsupportedFileFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except EmptyDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except CorruptDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DocumentParsingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Document parsing error: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error while processing resume: {exc}",
        ) from exc

    return ResumeUploadResponse(
        file_name=doc_result.file_name,
        file_type=doc_result.file_type,
        page_count=doc_result.page_count,
        char_count=doc_result.char_count,
        word_count=doc_result.word_count,
        cleaned_text=doc_result.cleaned_text,
        sections=doc_result.sections,
        profile=profile,
        metadata=doc_result.metadata,
    )


@router.post(
    "/parse",
    response_model=DocumentParseResult,
    status_code=status.HTTP_200_OK,
    summary="Parse raw document text without full entity extraction",
)
async def parse_resume_only(file: UploadFile = File(...)) -> DocumentParseResult:
    """Parses text and sections from PDF/DOCX without running information extraction."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided in upload payload.",
        )

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Only .pdf and .docx files are accepted.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    try:
        return parse_document(file_source=contents, file_name=file.filename)
    except (EmptyDocumentError, UnsupportedFileFormatError, CorruptDocumentError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
