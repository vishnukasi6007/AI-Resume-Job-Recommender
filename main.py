"""FastAPI Application Entrypoint.

AI-Powered Resume Screening and Job Recommendation System.
"""

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.endpoints.health import router as health_router
from backend.app.api.router import api_router
from backend.app.core.parser import (
    CorruptDocumentError,
    DocumentParsingError,
    EmptyDocumentError,
    UnsupportedFileFormatError,
)

app = FastAPI(
    title="AI Resume Screening & Job Recommendation System",
    description=(
        "Production-grade, placement-level AI/ML API for document parsing, "
        "information and skill extraction, explainable ATS matching, and "
        "career job role recommendations."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ==============================================================================
# CORS Configuration (Configured for standard Vite / React dev servers)
# ==============================================================================
origins = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "*",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Exception Handlers
# ==============================================================================
@app.exception_handler(UnsupportedFileFormatError)
async def unsupported_format_handler(request: Request, exc: UnsupportedFileFormatError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc), "error_type": "UnsupportedFileFormat"},
    )


@app.exception_handler(EmptyDocumentError)
async def empty_doc_handler(request: Request, exc: EmptyDocumentError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc), "error_type": "EmptyDocument"},
    )


@app.exception_handler(CorruptDocumentError)
async def corrupt_doc_handler(request: Request, exc: CorruptDocumentError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc), "error_type": "CorruptDocument"},
    )


@app.exception_handler(DocumentParsingError)
async def parsing_error_handler(request: Request, exc: DocumentParsingError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": str(exc), "error_type": "DocumentParsingError"},
    )


# ==============================================================================
# Routes Mount
# ==============================================================================

# Health check available directly at root (/health) and under /api/v1 (/api/v1/health)
app.include_router(health_router, tags=["Health"])

# Mount versioned API router
app.include_router(api_router, prefix="/api/v1")


@app.get("/", tags=["Root"], summary="API Root Overview")
def root():
    """Welcome endpoint providing quick links to interactive documentation."""
    return {
        "message": "Welcome to the AI-Powered Resume Screening & Job Recommendation API",
        "docs_url": "/docs",
        "redoc_url": "/redoc",
        "health_check": "/health",
        "api_v1_prefix": "/api/v1",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)
