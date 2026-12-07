"""Resume and Document Parsing Module.

Handles robust text extraction from PDF and DOCX files,
layout-aware sanitization, Unicode normalization, and metadata recovery.
"""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import docx
import pdfplumber

from backend.app.schemas.document import DocumentParseResult, TextCleaningOptions


# ==============================================================================
# Custom Exceptions for Granular Error Handling
# ==============================================================================

class DocumentParsingError(Exception):
    """Base exception for all document parsing errors."""
    pass


class UnsupportedFileFormatError(DocumentParsingError):
    """Raised when an uploaded document is not a supported format (PDF or DOCX)."""
    pass


class CorruptDocumentError(DocumentParsingError):
    """Raised when a file cannot be opened or decoded due to corruption."""
    pass


class EmptyDocumentError(DocumentParsingError):
    """Raised when an uploaded document contains no extractable text (e.g., scanned image PDF)."""
    pass


# ==============================================================================
# Text Cleaning & Normalization Pipeline
# ==============================================================================

# Common bullet and separator symbols found in resumes
_BULLET_SYMBOLS = r"[\u2022\u2023\u25E6\u2043\u2219\u25AA\u25AB\u25B6\u25CF\u25CB\u2713\u2714\u2605\u2726\u25C6\u25C7]"
# Leading bullet at the start of a line (*, -, +, or Unicode glyphs)
_LINE_BULLET_PATTERN = re.compile(rf"(?:^|\n)\s*(?:{_BULLET_SYMBOLS}|[*–—])\s*")
# Inline bullet glyphs used as mid-sentence delimiters
_INLINE_BULLET_PATTERN = re.compile(rf"\s*{_BULLET_SYMBOLS}\s*")
# Excessive spaces (not newlines)
_MULTI_SPACE_PATTERN = re.compile(r"[ \t]+")
# More than two consecutive newlines
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")


def clean_extracted_text(
    raw_text: str,
    options: Optional[TextCleaningOptions] = None,
) -> str:
    """Sanitizes raw document text into clean, normalized text suitable for NLP.

    Steps:
    1. Unicode normalization (NFKC decomposes ligatures like 'fi' -> 'f' + 'i').
    2. Replace common decorative bullets with standard dashes or clean spacing.
    3. Remove non-printable / control characters (retaining newlines & tabs).
    4. Collapse horizontal whitespace runs while keeping paragraph breaks.
    5. Clean up leading/trailing empty lines.

    Args:
        raw_text: Raw string extracted from document.
        options: Optional configuration for cleaning toggles.

    Returns:
        Cleaned, normalized string.
    """
    if not raw_text:
        return ""

    opts = options or TextCleaningOptions()
    text = raw_text

    # 1. Unicode Normalization (NFKC form converts ligatures and special glyphs to standard chars)
    if opts.normalize_unicode:
        text = unicodedata.normalize("NFKC", text)

    # 2. Bullet point normalization
    if opts.replace_bullets:
        text = _LINE_BULLET_PATTERN.sub("\n- ", text)
        text = _INLINE_BULLET_PATTERN.sub(" | ", text)

    # 3. Replace non-breaking spaces and irregular whitespace characters
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")

    # 4. Remove control characters except standard whitespace (\n, \r, \t)
    text = "".join(ch for ch in text if ch.isprintable() or ch in ("\n", "\r", "\t"))

    # 5. Standardize carriage returns to standard newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 6. Normalize per-line horizontal whitespace
    lines = [_MULTI_SPACE_PATTERN.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # 7. Collapse excessive consecutive blank lines (> 2 newlines -> 2 newlines)
    if opts.preserve_newlines:
        text = _MULTI_NEWLINE_PATTERN.sub("\n\n", text)
    else:
        text = _MULTI_SPACE_PATTERN.sub(" ", text)

    return text.strip()


# ==============================================================================
# PDF Parser
# ==============================================================================

def extract_text_from_pdf(
    file_source: Union[str, Path, BinaryIO, bytes],
) -> Tuple[str, int, Dict[str, Any]]:
    """Extracts raw text and metadata from a PDF file.

    Uses layout-aware extraction to preserve section headers and paragraph structure.

    Args:
        file_source: File path, open binary stream, or bytes buffer.

    Returns:
        Tuple of (raw_text, page_count, metadata_dict).

    Raises:
        CorruptDocumentError: If PDF structure is invalid or password protected.
        EmptyDocumentError: If the PDF has no text layer (e.g., scanned image).
    """
    try:
        # Wrap bytes in BytesIO if needed
        if isinstance(file_source, bytes):
            stream = io.BytesIO(file_source)
        elif isinstance(file_source, (str, Path)):
            stream = str(file_source)
        else:
            stream = file_source

        extracted_pages: List[str] = []
        metadata: Dict[str, Any] = {}

        with pdfplumber.open(stream) as pdf:
            page_count = len(pdf.pages)
            if pdf.metadata:
                metadata = {
                    k: str(v)
                    for k, v in pdf.metadata.items()
                    if v is not None and not k.startswith("_")
                }

            for page_idx, page in enumerate(pdf.pages, start=1):
                # Extract text using tolerance settings suitable for columnar / resume layouts
                page_text = page.extract_text(
                    x_tolerance=2,
                    y_tolerance=3,
                    layout=False,
                )
                if page_text:
                    extracted_pages.append(page_text)

        full_raw_text = "\n\n".join(extracted_pages).strip()

        if not full_raw_text or len(full_raw_text) < 10:
            raise EmptyDocumentError(
                "PDF contains no extractable text. The file might be a scanned image or empty. "
                "Ensure the PDF was created with selectable text."
            )

        return full_raw_text, page_count, metadata

    except (EmptyDocumentError, UnsupportedFileFormatError):
        raise
    except Exception as exc:
        raise CorruptDocumentError(f"Failed to read PDF file: {exc}") from exc


# ==============================================================================
# DOCX Parser
# ==============================================================================

def extract_text_from_docx(
    file_source: Union[str, Path, BinaryIO, bytes],
) -> Tuple[str, int, Dict[str, Any]]:
    """Extracts raw text and metadata from a DOCX file.

    Extracts text from both standard paragraphs AND embedded tables to ensure
    skills, education, and side-by-side columns are not omitted.

    Args:
        file_source: File path, open binary stream, or bytes buffer.

    Returns:
        Tuple of (raw_text, estimated_page_count, metadata_dict).

    Raises:
        CorruptDocumentError: If DOCX file is invalid or corrupted.
        EmptyDocumentError: If DOCX contains no text.
    """
    try:
        if isinstance(file_source, bytes):
            stream = io.BytesIO(file_source)
        elif isinstance(file_source, (str, Path)):
            stream = str(file_source)
        else:
            stream = file_source

        doc = docx.Document(stream)
        text_blocks: List[str] = []

        # 1. Extract standard paragraphs
        for para in doc.paragraphs:
            content = para.text.strip()
            if content:
                text_blocks.append(content)

        # 2. Extract text inside tables (vital for resumes using multi-column table layouts)
        for table in doc.tables:
            for row in table.rows:
                # Deduplicate merged cells by reading distinct text entries in row
                cell_texts: List[str] = []
                for cell in row.cells:
                    cleaned_cell = cell.text.strip()
                    if cleaned_cell and (not cell_texts or cleaned_cell != cell_texts[-1]):
                        cell_texts.append(cleaned_cell)
                if cell_texts:
                    text_blocks.append(" | ".join(cell_texts))

        full_raw_text = "\n\n".join(text_blocks).strip()

        if not full_raw_text or len(full_raw_text) < 10:
            raise EmptyDocumentError(
                "DOCX document contains no readable text or is empty."
            )

        # Extract core document properties
        metadata: Dict[str, Any] = {}
        try:
            core_props = doc.core_properties
            for attr in ("author", "title", "subject", "created", "modified"):
                val = getattr(core_props, attr, None)
                if val is not None:
                    metadata[attr] = str(val)
        except Exception:
            pass  # Non-fatal if core properties can't be read

        # Estimate page count (~500 words per standard page)
        words = full_raw_text.split()
        estimated_pages = max(1, (len(words) // 500) + (1 if len(words) % 500 > 0 else 0))

        return full_raw_text, estimated_pages, metadata

    except (EmptyDocumentError, UnsupportedFileFormatError):
        raise
    except Exception as exc:
        raise CorruptDocumentError(f"Failed to read DOCX file: {exc}") from exc


# ==============================================================================
# Resume Semantic Section Segmenter
# ==============================================================================

SECTION_SYNONYMS: Dict[str, List[str]] = {
    "summary": ["summary", "professional summary", "career objective", "objective", "profile", "about me"],
    "skills": [
        "skills", "technical skills", "core competencies", "technologies",
        "tech stack", "skills & tools", "areas of expertise", "programming languages"
    ],
    "experience": [
        "experience", "work experience", "employment history", "professional experience",
        "internships", "work history", "career history"
    ],
    "education": [
        "education", "academic background", "academics", "qualifications",
        "education & certifications", "academic qualifications"
    ],
    "projects": ["projects", "personal projects", "academic projects", "key projects", "notable projects"],
    "certifications": ["certifications", "licenses & certifications", "certificates", "courses", "training"],
}


def extract_sections(text: str) -> Dict[str, str]:
    """Splits cleaned resume text into common semantic sections.

    Identifies standard resume headers (e.g., 'EDUCATION', 'WORK EXPERIENCE',
    'TECHNICAL SKILLS') and segments text content under each category.

    Args:
        text: Normalized cleaned resume text.

    Returns:
        Dictionary mapping section names (e.g. 'skills', 'experience') to text blocks.
    """
    if not text:
        return {}

    # Build reverse lookup: lowercase phrase -> canonical section key
    lookup: Dict[str, str] = {}
    for section_name, synonyms in SECTION_SYNONYMS.items():
        for syn in synonyms:
            lookup[syn] = section_name

    lines = text.split("\n")
    sections: Dict[str, List[str]] = {}
    current_section = "header"

    # Regex to identify likely section header lines: short line (1 to 4 words), no terminal punctuation except colon
    header_regex = re.compile(r"^[\s#*–—]*([A-Za-z0-9\s&,/]+?)[:\s]*$")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        match = header_regex.match(stripped)
        matched_section = None
        if match and len(stripped.split()) <= 4:
            clean_header = match.group(1).strip().lower()
            if clean_header in lookup:
                matched_section = lookup[clean_header]

        if matched_section:
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            if current_section not in sections:
                sections[current_section] = []
            sections[current_section].append(stripped)

    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


# ==============================================================================
# Unified Public Ingestion API
# ==============================================================================

def parse_document(
    file_source: Union[str, Path, BinaryIO, bytes],
    file_name: Optional[str] = None,
    cleaning_options: Optional[TextCleaningOptions] = None,
) -> DocumentParseResult:
    """Main entry point to parse a resume document (PDF or DOCX).

    Args:
        file_source: File path, open binary stream, or bytes buffer.
        file_name: Optional file name (used to resolve extension if file_source is a stream).
        cleaning_options: Optional custom text cleaning options.

    Returns:
        DocumentParseResult with raw_text, cleaned_text, metrics, sections, and metadata.

    Raises:
        UnsupportedFileFormatError: If file extension is not .pdf or .docx.
        CorruptDocumentError: If document cannot be parsed.
        EmptyDocumentError: If no extractable text is present.
    """
    # Determine filename and extension
    resolved_name = "document"
    if file_name:
        resolved_name = file_name
    elif isinstance(file_source, (str, Path)):
        resolved_name = Path(file_source).name

    suffix = Path(resolved_name).suffix.lower()

    if suffix == ".pdf":
        raw_text, page_count, metadata = extract_text_from_pdf(file_source)
        doc_type = "pdf"
    elif suffix in (".docx", ".doc"):
        if suffix == ".doc":
            raise UnsupportedFileFormatError(
                "Legacy .doc format is not supported. Please convert to modern .docx or .pdf."
            )
        raw_text, page_count, metadata = extract_text_from_docx(file_source)
        doc_type = "docx"
    else:
        raise UnsupportedFileFormatError(
            f"Unsupported file format '{suffix}'. Only .pdf and .docx files are accepted."
        )

    # Clean and sanitize the extracted text
    cleaned = clean_extracted_text(raw_text, options=cleaning_options)
    sections = extract_sections(cleaned)
    words = cleaned.split()

    return DocumentParseResult(
        file_name=resolved_name,
        file_type=doc_type,
        raw_text=raw_text,
        cleaned_text=cleaned,
        sections=sections,
        page_count=page_count,
        char_count=len(cleaned),
        word_count=len(words),
        metadata=metadata,
    )

