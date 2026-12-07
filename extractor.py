"""Resume Information Extraction Module.

Extracts structured information from parsed resume text, including:
- Candidate Name
- Contact Information (Email, Phone, Professional Links)
- Categorized Technical and Soft Skills
- Education Details (Degree, Institution, Year, GPA/Grade)
- Work Experience & Internships (Title, Company, Duration, Responsibilities)
- Total Professional Experience Estimation
- Academic & Personal Projects (Title, Description, Auto-tagged Tech Stack)
- Certifications & Licenses
- Professional Summary / Objective
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.core.skill_matcher import SkillMatcher, get_skill_matcher
from backend.app.schemas.document import DocumentParseResult
from backend.app.schemas.profile import (
    CategorizedSkills,
    EducationItem,
    ExperienceItem,
    ExtractedResumeProfile,
    ProjectItem,
)


# ==============================================================================
# Regular Expression Patterns
# ==============================================================================

# Contact patterns
_EMAIL_REGEX = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

_PHONE_REGEX = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}|\+?\d{1,3}[-.\s]?[6-9]\d{9}"
)

_LINK_REGEX = re.compile(
    r"(?:https?://(?:www\.)?|www\.)[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s,;()]*)?|"
    r"\b(?:github|linkedin|leetcode|kaggle|gitlab)\.com/[a-zA-Z0-9_-]+(?:/[^\s,;()]*)?",
    re.IGNORECASE,
)

# Degree patterns
_DEGREE_REGEX = re.compile(
    r"(?i)\b("
    r"b\.?tech(?:nology)?|b\.?e\.?|b\.?s\.?c?|bachelor(?:[\'s]|\s+of\s+)?(?:technology|science|engineering|arts|computer\s+applications)?|"
    r"m\.?tech(?:nology)?|m\.?e\.?|m\.?s\.?c?|master(?:[\'s]|\s+of\s+)?(?:technology|science|engineering|arts|computer\s+applications|business\s+administration)?|"
    r"ph\.?d|doctorate|diploma|bca|mca|mba|bba"
    r")\b"
)

_INSTITUTION_KEYWORDS = [
    "university", "college", "institute", "school", "academy", "polytechnic",
    "iit", "nit", "iiit", "bits", "stanford", "mit", "harvard", "oxford", "cambridge"
]

_YEAR_RANGE_REGEX = re.compile(
    r"\b((?:19|20)\d{2}\s*[-–—to]+\s*(?:(?:19|20)\d{2}|present|current)|\b(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)

_GRADE_REGEX = re.compile(
    r"(?i)\b(?:cgpa|gpa|grade|score|percentage|marks)[:\s]*([0-9]+(?:\.[0-9]+)?(?:\s*/\s*(?:10|4|100))?)|\b([0-9]+(?:\.[0-9]+)?%)\b"
)

# Explicit experience statement pattern (e.g. "3+ years of experience")
_EXPLICIT_EXP_REGEX = re.compile(
    r"\b(\d+(?:\.\d+)?)\+?\s*years?(?:\s+of)?(?:\s+(?:professional|industry|software|relevant))?\s+experience\b",
    re.IGNORECASE,
)

# Date duration pattern for work experience entries (e.g., "Jan 2021 - May 2023" or "2021 - Present")
_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_WORK_DATE_REGEX = re.compile(
    rf"(?i)\b({_MONTHS}\s+(?:19|20)\d{{2}}|(?:19|20)\d{{2}})\s*[-–—to]+\s*({_MONTHS}\s+(?:19|20)\d{{2}}|(?:19|20)\d{{2}}|present|current)\b"
)

# Common Job Titles
_JOB_TITLE_REGEX = re.compile(
    r"(?i)\b("
    r"software\s+engineer|frontend\s+developer|backend\s+developer|full\s*stack\s+developer|"
    r"machine\s+learning\s+engineer|ml\s+engineer|data\s+scientist|data\s+analyst|"
    r"ai\s+engineer|ai\s+researcher|devops\s+engineer|cloud\s+architect|cloud\s+engineer|"
    r"web\s+developer|mobile\s+developer|android\s+developer|ios\s+developer|"
    r"intern|software\s+intern|developer\s+intern|research\s+intern|"
    r"technical\s+lead|tech\s+lead|project\s+manager|product\s+manager|systems\s+engineer"
    r")\b"
)


# ==============================================================================
# Extraction Sub-routines
# ==============================================================================

def extract_contacts(text: str) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Extracts email, phone number, and web profile links from text."""
    if not text:
        return None, None, []

    # 1. Email extraction
    email_match = _EMAIL_REGEX.search(text)
    email = email_match.group(0).lower() if email_match else None

    # 2. Phone extraction
    phone_match = _PHONE_REGEX.search(text)
    phone = phone_match.group(0).strip() if phone_match else None

    # 3. Links / URLs extraction
    raw_links = _LINK_REGEX.findall(text)
    formatted_links: List[str] = []
    seen: Set[str] = set()

    for link in raw_links:
        cleaned = link.strip().rstrip(".,;/")
        if not cleaned:
            continue
        # Normalize to full URL
        if not cleaned.startswith("http://") and not cleaned.startswith("https://"):
            cleaned = f"https://{cleaned}"
        if cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            formatted_links.append(cleaned)

    return email, phone, formatted_links


def extract_candidate_name(text: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Identifies the candidate's full name.

    Analyzes the header area of the resume, filtering out contact lines,
    document titles, and structural labels.
    """
    if not text:
        return None

    # Common words to exclude from candidate name lines
    excluded_words = {
        "resume", "curriculum", "vitae", "cv", "page", "phone", "email",
        "mobile", "contact", "address", "linkedin", "github", "portfolio",
        "summary", "profile", "objective", "skills", "experience", "education"
    }

    lines = [line.strip() for line in text.split("\n") if line.strip()]

    # Scan the top 5 lines
    for line in lines[:5]:
        # Skip lines containing email, numbers, or URLs
        if "@" in line or any(ch.isdigit() for ch in line) or "http" in line.lower() or "www." in line.lower():
            continue

        # Clean punctuation
        cleaned_line = re.sub(r"[^A-Za-z\s.-]", " ", line).strip()
        words = cleaned_line.split()

        # A typical name has 2 to 4 words
        if 2 <= len(words) <= 4:
            if not any(w.lower() in excluded_words for w in words):
                # Ensure each word starts with an uppercase or is an initial
                if all(w[0].isupper() or len(w) == 1 for w in words):
                    formatted_words = [
                        w.upper() if len(w) <= 2 and (w.endswith(".") or len(w) == 1) else w.capitalize()
                        for w in words
                    ]
                    return " ".join(formatted_words)

    # Fallback to document metadata author if available and valid
    if metadata and "author" in metadata:
        meta_author = str(metadata["author"]).strip()
        if meta_author and len(meta_author.split()) >= 2:
            return meta_author

    return None


def extract_education(text: str, sections: Dict[str, str]) -> List[EducationItem]:
    """Extracts degree, institution, graduation year, and GPA from resume text."""
    edu_text = sections.get("education", "")
    if not edu_text:
        # Fallback to full text if education section was not cleanly separated
        edu_text = text

    items: List[EducationItem] = []
    lines = [line.strip() for line in edu_text.split("\n") if line.strip()]

    for idx, line in enumerate(lines):
        degree_match = _DEGREE_REGEX.search(line)
        if degree_match:
            degree_str = line  # Start with the line containing degree

            # Find year in current line or neighboring lines
            year_val: Optional[str] = None
            for check_idx in [idx, idx + 1, idx + 2]:
                if 0 <= check_idx < len(lines):
                    ym = _YEAR_RANGE_REGEX.search(lines[check_idx])
                    if ym:
                        year_val = ym.group(0).strip()
                        break

            # Find grade in current line or neighboring line
            grade_val: Optional[str] = None
            for check_idx in [idx, idx + 1, idx + 2]:
                if 0 <= check_idx < len(lines):
                    gm = _GRADE_REGEX.search(lines[check_idx])
                    if gm:
                        val = gm.group(1) or gm.group(2)
                        if val:
                            grade_val = val.strip()
                            break

            # Find institution in current line or nearby lines
            institution: Optional[str] = None
            for check_idx in [idx, idx + 1, idx - 1, idx + 2]:
                if 0 <= check_idx < len(lines):
                    cand_line = lines[check_idx]
                    if any(inst_kw in cand_line.lower() for inst_kw in _INSTITUTION_KEYWORDS):
                        # Clean out degree and year substrings from institution name
                        clean_inst = cand_line.split("|")[0].strip()
                        clean_inst = re.sub(_YEAR_RANGE_REGEX, "", clean_inst).strip()
                        institution = clean_inst.strip(",- ")
                        break

            items.append(
                EducationItem(
                    degree=degree_match.group(0).strip(),
                    institution=institution,
                    year=year_val,
                    grade=grade_val,
                )
            )

    return items


def _parse_date_to_datetime(date_str: str) -> Optional[datetime]:
    """Converts a month-year or year string to a datetime object."""
    date_str = date_str.strip().lower()
    if date_str in ("present", "current", "now"):
        return datetime.now()

    # Try Month Year format (e.g., 'Jan 2021')
    for fmt in ("%b %Y", "%B %Y", "%m/%Y", "%Y"):
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            pass

    # Extract 4-digit year if present
    year_match = re.search(r"\b(19|20)\d{2}\b", date_str)
    if year_match:
        try:
            return datetime(year=int(year_match.group(0)), month=1, day=1)
        except ValueError:
            pass

    return None


def extract_experience(
    text: str,
    sections: Dict[str, str],
) -> Tuple[List[ExperienceItem], float]:
    """Extracts work experience records and computes estimated total years of experience."""
    exp_text = sections.get("experience", "")
    if not exp_text:
        exp_text = text

    experience_items: List[ExperienceItem] = []
    lines = [line.strip() for line in exp_text.split("\n") if line.strip()]

    current_title: Optional[str] = None
    current_company: Optional[str] = None
    current_duration: Optional[str] = None
    current_desc: List[str] = []

    total_months = 0

    for line in lines:
        title_match = _JOB_TITLE_REGEX.search(line)
        date_match = _WORK_DATE_REGEX.search(line)

        if title_match:
            # Save previous experience item if one was in progress
            if current_title:
                experience_items.append(
                    ExperienceItem(
                        title=current_title,
                        company=current_company,
                        duration=current_duration,
                        description="\n".join(current_desc).strip() or None,
                    )
                )
                current_desc = []

            current_title = line.split("|")[0].split("-")[0].strip()
            # Check if company is on the same line
            if "|" in line:
                parts = line.split("|")
                if len(parts) > 1:
                    current_company = parts[1].strip()
            elif "-" in line:
                parts = line.split("-")
                if len(parts) > 1:
                    current_company = parts[1].strip()

            if date_match:
                current_duration = date_match.group(0).strip()
            else:
                current_duration = None

        elif date_match:
            current_duration = date_match.group(0).strip()
            # Calculate months
            start_dt = _parse_date_to_datetime(date_match.group(1))
            end_dt = _parse_date_to_datetime(date_match.group(2))
            if start_dt and end_dt and end_dt >= start_dt:
                months = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month)
                total_months += max(1, months)

        else:
            if current_title:
                current_desc.append(line)

    # Append trailing experience item
    if current_title:
        experience_items.append(
            ExperienceItem(
                title=current_title,
                company=current_company,
                duration=current_duration,
                description="\n".join(current_desc).strip() or None,
            )
        )

    # Check for explicit experience statement in full text (e.g. "3+ years of experience")
    explicit_match = _EXPLICIT_EXP_REGEX.search(text)
    explicit_years = float(explicit_match.group(1)) if explicit_match else 0.0

    calculated_years = round(total_months / 12.0, 1)
    total_experience_years = max(explicit_years, calculated_years)

    return experience_items, total_experience_years


def extract_projects(
    text: str,
    sections: Dict[str, str],
    skill_matcher: SkillMatcher,
) -> List[ProjectItem]:
    """Extracts project titles, descriptions, and auto-tags technology stacks."""
    proj_text = sections.get("projects", "")
    if not proj_text:
        return []

    project_items: List[ProjectItem] = []
    lines = [line.strip() for line in proj_text.split("\n") if line.strip()]

    current_title: Optional[str] = None
    current_desc: List[str] = []

    for line in lines:
        clean_line = line.strip()
        # Skip section header lines
        if clean_line.lower().rstrip(":") in (
            "projects", "personal projects", "academic projects", "key projects", "notable projects"
        ):
            continue

        # A project heading is typically a short line without leading bullet
        is_bullet = clean_line.startswith("-") or clean_line.startswith("*")
        if not is_bullet and len(clean_line.split()) <= 8:
            if current_title:
                desc_str = "\n".join(current_desc).strip()
                tech_skills = skill_matcher.extract_skills(f"{current_title} {desc_str}").all_skills
                project_items.append(
                    ProjectItem(
                        title=current_title,
                        description=desc_str or None,
                        tech_stack=tech_skills,
                    )
                )
                current_desc = []
            current_title = clean_line.split("|")[0].split(":")[0].strip()
        else:
            current_desc.append(clean_line)

    if current_title:
        desc_str = "\n".join(current_desc).strip()
        tech_skills = skill_matcher.extract_skills(f"{current_title} {desc_str}").all_skills
        project_items.append(
            ProjectItem(
                title=current_title,
                description=desc_str or None,
                tech_stack=tech_skills,
            )
        )

    return project_items


def extract_certifications(text: str, sections: Dict[str, str]) -> List[str]:
    """Extracts list of certifications and licenses."""
    cert_text = sections.get("certifications", "")
    if not cert_text:
        return []

    cert_items: List[str] = []
    for line in cert_text.split("\n"):
        clean_line = line.strip().lstrip("-*•▪ ").strip()
        if clean_line and len(clean_line) > 3 and not clean_line.lower().startswith("certif"):
            cert_items.append(clean_line)
    return cert_items


def extract_summary(text: str, sections: Dict[str, str]) -> Optional[str]:
    """Extracts candidate professional summary or objective statement."""
    summary_text = sections.get("summary", "")
    if summary_text:
        return summary_text.strip()
    return None


# ==============================================================================
# Unified Public Profile Extraction API
# ==============================================================================

def extract_profile_from_document(
    document_result: DocumentParseResult,
    skill_matcher: Optional[SkillMatcher] = None,
) -> ExtractedResumeProfile:
    """Extracts a complete structured profile from parsed document output.

    Args:
        document_result: Output from `parse_document()`.
        skill_matcher: Optional custom SkillMatcher instance.

    Returns:
        ExtractedResumeProfile with all parsed entities and skills.
    """
    matcher = skill_matcher or get_skill_matcher()
    raw_text = document_result.cleaned_text
    sections = document_result.sections

    # 1. Contact Info & Name
    email, phone, links = extract_contacts(raw_text)
    name = extract_candidate_name(raw_text, metadata=document_result.metadata)

    # 2. Categorized Skills
    # Prioritize dedicated skills section if present, then combine with full document
    skills_context = f"{sections.get('skills', '')}\n\n{raw_text}"
    skills = matcher.extract_skills(skills_context)

    # 3. Education
    education = extract_education(raw_text, sections)

    # 4. Experience & Total Experience Calculation
    experience, total_exp_years = extract_experience(raw_text, sections)

    # 5. Projects with auto-tagged tech stacks
    projects = extract_projects(raw_text, sections, matcher)

    # 6. Certifications
    certifications = extract_certifications(raw_text, sections)

    # 7. Summary
    summary = extract_summary(raw_text, sections)

    return ExtractedResumeProfile(
        file_name=document_result.file_name,
        name=name,
        email=email,
        phone=phone,
        links=links,
        summary=summary,
        skills=skills,
        education=education,
        experience=experience,
        total_experience_years=total_exp_years,
        projects=projects,
        certifications=certifications,
        raw_sections=sections,
        metadata=document_result.metadata,
    )
