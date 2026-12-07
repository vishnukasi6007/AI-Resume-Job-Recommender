"""Job Description Skill Extraction Engine.

Extracts technical and professional skills from job descriptions, normalizes
skill variations using the curated skills taxonomy, and accurately differentiates
between mandatory/required skills and preferred/nice-to-have skills.

Key Capabilities:
1. Section-aware parsing: Detects 'Required Qualifications', 'Preferred Qualifications',
   'Responsibilities', and 'Overview' sections.
2. Inline prefix detection: Handles 'Required: ...' and 'Nice to have: ...' bullet markers.
3. Sentence-level semantic cues: Identifies qualification cues like 'is a plus',
   'bonus points', 'must have', 'proficiency in'.
4. Taxonomy normalization: Standardizes variants (e.g. 'ML' -> 'Machine Learning',
   'k8s' -> 'Kubernetes') and guarantees strict boundary safety.
5. Clean, structured outputs: Produces disjoint required and preferred skill sets,
   categorized breakdowns, and detailed context snippets.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.core.skill_extractor import (
    BaseSkillExtractor,
    SkillMatchDetail,
    TaxonomySkillExtractor,
    get_skill_extractor,
)
from backend.app.schemas.matching import (
    ExtractedJobSkill,
    JobDescriptionSkills,
)
from backend.app.schemas.profile import CategorizedSkills


# ==============================================================================
# Regex Patterns for Section Headers
# ==============================================================================

_PREFERRED_SECTION_RE = re.compile(
    r"^(?:[#*\-_>\s]*)"
    r"(?:"
    r"preferred(?:\s+(?:qualifications?|skills?|requirements?|experience|background|competencies))?|"
    r"nice\s+to\s+haves?|"
    r"good\s+to\s+haves?|"
    r"bonus\s+(?:points?|qualifications?|skills?|experience)?|"
    r"desired(?:\s+(?:qualifications?|skills?|requirements?|experience|background))?|"
    r"pluses?|"
    r"what\s+gives\s+you\s+an\s+edge|"
    r"would\s+be\s+(?:great|a\s+plus)|"
    r"additional\s+(?:qualifications?|skills?|assets)|"
    r"optional(?:\s+(?:skills?|qualifications?))?|"
    r"secondary\s+skills?"
    r")"
    r"(?:\s*\(.*?\))?"
    r"[:\s\-_*]*$",
    re.IGNORECASE,
)

_REQUIRED_SECTION_RE = re.compile(
    r"^(?:[#*\-_>\s]*)"
    r"(?:"
    r"required(?:\s+(?:qualifications?|skills?|requirements?|experience|background|competencies))?|"
    r"minimum(?:\s+(?:qualifications?|requirements?|skills?|experience|background))?|"
    r"basic\s+(?:qualifications?|requirements?|skills?)|"
    r"core\s+(?:requirements?|qualifications?|skills?)|"
    r"key\s+(?:requirements?|qualifications?|skills?)|"
    r"technical\s+(?:requirements?|qualifications?|skills?)|"
    r"must[\s\-]haves?|"
    r"what\s+you(?:'ll)?\s+(?:need|bring)|"
    r"what\s+we(?:'re)?\s+looking\s+for|"
    r"candidate\s+(?:profile|qualifications?)|"
    r"skill\s+requirements?|"
    r"essential(?:\s+(?:skills?|qualifications?|requirements?))?|"
    r"primary\s+skills?|"
    r"qualifications?|"
    r"requirements?"
    r")"
    r"(?:\s*\(.*?\))?"
    r"[:\s\-_*]*$",
    re.IGNORECASE,
)

_RESPONSIBILITIES_SECTION_RE = re.compile(
    r"^(?:[#*\-_>\s]*)"
    r"(?:"
    r"responsibilities|"
    r"key\s+responsibilities|"
    r"what\s+you(?:'ll)?\s+do|"
    r"what\s+you\s+will\s+do|"
    r"duties|"
    r"role\s+overview|"
    r"day\s+to\s+day|"
    r"the\s+role"
    r")"
    r"[:\s\-_*]*$",
    re.IGNORECASE,
)

_GENERAL_SECTION_RE = re.compile(
    r"^(?:[#*\-_>\s]*)"
    r"(?:"
    r"about\s+(?:us|the\s+role|the\s+company|the\s+team|the\s+job)|"
    r"company\s+overview|"
    r"who\s+we\s+are|"
    r"job\s+summary|"
    r"overview|"
    r"benefits|"
    r"perks|"
    r"compensation"
    r")"
    r"[:\s\-_*]*$",
    re.IGNORECASE,
)


# ==============================================================================
# Regex Patterns for Inline Prefixes & Sentence-Level Cues
# ==============================================================================

_INLINE_PREFERRED_PREFIX_RE = re.compile(
    r"^(?:[-*•\d.)\s]*)"
    r"(?:preferred|nice\s+to\s+have|good\s+to\s+have|bonus|desired|optional|pluses?)"
    r"\s*[:\-]\s*(.*)$",
    re.IGNORECASE,
)

_INLINE_REQUIRED_PREFIX_RE = re.compile(
    r"^(?:[-*•\d.)\s]*)"
    r"(?:required|must\s+have|minimum(?:\s+requirements?)?|mandatory|essential|core)"
    r"\s*[:\-]\s*(.*)$",
    re.IGNORECASE,
)

_SENTENCE_PREFERRED_CUE_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:is|are|would\s+be)\s+(?:a\s+)?(?:big\s+|huge\s+|strong\s+|great\s+)?plus\b|"
    r"(?:is|are|strongly\s+|highly\s+)?preferred\b|"
    r"(?:is|are|a\s+)?bonus\b|"
    r"bonus\s+(?:points?|if\s+you\s+have)\b|"
    r"nice\s+to\s+have\b|"
    r"good\s+to\s+have\b|"
    r"(?:is|are|highly\s+)?desirable\b|"
    r"advantageous\b|"
    r"an\s+advantage\b|"
    r"optional\b"
    r")"
)

_SENTENCE_REQUIRED_CUE_RE = re.compile(
    r"(?i)\b(?:"
    r"must\s+have\b|"
    r"must\s+possess\b|"
    r"must\s+be\s+proficient\b|"
    r"(?:is|are)\s+required\b|"
    r"(?:is|are)\s+mandatory\b|"
    r"(?:is|are)\s+essential\b|"
    r"minimum\s+(?:of\s+)?\d+\+?\s*years?\b|"
    r"proficiency\s+in\b|"
    r"solid\s+(?:knowledge|understanding|experience)\s+of\b|"
    r"strong\s+(?:knowledge|understanding|experience)\s+(?:in|of|with)\b|"
    r"proven\s+(?:track\s+record|experience)\s+with\b"
    r")"
)


# ==============================================================================
# Helpers
# ==============================================================================

def build_categorized_skills(skills: List[str], skill_category_map: Dict[str, str]) -> CategorizedSkills:
    """Groups a flat list of canonical skills into categorized domain buckets."""
    cat_buckets: Dict[str, List[str]] = {
        "languages": [],
        "frameworks_libraries": [],
        "databases": [],
        "cloud_devops": [],
        "core_cs_ai": [],
        "soft_skills": [],
    }

    for skill in sorted(set(skills)):
        category = skill_category_map.get(skill)
        if category and category in cat_buckets:
            cat_buckets[category].append(skill)
        else:
            cat_buckets["core_cs_ai"].append(skill)

    for cat in cat_buckets:
        cat_buckets[cat] = sorted(set(cat_buckets[cat]))

    return CategorizedSkills(
        languages=cat_buckets["languages"],
        frameworks_libraries=cat_buckets["frameworks_libraries"],
        databases=cat_buckets["databases"],
        cloud_devops=cat_buckets["cloud_devops"],
        core_cs_ai=cat_buckets["core_cs_ai"],
        soft_skills=cat_buckets["soft_skills"],
        all_skills=sorted(set(skills)),
    )


def is_header_line(line: str) -> bool:
    """Determines if a given line is formatted as a section header rather than body text."""
    stripped = line.strip()
    if not stripped:
        return False

    # Headings formatted with markdown or formatting symbols
    if stripped.startswith(("#", "##", "###", "===", "---")):
        return True
    if (stripped.startswith("**") and stripped.endswith("**")) or (stripped.startswith("__") and stripped.endswith("__")):
        return True

    # Length and word count limits for plain text headers
    words = stripped.split()
    if len(words) > 10 or len(stripped) > 80:
        return False

    # Headers often end with colon
    if stripped.endswith(":"):
        return True

    # Avoid regular sentences ending with terminal punctuation
    if stripped[-1] in (".", "?", "!"):
        return False

    return True


# ==============================================================================
# Core Extractor Implementation
# ==============================================================================

class JobDescriptionSkillExtractor:
    """Production-grade Job Description Skill Extractor.

    Identifies technical skills, normalizes them via the taxonomy, and separates
    mandatory requirements from preferred qualifications based on structural
    and linguistic cues.
    """

    def __init__(self, skill_extractor: Optional[BaseSkillExtractor] = None) -> None:
        self.skill_extractor = skill_extractor or get_skill_extractor()

    def extract_job_skills(self, text: str) -> JobDescriptionSkills:
        """Extracts required and preferred skills from a job description."""
        if not text or not isinstance(text, str) or not text.strip():
            return JobDescriptionSkills()

        # Sanitize whitespace & unicode
        clean_text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").replace("\u200b", "")

        lines = clean_text.split("\n")
        current_section = "general"

        # Tracks highest priority detected for each canonical skill:
        # 3 = Explicit Required
        # 2 = Explicit Preferred
        # 1 = General Context (Responsibilities / Overview)
        skill_priorities: Dict[str, int] = {}
        skill_categories: Dict[str, str] = {}
        skill_details: List[ExtractedJobSkill] = []
        raw_sections_detected: Dict[str, List[str]] = {}

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            # 1. Section Header Detection
            if is_header_line(line):
                if _PREFERRED_SECTION_RE.match(line):
                    current_section = "preferred"
                    continue
                elif _REQUIRED_SECTION_RE.match(line):
                    current_section = "required"
                    continue
                elif _RESPONSIBILITIES_SECTION_RE.match(line):
                    current_section = "responsibilities"
                    continue
                elif _GENERAL_SECTION_RE.match(line):
                    current_section = "general"
                    continue

            # 2. Check for Composite Lines (e.g. "Required: Python. Nice to have: Docker")
            # Split line into sub-segments if multiple explicit prefixes exist
            clause_parts: List[Tuple[str, Optional[int]]] = []

            # Check if line matches an inline bullet prefix
            pref_match = _INLINE_PREFERRED_PREFIX_RE.match(line)
            req_match = _INLINE_REQUIRED_PREFIX_RE.match(line)

            if pref_match:
                clause_parts.append((pref_match.group(1), 2))
            elif req_match:
                clause_parts.append((req_match.group(1), 3))
            else:
                # Split composite sentences by punctuation or semicolons
                sub_sentences = re.split(r"(?<=[;!?])\s+|\.\s+(?=[A-Z])", line)
                for sent in sub_sentences:
                    sent_strip = sent.strip()
                    if not sent_strip:
                        continue
                    clause_parts.append((sent_strip, None))

            # 3. Process each segment
            for segment, explicit_priority in clause_parts:
                matches: List[SkillMatchDetail] = self.skill_extractor.extract_skills_detailed(segment)
                if not matches:
                    continue

                for match in matches:
                    canonical = match.canonical
                    category = match.category
                    skill_categories[canonical] = category

                    # Determine priority for this occurrence
                    priority = 1
                    if explicit_priority is not None:
                        priority = explicit_priority
                    elif _SENTENCE_REQUIRED_CUE_RE.search(segment):
                        priority = 3
                    elif _SENTENCE_PREFERRED_CUE_RE.search(segment):
                        priority = 2
                    elif current_section == "required":
                        priority = 3
                    elif current_section == "preferred":
                        priority = 2
                    else:
                        priority = 1

                    # Update highest recorded priority
                    current_max = skill_priorities.get(canonical, 0)
                    skill_priorities[canonical] = max(current_max, priority)

                    req_type = "preferred" if priority == 2 else "required"
                    skill_details.append(
                        ExtractedJobSkill(
                            name=canonical,
                            category=category,
                            requirement_type=req_type,
                            context_snippet=segment,
                            section=current_section,
                        )
                    )

                    sec_name = current_section
                    if sec_name not in raw_sections_detected:
                        raw_sections_detected[sec_name] = []
                    if canonical not in raw_sections_detected[sec_name]:
                        raw_sections_detected[sec_name].append(canonical)

        # 4. Partition into Disjoint Required and Preferred Lists
        required_skills: List[str] = []
        preferred_skills: List[str] = []

        for skill, priority in skill_priorities.items():
            if priority == 3:
                required_skills.append(skill)
            elif priority == 2:
                preferred_skills.append(skill)
            else:
                # Priority 1: Unclassified technical skills in job descriptions default to required
                required_skills.append(skill)

        required_skills = sorted(set(required_skills))
        preferred_skills = sorted(set(preferred_skills))
        all_skills = sorted(set(required_skills) | set(preferred_skills))

        # 5. Build Categorized Representations
        categorized_required = build_categorized_skills(required_skills, skill_categories)
        categorized_preferred = build_categorized_skills(preferred_skills, skill_categories)
        categorized_all = build_categorized_skills(all_skills, skill_categories)

        return JobDescriptionSkills(
            required_skills=required_skills,
            preferred_skills=preferred_skills,
            all_skills=all_skills,
            categorized_required=categorized_required,
            categorized_preferred=categorized_preferred,
            categorized_all=categorized_all,
            skill_details=skill_details,
            raw_sections_detected=raw_sections_detected,
        )


# ==============================================================================
# Singleton Factory and Convenience Function
# ==============================================================================

_DEFAULT_JD_SKILL_EXTRACTOR: Optional[JobDescriptionSkillExtractor] = None


def get_jd_skill_extractor() -> JobDescriptionSkillExtractor:
    """Returns a singleton instance of the JobDescriptionSkillExtractor."""
    global _DEFAULT_JD_SKILL_EXTRACTOR
    if _DEFAULT_JD_SKILL_EXTRACTOR is None:
        _DEFAULT_JD_SKILL_EXTRACTOR = JobDescriptionSkillExtractor()
    return _DEFAULT_JD_SKILL_EXTRACTOR


def extract_job_skills(text: str) -> JobDescriptionSkills:
    """Convenience function to extract skills from a job description."""
    return get_jd_skill_extractor().extract_job_skills(text)
