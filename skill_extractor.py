"""Extensible Natural Language Skill Extraction Module.

Provides:
- BaseSkillExtractor: Abstract base class for extensible rule-based or ML/NLP extractors.
- TaxonomySkillExtractor: High-precision taxonomy & pattern-based extractor with
  alias normalization, variation handling (e.g., 'machine learning', 'Machine-Learning', 'ML'),
  and strict token boundary controls to avoid false positives.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from backend.app.schemas.profile import CategorizedSkills

# Default path to skills taxonomy dataset
_DEFAULT_TAXONOMY_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "skills" / "skills_taxonomy.json"
)


class SkillMatchDetail(BaseModel):
    """Detailed information for a single detected skill occurrence."""

    canonical: str = Field(..., description="Standardized canonical skill name (e.g., 'Machine Learning')")
    category: str = Field(..., description="Taxonomy category (e.g., 'core_cs_ai', 'languages')")
    matched_text: str = Field(..., description="Exact substring matched in the input text")


class BaseSkillExtractor(ABC):
    """Abstract Base Class defining the interface for skill extraction components.

    Allows replacing or augmenting rule/taxonomy extraction with ML, NER, or
    transformer-based models in future iterations without modifying consumers.
    """

    @abstractmethod
    def extract_skills(self, text: str) -> CategorizedSkills:
        """Extracts and normalizes skills into structured categories."""
        pass

    @abstractmethod
    def extract_skills_detailed(self, text: str) -> List[SkillMatchDetail]:
        """Extracts skills with detailed match metadata (spans, category, canonical)."""
        pass


class TaxonomySkillExtractor(BaseSkillExtractor):
    """Production-grade, taxonomy-driven NLP skill extractor.

    Features:
    - Normalizes multi-word skill variants (spaces, hyphens, underscores).
    - Maps diverse abbreviations and aliases (e.g., 'ML' / 'Machine-Learning' -> 'Machine Learning').
    - Implements strict word boundary guards to avoid extracting random English words.
    - Automatically deduplicates and sorts results across technical domains.
    """

    def __init__(self, taxonomy_path: Optional[Path | str] = None) -> None:
        self.taxonomy_path = Path(taxonomy_path) if taxonomy_path else _DEFAULT_TAXONOMY_PATH
        self._patterns: Dict[str, List[Tuple[str, re.Pattern]]] = {}
        self._load_taxonomy()

    def _load_taxonomy(self) -> None:
        """Loads skills taxonomy from JSON and compiles regex patterns with alias variations."""
        if not self.taxonomy_path.exists():
            raise FileNotFoundError(f"Skills taxonomy file not found at: {self.taxonomy_path}")

        with open(self.taxonomy_path, "r", encoding="utf-8") as f:
            data: Dict[str, List[Dict[str, Any]]] = json.load(f)

        for category, skills_list in data.items():
            compiled_category: List[Tuple[str, re.Pattern]] = []
            for item in skills_list:
                canonical = item["canonical"]
                aliases = list(item.get("aliases", []))
                # Ensure canonical name itself is always included in search targets
                if canonical.lower() not in [a.lower() for a in aliases]:
                    aliases.append(canonical)

                pattern = self._build_skill_pattern(aliases)
                compiled_category.append((canonical, pattern))

            self._patterns[category] = compiled_category

    def _build_skill_pattern(self, aliases: List[str]) -> re.Pattern:
        """Constructs an intelligent regex pattern supporting flexible separators

        (spaces, hyphens, underscores) while enforcing token boundary safety.
        """
        subpatterns: List[str] = []

        left_boundary = r"(?:(?<=[\s,;:(\[/])|^)"
        right_boundary = r"(?:(?=[\s,;:)/\]\.]|$))"

        for alias in aliases:
            lower_alias = alias.lower().strip()
            if not lower_alias:
                continue

            # Special single-letter language: 'C' (must not match C++, C#, CSS, or words)
            if lower_alias == "c":
                subpatterns.append(rf"{left_boundary}[cC]{right_boundary}(?!\+\+|#)")
            # Special single-letter language: 'R' (must not match R&D)
            elif lower_alias == "r":
                subpatterns.append(rf"{left_boundary}[rR]{right_boundary}(?!&[dD])")
            # Special single-word: 'Go' (must not match 'going', 'good', etc.)
            elif lower_alias == "go":
                subpatterns.append(rf"{left_boundary}go(?:lang)?{right_boundary}")
            # Special acronym: 'JS' (must not match '.js' extension in react.js, node.js, etc.)
            elif lower_alias == "js":
                subpatterns.append(rf"{left_boundary}js{right_boundary}")
            # Special symbols: 'C++', 'C#', '.NET', 'CI/CD'
            elif any(sym in alias for sym in ("+", "#", "/", ".")):
                escaped = re.escape(lower_alias)
                # Allow flexible separator for slash or dots if present
                escaped = re.sub(r"\\/", r"[-/\\s]+", escaped)
                subpatterns.append(rf"{left_boundary}{escaped}{right_boundary}")
            else:
                escaped = re.escape(lower_alias)
                # Replace escaped spaces and hyphens with a flexible separator regex
                # so 'machine learning', 'machine-learning', 'machine_learning' all match
                flexible = re.sub(r"(\\\s+|\\-|\\_)", r"[-_\\s]+", escaped)
                subpatterns.append(rf"\b{flexible}\b")

        combined = "|".join(f"(?:{p})" for p in subpatterns)
        return re.compile(combined, re.IGNORECASE)

    def extract_skills_detailed(self, text: str) -> List[SkillMatchDetail]:
        """Extracts skills and returns individual match details with categories and matched substrings."""
        if not text or not text.strip():
            return []

        clean_text = text.replace("\xa0", " ").replace("\u200b", "")
        details: List[SkillMatchDetail] = []
        seen_canonicals: Set[str] = set()

        for category, skill_patterns in self._patterns.items():
            for canonical_name, pattern in skill_patterns:
                match = pattern.search(clean_text)
                if match:
                    if canonical_name not in seen_canonicals:
                        seen_canonicals.add(canonical_name)
                        details.append(
                            SkillMatchDetail(
                                canonical=canonical_name,
                                category=category,
                                matched_text=match.group(0),
                            )
                        )

        return sorted(details, key=lambda d: d.canonical)

    def extract_skills(self, text: str) -> CategorizedSkills:
        """Extracts, normalizes, and groups skills into categorized technical domains."""
        if not text or not text.strip():
            return CategorizedSkills()

        clean_text = text.replace("\xa0", " ").replace("\u200b", "")

        result_dict: Dict[str, List[str]] = {
            "languages": [],
            "frameworks_libraries": [],
            "databases": [],
            "cloud_devops": [],
            "core_cs_ai": [],
            "soft_skills": [],
        }
        all_detected: Set[str] = set()

        for category, skill_patterns in self._patterns.items():
            matched_in_cat: Set[str] = set()
            for canonical_name, pattern in skill_patterns:
                if pattern.search(clean_text):
                    matched_in_cat.add(canonical_name)
                    all_detected.add(canonical_name)

            result_dict[category] = sorted(list(matched_in_cat))

        return CategorizedSkills(
            languages=result_dict.get("languages", []),
            frameworks_libraries=result_dict.get("frameworks_libraries", []),
            databases=result_dict.get("databases", []),
            cloud_devops=result_dict.get("cloud_devops", []),
            core_cs_ai=result_dict.get("core_cs_ai", []),
            soft_skills=result_dict.get("soft_skills", []),
            all_skills=sorted(list(all_detected)),
        )


# ==============================================================================
# Aliases & Singleton Management
# ==============================================================================

# SkillMatcher alias preserved for backward compatibility
SkillMatcher = TaxonomySkillExtractor

_DEFAULT_EXTRACTOR: Optional[TaxonomySkillExtractor] = None


def get_skill_extractor() -> TaxonomySkillExtractor:
    """Returns or initializes the default TaxonomySkillExtractor singleton."""
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = TaxonomySkillExtractor()
    return _DEFAULT_EXTRACTOR


# Backward-compatible accessor
get_skill_matcher = get_skill_extractor
