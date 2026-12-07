"""Backward-compatible wrapper for Skill Extraction Engine.

Redirects to TaxonomySkillExtractor in backend.app.core.skill_extractor.
"""

from backend.app.core.skill_extractor import (
    BaseSkillExtractor,
    SkillMatchDetail,
    SkillMatcher,
    TaxonomySkillExtractor,
    get_skill_extractor,
    get_skill_matcher,
)

__all__ = [
    "BaseSkillExtractor",
    "SkillMatchDetail",
    "SkillMatcher",
    "TaxonomySkillExtractor",
    "get_skill_extractor",
    "get_skill_matcher",
]
