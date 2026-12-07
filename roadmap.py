"""Explainable Personalized Learning Roadmap Engine.

Generates structured, pedagogical, milestone-based learning roadmaps tailored
to a candidate's identified skill gaps for a target job role.

Reuses:
- SkillGapAnalyzer (from skill_gap) for gap identification and distinction between required and preferred skills.
- JobRoleRecommender (from recommender) for benchmark role definitions.
- TaxonomySkillExtractor (from skill_matcher / skill_extractor) for skill alias normalization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from backend.app.core.recommender import JobRoleRecommender, get_job_recommender
from backend.app.core.skill_gap import SkillGapAnalyzer, get_skill_gap_analyzer
from backend.app.core.skill_matcher import SkillMatcher, get_skill_matcher
from backend.app.schemas.profile import CategorizedSkills, ExtractedResumeProfile
from backend.app.schemas.recommendation import JobRoleDefinition
from backend.app.schemas.roadmap import (
    RoadmapMilestone,
    RoadmapResult,
    SkillRoadmapConfigItem,
)
from backend.app.schemas.skill_gap import SkillGapResult

_DEFAULT_ROADMAP_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "skills" / "learning_roadmap.json"
)


class RoadmapGenerator:
    """Personalized Learning Roadmap Engine."""

    def __init__(
        self,
        config_path: Optional[Path | str] = None,
        skill_configs: Optional[Dict[str, SkillRoadmapConfigItem]] = None,
        skill_gap_analyzer: Optional[SkillGapAnalyzer] = None,
        recommender: Optional[JobRoleRecommender] = None,
        skill_matcher: Optional[SkillMatcher] = None,
    ) -> None:
        self.config_path = Path(config_path) if config_path else _DEFAULT_ROADMAP_CONFIG_PATH
        self.skill_gap_analyzer = skill_gap_analyzer or get_skill_gap_analyzer()
        self.recommender = recommender or get_job_recommender()
        self.skill_matcher = skill_matcher or get_skill_matcher()
        self.skill_configs: Dict[str, SkillRoadmapConfigItem] = {}

        if skill_configs is not None:
            self.skill_configs = dict(skill_configs)
        else:
            self._load_configs()

    def _load_configs(self) -> None:
        """Loads benchmark skill learning paths from JSON configuration."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Roadmap configuration not found at: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.skill_configs = {
            k: SkillRoadmapConfigItem(**v) for k, v in data.items()
        }

    def _get_skill_config(self, skill_name: str) -> SkillRoadmapConfigItem:
        """Retrieves learning path specification for a skill, or safe default for unknown skills."""
        if skill_name in self.skill_configs:
            return self.skill_configs[skill_name]

        # Case-insensitive lookup
        lower_name = skill_name.lower().strip()
        for k, v in self.skill_configs.items():
            if k.lower() == lower_name:
                return v

        # Safe fallback defaults for custom or unknown skills
        return SkillRoadmapConfigItem(
            skill=skill_name,
            category="specialized",
            difficulty="Intermediate",
            prerequisites=[],
            recommended_order=3,
            estimated_hours=25,
            suggested_project=f"Complete a guided tutorial and implement a hands-on project utilizing {skill_name}.",
        )

    def _generate_milestone_reason(
        self,
        skill: str,
        target_role: str,
        is_required: bool,
        unlocked_skills: List[str],
    ) -> str:
        """Generates an intuitive, explainable reason for recommending this skill."""
        if is_required and unlocked_skills:
            return (
                f"Core mandatory requirement for {target_role}; foundational prerequisite "
                f"for {', '.join(unlocked_skills)}."
            )
        elif is_required:
            return f"Core mandatory requirement for {target_role}."
        elif unlocked_skills:
            return (
                f"Recommended complementary skill that unlocks {', '.join(unlocked_skills)}."
            )
        else:
            return (
                f"High-value optional skill that strengthens candidate profile for {target_role}."
            )

    def generate_roadmap(
        self,
        candidate: Optional[Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str]] = None,
        target_role: Optional[Union[JobRoleDefinition, str]] = None,
        skill_gap: Optional[SkillGapResult] = None,
    ) -> RoadmapResult:
        """Generates a personalized, topologically sequenced learning roadmap.

        Args:
            candidate: Candidate profile or skills.
            target_role: Target role identifier, title, or JobRoleDefinition.
            skill_gap: Optional precomputed SkillGapResult.

        Returns:
            RoadmapResult detailing ordered milestones, total estimated hours, and projects.
        """
        # 1. Resolve Skill Gap Result
        if skill_gap is None:
            if candidate is None or target_role is None:
                raise ValueError("Must provide either 'skill_gap' or both 'candidate' and 'target_role'.")
            skill_gap = self.skill_gap_analyzer.analyze_role_gap(candidate, target_role)

        role_title = skill_gap.target_role or "Target Role"
        role_id = skill_gap.target_role_id

        # Candidate skills already possessed
        possessed_set = set(skill_gap.matched_skills) | set(skill_gap.candidate_skills_detected)

        # Missing skills to acquire (strictly excluding already possessed skills)
        missing_req_set = set(skill_gap.missing_required_skills) - possessed_set
        missing_pref_set = set(skill_gap.missing_preferred_skills) - possessed_set
        all_missing = sorted(list(missing_req_set | missing_pref_set))

        # Edge case: Candidate missing NO skills (100% match)
        if not all_missing:
            return RoadmapResult(
                target_role=role_title,
                target_role_id=role_id,
                candidate_skills_possessed=sorted(list(possessed_set)),
                total_skills_possessed=len(possessed_set),
                total_missing_skills=0,
                missing_required_skills=[],
                missing_preferred_skills=[],
                total_estimated_hours=0,
                estimated_weeks=0.0,
                milestones=[],
                summary=(
                    f"Candidate already possesses all required and preferred skills for {role_title}. "
                    "No learning milestones needed; candidate is job-ready!"
                ),
            )

        # 2. Dependency Graph and Fan-Out Computation
        # Build prerequisite map for missing skills
        prereqs_map: Dict[str, List[str]] = {}
        fan_out_map: Dict[str, List[str]] = {s: [] for s in all_missing}

        for skill in all_missing:
            cfg = self._get_skill_config(skill)
            # Prerequisites that are also among missing skills
            needed_prereqs = [p for p in cfg.prerequisites if p in all_missing]
            prereqs_map[skill] = needed_prereqs
            for p in needed_prereqs:
                if p in fan_out_map:
                    fan_out_map[p].append(skill)

        # 3. Topological Priority Ordering Loop
        learned_set: Set[str] = set(possessed_set)
        remaining: Set[str] = set(all_missing)
        milestones: List[RoadmapMilestone] = []

        while remaining:
            # Find all skills whose missing prerequisites have now been learned
            ready = [
                s for s in remaining
                if all(p in learned_set for p in prereqs_map[s])
            ]

            # In case of circular dependency in custom data, fall back to all remaining
            if not ready:
                ready = list(remaining)

            # Prioritization criteria:
            # 1. Required skills (is_required: True before False)
            # 2. Prerequisites for other missing skills (fan_out: higher first)
            # 3. Recommended order tier from config (1 before 2 before 3...)
            # 4. Estimated hours (ascending: foundational wins first)
            # 5. Alphabetical tie-breaking
            def sort_key(s: str) -> Tuple[int, int, int, int, str]:
                is_req = 0 if s in missing_req_set else 1
                fan_out = -len(fan_out_map.get(s, []))
                cfg = self._get_skill_config(s)
                rec_order = cfg.recommended_order
                hours = cfg.estimated_hours
                return (is_req, fan_out, rec_order, hours, s)

            ready.sort(key=sort_key)
            chosen_skill = ready[0]

            # Mark chosen skill as learned
            learned_set.add(chosen_skill)
            remaining.remove(chosen_skill)

            # Build milestone details
            cfg = self._get_skill_config(chosen_skill)
            is_required = chosen_skill in missing_req_set
            fan_out_list = sorted(fan_out_map.get(chosen_skill, []))
            unmet_prereqs = sorted([p for p in cfg.prerequisites if p not in possessed_set])

            if is_required:
                priority = "High"
                priority_level = 1
                req_type = "required"
            elif fan_out_list:
                priority = "Medium"
                priority_level = 2
                req_type = "preferred"
            else:
                priority = "Low" if cfg.difficulty == "Advanced" else "Medium"
                priority_level = 3 if cfg.difficulty == "Advanced" else 2
                req_type = "preferred"

            reason = self._generate_milestone_reason(
                skill=chosen_skill,
                target_role=role_title,
                is_required=is_required,
                unlocked_skills=fan_out_list,
            )

            milestones.append(
                RoadmapMilestone(
                    step=len(milestones) + 1,
                    skill=chosen_skill,
                    priority=priority,
                    priority_level=priority_level,
                    requirement_type=req_type,
                    reason=reason,
                    prerequisites=sorted(cfg.prerequisites),
                    unmet_prerequisites=unmet_prereqs,
                    difficulty=cfg.difficulty,
                    estimated_hours=cfg.estimated_hours,
                    suggested_project=cfg.suggested_project,
                )
            )

        total_hours = sum(m.estimated_hours for m in milestones)
        estimated_weeks = round(total_hours / 15.0, 1)

        summary = (
            f"Personalized learning roadmap for {role_title}: {len(milestones)} skills to master "
            f"({len(missing_req_set)} core required, {len(missing_pref_set)} optional). "
            f"Total estimated time: {total_hours} hours (~{estimated_weeks} weeks at 15 hrs/week)."
        )

        return RoadmapResult(
            target_role=role_title,
            target_role_id=role_id,
            candidate_skills_possessed=sorted(list(possessed_set)),
            total_skills_possessed=len(possessed_set),
            total_missing_skills=len(milestones),
            missing_required_skills=sorted(list(missing_req_set)),
            missing_preferred_skills=sorted(list(missing_pref_set)),
            total_estimated_hours=total_hours,
            estimated_weeks=estimated_weeks,
            milestones=milestones,
            summary=summary,
        )


# Global singleton instance
_DEFAULT_ROADMAP_GENERATOR: Optional[RoadmapGenerator] = None


def get_roadmap_generator() -> RoadmapGenerator:
    """Returns or initializes the default RoadmapGenerator singleton."""
    global _DEFAULT_ROADMAP_GENERATOR
    if _DEFAULT_ROADMAP_GENERATOR is None:
        _DEFAULT_ROADMAP_GENERATOR = RoadmapGenerator()
    return _DEFAULT_ROADMAP_GENERATOR


def generate_learning_roadmap(
    candidate: Optional[Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str]] = None,
    target_role: Optional[Union[JobRoleDefinition, str]] = None,
    skill_gap: Optional[SkillGapResult] = None,
) -> RoadmapResult:
    """Convenience function for personalized learning roadmap generation."""
    return get_roadmap_generator().generate_roadmap(
        candidate=candidate,
        target_role=target_role,
        skill_gap=skill_gap,
    )
