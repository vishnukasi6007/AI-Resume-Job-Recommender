"""Explainable Job Role Recommendation Engine.

Recommends suitable job roles to a candidate based on skills extracted from
their resume, evaluating compatibility against a configurable catalog of
technical role profiles using transparent, deterministic matching logic.

Reuses the existing SkillMatcher (TaxonomySkillExtractor) and ResumeJobMatcher
modules for skill extraction, alias normalization, and skill compatibility scoring.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from backend.app.core.matcher import ResumeJobMatcher, get_resume_job_matcher
from backend.app.core.skill_matcher import SkillMatcher, get_skill_matcher
from backend.app.schemas.matching import JobDescriptionSkills
from backend.app.schemas.profile import CategorizedSkills, ExtractedResumeProfile
from backend.app.schemas.recommendation import (
    JobRecommendation,
    JobRoleDefinition,
    RecommendationResult,
    RoleScoreBreakdown,
)

_DEFAULT_ROLES_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "jobs" / "job_roles.json"
)


class JobRoleRecommender:
    """Calculates explainable job role match scores and ranks suitable positions."""

    def __init__(
        self,
        roles_path: Optional[Path | str] = None,
        roles: Optional[List[JobRoleDefinition]] = None,
        skill_matcher: Optional[SkillMatcher] = None,
        matcher: Optional[ResumeJobMatcher] = None,
    ) -> None:
        self.roles_path = Path(roles_path) if roles_path else _DEFAULT_ROLES_PATH
        self.skill_matcher = skill_matcher or get_skill_matcher()
        self.matcher = matcher or get_resume_job_matcher()
        self.roles: List[JobRoleDefinition] = []

        if roles is not None:
            self.roles = list(roles)
        else:
            self._load_roles()

    def _load_roles(self) -> None:
        """Loads benchmark job role definitions from JSON storage."""
        if not self.roles_path.exists():
            raise FileNotFoundError(f"Job roles catalog not found at: {self.roles_path}")

        with open(self.roles_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.roles = [JobRoleDefinition(**item) for item in data]

    def _resolve_candidate_skills(
        self,
        candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
    ) -> Set[str]:
        """Extracts and normalizes all candidate skills using the taxonomy skill extractor."""
        cand_skill_names: Set[str] = set()

        if isinstance(candidate, ExtractedResumeProfile):
            for skill in candidate.skills.all_skills:
                matches = self.skill_matcher.extract_skills_detailed(skill)
                if matches:
                    cand_skill_names.update(m.canonical for m in matches)
                elif skill and skill.strip():
                    cand_skill_names.add(skill.strip())
            for proj in candidate.projects:
                for skill in proj.tech_stack:
                    matches = self.skill_matcher.extract_skills_detailed(skill)
                    if matches:
                        cand_skill_names.update(m.canonical for m in matches)
                    elif skill and skill.strip():
                        cand_skill_names.add(skill.strip())
        elif isinstance(candidate, CategorizedSkills):
            for skill in candidate.all_skills:
                matches = self.skill_matcher.extract_skills_detailed(skill)
                if matches:
                    cand_skill_names.update(m.canonical for m in matches)
                elif skill and skill.strip():
                    cand_skill_names.add(skill.strip())
        elif isinstance(candidate, str):
            extracted = self.skill_matcher.extract_skills(candidate)
            cand_skill_names.update(extracted.all_skills)
        elif isinstance(candidate, (list, set, tuple)):
            for item in candidate:
                if not item or not isinstance(item, str) or not item.strip():
                    continue
                matches = self.skill_matcher.extract_skills_detailed(item)
                if matches:
                    cand_skill_names.update(m.canonical for m in matches)
                else:
                    cand_skill_names.add(item.strip())
        else:
            raise TypeError(f"Unsupported candidate skills input type: {type(candidate)}")

        return cand_skill_names

    def calculate_role_fit(
        self,
        profile: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
        role: JobRoleDefinition,
    ) -> JobRecommendation:
        """Calculates a multi-dimensional explainable fit score for a specific role.

        Reuses ResumeJobMatcher.match_skills to evaluate required and preferred skills.
        Weights:
        - 55% Required / Core Skills Match
        - 25% Preferred / Complementary Skills Match
        - 15% Project & Domain Alignment
        - 5%  Experience Level Suitability
        (For pure skill inputs without project/experience metadata, weights evaluate direct skill match: 70% req / 30% pref).
        """
        cand_skill_names = self._resolve_candidate_skills(profile)

        # Edge case: If candidate has ZERO skills detected across the resume
        if not cand_skill_names:
            reasoning = f"No technical skills found matching the requirements for {role.title}."
            return JobRecommendation(
                role_id=role.role_id,
                title=role.title,
                category=role.category,
                description=role.description,
                required_skills=role.required_skills,
                preferred_skills=role.preferred_skills,
                fit_score=0.0,
                confidence_tier="Low Match",
                matched_skills=[],
                missing_critical_skills=sorted(role.required_skills),
                matched_preferred_skills=[],
                breakdown=RoleScoreBreakdown(
                    required_skills_match=0.0,
                    preferred_skills_match=0.0,
                    project_alignment=0.0,
                    experience_alignment=1.0 if role.min_experience_years == 0.0 else 0.5,
                ),
                reasoning=reasoning,
            )

        # Reuse ResumeJobMatcher.match_skills to compare candidate skills against role requirements
        jd_skills = JobDescriptionSkills(
            required_skills=role.required_skills,
            preferred_skills=role.preferred_skills,
        )
        skill_comp = self.matcher.match_skills(
            candidate_skills=cand_skill_names,
            job_description=jd_skills,
            required_weight=0.70,
            preferred_weight=0.30,
        )

        matched_required = skill_comp.matched_required_skills
        missing_required = skill_comp.missing_required_skills
        matched_preferred = skill_comp.matched_preferred_skills
        all_matched = skill_comp.matched_skills

        req_score = (
            len(matched_required) / len(role.required_skills)
            if role.required_skills
            else 1.0
        )
        pref_score = (
            len(matched_preferred) / len(role.preferred_skills)
            if role.preferred_skills
            else 1.0
        )

        is_full_profile = isinstance(profile, ExtractedResumeProfile)

        # Project alignment
        project_alignment = 0.0
        if is_full_profile and profile.projects:
            aligned_projects = 0
            role_tech_pool = {s.lower() for s in (role.required_skills + role.preferred_skills)}
            for proj in profile.projects:
                proj_skills = {s.lower() for s in proj.tech_stack}
                if proj_skills.intersection(role_tech_pool) or any(
                    w.lower() in (proj.title or "").lower() for w in role.title.split()
                ):
                    aligned_projects += 1
            project_alignment = min(1.0, aligned_projects / max(1, len(profile.projects)))
        elif len(matched_required) > 0:
            project_alignment = 0.4
        else:
            project_alignment = 0.0

        # Experience suitability
        exp_score = 1.0
        if role.min_experience_years > 0.0:
            cand_exp = profile.total_experience_years if is_full_profile else 0.0
            if cand_exp >= role.min_experience_years:
                exp_score = 1.0
            else:
                exp_score = max(0.5, cand_exp / role.min_experience_years)

        # Composite score
        if is_full_profile:
            composite_score = (
                (0.55 * req_score)
                + (0.25 * pref_score)
                + (0.15 * project_alignment)
                + (0.05 * exp_score)
            ) * 100.0
        else:
            composite_score = skill_comp.compatibility_score

        composite_score = round(max(0.0, min(100.0, composite_score)), 1)

        # Confidence Tier
        if composite_score >= 70.0:
            confidence_tier = "Strong Match"
        elif composite_score >= 50.0:
            confidence_tier = "Good Match"
        elif composite_score >= 30.0:
            confidence_tier = "Potential Fit"
        else:
            confidence_tier = "Low Match"

        # Explainability Reasoning
        reasoning = self._generate_reasoning(
            role_title=role.title,
            score=composite_score,
            tier=confidence_tier,
            matched_req=matched_required,
            total_req=len(role.required_skills),
            missing_req=missing_required,
            matched_pref=matched_preferred,
            total_pref=len(role.preferred_skills),
        )

        return JobRecommendation(
            role_id=role.role_id,
            title=role.title,
            category=role.category,
            description=role.description,
            required_skills=role.required_skills,
            preferred_skills=role.preferred_skills,
            fit_score=composite_score,
            confidence_tier=confidence_tier,
            matched_skills=all_matched,
            missing_critical_skills=missing_required,
            matched_preferred_skills=matched_preferred,
            breakdown=RoleScoreBreakdown(
                required_skills_match=round(req_score, 2),
                preferred_skills_match=round(pref_score, 2),
                project_alignment=round(project_alignment, 2),
                experience_alignment=round(exp_score, 2),
            ),
            reasoning=reasoning,
        )

    def _generate_reasoning(
        self,
        role_title: str,
        score: float,
        tier: str,
        matched_req: List[str],
        total_req: int,
        missing_req: List[str],
        matched_pref: List[str],
        total_pref: int,
    ) -> str:
        """Generates an intuitive, natural language explanation of the match result."""
        if score == 0.0:
            return f"No technical skills found matching the requirements for {role_title}."

        parts: List[str] = [f"{tier} ({score}%):"]

        if matched_req:
            parts.append(
                f"Satisfies {len(matched_req)}/{total_req} core skills ({', '.join(matched_req)})."
            )
        else:
            parts.append(f"Missing all {total_req} core required skills.")

        if matched_pref:
            parts.append(
                f"Has {len(matched_pref)}/{total_pref} complementary skills ({', '.join(matched_pref)})."
            )

        if missing_req:
            parts.append(
                f"Recommended skills to acquire: {', '.join(missing_req)}."
            )

        return " ".join(parts)

    def recommend_roles(
        self,
        profile: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
        top_k: int = 5,
        min_score_threshold: float = 0.0,
    ) -> RecommendationResult:
        """Evaluates candidate profile/skills across all roles and returns ranked recommendations.

        Args:
            profile: Extracted resume profile, CategorizedSkills, skill list/set, or raw text.
            top_k: Number of highest ranking roles to return.
            min_score_threshold: Minimum fit score (0-100) to be included.

        Returns:
            RecommendationResult with ranked JobRecommendation list.
        """
        cand_skill_names = self._resolve_candidate_skills(profile)

        evaluated: List[JobRecommendation] = []
        for role in self.roles:
            rec = self.calculate_role_fit(profile, role)
            if rec.fit_score >= min_score_threshold:
                evaluated.append(rec)

        # Sort descending by fit score, tie-breaking alphabetically by title
        evaluated.sort(key=lambda r: (-r.fit_score, r.title))

        top_recommendations = evaluated[:top_k]
        top_role = top_recommendations[0].title if top_recommendations else None

        cand_name = profile.name if isinstance(profile, ExtractedResumeProfile) else None

        return RecommendationResult(
            candidate_name=cand_name,
            total_skills_detected=len(cand_skill_names),
            top_recommended_role=top_role,
            recommendations=top_recommendations,
        )


# Global singleton instance for efficient reuse
_DEFAULT_RECOMMENDER: Optional[JobRoleRecommender] = None


def get_job_recommender() -> JobRoleRecommender:
    """Returns or initializes the default JobRoleRecommender instance."""
    global _DEFAULT_RECOMMENDER
    if _DEFAULT_RECOMMENDER is None:
        _DEFAULT_RECOMMENDER = JobRoleRecommender()
    return _DEFAULT_RECOMMENDER


def recommend_job_roles(
    candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
    top_k: int = 5,
    min_score_threshold: float = 0.0,
) -> RecommendationResult:
    """Convenience function to recommend roles for any supported candidate representation."""
    return get_job_recommender().recommend_roles(
        profile=candidate,
        top_k=top_k,
        min_score_threshold=min_score_threshold,
    )
