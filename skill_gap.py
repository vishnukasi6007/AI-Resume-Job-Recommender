"""Explainable Skill Gap Analysis Engine.

Compares candidate resume skills against benchmark job roles or target job
descriptions to identify exact skill matches, critical missing skills,
optional missing skills, and calculate coverage percentages.

Reuses:
- TaxonomySkillExtractor (from skill_matcher / skill_extractor) for skill alias normalization and boundary safety.
- ResumeJobMatcher (from matcher) for skill compatibility matching.
- JobRoleRecommender (from recommender) for benchmark role taxonomy.
- JobDescriptionSkillExtractor (from jd_skill_extractor) for parsing job descriptions into required vs preferred skills.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Union

from backend.app.core.jd_skill_extractor import (
    JobDescriptionSkillExtractor,
    get_jd_skill_extractor,
)
from backend.app.core.matcher import ResumeJobMatcher, get_resume_job_matcher
from backend.app.core.recommender import JobRoleRecommender, get_job_recommender
from backend.app.core.skill_matcher import SkillMatcher, get_skill_matcher
from backend.app.schemas.matching import (
    JobDescriptionInput,
    JobDescriptionSkills,
    ParsedJobDescription,
)
from backend.app.schemas.profile import CategorizedSkills, ExtractedResumeProfile
from backend.app.schemas.recommendation import JobRoleDefinition
from backend.app.schemas.skill_gap import SkillGapResult


class SkillGapAnalyzer:
    """Explainable, deterministic Skill Gap Analysis service."""

    def __init__(
        self,
        skill_matcher: Optional[SkillMatcher] = None,
        matcher: Optional[ResumeJobMatcher] = None,
        recommender: Optional[JobRoleRecommender] = None,
        jd_skill_extractor: Optional[JobDescriptionSkillExtractor] = None,
    ) -> None:
        self.skill_matcher = skill_matcher or get_skill_matcher()
        self.matcher = matcher or get_resume_job_matcher()
        self.recommender = recommender or get_job_recommender()
        self.jd_skill_extractor = jd_skill_extractor or get_jd_skill_extractor()

    def _resolve_candidate_skills(
        self,
        candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
    ) -> Set[str]:
        """Extracts and normalizes candidate skills into canonical names using existing taxonomy."""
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

    def _find_role(self, role_identifier: Union[JobRoleDefinition, str]) -> JobRoleDefinition:
        """Looks up a benchmark job role from the catalog by ID or title."""
        if isinstance(role_identifier, JobRoleDefinition):
            return role_identifier

        target_str = str(role_identifier).strip()
        lower_target = target_str.lower()
        normalized_target_slug = lower_target.replace(" ", "_").replace("-", "_")

        for role in self.recommender.roles:
            if (
                role.role_id.lower() == lower_target
                or role.role_id.lower() == normalized_target_slug
                or role.title.lower() == lower_target
            ):
                return role

        available = sorted([r.title for r in self.recommender.roles])
        raise ValueError(
            f"Job role '{role_identifier}' not found in role taxonomy. Available roles: {', '.join(available)}"
        )

    def _generate_explanation(
        self,
        target_title: str,
        total_matched: int,
        total_target: int,
        skill_coverage: float,
        matched_req: List[str],
        total_req: int,
        missing_req: List[str],
        matched_pref: List[str],
        total_pref: int,
        missing_pref: List[str],
        is_empty_candidate: bool,
    ) -> str:
        """Generates an intuitive, explainable plain-text summary of the skill gap analysis."""
        if is_empty_candidate:
            return (
                f"No technical skills detected from the candidate profile. Missing all {total_req} "
                f"required skills for {target_title}: {', '.join(missing_req)}."
            )

        if total_target > 0 and total_matched == total_target:
            return (
                f"Complete skill match for {target_title}: 100.0% coverage. Candidate possesses all "
                f"{total_req} required skills ({', '.join(matched_req)}) and all {total_pref} "
                f"preferred skills. No skill gaps identified."
            )

        if total_matched == 0:
            return (
                f"Skill Gap Analysis for {target_title}: 0.0% skill coverage. No overlapping technical skills "
                f"detected. Missing all {total_req} required skills: {', '.join(missing_req)}."
            )

        parts: List[str] = [
            f"Skill Gap Analysis for {target_title}: {skill_coverage}% overall coverage "
            f"({total_matched}/{total_target} skills matched)."
        ]

        if total_req > 0:
            if len(matched_req) == total_req:
                parts.append(f"All {total_req} core required skills satisfied ({', '.join(matched_req)}).")
            else:
                parts.append(
                    f"Satisfies {len(matched_req)}/{total_req} core skills ({', '.join(matched_req)})."
                )

        if missing_req:
            parts.append(f"Missing critical skills to acquire: {', '.join(missing_req)}.")

        if matched_pref:
            parts.append(
                f"Has {len(matched_pref)}/{total_pref} optional skills ({', '.join(matched_pref)})."
            )

        if missing_pref:
            parts.append(f"Missing optional skills: {', '.join(missing_pref)}.")

        return " ".join(parts)

    def analyze_role_gap(
        self,
        candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
        role: Union[JobRoleDefinition, str],
    ) -> SkillGapResult:
        """Performs skill gap analysis for a candidate against a target benchmark job role.

        Args:
            candidate: Candidate profile, CategorizedSkills, skill list/set, or raw resume text.
            role: JobRoleDefinition or role identifier string (e.g. 'python_developer', 'Python Developer').

        Returns:
            SkillGapResult detailing matched skills, missing required & preferred skills,
            and coverage metrics.
        """
        job_role = self._find_role(role)
        return self._compute_gap(
            candidate=candidate,
            required_skills=job_role.required_skills,
            preferred_skills=job_role.preferred_skills,
            target_role=job_role.title,
            target_role_id=job_role.role_id,
            target_category=job_role.category,
        )

    def analyze_job_description_gap(
        self,
        candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
        job_description: Union[JobDescriptionInput, ParsedJobDescription, JobDescriptionSkills, str],
        job_title: Optional[str] = None,
    ) -> SkillGapResult:
        """Performs skill gap analysis for a candidate against a job description.

        Args:
            candidate: Candidate profile, CategorizedSkills, skill list/set, or raw text.
            job_description: Job posting text, JobDescriptionInput, or parsed skills.
            job_title: Optional title override for the position.

        Returns:
            SkillGapResult detailing matched skills, missing required & preferred skills,
            and coverage metrics.
        """
        title = job_title or "Target Job Description"
        category = "Custom Job Posting"

        if isinstance(job_description, JobDescriptionSkills):
            req_skills = job_description.required_skills
            pref_skills = job_description.preferred_skills
        elif isinstance(job_description, ParsedJobDescription):
            req_skills = job_description.required_skills
            pref_skills = job_description.preferred_skills
            title = job_title or job_description.title or title
            category = "Custom Job Posting"
        elif isinstance(job_description, JobDescriptionInput):
            parsed_skills = self.jd_skill_extractor.extract_job_skills(job_description.raw_text)
            req_skills = parsed_skills.required_skills
            pref_skills = parsed_skills.preferred_skills
            title = job_title or job_description.title or title
        elif isinstance(job_description, str):
            parsed_skills = self.jd_skill_extractor.extract_job_skills(job_description)
            req_skills = parsed_skills.required_skills
            pref_skills = parsed_skills.preferred_skills
        else:
            raise TypeError(f"Unsupported job_description type: {type(job_description)}")

        return self._compute_gap(
            candidate=candidate,
            required_skills=req_skills,
            preferred_skills=pref_skills,
            target_role=title,
            target_role_id=None,
            target_category=category,
        )

    def analyze_gap(
        self,
        candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
        target: Optional[Union[JobRoleDefinition, JobDescriptionInput, ParsedJobDescription, JobDescriptionSkills, str]] = None,
        role_id: Optional[str] = None,
        job_description: Optional[Union[JobDescriptionInput, str]] = None,
        job_title: Optional[str] = None,
    ) -> SkillGapResult:
        """Unified entry point to analyze skill gap against a role ID, title, or job description.

        Args:
            candidate: Candidate profile or skills.
            target: Role slug/title, JobRoleDefinition, JD text, or JD input.
            role_id: Explicit role ID slug from taxonomy.
            job_description: Explicit raw job description string or input.
            job_title: Optional title override.

        Returns:
            SkillGapResult with structured match and gap metrics.
        """
        if role_id is not None:
            return self.analyze_role_gap(candidate, role_id)

        if job_description is not None:
            return self.analyze_job_description_gap(candidate, job_description, job_title)

        if target is None:
            raise ValueError("Either 'target', 'role_id', or 'job_description' must be provided.")

        if isinstance(target, JobRoleDefinition):
            return self.analyze_role_gap(candidate, target)

        if isinstance(target, (JobDescriptionInput, ParsedJobDescription, JobDescriptionSkills)):
            return self.analyze_job_description_gap(candidate, target, job_title)

        if isinstance(target, str):
            # Check if target matches a known role in taxonomy
            clean_target = target.strip()
            lower_target = clean_target.lower()
            slug_target = lower_target.replace(" ", "_").replace("-", "_")

            is_known_role = any(
                r.role_id.lower() in (lower_target, slug_target) or r.title.lower() == lower_target
                for r in self.recommender.roles
            )
            if is_known_role:
                return self.analyze_role_gap(candidate, clean_target)

            # If it's a long multiline text or contains JD keywords, treat as JD
            if len(clean_target.split()) > 10 or "\n" in clean_target:
                return self.analyze_job_description_gap(candidate, clean_target, job_title)

            # Otherwise, attempt role lookup (which will raise a clear ValueError if unknown)
            return self.analyze_role_gap(candidate, clean_target)

        raise TypeError(f"Unsupported target type: {type(target)}")

    def _compute_gap(
        self,
        candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
        required_skills: List[str],
        preferred_skills: List[str],
        target_role: Optional[str] = None,
        target_role_id: Optional[str] = None,
        target_category: Optional[str] = None,
    ) -> SkillGapResult:
        """Internal computation engine reusing ResumeJobMatcher.match_skills."""
        cand_skill_names = self._resolve_candidate_skills(candidate)
        is_empty_candidate = len(cand_skill_names) == 0

        # Construct target JD skills payload
        jd_skills = JobDescriptionSkills(
            required_skills=required_skills,
            preferred_skills=preferred_skills,
        )

        # Delegate skill matching to ResumeJobMatcher
        skill_comp = self.matcher.match_skills(
            candidate_skills=cand_skill_names,
            job_description=jd_skills,
            required_weight=0.70,
            preferred_weight=0.30,
        )

        matched_required = sorted(skill_comp.matched_required_skills)
        missing_required = sorted(skill_comp.missing_required_skills)
        matched_preferred = sorted(skill_comp.matched_preferred_skills)
        missing_preferred = sorted(skill_comp.missing_preferred_skills)
        all_matched = sorted(skill_comp.matched_skills)

        all_target = sorted(list(set(required_skills) | set(preferred_skills)))
        n_total_target = len(all_target)
        n_req = len(required_skills)
        n_pref = len(preferred_skills)

        # Overall coverage (ratio of matched skills to total target skills)
        if n_total_target > 0:
            coverage_pct = round((len(all_matched) / n_total_target) * 100.0, 1)
        else:
            coverage_pct = 100.0 if not is_empty_candidate else 0.0

        req_coverage_pct = round(skill_comp.required_match_score, 1)
        pref_coverage_pct = round(skill_comp.preferred_match_score, 1)
        weighted_coverage_pct = round(skill_comp.compatibility_score, 1)

        # Readiness Tier evaluation
        if is_empty_candidate:
            readiness_tier = "Major Gap"
        elif coverage_pct >= 80.0 or (req_coverage_pct == 100.0 and weighted_coverage_pct >= 75.0):
            readiness_tier = "Job Ready"
        elif coverage_pct >= 50.0 or req_coverage_pct >= 65.0:
            readiness_tier = "Near Ready"
        elif coverage_pct > 0.0 or req_coverage_pct > 0.0:
            readiness_tier = "Skill Gap Exists"
        else:
            readiness_tier = "Major Gap"

        # Generate explainable summary
        explanation = self._generate_explanation(
            target_title=target_role or "Target Role",
            total_matched=len(all_matched),
            total_target=n_total_target,
            skill_coverage=coverage_pct,
            matched_req=matched_required,
            total_req=n_req,
            missing_req=missing_required,
            matched_pref=matched_preferred,
            total_pref=n_pref,
            missing_pref=missing_preferred,
            is_empty_candidate=is_empty_candidate,
        )

        return SkillGapResult(
            target_role=target_role,
            target_role_id=target_role_id,
            target_category=target_category,
            matched_skills=all_matched,
            matched_required_skills=matched_required,
            matched_preferred_skills=matched_preferred,
            missing_required_skills=missing_required,
            missing_important_skills=missing_required,
            missing_preferred_skills=missing_preferred,
            missing_optional_skills=missing_preferred,
            required_skills=sorted(required_skills),
            preferred_skills=sorted(preferred_skills),
            all_target_skills=all_target,
            skill_coverage_percentage=coverage_pct,
            required_coverage_percentage=req_coverage_pct,
            preferred_coverage_percentage=pref_coverage_pct,
            weighted_coverage_percentage=weighted_coverage_pct,
            candidate_skills_detected=sorted(list(cand_skill_names)),
            total_candidate_skills=len(cand_skill_names),
            readiness_tier=readiness_tier,
            explanation=explanation,
        )


# Global singleton instance
_DEFAULT_SKILL_GAP_ANALYZER: Optional[SkillGapAnalyzer] = None


def get_skill_gap_analyzer() -> SkillGapAnalyzer:
    """Returns or initializes the default SkillGapAnalyzer singleton."""
    global _DEFAULT_SKILL_GAP_ANALYZER
    if _DEFAULT_SKILL_GAP_ANALYZER is None:
        _DEFAULT_SKILL_GAP_ANALYZER = SkillGapAnalyzer()
    return _DEFAULT_SKILL_GAP_ANALYZER


def analyze_skill_gap(
    candidate: Union[ExtractedResumeProfile, CategorizedSkills, List[str], Set[str], tuple, str],
    target: Optional[Union[JobRoleDefinition, JobDescriptionInput, ParsedJobDescription, JobDescriptionSkills, str]] = None,
    role_id: Optional[str] = None,
    job_description: Optional[Union[JobDescriptionInput, str]] = None,
    job_title: Optional[str] = None,
) -> SkillGapResult:
    """Convenience function for skill gap analysis."""
    return get_skill_gap_analyzer().analyze_gap(
        candidate=candidate,
        target=target,
        role_id=role_id,
        job_description=job_description,
        job_title=job_title,
    )
