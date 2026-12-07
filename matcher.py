"""Resume Screening and Job Description Matching Engine.

Computes multi-factor, explainable ATS match scores by comparing candidate resumes
against target job descriptions. Uses a hybrid approach combining:
- Direct skill set overlap and gap identification
- TF-IDF lexical and semantic cosine similarity
- Professional experience level alignment
- Education qualification compatibility
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.core.extractor import extract_profile_from_document
from backend.app.core.parser import parse_document
from backend.app.core.skill_matcher import SkillMatcher, get_skill_matcher
from backend.app.schemas.document import DocumentParseResult
from backend.app.schemas.matching import (
    JobDescriptionInput,
    JobDescriptionSkills,
    JobMatchResult,
    MatchScoreBreakdown,
    MatchWeightsConfig,
    ParsedJobDescription,
    SkillCompatibilityResult,
)
from backend.app.schemas.profile import CategorizedSkills, ExtractedResumeProfile


# Regex for experience mentions in JD (e.g. "3+ years", "at least 2 years of experience")
_JD_EXP_REGEX = re.compile(
    r"(?i)\b(?:minimum\s+of\s+|at\s+least\s+)?(\d+(?:\.\d+)?)\+?\s*years?(?:\s+of)?(?:\s+(?:relevant|industry|professional|software|hands-on))?\s+experience\b"
)

# Common degree keywords in JD
_JD_DEGREE_KEYWORDS = {
    "bachelor": ["bachelor", "b.tech", "b.e", "b.s", "bs", "undergraduate"],
    "master": ["master", "m.tech", "m.e", "m.s", "ms", "postgraduate", "mba", "mca"],
    "phd": ["ph.d", "phd", "doctorate"],
    "computer_science": ["computer science", "cs", "information technology", "it", "software engineering"],
}


from backend.app.core.jd_skill_extractor import (
    JobDescriptionSkillExtractor,
    get_jd_skill_extractor,
)


class JobDescriptionParser:
    """Extracts structured entities, skills, and requirements from job postings."""

    def __init__(
        self,
        skill_matcher: Optional[SkillMatcher] = None,
        jd_skill_extractor: Optional[JobDescriptionSkillExtractor] = None,
    ) -> None:
        self.skill_matcher = skill_matcher or get_skill_matcher()
        self.jd_skill_extractor = jd_skill_extractor or get_jd_skill_extractor()

    def parse(self, jd_input: Union[JobDescriptionInput, str]) -> ParsedJobDescription:
        """Parses a raw job description or input payload into structured requirements."""
        if isinstance(jd_input, str):
            payload = JobDescriptionInput(raw_text=jd_input)
        else:
            payload = jd_input

        raw_text = payload.raw_text.strip()
        if not raw_text:
            return ParsedJobDescription(
                title=payload.title or "Untitled Position",
                company=payload.company,
                raw_text="",
                required_skills=[],
                preferred_skills=[],
                required_experience_years=payload.min_experience_years or 0.0,
                preferred_degrees=[],
            )

        # 1. Extract Skills using JD skill extractor
        jd_skills = self.jd_skill_extractor.extract_job_skills(raw_text)
        extracted_skills = jd_skills.categorized_all

        # 2. Extract Experience requirement
        exp_years = payload.min_experience_years
        if exp_years is None:
            exp_match = _JD_EXP_REGEX.search(raw_text)
            exp_years = float(exp_match.group(1)) if exp_match else 0.0

        # 3. Detect Preferred Degrees
        preferred_degrees: List[str] = []
        if payload.required_degree:
            preferred_degrees.append(payload.required_degree)
        else:
            lower_text = raw_text.lower()
            if any(k in lower_text for k in _JD_DEGREE_KEYWORDS["computer_science"]):
                preferred_degrees.append("Computer Science / IT")
            if any(k in lower_text for k in _JD_DEGREE_KEYWORDS["bachelor"]):
                preferred_degrees.append("Bachelor's Degree")
            if any(k in lower_text for k in _JD_DEGREE_KEYWORDS["master"]):
                preferred_degrees.append("Master's Degree")

        # 4. Infer title if missing
        title = payload.title
        if not title:
            # Check first line of JD
            first_line = raw_text.split("\n")[0].strip()
            if 1 <= len(first_line.split()) <= 6 and not any(p in first_line for p in (".", "?", "!")):
                title = first_line
            else:
                title = "Target Position"

        return ParsedJobDescription(
            title=title,
            company=payload.company,
            raw_text=raw_text,
            skills=extracted_skills,
            required_skills=jd_skills.required_skills,
            preferred_skills=jd_skills.preferred_skills,
            required_experience_years=exp_years,
            preferred_degrees=preferred_degrees,
        )


def calculate_tfidf_similarity(text1: str, text2: str) -> float:
    """Computes TF-IDF cosine similarity between two text documents.

    Returns:
        Similarity score scaled to 0.0 - 100.0.
    """
    clean_t1 = (text1 or "").strip()
    clean_t2 = (text2 or "").strip()

    if not clean_t1 or not clean_t2:
        return 0.0

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform([clean_t1, clean_t2])
        sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        return round(max(0.0, min(100.0, sim * 100.0)), 1)
    except Exception:
        # Fallback if texts contain only stopwords or punctuation
        return 0.0


class ResumeJobMatcher:
    """Hybrid ATS Resume-to-Job Description Matching Engine."""

    def __init__(
        self,
        skill_matcher: Optional[SkillMatcher] = None,
        jd_parser: Optional[JobDescriptionParser] = None,
    ) -> None:
        self.skill_matcher = skill_matcher or get_skill_matcher()
        self.jd_parser = jd_parser or JobDescriptionParser(self.skill_matcher)

    def _resolve_profile(
        self,
        resume_source: Union[ExtractedResumeProfile, DocumentParseResult, str, bytes],
    ) -> ExtractedResumeProfile:
        """Coerces any supported resume representation into an ExtractedResumeProfile."""
        if isinstance(resume_source, ExtractedResumeProfile):
            return resume_source
        elif isinstance(resume_source, DocumentParseResult):
            return extract_profile_from_document(resume_source, self.skill_matcher)
        elif isinstance(resume_source, (str, bytes)):
            # If string looks like a file path
            if isinstance(resume_source, str) and (resume_source.endswith(".pdf") or resume_source.endswith(".docx")):
                doc = parse_document(resume_source)
                return extract_profile_from_document(doc, self.skill_matcher)
            else:
                # Raw text string
                doc = DocumentParseResult(
                    file_name="resume_text",
                    file_type="text",
                    raw_text=resume_source if isinstance(resume_source, str) else resume_source.decode("utf-8", errors="ignore"),
                    cleaned_text=resume_source if isinstance(resume_source, str) else resume_source.decode("utf-8", errors="ignore"),
                    char_count=len(resume_source),
                    word_count=len(str(resume_source).split()),
                )
                return extract_profile_from_document(doc, self.skill_matcher)
        else:
            raise TypeError(f"Unsupported resume input type: {type(resume_source)}")

    def match_skills(
        self,
        candidate_skills: Union[List[str], Set[str], CategorizedSkills, str, ExtractedResumeProfile],
        job_description: Union[JobDescriptionSkills, ParsedJobDescription, JobDescriptionInput, str],
        required_weight: float = 0.70,
        preferred_weight: float = 0.30,
    ) -> SkillCompatibilityResult:
        """Compares candidate skills against job required and preferred skills with explainable scoring.

        Args:
            candidate_skills: Candidate skills (list, set, CategorizedSkills, raw text, or Profile).
            job_description: Target job description (JobDescriptionSkills, ParsedJobDescription, or raw text).
            required_weight: Importance weighting of required skills (default: 0.70).
            preferred_weight: Importance weighting of preferred skills (default: 0.30).

        Returns:
            SkillCompatibilityResult with transparent score, matched skills, and missing skills.
        """
        # Normalize weights
        total_w = required_weight + preferred_weight
        if total_w > 0:
            req_w = required_weight / total_w
            pref_w = preferred_weight / total_w
        else:
            req_w, pref_w = 0.70, 0.30

        # 1. Normalize and extract candidate skills
        cand_skill_names: Set[str] = set()

        if isinstance(candidate_skills, ExtractedResumeProfile):
            cand_skill_names.update(candidate_skills.skills.all_skills)
            for proj in candidate_skills.projects:
                cand_skill_names.update(proj.tech_stack)
        elif isinstance(candidate_skills, CategorizedSkills):
            cand_skill_names.update(candidate_skills.all_skills)
        elif isinstance(candidate_skills, str):
            extracted = self.skill_matcher.extract_skills(candidate_skills)
            cand_skill_names.update(extracted.all_skills)
        elif isinstance(candidate_skills, (list, set, tuple)):
            for item in candidate_skills:
                if not item or not isinstance(item, str) or not item.strip():
                    continue
                matches = self.skill_matcher.extract_skills_detailed(item)
                if matches:
                    for m in matches:
                        cand_skill_names.add(m.canonical)
                else:
                    cand_skill_names.add(item.strip())
        else:
            raise TypeError(f"Unsupported candidate_skills type: {type(candidate_skills)}")

        cand_map: Dict[str, str] = {s.lower(): s for s in cand_skill_names}

        # 2. Extract and partition job skills into required and preferred
        if isinstance(job_description, JobDescriptionSkills):
            raw_req = list(job_description.required_skills)
            raw_pref = list(job_description.preferred_skills)
        elif isinstance(job_description, ParsedJobDescription):
            raw_req = list(job_description.required_skills)
            raw_pref = list(job_description.preferred_skills)
            if not raw_req and not raw_pref and job_description.skills.all_skills:
                raw_req = list(job_description.skills.all_skills)
        elif isinstance(job_description, (JobDescriptionInput, str)):
            parsed = self.jd_parser.parse(job_description)
            raw_req = list(parsed.required_skills)
            raw_pref = list(parsed.preferred_skills)
            if not raw_req and not raw_pref and parsed.skills.all_skills:
                raw_req = list(parsed.skills.all_skills)
        else:
            raise TypeError(f"Unsupported job_description type: {type(job_description)}")

        req_set: Set[str] = set()
        for r in raw_req:
            if r and isinstance(r, str) and r.strip():
                matches = self.skill_matcher.extract_skills_detailed(r)
                if matches:
                    for m in matches:
                        req_set.add(m.canonical)
                else:
                    req_set.add(r.strip())

        pref_set: Set[str] = set()
        for p in raw_pref:
            if p and isinstance(p, str) and p.strip():
                matches = self.skill_matcher.extract_skills_detailed(p)
                if matches:
                    for m in matches:
                        if m.canonical not in req_set:
                            pref_set.add(m.canonical)
                else:
                    if p.strip() not in req_set:
                        pref_set.add(p.strip())

        # 3. Match candidate skills against required & preferred sets
        matched_required: List[str] = []
        missing_required: List[str] = []

        for req_skill in sorted(req_set):
            req_lower = req_skill.lower()
            if req_lower in cand_map:
                matched_required.append(cand_map[req_lower])
            else:
                found = False
                for c_lower, orig in cand_map.items():
                    if req_lower in c_lower or c_lower in req_lower:
                        matched_required.append(orig)
                        found = True
                        break
                if not found:
                    missing_required.append(req_skill)

        matched_preferred: List[str] = []
        missing_preferred: List[str] = []

        for pref_skill in sorted(pref_set):
            pref_lower = pref_skill.lower()
            if pref_lower in cand_map:
                matched_preferred.append(cand_map[pref_lower])
            else:
                found = False
                for c_lower, orig in cand_map.items():
                    if pref_lower in c_lower or c_lower in pref_lower:
                        matched_preferred.append(orig)
                        found = True
                        break
                if not found:
                    missing_preferred.append(pref_skill)

        matched_required = sorted(set(matched_required))
        missing_required = sorted(set(missing_required))
        matched_preferred = sorted(set(matched_preferred))
        missing_preferred = sorted(set(missing_preferred))
        matched_all = sorted(set(matched_required) | set(matched_preferred))

        # 4. Score Calculation
        n_req = len(req_set)
        n_pref = len(pref_set)

        if n_req > 0:
            req_match_score = (len(matched_required) / n_req) * 100.0
        else:
            req_match_score = 100.0 if cand_skill_names else 0.0

        if n_pref > 0:
            pref_match_score = (len(matched_preferred) / n_pref) * 100.0
        else:
            pref_match_score = 100.0 if (n_req > 0 and len(matched_required) > 0) else 0.0

        if n_req > 0 and n_pref > 0:
            compatibility_score = (req_w * req_match_score) + (pref_w * pref_match_score)
        elif n_req > 0 and n_pref == 0:
            compatibility_score = req_match_score
        elif n_req == 0 and n_pref > 0:
            compatibility_score = pref_match_score
        else:
            compatibility_score = 0.0

        compatibility_score = round(max(0.0, min(100.0, compatibility_score)), 1)
        req_match_score = round(max(0.0, min(100.0, req_match_score)), 1)
        pref_match_score = round(max(0.0, min(100.0, pref_match_score)), 1)

        # 5. Build Transparent Human-Readable Explanation
        explanation = self._build_skill_explanation(
            total_score=compatibility_score,
            req_score=req_match_score,
            pref_score=pref_match_score,
            req_weight=req_w,
            pref_weight=pref_w,
            matched_req=matched_required,
            missing_req=missing_required,
            total_req=n_req,
            matched_pref=matched_preferred,
            missing_pref=missing_preferred,
            total_pref=n_pref,
        )

        return SkillCompatibilityResult(
            compatibility_score=compatibility_score,
            matched_skills=matched_all,
            matched_required_skills=matched_required,
            matched_preferred_skills=matched_preferred,
            missing_required_skills=missing_required,
            missing_preferred_skills=missing_preferred,
            required_match_score=req_match_score,
            preferred_match_score=pref_match_score,
            required_weight=round(req_w, 2),
            preferred_weight=round(pref_w, 2),
            explanation=explanation,
        )

    def _build_skill_explanation(
        self,
        total_score: float,
        req_score: float,
        pref_score: float,
        req_weight: float,
        pref_weight: float,
        matched_req: List[str],
        missing_req: List[str],
        total_req: int,
        matched_pref: List[str],
        missing_pref: List[str],
        total_pref: int,
    ) -> str:
        """Builds a step-by-step mathematical and textual explanation for the skill match."""
        lines: List[str] = [
            f"Compatibility Score: {total_score}%",
            "",
            "Transparent Scoring Formula:",
        ]

        if total_req > 0 and total_pref > 0:
            lines.append(
                f"- Required Skills ({int(round(req_weight * 100))}% weight): Matched {len(matched_req)} of {total_req} ({req_score}%) "
                f"-> Contribution: {round(req_weight * req_score, 1)} pts"
            )
            lines.append(
                f"- Preferred Skills ({int(round(pref_weight * 100))}% weight): Matched {len(matched_pref)} of {total_pref} ({pref_score}%) "
                f"-> Contribution: {round(pref_weight * pref_score, 1)} pts"
            )
            lines.append(
                f"Calculation: ({req_weight:.2f} * {req_score}) + ({pref_weight:.2f} * {pref_score}) = {total_score} / 100.0"
            )
        elif total_req > 0:
            lines.append(
                f"- Required Skills (100% weight): Matched {len(matched_req)} of {total_req} ({req_score}%) "
                f"-> Score: {total_score} pts"
            )
        elif total_pref > 0:
            lines.append(
                f"- Preferred Skills (100% weight): Matched {len(matched_pref)} of {total_pref} ({pref_score}%) "
                f"-> Score: {total_score} pts"
            )
        else:
            lines.append("- No technical skills specified in job description.")

        lines.append("")
        lines.append("Skill Breakdown:")
        lines.append(f"  * Matched Required ({len(matched_req)}): {', '.join(matched_req) if matched_req else 'None'}")
        lines.append(f"  * Missing Required ({len(missing_req)}): {', '.join(missing_req) if missing_req else 'None'}")
        lines.append(f"  * Matched Preferred ({len(matched_pref)}): {', '.join(matched_pref) if matched_pref else 'None'}")
        lines.append(f"  * Missing Preferred ({len(missing_pref)}): {', '.join(missing_pref) if missing_pref else 'None'}")

        return "\n".join(lines)

    def match(
        self,
        resume: Union[ExtractedResumeProfile, DocumentParseResult, str, bytes],
        job_description: Union[JobDescriptionInput, str],
        weights_config: Optional[MatchWeightsConfig] = None,
    ) -> JobMatchResult:
        """Performs end-to-end ATS screening of a resume against a target job description.

        Args:
            resume: Candidate resume (Profile, DocumentParseResult, or text/path).
            job_description: Target job description text or input model.
            weights_config: Optional custom scoring weights.

        Returns:
            JobMatchResult containing overall score, breakdown, gaps, and strengths.
        """
        weights = weights_config or MatchWeightsConfig()
        profile = self._resolve_profile(resume)
        parsed_jd = self.jd_parser.parse(job_description)

        # 1. Skill Overlap & Gap Identification via match_skills
        skill_result = self.match_skills(
            candidate_skills=profile,
            job_description=parsed_jd,
            required_weight=0.70,
            preferred_weight=0.30,
        )

        matched_skills = skill_result.matched_skills
        matched_required = skill_result.matched_required_skills
        matched_preferred = skill_result.matched_preferred_skills
        missing_required = skill_result.missing_required_skills
        missing_preferred = skill_result.missing_preferred_skills
        missing_skills = sorted(set(missing_required) | set(missing_preferred))

        total_jd_skills = len(matched_skills) + len(missing_skills)
        skill_overlap_ratio = (len(matched_skills) / total_jd_skills) if total_jd_skills > 0 else (1.0 if profile.skills.all_skills else 0.0)
        skill_score = skill_result.compatibility_score

        # 2. Text / Lexical TF-IDF Similarity
        # Combine candidate summary, skills, experience and projects for dense text representation
        resume_corpus = (
            f"{profile.summary or ''}\n"
            f"{' '.join(profile.skills.all_skills)}\n"
            f"{' '.join(p.title + ' ' + (p.description or '') for p in profile.projects)}\n"
            f"{' '.join(e.title + ' ' + (e.description or '') for e in profile.experience)}"
        ).strip()

        text_similarity = calculate_tfidf_similarity(resume_corpus, parsed_jd.raw_text)

        # 3. Experience Match Evaluation
        cand_exp = profile.total_experience_years
        req_exp = parsed_jd.required_experience_years

        if req_exp <= 0.0:
            exp_score = 100.0
            exp_comment = "No strict prior experience required. Candidate meets the criteria."
        elif cand_exp >= req_exp:
            exp_score = 100.0
            exp_comment = f"Candidate exceeds experience requirement ({cand_exp} yrs vs {req_exp} yrs required)."
        else:
            ratio = cand_exp / req_exp
            exp_score = round(max(30.0, ratio * 100.0), 1)
            exp_comment = f"Candidate has {cand_exp} yrs experience; role requests {req_exp} yrs."

        # 4. Education Match Evaluation
        cand_degrees = [e.degree.lower() for e in profile.education]
        edu_score = 50.0  # Neutral baseline
        edu_comment = "General educational background provided."

        if not parsed_jd.preferred_degrees:
            edu_score = 100.0
            edu_comment = "No specific educational constraints mentioned in job description."
        else:
            # Check for CS / Engineering degree match
            has_cs = any(
                any(cs_kw in deg for cs_kw in ["tech", "science", "engineering", "bca", "mca", "computer"])
                for deg in cand_degrees
            )
            has_degree = len(profile.education) > 0

            if has_cs:
                edu_score = 100.0
                edu_comment = "Candidate holds a relevant Technical / Computer Science degree."
            elif has_degree:
                edu_score = 75.0
                edu_comment = "Candidate has a completed degree in an allied discipline."
            else:
                edu_score = 40.0
                edu_comment = "No formal degree credentials explicitly identified."

        # 5. Overall Weighted Composite Match Score
        # If candidate has zero skills and empty text: 0.0
        if not profile.skills.all_skills and not resume_corpus:
            overall_score = 0.0
        else:
            overall_score = (
                (weights.skill_weight * skill_score)
                + (weights.text_sim_weight * text_similarity)
                + (weights.experience_weight * exp_score)
                + (weights.education_weight * edu_score)
            )

        overall_score = round(max(0.0, min(100.0, overall_score)), 1)

        # 6. Qualitative Tier
        if overall_score >= 75.0:
            match_tier = "Strong Fit"
        elif overall_score >= 55.0:
            match_tier = "Good Fit"
        elif overall_score >= 35.0:
            match_tier = "Moderate Fit"
        else:
            match_tier = "Low Fit"

        # 7. Strengths & Gaps Construction
        strengths: List[str] = []
        gaps: List[str] = []

        if matched_skills:
            strengths.append(
                f"Possesses {len(matched_skills)} core requested skills: {', '.join(matched_skills[:6])}"
                + ("..." if len(matched_skills) > 6 else "")
            )
        if cand_exp >= req_exp and req_exp > 0.0:
            strengths.append(f"Meets or exceeds experience requirement ({cand_exp} years).")
        if edu_score >= 90.0:
            strengths.append("Educational background aligns directly with the target role.")

        if missing_skills:
            gaps.append(
                f"Missing {len(missing_skills)} requested technical skills: {', '.join(missing_skills[:6])}"
                + ("..." if len(missing_skills) > 6 else "")
            )
        if cand_exp < req_exp:
            gaps.append(f"Experience deficit: {cand_exp} years vs {req_exp} years requested.")
        if not profile.skills.all_skills:
            gaps.append("No technical skills were detected from the resume.")

        # 8. Summary Explanation
        summary_explanation = self._build_summary(
            tier=match_tier,
            score=overall_score,
            job_title=parsed_jd.title or "Target Position",
            matched_count=len(matched_skills),
            total_req_count=total_jd_skills,
            cand_exp=cand_exp,
            req_exp=req_exp,
            missing_skills=missing_skills,
        )

        return JobMatchResult(
            candidate_name=profile.name,
            job_title=parsed_jd.title,
            overall_match_score=overall_score,
            match_tier=match_tier,
            matched_skills=matched_skills,
            matched_required_skills=matched_required,
            matched_preferred_skills=matched_preferred,
            missing_skills=missing_skills,
            missing_required_skills=missing_required,
            missing_preferred_skills=missing_preferred,
            skill_overlap_ratio=round(skill_overlap_ratio, 2),
            candidate_experience_years=cand_exp,
            required_experience_years=req_exp,
            experience_fit_comment=exp_comment,
            education_fit_comment=edu_comment,
            strengths=strengths,
            gaps=gaps,
            detailed_breakdown=MatchScoreBreakdown(
                skill_match_score=round(skill_score, 1),
                required_skill_score=round(skill_result.required_match_score, 1),
                preferred_skill_score=round(skill_result.preferred_match_score, 1),
                text_similarity_score=round(text_similarity, 1),
                experience_match_score=round(exp_score, 1),
                education_match_score=round(edu_score, 1),
                weights_applied={
                    "skill_weight": weights.skill_weight,
                    "text_sim_weight": weights.text_sim_weight,
                    "experience_weight": weights.experience_weight,
                    "education_weight": weights.education_weight,
                },
            ),
            summary_explanation=summary_explanation,
            score_explanation=skill_result.explanation,
        )

    def _build_summary(
        self,
        tier: str,
        score: float,
        job_title: str,
        matched_count: int,
        total_req_count: int,
        cand_exp: float,
        req_exp: float,
        missing_skills: List[str],
    ) -> str:
        """Generates an executive ATS screening verdict."""
        if score == 0.0:
            return f"Low Fit (0.0%): Insufficient technical content found on resume to match {job_title}."

        verdict = f"{tier} ({score}% match for {job_title}). "

        if total_req_count > 0:
            verdict += f"Candidate matches {matched_count} out of {total_req_count} skills highlighted in the job posting. "

        if req_exp > 0.0:
            if cand_exp >= req_exp:
                verdict += f"Candidate meets the {req_exp}-year experience requirement. "
            else:
                verdict += f"Candidate has {cand_exp} years, which is below the requested {req_exp} years. "

        if missing_skills:
            top_missing = missing_skills[:4]
            verdict += f"Primary skill gaps to address: {', '.join(top_missing)}."

        return verdict.strip()


# Global singleton instance
_DEFAULT_MATCHER: Optional[ResumeJobMatcher] = None


def get_resume_job_matcher() -> ResumeJobMatcher:
    """Returns or initializes the default ResumeJobMatcher singleton."""
    global _DEFAULT_MATCHER
    if _DEFAULT_MATCHER is None:
        _DEFAULT_MATCHER = ResumeJobMatcher()
    return _DEFAULT_MATCHER


def match_resume_to_job(
    resume: Union[ExtractedResumeProfile, DocumentParseResult, str, bytes],
    job_description: Union[JobDescriptionInput, str],
    weights_config: Optional[MatchWeightsConfig] = None,
) -> JobMatchResult:
    """Convenience function for end-to-end resume-to-job ATS matching."""
    return get_resume_job_matcher().match(resume, job_description, weights_config)


def match_resume_skills(
    candidate_skills: Union[List[str], Set[str], CategorizedSkills, str, ExtractedResumeProfile],
    job_description: Union[JobDescriptionSkills, ParsedJobDescription, JobDescriptionInput, str],
    required_weight: float = 0.70,
    preferred_weight: float = 0.30,
) -> SkillCompatibilityResult:
    """Convenience function for transparent skill-level compatibility scoring."""
    return get_resume_job_matcher().match_skills(
        candidate_skills=candidate_skills,
        job_description=job_description,
        required_weight=required_weight,
        preferred_weight=preferred_weight,
    )
