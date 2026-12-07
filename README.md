# AI-Powered Resume Screening & Job Recommendation System

A placement-level, production-grade AI/ML system designed to bridge the gap between job seekers and recruiters using explainable Natural Language Processing (NLP) and vector embeddings.

---

## 📌 Project Overview

This project implements an intelligent, transparent **Applicant Tracking System (ATS)** and **Career Recommender Engine**:

- **For Candidates:** Analyzes resumes against target Job Descriptions (JDs), delivers multi-dimensional match scoring (dense semantic + sparse lexical similarity), highlights missing critical skills, and provides structured learning roadmaps.
- **For Recruiters:** Automates resume ingestion, extracts structured candidate profiles, and objectively ranks candidates with defensible explanations.

Unlike basic LLM/API wrappers, this system is built on **ground-truth NLP algorithms** (Sentence-Transformers, TF-IDF, spaCy custom entity-ruler taxonomy, and vector similarity search).

---

## 🏗️ System Architecture

```
User / Recruiter
       │
       ▼
React Frontend (Vite + Tailwind CSS)
       │
       ▼  REST API (JSON)
FastAPI Backend
       ├── Ingestion: Document Parsers (pdfplumber, python-docx)
       ├── Extraction: spaCy NER & Domain Skill Taxonomy
       ├── Core Matching:
       │     ├── Dense Semantic Similarity (Sentence-BERT: all-MiniLM-L6-v2) [40%]
       │     ├── Sparse Lexical Similarity (TF-IDF Vectorizer) [30%]
       │     └── Explicit Skill Overlap Ratio [30%]
       ├── Recommendation: Vector Search across Benchmark Job Corpus
       ├── Gap Analysis: Set-difference & Importance-Weighted Taxonomy
       └── Persistence: SQLite / PostgreSQL via SQLAlchemy
```

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.10+, FastAPI, Pydantic, Uvicorn |
| **Core ML / NLP** | spaCy, Sentence-Transformers (`all-MiniLM-L6-v2`), scikit-learn (TF-IDF), NumPy |
| **Document Ingestion** | pdfplumber, python-docx |
| **Database** | SQLite (Dev) / PostgreSQL (Prod), SQLAlchemy ORM |
| **Frontend** | React (Vite), Tailwind CSS, Lucide Icons |
| **Testing** | pytest |

---

## 📁 Directory Structure

```
AI-Resume-Job-Recommender/
├── .gitignore
├── README.md
├── requirements.txt
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── endpoints/
│   │   │       └── __init__.py
│   │   ├── core/
│   │   │   └── __init__.py          # Parsers, matchers, recommenders
│   │   ├── db/
│   │   │   └── __init__.py          # Database models & connections
│   │   ├── schemas/
│   │   │   └── __init__.py          # Pydantic schemas
│   │   └── data/
│   │       ├── skills/              # Categorized skills taxonomy
│   │       └── jobs/                # Curated job posting corpus
│   ├── tests/
│   │   └── __init__.py              # Automated test suites
│   └── requirements.txt
├── docs/                            # Architecture diagrams & interview prep notes
└── frontend/                        # Web interface (React + Vite)
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10 or higher installed.

### 2. Activate Virtual Environment (Windows)
A virtual environment `.venv` is configured in the root directory.

* **PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(If script execution is disabled, run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` first)*

* **Command Prompt (cmd):**
  ```cmd
  .\.venv\Scripts\activate.bat
  ```

* **Git Bash:**
  ```bash
  source .venv/Scripts/activate
  ```

### 3. Install Dependencies
```powershell
pip install -r backend/requirements.txt
```

### 4. Run Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v
```

---

## 🧠 NLP Skill Extraction Engines

### 1. Resume Skill Extractor (`backend/app/core/skill_extractor.py`)
- **Taxonomy-Driven**: Normalizes 150+ skills across 6 technical domains (Languages, Frameworks & Libraries, Databases, Cloud & DevOps, Core CS & AI/ML, Soft Skills).
- **Variant Normalization**: Seamlessly resolves synonyms, hyphenations, and acronyms (`ML` / `Machine-Learning` $\to$ `Machine Learning`).
- **Boundary Safety**: Prevents isolated character false positives (e.g. `C` vs `Company` / `C++`, `Go` vs `going`, `R` vs `R&D`).

### 2. Job Description Skill Extractor (`backend/app/core/jd_skill_extractor.py`)
- **Section & Cue Awareness**: Differentiates between **Required** and **Preferred** qualifications via header parsing (`Required Qualifications:` vs `Preferred Qualifications:`), inline bullet prefixes (`Required: ...`, `Nice to have: ...`), and sentence-level cues (`is a plus`, `must have`).
- **Precedence & Deduplication**: Resolves conflicting mentions (explicit requirements take precedence over preferred mentions) and guarantees disjoint output sets.
- **Categorized Breakdown**: Delivers structured outputs (`required_skills`, `preferred_skills`, `all_skills`, `categorized_required`, `categorized_preferred`, `skill_details`).

---

## ⚖️ Resume-to-Job Matching Engine (`backend/app/core/matcher.py`)

Provides deterministic, transparent, and explainable compatibility scoring comparing candidate skills against job requirements:

### 1. Skill Compatibility Formula
$$\text{Skill Score} = (W_{\text{req}} \times S_{\text{req}}) + (W_{\text{pref}} \times S_{\text{pref}})$$

- **Required Skills Weight ($W_{\text{req}} = 0.70$ / $70\%$)**: Mandatory criteria heavily influence the match.
- **Preferred Skills Weight ($W_{\text{pref}} = 0.30$ / $30\%$)**: Nice-to-have or bonus skills provide supplementary points.
- **Required Match Score ($S_{\text{req}}$)**: $\frac{|M_{\text{req}}|}{|R|} \times 100$
- **Preferred Match Score ($S_{\text{pref}}$)**: $\frac{|M_{\text{pref}}|}{|P|} \times 100$

### 2. Explainable Candidate Output
- **`matched_required_skills`**: Mandatory skills confirmed in resume.
- **`missing_required_skills`**: Critical gaps that must be satisfied for the role.
- **`matched_preferred_skills`**: Bonus skills that elevate candidate ranking.
- **`missing_preferred_skills`**: Optional skills that candidate can acquire to reach $100.0\%$.
- **`score_explanation`**: Plain-text breakdown showing exact arithmetic contributions and actionable next steps.

---

## 🎯 Job Role Recommendation Engine (`backend/app/core/recommender.py`)

Recommends suitable career paths and job roles to candidates based on skills extracted from their resume, evaluating compatibility against a configurable benchmark role taxonomy using deterministic, mathematically defensible scoring:

### 1. Architecture & Module Reuse
- **No Duplicate Logic**: Reuses `SkillMatcher` (`TaxonomySkillExtractor`) for skill extraction, boundary protection, and alias normalization (e.g. `ML` $\to$ `Machine Learning`, `k8s` $\to$ `Kubernetes`, `postgres` $\to$ `PostgreSQL`).
- **Matching Reuse**: Reuses `ResumeJobMatcher.match_skills` to compare candidate skills against each role's required and preferred skill profiles.
- **Deduplication**: Automatically eliminates redundant skill variations and prevents score inflation.
- **Configurable Taxonomy**: Role definitions are maintained in a separate JSON configuration (`backend/app/data/jobs/job_roles.json`) or injected in-memory, making taxonomy expansion seamless.

### 2. Initial Role Taxonomy
Includes core industry benchmark roles with curated skill profiles:
- **Software Engineer**: Data Structures & Algorithms, Git, Object-Oriented Programming (Preferred: Python, Java, C++, SQL, Docker, System Design)
- **Python Developer**: Python, SQL, Git (Preferred: FastAPI, Django, Flask, PostgreSQL, Docker, Redis, REST API, Linux)
- **Data Analyst**: SQL, Python (Preferred: Pandas, NumPy, PostgreSQL, Problem Solving, Communication)
- **Data Scientist**: Python, Machine Learning, Pandas, NumPy (Preferred: Scikit-Learn, SQL, Deep Learning, DSA, R)
- **Machine Learning Engineer**: Python, Machine Learning, Scikit-Learn (Preferred: PyTorch, TensorFlow, Deep Learning, Docker, NLP, FastAPI)
- **AI Engineer**: Python, Deep Learning, Natural Language Processing (Preferred: PyTorch, LLMs, Hugging Face, LangChain, FastAPI, Docker)
- **Backend Developer**: REST API, SQL, Git (Preferred: Python, Node.js, FastAPI, PostgreSQL, MongoDB, Redis, Docker, System Design)
- **Full Stack Developer**: JavaScript, SQL, Git, REST API (Preferred: React, Node.js, TypeScript, Python, PostgreSQL, Docker, Tailwind CSS)
- **DevOps Engineer**: Docker, Linux, Git, CI/CD (Preferred: Kubernetes, AWS, Terraform, Ansible, Nginx, Shell, Python)
- **Cloud Engineer**: AWS, Docker, Linux, Terraform (Preferred: Kubernetes, CI/CD, Azure, GCP, Python, Shell, Nginx)
*(Also includes Frontend Developer, Web Developer, and Java Developer).*

### 3. Scoring & Explainability
- **Multi-Factor Profile Scoring**:
  $$\text{Fit Score} = (0.55 \times S_{\text{req}}) + (0.25 \times S_{\text{pref}}) + (0.15 \times A_{\text{proj}}) + (0.05 \times E_{\text{exp}})$$
  *(For pure skill inputs without projects/experience, evaluates $70\%$ Required / $30\%$ Preferred).*
- **Confidence Tiers**:
  - `Strong Match`: $\ge 70.0\%$
  - `Good Match`: $50.0\% - 69.9\%$
  - `Potential Fit`: $30.0\% - 49.9\%$
  - `Low Match`: $< 30.0\%$
- **Transparent Output**:
  - `matched_skills`: Confirmed candidate skills matching role requirements.
  - `missing_critical_skills`: Non-negotiable core skills the candidate lacks.
  - `breakdown`: Sub-scores for required skills, preferred skills, project alignment, and experience suitability.
  - `reasoning`: Natural language explanation detailing satisfaction ratio and recommended skills to acquire.

### 4. Code Example
```python
from backend.app.core.recommender import get_job_recommender

recommender = get_job_recommender()

# Recommend from extracted skills or profile
result = recommender.recommend_roles(
    profile=["python3", "k8s", "ML", "postgres", "fast-api", "ci cd"],
    top_k=3
)

for rec in result.recommendations:
    print(f"{rec.title}: {rec.fit_score}% ({rec.confidence_tier})")
    print(f"  Matched: {rec.matched_skills}")
    print(f"  Missing Critical: {rec.missing_critical_skills}")
    print(f"  Reasoning: {rec.reasoning}")
```

---

## 🔍 Skill Gap Analysis Engine (`backend/app/core/skill_gap.py`)

Provides precise, explainable skill gap identification comparing candidate competencies against target benchmark job roles or custom job postings:

### 1. Architecture & Module Reuse
- **Zero Duplication**:
  - Reuses `SkillMatcher` (`TaxonomySkillExtractor`) for token boundary enforcement and alias normalization (e.g. `k8s` $\to$ `Kubernetes`, `python3` $\to$ `Python`).
  - Reuses `ResumeJobMatcher.match_skills` for transparent set intersection and gap identification.
  - Reuses `JobRoleRecommender` for benchmark role taxonomy lookups.
  - Reuses `JobDescriptionSkillExtractor` for section-aware segmenting of raw job postings into required vs preferred requirements.
- **Dual Target Ingestion**: Seamlessly analyzes gaps against either a **selected benchmark role** (by title or role ID slug) or a **custom job description** (raw text or structured payload).

### 2. Required vs. Preferred Skill Distinction
Separates mandatory prerequisites from optional or complementary skills:
- **`matched_required_skills`**: Core skills candidate possesses.
- **`missing_required_skills` / `missing_important_skills`**: Non-negotiable missing core skills that must be prioritized.
- **`matched_preferred_skills`**: Nice-to-have or bonus skills satisfied.
- **`missing_preferred_skills` / `missing_optional_skills`**: Secondary/complementary skills candidate can acquire.

### 3. Quantitative Coverage Metrics
- **Overall Skill Coverage**:
  $$\text{Coverage} = \frac{|\text{Matched Skills}|}{|\text{All Target Skills}|} \times 100$$
- **Required Coverage ($S_{\text{req}}$)**:
  $$\text{Required Coverage} = \frac{|\text{Matched Required Skills}|}{|\text{Total Required Skills}|} \times 100$$
- **Preferred Coverage ($S_{\text{pref}}$)**:
  $$\text{Preferred Coverage} = \frac{|\text{Matched Preferred Skills}|}{|\text{Total Preferred Skills}|} \times 100$$
- **Weighted Coverage**:
  $$\text{Weighted Coverage} = (0.70 \times S_{\text{req}}) + (0.30 \times S_{\text{pref}})$$
- **Readiness Tiers**:
  - `Job Ready`: $\ge 80.0\%$ overall coverage or $100\%$ required coverage with $\ge 75\%$ weighted coverage.
  - `Near Ready`: $\ge 50.0\%$ overall coverage or $\ge 65\%$ required coverage.
  - `Skill Gap Exists`: Has partial matches requiring structured upskilling.
  - `Major Gap`: Minimal to no matching skills ($0\%$).

### 4. Code Example
```python
from backend.app.core.skill_gap import analyze_skill_gap

# Analyze gap against a benchmark role
result = analyze_skill_gap(
    candidate=["python3", "fast-api"],
    role_id="python_developer"
)

print(f"Target: {result.target_role} ({result.readiness_tier})")
print(f"Coverage: {result.skill_coverage_percentage}% (Required: {result.required_coverage_percentage}%)")
print(f"Matched: {result.matched_skills}")
print(f"Missing Core: {result.missing_important_skills}")
print(f"Missing Optional: {result.missing_optional_skills}")
print(f"Summary: {result.explanation}")
```

---

## 📅 Phased Development Plan
- [x] **Phase 0:** Project Scaffolding & Virtual Environment Setup
- [x] **Phase 1:** Document Ingestion Pipeline (PDF/DOCX Extraction & Sanitization)
- [x] **Phase 2:** Skill Taxonomy & Entity Information Extraction (Curated Taxonomy NLP & Alias Normalization)
- [x] **Phase 3:** Core Hybrid Matching Engine (TF-IDF Cosine Similarity + Skill Overlap Ratio)
- [x] **Phase 4:** Job Role Recommendation Engine (Taxonomy Matching, Explainable Scoring & Gaps)
- [x] **Phase 5:** Skill Gap Analysis Engine (Required vs Preferred Breakdown, Coverage & Gaps)
- [x] **Phase 6:** FastAPI REST API Integration Layer (Upload, Parse, Match, Recommend, Health)
- [ ] **Phase 7:** Database Layer (SQLite / SQLAlchemy)
- [ ] **Phase 8:** Modern Frontend Interface (React + Vite + Tailwind CSS)
- [ ] **Phase 9:** Placement Evaluation, Metrics & Interview Demo Guide


