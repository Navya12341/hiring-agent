"""
Resume Scoring Engine — deterministic, reusable scoring module.

Scoring weights:
  Skills match        40 %
  Work experience     30 %
  Projects            15 %
  Certifications      15 %

All weights are configurable via environment variables for easy tuning.
"""

import os
from typing import Optional

from app.models.schemas import ParsedResume, ScoreBreakdown
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Weight configuration (overridable via env) ─────────────────────────────────
WEIGHT_SKILLS = float(os.getenv("SCORE_WEIGHT_SKILLS", "40"))
WEIGHT_EXPERIENCE = float(os.getenv("SCORE_WEIGHT_EXPERIENCE", "30"))
WEIGHT_PROJECTS = float(os.getenv("SCORE_WEIGHT_PROJECTS", "15"))
WEIGHT_CERTIFICATIONS = float(os.getenv("SCORE_WEIGHT_CERTS", "15"))

# ── Thresholds ─────────────────────────────────────────────────────────────────
MAX_EXPERIENCE_YEARS = float(os.getenv("MAX_EXPERIENCE_YEARS", "10"))
MAX_PROJECTS = int(os.getenv("MAX_PROJECTS", "5"))
MAX_CERTS = int(os.getenv("MAX_CERTS", "5"))

# Common "must-have" skills used when no job description is provided
DEFAULT_SOUGHT_SKILLS: list[str] = [
    "python", "java", "javascript", "typescript", "react", "node",
    "sql", "nosql", "mongodb", "postgresql", "docker", "kubernetes",
    "aws", "azure", "gcp", "machine learning", "deep learning",
    "fastapi", "django", "flask", "git", "ci/cd", "rest", "api",
    "data structures", "algorithms", "system design",
]


def score_resume(
    parsed_resume: ParsedResume,
    job_description: Optional[str] = None,
) -> ScoreBreakdown:
    """
    Compute a deterministic score (0–100) for the parsed resume.

    Args:
        parsed_resume:   Structured candidate data.
        job_description: Optional JD text used to derive required skills.

    Returns:
        ScoreBreakdown with per-category scores and a total.
    """
    sought_skills = _extract_skills_from_jd(job_description) if job_description else DEFAULT_SOUGHT_SKILLS

    skills_score = _score_skills(parsed_resume.skills, sought_skills)
    experience_score = _score_experience(parsed_resume.years_of_experience)
    projects_score = _score_projects(len(parsed_resume.projects))
    certs_score = _score_certifications(len(parsed_resume.certifications))

    total = round(skills_score + experience_score + projects_score + certs_score, 2)

    breakdown = ScoreBreakdown(
        skills_score=skills_score,
        experience_score=experience_score,
        projects_score=projects_score,
        certifications_score=certs_score,
        total=total,
    )

    logger.info(
        f"Score breakdown — skills: {skills_score}, experience: {experience_score}, "
        f"projects: {projects_score}, certs: {certs_score}, TOTAL: {total}"
    )
    return breakdown


# ── Sub-scorers ────────────────────────────────────────────────────────────────

def _score_skills(
    candidate_skills: list[str],
    sought_skills: list[str],
) -> float:
    """
    Skills match score (0 – WEIGHT_SKILLS).
    Ratio of matched skills to total sought skills, scaled to max weight.
    """
    if not sought_skills:
        return WEIGHT_SKILLS  # No JD → full credit

    candidate_lower = {s.lower().strip() for s in candidate_skills}
    sought_lower = {s.lower().strip() for s in sought_skills}

    matched = 0
    for skill in sought_lower:
        # Partial-match: "machine learning" matches "ml" etc.
        if any(skill in c or c in skill for c in candidate_lower):
            matched += 1

    ratio = matched / len(sought_lower)
    return round(ratio * WEIGHT_SKILLS, 2)


def _score_experience(years: float) -> float:
    """
    Experience score (0 – WEIGHT_EXPERIENCE).
    Linear scale up to MAX_EXPERIENCE_YEARS, then capped.
    """
    if years <= 0:
        return 0.0
    ratio = min(years / MAX_EXPERIENCE_YEARS, 1.0)
    return round(ratio * WEIGHT_EXPERIENCE, 2)


def _score_projects(project_count: int) -> float:
    """
    Projects score (0 – WEIGHT_PROJECTS).
    Each project adds weight; capped at MAX_PROJECTS.
    """
    if project_count <= 0:
        return 0.0
    ratio = min(project_count / MAX_PROJECTS, 1.0)
    return round(ratio * WEIGHT_PROJECTS, 2)


def _score_certifications(cert_count: int) -> float:
    """
    Certifications score (0 – WEIGHT_CERTIFICATIONS).
    Each certification adds weight; capped at MAX_CERTS.
    """
    if cert_count <= 0:
        return 0.0
    ratio = min(cert_count / MAX_CERTS, 1.0)
    return round(ratio * WEIGHT_CERTIFICATIONS, 2)


# ── JD skill extractor ─────────────────────────────────────────────────────────

def _extract_skills_from_jd(jd_text: str) -> list[str]:
    """
    Naive keyword extraction from job description.
    Matches known technology keywords in the JD text.
    """
    jd_lower = jd_text.lower()
    known_keywords = [
        "python", "java", "javascript", "typescript", "golang", "rust", "c++",
        "react", "angular", "vue", "nextjs", "node", "express", "fastapi",
        "django", "flask", "spring", "hibernate",
        "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
        "docker", "kubernetes", "terraform", "ansible",
        "aws", "azure", "gcp", "lambda", "s3", "ec2",
        "machine learning", "deep learning", "pytorch", "tensorflow", "nlp",
        "git", "ci/cd", "jenkins", "github actions", "rest", "graphql", "grpc",
        "microservices", "kafka", "rabbitmq", "celery",
        "data structures", "algorithms", "system design", "api",
    ]
    return [kw for kw in known_keywords if kw in jd_lower] or DEFAULT_SOUGHT_SKILLS
