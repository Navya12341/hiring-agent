"""
AI-powered candidate summarization service.
Generates a concise summary, strengths, weaknesses, and a hiring recommendation.
"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import CandidateSummary, ParsedResume, ScoreBreakdown
from app.services.llm_client import get_llm
from app.utils.logger import get_logger
from app.utils.retry import async_retry

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an expert technical recruiter. Analyze the candidate profile and return ONLY a JSON object.

JSON schema:
{
  "summary": "2-3 sentence professional overview of the candidate",
  "strengths": ["strength 1", "strength 2", "strength 3"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "hiring_recommendation": "One clear sentence recommending or not recommending hire"
}

Rules:
- Be specific and factual — reference actual skills/projects from the profile.
- strengths: list 3-5 concrete strengths.
- weaknesses: list 2-3 honest gaps or concerns.
- hiring_recommendation: must be direct and actionable.
- Return ONLY the JSON object, no markdown, no explanation.
"""


@async_retry(max_attempts=3, base_delay=1.0, exceptions=(Exception,))
async def generate_candidate_summary(
    parsed_resume: ParsedResume,
    score_breakdown: ScoreBreakdown,
    job_description: str = "",
) -> CandidateSummary:
    """
    Use the LLM to produce a structured candidate evaluation summary.

    Args:
        parsed_resume:   Structured candidate data.
        score_breakdown: Computed score details.
        job_description: Optional JD for context-aware analysis.

    Returns:
        CandidateSummary with summary, strengths, weaknesses, and recommendation.
    """
    llm = get_llm()

    profile_text = _build_profile_text(parsed_resume, score_breakdown, job_description)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=profile_text),
    ]

    response = await llm.ainvoke(messages)
    raw_json = _clean_json(response.content)

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.error(f"Summary LLM returned invalid JSON: {raw_json[:200]}")
        raise ValueError(f"Summary JSON parse error: {exc}") from exc

    summary = CandidateSummary(
        summary=data.get("summary", ""),
        strengths=data.get("strengths", []),
        weaknesses=data.get("weaknesses", []),
        hiring_recommendation=data.get("hiring_recommendation", ""),
    )

    logger.info(
        f"Summary generated for {parsed_resume.candidate_name} — "
        f"{len(summary.strengths)} strengths, {len(summary.weaknesses)} weaknesses"
    )
    return summary


def _build_profile_text(
    resume: ParsedResume,
    score: ScoreBreakdown,
    jd: str,
) -> str:
    """Build a compact text representation of the candidate profile for the LLM."""
    lines = [
        f"Candidate: {resume.candidate_name}",
        f"Experience: {resume.years_of_experience} years",
        f"Skills: {', '.join(resume.skills[:20])}",
        f"Score: {score.total}/100",
        f"  - Skills: {score.skills_score}/40",
        f"  - Experience: {score.experience_score}/30",
        f"  - Projects: {score.projects_score}/15",
        f"  - Certifications: {score.certifications_score}/15",
    ]

    if resume.education:
        edu_str = ", ".join(
            f"{e.degree} @ {e.institution}" for e in resume.education[:3]
        )
        lines.append(f"Education: {edu_str}")

    if resume.projects:
        proj_str = ", ".join(p.name for p in resume.projects[:4])
        lines.append(f"Projects: {proj_str}")

    if resume.certifications:
        cert_str = ", ".join(c.name for c in resume.certifications[:5])
        lines.append(f"Certifications: {cert_str}")

    if jd:
        lines.append(f"\nJob Description (excerpt):\n{jd[:500]}")

    return "\n".join(lines)


def _clean_json(text: str) -> str:
    """Strip markdown fences and leading/trailing whitespace."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text
