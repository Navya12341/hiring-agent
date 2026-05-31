"""
AI-powered interview question generator.
Produces personalized easy / medium / hard questions based on the candidate's
skills, projects, and experience level.
"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import InterviewQuestions, ParsedResume
from app.services.llm_client import get_llm
from app.utils.logger import get_logger
from app.utils.retry import async_retry

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a senior technical interviewer. Generate interview questions personalized to this candidate.

Return ONLY a JSON object with this schema:
{
  "easy": ["question 1", "question 2", "question 3"],
  "medium": ["question 1", "question 2", "question 3"],
  "hard": ["question 1", "question 2", "question 3"]
}

Rules:
- easy:   Basic concept checks (3-4 questions). Suitable for a 30-min phone screen.
- medium: Applied problem-solving related to their stated skills (3-4 questions).
- hard:   Deep-dive system design / architecture questions tailored to their projects (3 questions).
- Questions MUST reference the candidate's actual skills and projects — no generic questions.
- Return ONLY the JSON object, no markdown fences, no explanation.
"""


@async_retry(max_attempts=3, base_delay=1.0, exceptions=(Exception,))
async def generate_interview_questions(
    parsed_resume: ParsedResume,
    job_description: str = "",
) -> InterviewQuestions:
    """
    Generate tiered interview questions tailored to the candidate.

    Args:
        parsed_resume:   Structured candidate data.
        job_description: Optional JD to align questions with role requirements.

    Returns:
        InterviewQuestions with easy / medium / hard question lists.
    """
    llm = get_llm()

    candidate_context = _build_context(parsed_resume, job_description)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=candidate_context),
    ]

    response = await llm.ainvoke(messages)
    raw_json = _clean_json(response.content)

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.error(f"Interview questions LLM returned invalid JSON: {raw_json[:200]}")
        raise ValueError(f"Interview questions JSON parse error: {exc}") from exc

    questions = InterviewQuestions(
        easy=data.get("easy", []),
        medium=data.get("medium", []),
        hard=data.get("hard", []),
    )

    logger.info(
        f"Interview questions generated — "
        f"easy: {len(questions.easy)}, "
        f"medium: {len(questions.medium)}, "
        f"hard: {len(questions.hard)}"
    )
    return questions


def _build_context(resume: ParsedResume, jd: str) -> str:
    """Build a compact candidate context string for the LLM."""
    parts = [
        f"Candidate: {resume.candidate_name}",
        f"Experience: {resume.years_of_experience} years",
        f"Skills: {', '.join(resume.skills[:25])}",
    ]

    if resume.projects:
        proj_details = []
        for p in resume.projects[:4]:
            tech_str = ", ".join(p.technologies[:5]) if p.technologies else "N/A"
            proj_details.append(f"  - {p.name}: {p.description[:120]} (Tech: {tech_str})")
        parts.append("Projects:\n" + "\n".join(proj_details))

    if resume.certifications:
        cert_names = ", ".join(c.name for c in resume.certifications[:5])
        parts.append(f"Certifications: {cert_names}")

    if jd:
        parts.append(f"\nTarget Role (from JD excerpt):\n{jd[:400]}")

    return "\n".join(parts)


def _clean_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text
