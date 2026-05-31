"""
Resume parsing service.
Hybrid approach: regex for structured fields (email, phone) + LLM for
semantic extraction (skills, projects, education, experience).
"""

import json
import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import Certification, Education, ParsedResume, Project
from app.services.llm_client import get_llm
from app.utils.logger import get_logger
from app.utils.retry import async_retry

logger = get_logger(__name__)

# ── Regex patterns ─────────────────────────────────────────────────────────────

EMAIL_PATTERN = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", re.IGNORECASE
)
PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3}\)?[\s\-.]?)?\d{3}[\s\-.]?\d{4}"
)


# ── LLM prompt ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert resume parser. Extract structured information from the resume text.
Return ONLY a valid JSON object — no markdown fences, no explanation.

JSON schema:
{
  "candidate_name": "string",
  "skills": ["string"],
  "education": [
    {"degree": "string", "institution": "string", "year": "string or null", "gpa": "string or null"}
  ],
  "years_of_experience": float,
  "projects": [
    {"name": "string", "description": "string", "technologies": ["string"]}
  ],
  "certifications": [
    {"name": "string", "issuer": "string or null", "year": "string or null"}
  ]
}

Rules:
- years_of_experience: estimate from work history; 0 if student/fresher.
- skills: include all technical skills, programming languages, frameworks, tools.
- Extract up to 5 projects; if none found, use [].
- Extract certifications from sections like "Certifications", "Licenses", etc.
- candidate_name: full name from the top of the resume.
"""


@async_retry(max_attempts=3, base_delay=1.5, exceptions=(Exception,))
async def parse_resume_with_llm(raw_text: str) -> ParsedResume:
    """
    Parse raw resume text into a structured ParsedResume object.

    Strategy:
        1. Run regex extraction for email and phone (fast, deterministic).
        2. Send text to LLM for semantic field extraction.
        3. Merge both results into a validated ParsedResume.

    Args:
        raw_text: Cleaned plain text extracted from a resume PDF.

    Returns:
        A fully populated ParsedResume Pydantic model.
    """
    # ── Step 1: Regex extraction ───────────────────────────────────────────────
    email_match = EMAIL_PATTERN.search(raw_text)
    phone_match = PHONE_PATTERN.search(raw_text)

    email: Optional[str] = email_match.group(0) if email_match else None
    phone: Optional[str] = phone_match.group(0) if phone_match else None

    logger.info(f"Regex extraction — email: {email}, phone: {phone}")

    # ── Step 2: LLM semantic extraction ───────────────────────────────────────
    llm = get_llm()

    # Truncate to avoid exceeding token limits (~6000 chars ≈ ~1500 tokens)
    truncated_text = raw_text[:6000]

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Resume text:\n\n{truncated_text}"),
    ]

    response = await llm.ainvoke(messages)
    raw_json = response.content.strip()

    # Strip markdown fences if LLM adds them despite instructions
    raw_json = re.sub(r"^```(?:json)?", "", raw_json).strip()
    raw_json = re.sub(r"```$", "", raw_json).strip()

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.error(f"LLM returned invalid JSON: {raw_json[:200]}")
        raise ValueError(f"LLM JSON parsing failed: {exc}") from exc

    # ── Step 3: Construct and validate ParsedResume ────────────────────────────
    parsed = ParsedResume(
        candidate_name=data.get("candidate_name", "Unknown"),
        email=email or data.get("email"),
        phone=phone or data.get("phone"),
        skills=[s for s in data.get("skills", []) if isinstance(s, str)],
        education=[
            Education(**edu) for edu in data.get("education", []) if isinstance(edu, dict)
        ],
        years_of_experience=float(data.get("years_of_experience", 0.0)),
        projects=[
            Project(**proj) for proj in data.get("projects", []) if isinstance(proj, dict)
        ],
        certifications=[
            Certification(**cert)
            for cert in data.get("certifications", [])
            if isinstance(cert, dict)
        ],
        raw_text=raw_text,
    )

    logger.info(
        f"Resume parsed — name: {parsed.candidate_name}, "
        f"skills: {len(parsed.skills)}, "
        f"experience: {parsed.years_of_experience}y"
    )
    return parsed
