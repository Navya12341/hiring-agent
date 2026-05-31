"""
Pydantic models / schemas for the AI Hiring Pipeline.
All data structures used across the application are defined here.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, EmailStr, Field


# ── Enumerations ──────────────────────────────────────────────────────────────

class DecisionType(str, Enum):
    REJECT = "rejected"
    SCREENING = "screening_call"
    INTERVIEW = "technical_interview"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


# ── Resume / Candidate schemas ─────────────────────────────────────────────────

class Education(BaseModel):
    degree: str = Field(default="", description="Degree name, e.g. B.Tech Computer Science")
    institution: str = Field(default="", description="University or college name")
    year: Optional[str] = Field(default=None, description="Graduation year or range")
    gpa: Optional[str] = Field(default=None, description="GPA if mentioned")


class Project(BaseModel):
    name: str = Field(default="", description="Project title")
    description: str = Field(default="", description="Brief project description")
    technologies: list[str] = Field(default_factory=list, description="Technologies used")


class Certification(BaseModel):
    name: str = Field(default="", description="Certification title")
    issuer: Optional[str] = Field(default=None, description="Issuing organization")
    year: Optional[str] = Field(default=None, description="Year obtained")


class ParsedResume(BaseModel):
    """Structured representation of an extracted resume."""

    candidate_name: str = Field(default="Unknown", description="Full name of the candidate")
    email: Optional[str] = Field(default=None, description="Contact email address")
    phone: Optional[str] = Field(default=None, description="Contact phone number")
    skills: list[str] = Field(default_factory=list, description="Technical and soft skills")
    education: list[Education] = Field(default_factory=list, description="Educational background")
    years_of_experience: float = Field(default=0.0, description="Total years of professional experience")
    projects: list[Project] = Field(default_factory=list, description="Notable projects")
    certifications: list[Certification] = Field(default_factory=list, description="Professional certifications")
    raw_text: str = Field(default="", description="Full extracted text from the PDF")


# ── Scoring schema ─────────────────────────────────────────────────────────────

class ScoreBreakdown(BaseModel):
    skills_score: float = Field(ge=0, le=40, description="Skills match score (0-40)")
    experience_score: float = Field(ge=0, le=30, description="Experience score (0-30)")
    projects_score: float = Field(ge=0, le=15, description="Projects score (0-15)")
    certifications_score: float = Field(ge=0, le=15, description="Certifications score (0-15)")
    total: float = Field(ge=0, le=100, description="Total composite score (0-100)")


# ── AI Summary schema ──────────────────────────────────────────────────────────

class CandidateSummary(BaseModel):
    summary: str = Field(default="", description="Concise candidate overview")
    strengths: list[str] = Field(default_factory=list, description="Key candidate strengths")
    weaknesses: list[str] = Field(default_factory=list, description="Areas of concern or gaps")
    hiring_recommendation: str = Field(default="", description="AI hiring recommendation")


# ── Interview questions schema ─────────────────────────────────────────────────

class InterviewQuestions(BaseModel):
    easy: list[str] = Field(default_factory=list, description="Entry-level / warm-up questions")
    medium: list[str] = Field(default_factory=list, description="Intermediate questions")
    hard: list[str] = Field(default_factory=list, description="Advanced / deep-dive questions")


# ── Email payload schema ───────────────────────────────────────────────────────

class EmailPayload(BaseModel):
    to: str = Field(description="Recipient email address")
    subject: str = Field(description="Email subject line")
    body: str = Field(description="Rendered email body (HTML or plain text)")
    template_name: str = Field(description="Template used to render the email")


# ── LangGraph state schema ─────────────────────────────────────────────────────

class HiringPipelineState(BaseModel):
    """
    Central state object passed through the LangGraph workflow.
    Every node reads from and writes back to this model.
    """

    # Input
    raw_pdf_bytes: bytes = Field(default=b"", description="Raw PDF file bytes")
    job_description: str = Field(default="", description="Optional job description text")

    # Parsed outputs
    raw_text: str = Field(default="", description="Extracted text from PDF")
    parsed_resume: Optional[ParsedResume] = Field(default=None)

    # Scoring
    score_breakdown: Optional[ScoreBreakdown] = Field(default=None)
    final_score: float = Field(default=0.0)

    # Decision
    decision: Optional[DecisionType] = Field(default=None)

    # AI outputs
    candidate_summary: Optional[CandidateSummary] = Field(default=None)
    interview_questions: Optional[InterviewQuestions] = Field(default=None)

    # Email
    email_payload: Optional[EmailPayload] = Field(default=None)

    # Observability
    node_timings: dict[str, float] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    trace_id: str = Field(default="", description="Unique trace ID for this pipeline run")

    class Config:
        arbitrary_types_allowed = True


# ── API Response schema ────────────────────────────────────────────────────────

class HiringPipelineResponse(BaseModel):
    """Final JSON response returned from POST /upload-resume."""

    trace_id: str
    candidate_name: str
    email: Optional[str]
    phone: Optional[str]
    score: float
    score_breakdown: ScoreBreakdown
    decision: DecisionType
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    hiring_recommendation: str
    interview_questions: Optional[InterviewQuestions]
    skills: list[str]
    years_of_experience: float
    node_timings: dict[str, float]
    errors: list[str]


# ── Request schema (used internally) ──────────────────────────────────────────

class JobDescriptionRequest(BaseModel):
    """Optional payload body when no file is sent (for testing)."""

    job_description: Optional[str] = Field(default=None)
