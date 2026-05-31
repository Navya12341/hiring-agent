"""
FastAPI routes for the AI Hiring Pipeline.
Primary endpoint: POST /upload-resume
"""

import uuid
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile, status

from app.database.connection import save_pipeline_result
from app.graph.pipeline import run_hiring_pipeline
from app.models.schemas import HiringPipelineResponse, ScoreBreakdown
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"application/pdf", "binary/octet-stream"}


# ── POST /upload-resume ───────────────────────────────────────────────────────

@router.post(
    "/upload-resume",
    response_model=HiringPipelineResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload a candidate resume PDF",
    description=(
        "Accepts a PDF resume and an optional job description. "
        "Runs the full AI hiring pipeline: parse → score → summarize → route → email."
    ),
    tags=["Pipeline"],
)
async def upload_resume(
    background_tasks: BackgroundTasks,
    resume: Optional[UploadFile] = File(default=None, description="Candidate resume in PDF format"),
    resume_text: Optional[str] = Form(default=None, description="Raw resume text if PDF is not provided"),
    job_description: Optional[str] = Form(
        default=None,
        description="Optional job description text for contextual scoring",
    ),
):
    # ── Validate file ──────────────────────────────────────────────────────────
    if not resume and not resume_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either 'resume' file or 'resume_text' must be provided.",
        )

    pdf_bytes = b""
    if resume:
        if not resume.filename or not resume.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files are accepted.",
            )

        pdf_bytes = await resume.read()

        if len(pdf_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        if len(pdf_bytes) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
            )

    # ── Generate trace ID ──────────────────────────────────────────────────────
    trace_id = str(uuid.uuid4())[:12]
    logger.info(
        f"Resume upload received",
        extra={
            "trace_id": trace_id,
            "resume_filename": resume.filename if resume else "text_input",
            "size_bytes": len(pdf_bytes),
            "has_jd": bool(job_description),
        },
    )

    # ── Execute pipeline ───────────────────────────────────────────────────────
    try:
        final_state = await run_hiring_pipeline(
            pdf_bytes=pdf_bytes,
            resume_text=resume_text or "",
            job_description=job_description or "",
            trace_id=trace_id,
        )
    except Exception as exc:
        logger.error(f"Pipeline execution failed — trace_id={trace_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline failed: {str(exc)}",
        )

    # ── Persist to DB in background ───────────────────────────────────────────
    background_tasks.add_task(
        save_pipeline_result,
        trace_id=trace_id,
        state={
            "parsed_resume": final_state.parsed_resume,
            "final_score": final_state.final_score,
            "decision": final_state.decision.value if final_state.decision else "unknown",
            "node_timings": final_state.node_timings,
        },
    )

    # ── Build response ─────────────────────────────────────────────────────────
    parsed = final_state.parsed_resume
    summary_obj = final_state.candidate_summary
    score_bd = final_state.score_breakdown or ScoreBreakdown(
        skills_score=0, experience_score=0, projects_score=0,
        certifications_score=0, total=0,
    )

    response = HiringPipelineResponse(
        trace_id=trace_id,
        candidate_name=parsed.candidate_name if parsed else "Unknown",
        email=parsed.email if parsed else None,
        phone=parsed.phone if parsed else None,
        score=final_state.final_score,
        score_breakdown=score_bd,
        decision=final_state.decision,
        summary=summary_obj.summary if summary_obj else "",
        strengths=summary_obj.strengths if summary_obj else [],
        weaknesses=summary_obj.weaknesses if summary_obj else [],
        hiring_recommendation=summary_obj.hiring_recommendation if summary_obj else "",
        interview_questions=final_state.interview_questions,
        skills=parsed.skills if parsed else [],
        years_of_experience=parsed.years_of_experience if parsed else 0.0,
        node_timings=final_state.node_timings,
        errors=final_state.errors,
    )

    return response


# ── GET /candidates ───────────────────────────────────────────────────────────

@router.get(
    "/candidates",
    summary="List all processed candidates",
    tags=["Candidates"],
)
async def list_candidates(limit: int = 20, offset: int = 0):
    """Return a paginated list of candidates from the database."""
    import aiosqlite
    from app.database.connection import DB_PATH

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM candidates ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = await cursor.fetchall()

    return {"candidates": [dict(row) for row in rows], "limit": limit, "offset": offset}


# ── GET /candidates/{trace_id} ─────────────────────────────────────────────────

@router.get(
    "/candidates/{trace_id}",
    summary="Get a specific candidate result by trace ID",
    tags=["Candidates"],
)
async def get_candidate(trace_id: str):
    """Retrieve a specific candidate pipeline result."""
    import aiosqlite
    from app.database.connection import DB_PATH

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM candidates WHERE trace_id = ?", (trace_id,)
        )
        row = await cursor.fetchone()

    if not row:
        raise HTTPException(status_code=404, detail=f"Candidate with trace_id '{trace_id}' not found.")

    return dict(row)
