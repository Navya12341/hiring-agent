"""
LangGraph workflow nodes.
Each node receives the shared HiringPipelineState, performs its task,
and returns an updated copy of the state.
"""

from app.models.schemas import DecisionType, HiringPipelineState
from app.services.email_service import build_and_simulate_email
from app.services.interview_generator import generate_interview_questions
from app.services.pdf_parser import extract_text_from_pdf
from app.services.resume_parser import parse_resume_with_llm
from app.services.scorer import score_resume
from app.services.summarizer import generate_candidate_summary
from app.utils.logger import get_logger
from app.utils.timer import timed_node

logger = get_logger(__name__)


# ── Node 1: PDF text extraction ───────────────────────────────────────────────

async def node_parse_resume(state) -> dict:
    """
    Extract raw text from the uploaded PDF bytes.
    Writes: state.raw_text
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    raw_pdf_bytes = state.get("raw_pdf_bytes") if hasattr(state, "get") else state.raw_pdf_bytes
    raw_text_existing = state.get("raw_text") if hasattr(state, "get") else state.raw_text
    errors = state.get("errors") if hasattr(state, "get") else state.errors
    
    async with timed_node("parse_resume", node_timings):
        if raw_text_existing:
            logger.info(f"[{trace_id}] Using provided raw text — {len(raw_text_existing)} chars")
            return {"raw_text": raw_text_existing}

        try:
            raw_text = await extract_text_from_pdf(raw_pdf_bytes)
            logger.info(f"[{trace_id}] PDF parsed — {len(raw_text)} chars")
            return {"raw_text": raw_text}
        except Exception as exc:
            errors.append(f"parse_resume: {exc}")
            logger.error(f"[{trace_id}] PDF parse failed: {exc}")
            return {"errors": errors}


# ── Node 2: Structured resume extraction ──────────────────────────────────────

async def node_extract_candidate_info(state) -> dict:
    """
    Run LLM + regex extraction on raw_text to populate parsed_resume.
    Writes: state.parsed_resume
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    raw_text = state.get("raw_text") if hasattr(state, "get") else state.raw_text
    errors = state.get("errors") if hasattr(state, "get") else state.errors
    
    async with timed_node("extract_candidate_info", node_timings):
        if not raw_text:
            errors.append("extract_candidate_info: no raw_text available")
            return {"errors": errors}
        try:
            parsed = await parse_resume_with_llm(raw_text)
            logger.info(
                f"[{trace_id}] Extraction done — {parsed.candidate_name}, "
                f"{len(parsed.skills)} skills"
            )
            return {"parsed_resume": parsed}
        except Exception as exc:
            errors.append(f"extract_candidate_info: {exc}")
            logger.error(f"[{trace_id}] Extraction failed: {exc}")
            return {"errors": errors}


# ── Node 3: Resume scoring ─────────────────────────────────────────────────────

async def node_score_resume(state) -> dict:
    """
    Deterministically score the parsed resume.
    Writes: state.score_breakdown, state.final_score
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    parsed_resume = state.get("parsed_resume") if hasattr(state, "get") else state.parsed_resume
    job_description = state.get("job_description") if hasattr(state, "get") else state.job_description
    errors = state.get("errors") if hasattr(state, "get") else state.errors
    
    async with timed_node("score_resume", node_timings):
        if parsed_resume is None:
            errors.append("score_resume: parsed_resume is None")
            return {"errors": errors, "final_score": 0.0}
        try:
            breakdown = score_resume(
                parsed_resume,
                job_description=job_description,
            )
            logger.info(f"[{trace_id}] Score: {breakdown.total}/100")
            return {"score_breakdown": breakdown, "final_score": breakdown.total}
        except Exception as exc:
            errors.append(f"score_resume: {exc}")
            logger.error(f"[{trace_id}] Scoring failed: {exc}")
            return {"errors": errors, "final_score": 0.0}


# ── Node 4: AI candidate summary ──────────────────────────────────────────────

async def node_summarize_candidate(state) -> dict:
    """
    Generate AI summary, strengths, weaknesses, and hiring recommendation.
    Writes: state.candidate_summary
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    parsed_resume = state.get("parsed_resume") if hasattr(state, "get") else state.parsed_resume
    score_breakdown = state.get("score_breakdown") if hasattr(state, "get") else state.score_breakdown
    job_description = state.get("job_description") if hasattr(state, "get") else state.job_description
    errors = state.get("errors") if hasattr(state, "get") else state.errors
    
    async with timed_node("summarize_candidate", node_timings):
        if parsed_resume is None or score_breakdown is None:
            errors.append("summarize_candidate: missing parsed_resume or score_breakdown")
            return {"errors": errors}
        try:
            summary = await generate_candidate_summary(
                parsed_resume,
                score_breakdown,
                job_description=job_description,
            )
            logger.info(f"[{trace_id}] Summary generated")
            return {"candidate_summary": summary}
        except Exception as exc:
            errors.append(f"summarize_candidate: {exc}")
            logger.error(f"[{trace_id}] Summary failed: {exc}")
            return {"errors": errors}


# ── Node 5: Decision routing (deterministic) ──────────────────────────────────

async def node_decision_router(state) -> dict:
    """
    Assign a routing decision based on the final score.

    Routing table:
        score < 40      → REJECT
        40 ≤ score ≤ 70 → SCREENING
        score > 70      → INTERVIEW

    Writes: state.decision
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    final_score = state.get("final_score") if hasattr(state, "get") else state.final_score
    
    async with timed_node("decision_router", node_timings):
        score = final_score

        if score < 40:
            decision = DecisionType.REJECT
        elif score <= 70:
            decision = DecisionType.SCREENING
        else:
            decision = DecisionType.INTERVIEW

        logger.info(
            f"[{trace_id}] Decision: {decision.value} (score={score})"
        )
        return {"decision": decision}


# ── Node 6a: Reject path ──────────────────────────────────────────────────────

async def node_reject(state) -> dict:
    """
    Handle the rejection path: simulate sending a rejection email.
    Writes: state.email_payload
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    parsed_resume = state.get("parsed_resume") if hasattr(state, "get") else state.parsed_resume
    candidate_summary = state.get("candidate_summary") if hasattr(state, "get") else state.candidate_summary
    final_score = state.get("final_score") if hasattr(state, "get") else state.final_score
    errors = state.get("errors") if hasattr(state, "get") else state.errors
    
    async with timed_node("reject_node", node_timings):
        if parsed_resume is None:
            logger.warning(f"[{trace_id}] Reject node: parsed_resume is None")
            return {"node_timings": node_timings}
        try:
            summary_text = candidate_summary.summary if candidate_summary else ""
            payload = await build_and_simulate_email(
                parsed_resume,
                DecisionType.REJECT,
                final_score,
                summary=summary_text,
            )
            logger.info(f"[{trace_id}] Rejection email simulated")
            return {"email_payload": payload}
        except Exception as exc:
            errors.append(f"reject_node: {exc}")
            logger.error(f"[{trace_id}] Rejection email failed: {exc}")
            return {"errors": errors}


# ── Node 6b: Screening path ───────────────────────────────────────────────────

async def node_screening(state) -> dict:
    """
    Handle the screening-call path: simulate sending a screening invitation.
    Writes: state.email_payload
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    parsed_resume = state.get("parsed_resume") if hasattr(state, "get") else state.parsed_resume
    candidate_summary = state.get("candidate_summary") if hasattr(state, "get") else state.candidate_summary
    final_score = state.get("final_score") if hasattr(state, "get") else state.final_score
    errors = state.get("errors") if hasattr(state, "get") else state.errors
    
    async with timed_node("screening_node", node_timings):
        if parsed_resume is None:
            logger.warning(f"[{trace_id}] Screening node: parsed_resume is None")
            return {"node_timings": node_timings}
        try:
            summary_text = candidate_summary.summary if candidate_summary else ""
            payload = await build_and_simulate_email(
                parsed_resume,
                DecisionType.SCREENING,
                final_score,
                summary=summary_text,
            )
            logger.info(f"[{trace_id}] Screening invitation email simulated")
            return {"email_payload": payload}
        except Exception as exc:
            errors.append(f"screening_node: {exc}")
            logger.error(f"[{trace_id}] Screening email failed: {exc}")
            return {"errors": errors}


# ── Node 6c: Technical interview path ─────────────────────────────────────────

async def node_interview(state) -> dict:
    """
    Handle the technical-interview path:
      1. Generate personalized interview questions.
      2. Simulate sending an interview invitation email.
    Writes: state.interview_questions, state.email_payload
    """
    node_timings = state.get("node_timings") if hasattr(state, "get") else state.node_timings
    trace_id = state.get("trace_id") if hasattr(state, "get") else state.trace_id
    parsed_resume = state.get("parsed_resume") if hasattr(state, "get") else state.parsed_resume
    candidate_summary = state.get("candidate_summary") if hasattr(state, "get") else state.candidate_summary
    final_score = state.get("final_score") if hasattr(state, "get") else state.final_score
    job_description = state.get("job_description") if hasattr(state, "get") else state.job_description
    errors = state.get("errors") if hasattr(state, "get") else state.errors
    
    async with timed_node("interview_node", node_timings):
        if parsed_resume is None:
            logger.warning(f"[{trace_id}] Interview node: parsed_resume is None")
            return {"node_timings": node_timings}
        try:
            # Generate questions
            questions = await generate_interview_questions(
                parsed_resume,
                job_description=job_description,
            )

            # Simulate email
            summary_text = candidate_summary.summary if candidate_summary else ""
            payload = await build_and_simulate_email(
                parsed_resume,
                DecisionType.INTERVIEW,
                final_score,
                summary=summary_text,
            )
            logger.info(
                f"[{trace_id}] Interview questions generated & email simulated"
            )
            return {"interview_questions": questions, "email_payload": payload}
        except Exception as exc:
            errors.append(f"interview_node: {exc}")
            logger.error(f"[{trace_id}] Interview node failed: {exc}")
            return {"errors": errors}


# ── Routing function for conditional edges ─────────────────────────────────────

def route_decision(state) -> str:
    """
    Pure routing function used as a LangGraph conditional edge.
    Maps state.decision → node name.
    Handles both Pydantic models and dict-like AddableValuesDict objects.
    """
    decision_map = {
        DecisionType.REJECT: "reject_node",
        DecisionType.SCREENING: "screening_node",
        DecisionType.INTERVIEW: "interview_node",
    }
    # Handle both dict-like (AddableValuesDict) and Pydantic model access patterns
    if hasattr(state, "get"):
        decision = state.get("decision")
    else:
        decision = state.decision
    return decision_map.get(decision, "reject_node")
