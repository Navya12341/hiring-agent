"""
LangGraph workflow builder.
Wires all nodes and conditional edges into a compiled StateGraph.

Graph topology:

START
  → parse_resume
  → extract_candidate_info
  → score_resume
  → summarize_candidate
  → decision_router
      ├─[score < 40]────→ reject_node    → END
      ├─[40 ≤ score ≤ 70]→ screening_node → END
      └─[score > 70]────→ interview_node  → END
"""

import uuid
from typing import Optional

from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    node_decision_router,
    node_extract_candidate_info,
    node_interview,
    node_parse_resume,
    node_reject,
    node_score_resume,
    node_screening,
    node_summarize_candidate,
    route_decision,
)
from app.models.schemas import HiringPipelineState
from app.utils.logger import get_logger

logger = get_logger(__name__)


def build_hiring_graph():
    """
    Construct and compile the LangGraph StateGraph for the hiring pipeline.

    Returns:
        A compiled LangGraph runnable (supports .ainvoke()).
    """
    builder = StateGraph(HiringPipelineState)

    # ── Register nodes ─────────────────────────────────────────────────────────
    builder.add_node("parse_resume", node_parse_resume)
    builder.add_node("extract_candidate_info", node_extract_candidate_info)
    builder.add_node("score_resume", node_score_resume)
    builder.add_node("summarize_candidate", node_summarize_candidate)
    builder.add_node("decision_router", node_decision_router)
    builder.add_node("reject_node", node_reject)
    builder.add_node("screening_node", node_screening)
    builder.add_node("interview_node", node_interview)

    # ── Linear edges ───────────────────────────────────────────────────────────
    builder.add_edge(START, "parse_resume")
    builder.add_edge("parse_resume", "extract_candidate_info")
    builder.add_edge("extract_candidate_info", "score_resume")
    builder.add_edge("score_resume", "summarize_candidate")
    builder.add_edge("summarize_candidate", "decision_router")

    # ── Conditional branching edge ─────────────────────────────────────────────
    builder.add_conditional_edges(
        "decision_router",
        route_decision,
        {
            "reject_node": "reject_node",
            "screening_node": "screening_node",
            "interview_node": "interview_node",
        },
    )

    # ── Terminal edges ─────────────────────────────────────────────────────────
    builder.add_edge("reject_node", END)
    builder.add_edge("screening_node", END)
    builder.add_edge("interview_node", END)

    graph = builder.compile()
    logger.info("LangGraph hiring pipeline compiled successfully")
    return graph


# ── Singleton graph instance ───────────────────────────────────────────────────
_graph = None


def get_graph():
    """Return the compiled graph, building it once (singleton)."""
    global _graph
    if _graph is None:
        _graph = build_hiring_graph()
    return _graph


# ── Main execution entry point ─────────────────────────────────────────────────

async def run_hiring_pipeline(
    pdf_bytes: bytes = b"",
    resume_text: str = "",
    job_description: str = "",
    trace_id: Optional[str] = None,
) -> HiringPipelineState:
    """
    Execute the full hiring pipeline for a candidate.

    Args:
        pdf_bytes:       Raw bytes of the uploaded PDF resume.
        job_description: Optional job description text.
        trace_id:        Optional unique ID for tracing (auto-generated if None).

    Returns:
        Final HiringPipelineState with all fields populated.
    """
    trace_id = trace_id or str(uuid.uuid4())[:12]

    initial_state = HiringPipelineState(
        raw_pdf_bytes=pdf_bytes,
        raw_text=resume_text,
        job_description=job_description,
        trace_id=trace_id,
    )

    logger.info(f"Pipeline started — trace_id={trace_id}")

    graph = get_graph()
    raw_state = await graph.ainvoke(initial_state)
    final_state = HiringPipelineState(**raw_state)

    logger.info(
        f"Pipeline completed — trace_id={trace_id}, "
        f"decision={final_state.decision}, score={final_state.final_score}"
    )
    return final_state
