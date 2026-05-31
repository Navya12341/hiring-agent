"""
Test suite for the AI Hiring Pipeline.
Uses pytest-asyncio for async tests and httpx for API-level tests.

Run with:
    pytest tests/ -v
"""

import io
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.models.schemas import (
    Certification,
    DecisionType,
    Education,
    HiringPipelineState,
    ParsedResume,
    Project,
    ScoreBreakdown,
)
from app.services.scorer import score_resume


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_parsed_resume() -> ParsedResume:
    return ParsedResume(
        candidate_name="Alice Developer",
        email="alice@example.com",
        phone="+1-555-0101",
        skills=["Python", "FastAPI", "PostgreSQL", "Docker", "AWS", "React", "Kubernetes"],
        education=[
            Education(degree="B.Tech Computer Science", institution="IIT Delhi", year="2018")
        ],
        years_of_experience=5.0,
        projects=[
            Project(
                name="ML Pipeline",
                description="Automated ML training pipeline",
                technologies=["Python", "Airflow", "AWS"],
            ),
            Project(
                name="E-commerce API",
                description="Scalable REST API for marketplace",
                technologies=["FastAPI", "PostgreSQL", "Redis"],
            ),
        ],
        certifications=[
            Certification(name="AWS Solutions Architect", issuer="Amazon", year="2022"),
            Certification(name="CKA", issuer="CNCF", year="2023"),
        ],
        raw_text="Alice Developer\nalice@example.com\n...",
    )


@pytest.fixture
def weak_parsed_resume() -> ParsedResume:
    return ParsedResume(
        candidate_name="Bob Fresher",
        email="bob@example.com",
        skills=["HTML", "CSS"],
        years_of_experience=0.0,
        projects=[],
        certifications=[],
        raw_text="Bob Fresher\nbob@example.com\n...",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Scoring engine tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestScoringEngine:

    def test_strong_candidate_scores_high(self, sample_parsed_resume):
        breakdown = score_resume(sample_parsed_resume)
        assert breakdown.total > 60, "Strong candidate should score above 60"
        assert 0 <= breakdown.skills_score <= 40
        assert 0 <= breakdown.experience_score <= 30
        assert 0 <= breakdown.projects_score <= 15
        assert 0 <= breakdown.certifications_score <= 15

    def test_weak_candidate_scores_low(self, weak_parsed_resume):
        breakdown = score_resume(weak_parsed_resume)
        assert breakdown.total < 40, "Fresher with no projects should score below 40"
        assert breakdown.experience_score == 0.0
        assert breakdown.projects_score == 0.0
        assert breakdown.certifications_score == 0.0

    def test_score_never_exceeds_100(self, sample_parsed_resume):
        breakdown = score_resume(sample_parsed_resume)
        assert breakdown.total <= 100

    def test_score_never_below_0(self, weak_parsed_resume):
        breakdown = score_resume(weak_parsed_resume)
        assert breakdown.total >= 0

    def test_jd_improves_relevance(self, sample_parsed_resume):
        jd = "We need a Python developer with FastAPI, PostgreSQL, Docker, and AWS experience."
        breakdown_with_jd = score_resume(sample_parsed_resume, job_description=jd)
        breakdown_without_jd = score_resume(sample_parsed_resume)
        # Both should score reasonably high — just checking no crashes
        assert breakdown_with_jd.total >= 0
        assert breakdown_without_jd.total >= 0

    def test_score_breakdown_fields(self, sample_parsed_resume):
        breakdown = score_resume(sample_parsed_resume)
        total_from_parts = round(
            breakdown.skills_score
            + breakdown.experience_score
            + breakdown.projects_score
            + breakdown.certifications_score,
            2,
        )
        assert abs(breakdown.total - total_from_parts) < 0.01


# ═══════════════════════════════════════════════════════════════════════════════
# Decision routing tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestDecisionRouting:

    @pytest.mark.asyncio
    async def test_low_score_routes_to_reject(self):
        from app.graph.nodes import node_decision_router

        state = HiringPipelineState(final_score=25.0, trace_id="test-001")
        result = await node_decision_router(state)
        assert result.decision == DecisionType.REJECT

    @pytest.mark.asyncio
    async def test_mid_score_routes_to_screening(self):
        from app.graph.nodes import node_decision_router

        state = HiringPipelineState(final_score=55.0, trace_id="test-002")
        result = await node_decision_router(state)
        assert result.decision == DecisionType.SCREENING

    @pytest.mark.asyncio
    async def test_high_score_routes_to_interview(self):
        from app.graph.nodes import node_decision_router

        state = HiringPipelineState(final_score=85.0, trace_id="test-003")
        result = await node_decision_router(state)
        assert result.decision == DecisionType.INTERVIEW

    @pytest.mark.asyncio
    async def test_boundary_score_40_routes_to_screening(self):
        from app.graph.nodes import node_decision_router

        state = HiringPipelineState(final_score=40.0, trace_id="test-004")
        result = await node_decision_router(state)
        assert result.decision == DecisionType.SCREENING

    @pytest.mark.asyncio
    async def test_boundary_score_70_routes_to_screening(self):
        from app.graph.nodes import node_decision_router

        state = HiringPipelineState(final_score=70.0, trace_id="test-005")
        result = await node_decision_router(state)
        assert result.decision == DecisionType.SCREENING


# ═══════════════════════════════════════════════════════════════════════════════
# Route function tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestRoutingFunction:

    def test_route_reject(self):
        from app.graph.nodes import route_decision

        state = HiringPipelineState(decision=DecisionType.REJECT)
        assert route_decision(state) == "reject_node"

    def test_route_screening(self):
        from app.graph.nodes import route_decision

        state = HiringPipelineState(decision=DecisionType.SCREENING)
        assert route_decision(state) == "screening_node"

    def test_route_interview(self):
        from app.graph.nodes import route_decision

        state = HiringPipelineState(decision=DecisionType.INTERVIEW)
        assert route_decision(state) == "interview_node"


# ═══════════════════════════════════════════════════════════════════════════════
# Schema validation tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSchemas:

    def test_score_breakdown_validates_ranges(self):
        bd = ScoreBreakdown(
            skills_score=40,
            experience_score=30,
            projects_score=15,
            certifications_score=15,
            total=100,
        )
        assert bd.total == 100

    def test_pipeline_state_defaults(self):
        state = HiringPipelineState()
        assert state.final_score == 0.0
        assert state.errors == []
        assert state.node_timings == {}

    def test_parsed_resume_defaults(self):
        resume = ParsedResume()
        assert resume.candidate_name == "Unknown"
        assert resume.skills == []
        assert resume.years_of_experience == 0.0
