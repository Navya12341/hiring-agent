"""
Database connection module.
Uses aiosqlite for async SQLite access.
Designed so the DSN can be swapped to PostgreSQL (asyncpg) with minimal changes.
"""

import os
from typing import AsyncGenerator

import aiosqlite

from app.utils.logger import get_logger

logger = get_logger(__name__)

DB_PATH = os.getenv("DATABASE_URL", "hiring_pipeline.db")

# ── Schema ────────────────────────────────────────────────────────────────────

CREATE_CANDIDATES_TABLE = """
CREATE TABLE IF NOT EXISTS candidates (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id      TEXT    NOT NULL UNIQUE,
    candidate_name TEXT,
    email         TEXT,
    phone         TEXT,
    score         REAL,
    decision      TEXT,
    created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_PIPELINE_RUNS_TABLE = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id   TEXT NOT NULL,
    node_name  TEXT NOT NULL,
    duration_ms REAL,
    status     TEXT DEFAULT 'success',
    error_msg  TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
"""


async def init_db() -> None:
    """Create all tables if they do not exist."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(CREATE_CANDIDATES_TABLE)
        await db.execute(CREATE_PIPELINE_RUNS_TABLE)
        await db.commit()
    logger.info(f"Database initialized at '{DB_PATH}'")


async def get_db() -> AsyncGenerator[aiosqlite.Connection, None]:
    """Dependency-injectable async DB connection for FastAPI routes."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        yield db


async def save_pipeline_result(trace_id: str, state: dict) -> None:
    """
    Persist the final pipeline result to the candidates table.
    Called once the LangGraph workflow completes.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        parsed = state.get("parsed_resume") or {}
        candidate_name = (
            parsed.candidate_name if hasattr(parsed, "candidate_name") else "Unknown"
        )
        email = parsed.email if hasattr(parsed, "email") else None
        phone = parsed.phone if hasattr(parsed, "phone") else None

        await db.execute(
            """
            INSERT OR REPLACE INTO candidates
                (trace_id, candidate_name, email, phone, score, decision)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                candidate_name,
                email,
                phone,
                state.get("final_score", 0.0),
                state.get("decision", "unknown"),
            ),
        )

        # Persist per-node timings
        for node_name, duration_ms in state.get("node_timings", {}).items():
            await db.execute(
                """
                INSERT INTO pipeline_runs (trace_id, node_name, duration_ms)
                VALUES (?, ?, ?)
                """,
                (trace_id, node_name, duration_ms),
            )

        await db.commit()
    logger.info(f"Pipeline result persisted for trace_id={trace_id}")
