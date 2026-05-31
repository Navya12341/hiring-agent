"""
Timing utilities for tracing execution duration of pipeline nodes.
"""

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def timed_node(node_name: str, state_timings: dict) -> AsyncGenerator[None, None]:
    """
    Async context manager that measures the wall-clock time for a LangGraph
    node and writes the result into the shared state timings dict.

    Usage:
        async with timed_node("parse_resume", state.node_timings):
            ...do work...
    """
    start = time.perf_counter()
    logger.info(f"▶  Node '{node_name}' started")
    try:
        yield
    finally:
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        state_timings[node_name] = elapsed
        logger.info(f"■  Node '{node_name}' completed in {elapsed} ms")
