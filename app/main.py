"""
AI Hiring Pipeline - Main FastAPI Application
Production-grade resume screening and interview orchestration platform.
"""

import time
import uuid
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv(override=True)

# pyrefly: ignore [missing-import]
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.database.connection import init_db
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager — runs startup and shutdown logic."""
    logger.info("🚀 AI Hiring Pipeline starting up...")
    await init_db()
    logger.info("✅ Database initialized")
    yield
    logger.info("🛑 AI Hiring Pipeline shutting down...")


app = FastAPI(
    title="AI Hiring Pipeline",
    description="Production-grade AI-assisted resume screening and interview orchestration platform",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request tracing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def request_tracing_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(
        "➡️  Request started",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
        },
    )

    request.state.request_id = request_id
    response = await call_next(request)

    duration = round((time.time() - start_time) * 1000, 2)
    logger.info(
        "⬅️  Request completed",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "duration_ms": duration,
        },
    )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time"] = f"{duration}ms"
    return response


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(router, prefix="/api/v1")


@app.get("/", tags=["Health"])
async def root():
    return {"status": "online", "service": "AI Hiring Pipeline", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "timestamp": time.time()}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
