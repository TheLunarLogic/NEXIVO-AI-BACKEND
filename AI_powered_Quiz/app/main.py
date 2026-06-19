"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.logging import RequestLoggingMiddleware, logger, setup_logging
from app.routes.quiz import router as quiz_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    setup_logging()
    logger.info("🚀  Quiz Generator API starting up")
    yield
    logger.info("Quiz Generator API shutting down")


app = FastAPI(
    title="AI Quiz Generator",
    description=(
        "Generate high-quality quizzes from PDF files or topics "
        "using AWS Bedrock (LiteLLM), LangChain, and LangGraph."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── Middleware ──────────────────────────────────────────────────────────────── #

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(RequestLoggingMiddleware)

# ── Routes ─────────────────────────────────────────────────────────────────── #

app.include_router(quiz_router, tags=["Quiz"])


# ── Global exception handler ──────────────────────────────────────────────── #

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "An unexpected error occurred. Please try again later."},
    )


# ── Health check ───────────────────────────────────────────────────────────── #

@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy"}
