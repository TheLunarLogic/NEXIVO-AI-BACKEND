"""
NEXIVO-AI — Flowchart-to-Code Backend

FastAPI application entry point.
Loads environment variables, configures CORS, and mounts the
code-generation router.
"""

import os
import logging

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers.generate_code import router as generate_code_router

# ── Load .env before anything else touches os.getenv ────────────────────────
load_dotenv()

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── FastAPI app ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="NEXIVO-AI Flowchart-to-Code",
    description=(
        "Converts visual flowchart graphs into production-quality source code, "
        "a plain-English explanation, and a simulated dry run — powered by "
        "AWS Bedrock via LiteLLM."
    ),
    version="1.0.0",
)

# ── CORS — allow the frontend origin from env ──────────────────────────────
frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin,"*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount routers ──────────────────────────────────────────────────────────
app.include_router(generate_code_router)


@app.get("/health", tags=["Health"])
async def health_check():
    """Simple liveness probe."""
    return {"status": "ok", "service": "flowchart-to-code"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8005,
        reload=True,
    )
