"""
student_api.py
FastAPI endpoint for student chatbot integration.

Wraps the existing ncert_rag.py pipeline with:
  - Student context (class, subjects) from auth/session
  - Query classification and catalog narrowing (zero LLM cost)
  - Nearest Neighbors escalation (class + 1)
  - Question generation mode with structured output

Usage:
  uvicorn student_api:app --reload --port 8000

Dev testing (no auth):
  curl -X POST http://localhost:8000/api/v1/query \
    -H "Content-Type: application/json" \
    -H "X-Student-Class: 9" \
    -H "X-Student-Subjects: Math,Science,English,Social Science" \
    -d '{"query": "What is coordinate geometry?"}'
"""

import os
import json
import logging
from typing import Optional

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ncert_rag import load_catalog, ncert_rag
from text_rag import generate_questions
from query_router import (
    classify_query,
    narrow_catalog,
    check_tree_availability,
    get_available_summary,
)

logger = logging.getLogger(__name__)

CATALOG_PATH = "catalog.json"


# ── Pydantic Models ──────────────────────────────────────────────────────────

class StudentProfile(BaseModel):
    student_id: str = "dev-student"
    class_name: str                          # e.g. "9"
    subjects: list[str]                      # e.g. ["Math", "Science", "English"]
    section: Optional[str] = None            # e.g. "A"
    board: str = "NCERT"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    mode: str = Field(default="text", pattern="^(text|vision)$")
    target_class: Optional[str] = None       # Explicit class override
    target_subject: Optional[str] = None     # Explicit subject override
    generate_questions: bool = False
    difficulty: Optional[str] = Field(default=None, pattern="^(easy|medium|hard)$")
    num_questions: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    query: str
    mode: str
    resolved_class: str
    resolved_subjects: list[str]
    escalated: bool
    escalation_reason: Optional[str] = None
    query_type: str
    selected_chapters: list[str] = []
    retrieved_nodes: list[dict] = []
    answer: str = ""
    error: Optional[str] = None
    catalog_size: int = 0
    tree_available: bool = True


# ── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="NCERT RAG Student API",
    version="1.0",
    description="Student chatbot endpoint with context-aware query routing",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    """Load catalog once at startup."""
    try:
        app.state.catalog = load_catalog(CATALOG_PATH)
        logger.info(f"Loaded catalog with {len(app.state.catalog)} entries")
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Failed to load catalog: {e}")
        app.state.catalog = []


# ── Student Profile Extraction ───────────────────────────────────────────────

def get_student_profile(request: Request) -> StudentProfile:
    """
    Extract student profile from request.

    Production: decode JWT / session token.
    Dev mode:   read from X-Student-* headers.
    """
    student_class = request.headers.get("X-Student-Class")
    student_subjects = request.headers.get("X-Student-Subjects")

    if not student_class or not student_subjects:
        raise HTTPException(
            status_code=401,
            detail="Student context required. Set X-Student-Class and "
                   "X-Student-Subjects headers (dev) or provide auth token.",
        )

    return StudentProfile(
        student_id=request.headers.get("X-Student-Id", "dev-student"),
        class_name=student_class.strip(),
        subjects=[s.strip() for s in student_subjects.split(",")],
        section=request.headers.get("X-Student-Section"),
        board=request.headers.get("X-Student-Board", "NCERT"),
    )


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/api/v1/query", response_model=QueryResponse)
async def student_query(body: QueryRequest, request: Request):
    """
    Main student query endpoint.

    Flow:
      1. Extract student profile from auth/headers
      2. Classify query (zero LLM cost)
      3. Narrow catalog to student's scope
      4. Check tree availability
      5. Route to ncert_rag pipeline (2-4 LLM calls)
      6. Return structured response
    """
    # Step 1: Student profile
    student = get_student_profile(request)
    catalog = app.state.catalog

    if not catalog:
        raise HTTPException(status_code=503, detail="Catalog not loaded.")

    # Step 2: Classify query (zero cost)
    classification = classify_query(
        query=body.query,
        student_class=student.class_name,
        student_subjects=student.subjects,
        target_class=body.target_class,
        target_subject=body.target_subject,
        generate_questions=body.generate_questions,
        difficulty=body.difficulty,
    )

    # Step 3: Narrow catalog
    filtered, resolved_subjects = narrow_catalog(
        catalog, classification, student.subjects,
    )

    if not filtered:
        available = get_available_summary(catalog)
        available_str = ", ".join(
            f"{k} ({len(v)} ch)" for k, v in available.items()
        ) or "None"
        return QueryResponse(
            query=body.query,
            mode=body.mode,
            resolved_class=classification.target_class,
            resolved_subjects=resolved_subjects,
            escalated=classification.escalated,
            escalation_reason=classification.escalation_reason,
            query_type=classification.query_type,
            error=f"No content found for Class {classification.target_class} "
                  f"with subjects {resolved_subjects}. "
                  f"Available: {available_str}",
            catalog_size=0,
            tree_available=False,
        )

    # Step 4: Check tree availability
    available, unavailable = check_tree_availability(filtered)

    if not available:
        summary = get_available_summary(catalog)
        summary_str = ", ".join(
            f"{k} ({len(v)} ch)" for k, v in summary.items()
        ) or "None"
        unavail_titles = [e.get("chapter_title", "?") for e in unavailable[:5]]
        return QueryResponse(
            query=body.query,
            mode=body.mode,
            resolved_class=classification.target_class,
            resolved_subjects=resolved_subjects,
            escalated=classification.escalated,
            escalation_reason=classification.escalation_reason,
            query_type=classification.query_type,
            error=f"Trees not yet built for Class {classification.target_class}. "
                  f"Chapters awaiting indexing: {unavail_titles}. "
                  f"Available content: {summary_str}",
            catalog_size=len(filtered),
            tree_available=False,
        )

    # Step 5: Route to pipeline
    result = ncert_rag(
        query=body.query,
        catalog=available,
        mode=body.mode,
        max_chapters=3,
        verbose=False,
    )

    # Step 5b: If question generation mode, generate structured questions
    answer = result.get("answer", result.get("error", ""))
    if body.generate_questions and answer and not result.get("error"):
        # The pipeline already retrieved the context and generated an answer.
        # For question generation, we re-use the retrieved context to produce
        # structured questions. To avoid an extra retrieval pass, we call
        # generate_questions with the answer as context (it contains the
        # relevant content).
        from shared_rag_utils import DEFAULT_MODEL
        subject_str = body.target_subject or (
            resolved_subjects[0] if resolved_subjects else "NCERT"
        )
        questions_json = generate_questions(
            query=body.query,
            context=answer,
            model=DEFAULT_MODEL,
            subject=subject_str,
            difficulty=body.difficulty or "medium",
            num_questions=body.num_questions,
        )
        answer = questions_json

    # Step 6: Build response
    return QueryResponse(
        query=result.get("query", body.query),
        mode=result.get("mode", body.mode),
        resolved_class=classification.target_class,
        resolved_subjects=resolved_subjects,
        escalated=classification.escalated,
        escalation_reason=classification.escalation_reason,
        query_type=classification.query_type,
        selected_chapters=result.get("selected_chapters", []),
        retrieved_nodes=result.get("retrieved_nodes", []),
        answer=answer,
        error=result.get("error"),
        catalog_size=len(available),
        tree_available=True,
    )


@app.get("/api/v1/available-content")
async def list_available_content():
    """Return what classes/subjects have built trees."""
    catalog = app.state.catalog or []
    summary = get_available_summary(catalog)
    total_chapters = sum(len(v) for v in summary.values())
    return {
        "available": summary,
        "total_chapters": total_chapters,
        "total_catalog_entries": len(catalog),
    }


@app.get("/api/v1/health")
async def health_check():
    """Simple health check."""
    catalog_size = len(app.state.catalog) if hasattr(app.state, "catalog") else 0
    return {"status": "ok", "catalog_loaded": catalog_size > 0, "entries": catalog_size}
