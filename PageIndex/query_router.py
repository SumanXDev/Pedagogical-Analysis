"""
query_router.py
Rule-based query classification, catalog narrowing, and Nearest Neighbors logic.

Zero LLM cost — all classification is regex/keyword-based.

Used by student_api.py to pre-filter the catalog before passing to ncert_rag.py.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClassificationResult:
    target_class: str
    target_subjects: list = field(default_factory=list)
    escalated: bool = False
    escalation_reason: Optional[str] = None
    query_type: str = "normal"  # "normal" | "higher_level" | "explicit" | "question_gen"


# ── Regex patterns for explicit class mentions ────────────────────────────────

CLASS_PATTERNS = [
    re.compile(r'\bclass\s+(\d{1,2})\b', re.IGNORECASE),
    re.compile(r'\bgrade\s+(\d{1,2})\b', re.IGNORECASE),
    re.compile(r'\bstd\.?\s*(\d{1,2})\b', re.IGNORECASE),
    re.compile(r'\b(\d{1,2})(?:th|st|nd|rd)\s+(?:class|grade|standard)\b', re.IGNORECASE),
]

HIGHER_LEVEL_KEYWORDS = [
    "higher level", "higher class", "advanced level",
    "harder", "next level", "tough questions",
    "challenging", "competitive", "olympiad",
    "above my level", "senior class",
]

MAX_CLASS = 12


# ── Query Classification ─────────────────────────────────────────────────────

def classify_query(query, student_class, student_subjects,
                   target_class=None, target_subject=None,
                   generate_questions=False, difficulty=None):
    """
    Classify a student query to determine target class and subjects.

    Priority chain:
      1. Explicit override (target_class passed from request)
      2. Class mentioned in query text
      3. Higher-level keywords -> class + 1
      4. Question generation + difficulty="hard" -> class + 1
      5. Default -> student's own class + subjects

    Returns ClassificationResult (zero LLM cost).
    """
    query_lower = query.lower().strip()

    # Priority 1: Explicit override from request
    if target_class:
        return ClassificationResult(
            target_class=target_class,
            target_subjects=[target_subject] if target_subject else [],
            escalated=(target_class != student_class),
            escalation_reason=(
                f"Explicit class override to {target_class}"
                if target_class != student_class else None
            ),
            query_type="explicit",
        )

    # Priority 2: Class mentioned in query text
    for pattern in CLASS_PATTERNS:
        match = pattern.search(query_lower)
        if match:
            mentioned_class = match.group(1)
            return ClassificationResult(
                target_class=mentioned_class,
                target_subjects=[target_subject] if target_subject else [],
                escalated=(mentioned_class != student_class),
                escalation_reason=(
                    f"Student mentioned class {mentioned_class} in query"
                    if mentioned_class != student_class else None
                ),
                query_type="explicit",
            )

    # Priority 3: Higher-level keywords -> Nearest Neighbors (class + 1)
    for keyword in HIGHER_LEVEL_KEYWORDS:
        if keyword in query_lower:
            higher_class = str(min(int(student_class) + 1, MAX_CLASS))
            if higher_class == student_class:
                break  # Already at max, fall through to default
            return ClassificationResult(
                target_class=higher_class,
                target_subjects=[],
                escalated=True,
                escalation_reason=f"Keyword '{keyword}' detected -> class {higher_class}",
                query_type="higher_level",
            )

    # Priority 4: Question generation with hard difficulty -> class + 1
    if generate_questions and difficulty == "hard":
        higher_class = str(min(int(student_class) + 1, MAX_CLASS))
        if higher_class != student_class:
            return ClassificationResult(
                target_class=higher_class,
                target_subjects=[],
                escalated=True,
                escalation_reason=f"Hard questions requested -> class {higher_class}",
                query_type="question_gen",
            )

    # Priority 5: Default — student's own class, all their subjects
    return ClassificationResult(
        target_class=student_class,
        target_subjects=[],
        escalated=False,
        escalation_reason=None,
        query_type="question_gen" if generate_questions else "normal",
    )


# ── Catalog Narrowing ────────────────────────────────────────────────────────

def narrow_catalog(catalog, classification, student_subjects):
    """
    Pre-filter catalog based on classification result.

    Uses PREFIX matching for subjects so that:
      - "Social Science" matches "Social Science_Economics", "Social Science_History", etc.
      - "English" matches "English", "English_Hornbill", "English_Snapshots"

    Returns (filtered_catalog, resolved_subjects).
    """
    target_class = classification.target_class
    target_subjects = classification.target_subjects or student_subjects

    # Step 1: Filter by class (exact match)
    filtered = [e for e in catalog if e.get("class_name") == str(target_class)]

    # Step 2: Filter by subjects (prefix match)
    if target_subjects:
        subjects_lower = [s.lower() for s in target_subjects]
        filtered = [
            e for e in filtered
            if any(
                e.get("subject", "").lower().startswith(s)
                for s in subjects_lower
            )
        ]

    return filtered, target_subjects


# ── Tree Availability Check ──────────────────────────────────────────────────

def check_tree_availability(filtered_catalog):
    """
    Split catalog into entries with and without built trees.

    Returns (available, unavailable).
    """
    available = []
    unavailable = []
    for entry in filtered_catalog:
        tree_path = entry.get("tree_path", "")
        if tree_path and os.path.exists(tree_path):
            available.append(entry)
        else:
            unavailable.append(entry)
    return available, unavailable


def get_available_summary(catalog):
    """
    Summarize what classes/subjects have built trees.
    Returns dict like {"Class 9 Math": ["Number Systems", "Polynomials", ...]}.
    """
    summary = {}
    for entry in catalog:
        tree_path = entry.get("tree_path", "")
        if tree_path and os.path.exists(tree_path):
            key = f"Class {entry['class_name']} {entry['subject']}"
            summary.setdefault(key, []).append(entry.get("chapter_title", ""))
    return summary
