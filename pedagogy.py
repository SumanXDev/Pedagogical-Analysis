"""
pedagogy.py — offline Pedagogical Analysis Build Workflow.

Reads educationData.json, enumerates every leaf subtopic, runs the 6-step
AI pipeline per subtopic (E1-E6 factory), then writes a single
pedagogical_analysis.yaml output file.

Key fixes over v1:
  - Checkpoint/resume: every completed subtopic is appended to a .jsonl
    checkpoint file so a crashed run can be continued with --resume.
  - Non-pedagogical topic filter: structural items like "Learning
    Objectives", "Test Your Understanding", "Summary", etc. are skipped.
  - Bloom validation: invalid Bloom values produced by the LLM are
    corrected before writing to YAML.
  - Accurate metadata: total/processed counts reflect reality.
  - YAML is written sorted by subtopic_id for deterministic output.

Usage
-----
    python pedagogy.py --class_level 11 --subject Accountancy
    python pedagogy.py --class_level 11 --subject Accountancy --resume
    python pedagogy.py --class_level 11 --subject Accountancy --concurrency 2
    python pedagogy.py --class_level 11 --subject Accountancy --dry_run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

# Fix Windows console encoding for non-ASCII output
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass  # Python < 3.7 fallback

import yaml
from dotenv import load_dotenv
from agno.agent import Agent
from agno.models.google import Gemini

from models import (
    CounterOutput,
    InferenceResult,
    KeyConcept,
    ModulationRecipe,
    PedagogyInferenceOutput,
    QTypeCountResult,
    RecipeMinerOutput,
    SourcePage,
    SubtopicAnalysis,
    SubtopicInput,
    Supports,
    TaggerOutput,
    ValidatorOutput,
)
from page_index import page_index_search

# ── Load environment variables ────────────────────────────────────────────────
load_dotenv(Path(__file__).parent / ".env")
load_dotenv(Path(__file__).parent / "PageIndex" / ".env")

import os as _os
if _os.getenv("GEMINI_API_KEY") and not _os.getenv("GOOGLE_API_KEY"):
    _os.environ["GOOGLE_API_KEY"] = _os.environ["GEMINI_API_KEY"]

# ── Configuration ─────────────────────────────────────────────────────────────

FAST_MODEL = "gemini-3.1-flash-lite-preview"
CONCURRENCY_LIMIT = 3
EDUCATION_DATA_PATH = Path(__file__).parent / "educationData.json"
OUTPUT_DIR = Path(__file__).parent

VALID_BLOOM_LEVELS = {"Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"}

# Patterns that mark a Topic[] entry as non-pedagogical (structural/navigational)
_NON_CONTENT_PATTERNS = re.compile(
    r"^\s*("
    r"learning obj|test your understanding|questions for practice|"
    r"key terms|summary|checklist|introduction\b|activities|exercise|"
    r"do you know|things to do|project work|viva voce"
    r")",
    re.IGNORECASE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── ID utilities ──────────────────────────────────────────────────────────────

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _make_ids(class_level, subject, chapter_number, topic_index):
    s = _slug(subject)
    ch = f"ch_{class_level}_{s}_{chapter_number:03d}"
    tp = f"tp_{class_level}_{s}_{chapter_number:03d}"
    st = f"st_{class_level}_{s}_{chapter_number:03d}_{topic_index:03d}"
    return ch, tp, st, ch


# ── Topic filter ──────────────────────────────────────────────────────────────

def _is_pedagogical(topic_text: str) -> bool:
    """Return True only for real teachable subtopics.

    Filters out structural items: Learning Objectives, Test Your
    Understanding, Summary, Questions for Practice, Checklist, etc.
    A topic is considered pedagogical when it either carries a
    section-number prefix (e.g. '5.1 Need for Reconciliation') or its
    text does not match any of the known structural patterns.
    """
    stripped = topic_text.strip()
    # If it starts with a number pattern like "5.1" keep it unconditionally
    if re.match(r"^\d+\.\d+", stripped):
        return True
    # Reject known structural labels
    if _NON_CONTENT_PATTERNS.match(stripped):
        log.debug(f"[Filter] Skipping non-pedagogical topic: {stripped!r}")
        return False
    return True


# ── Bloom validator ───────────────────────────────────────────────────────────

def _fix_bloom_list(bloom_list: List[str]) -> List[str]:
    """Remove / correct invalid Bloom level strings."""
    fixed = []
    for b in bloom_list:
        if b in VALID_BLOOM_LEVELS:
            fixed.append(b)
        else:
            # Map common LLM hallucinations to closest valid level
            mapping = {
                "numerical": "Apply",
                "analysis": "Analyse",
                "synthesis": "Create",
                "knowledge": "Remember",
                "comprehension": "Understand",
                "evaluation": "Evaluate",
                "application": "Apply",
            }
            corrected = mapping.get(b.lower())
            if corrected:
                log.warning(f"[Bloom] Fixed invalid level {b!r} -> {corrected!r}")
                fixed.append(corrected)
            else:
                log.warning(f"[Bloom] Dropped unknown bloom level: {b!r}")
    return list(dict.fromkeys(fixed))  # dedupe, preserve order


# ── E0: enumerate subtopics ───────────────────────────────────────────────────

def enumerate_subtopics(class_level: int, subject: str) -> List[SubtopicInput]:
    with open(EDUCATION_DATA_PATH, "r", encoding="utf-8") as fh:
        edu_data = json.load(fh)

    subtopics: List[SubtopicInput] = []
    skipped = 0

    for cls_entry in edu_data.get("classes", []):
        if str(cls_entry.get("class")) != str(class_level):
            continue
        for subj_entry in cls_entry.get("subjects", []):
            if subj_entry.get("subject", "").lower() != subject.lower():
                continue
            for chap in subj_entry.get("chapters", []):
                chapter_number = int(chap.get("chapter_number", 0))
                chapter_name = chap.get("chapter_name", "")
                chapter_id, topic_id, _, _ = _make_ids(class_level, subject, chapter_number, 0)
                idx = 0
                for topic_text in chap.get("Topic", []):
                    if not _is_pedagogical(topic_text):
                        skipped += 1
                        continue
                    idx += 1
                    _, _, subtopic_id, _ = _make_ids(class_level, subject, chapter_number, idx)
                    subtopics.append(
                        SubtopicInput(
                            subtopic_id=subtopic_id,
                            parent_topic_id=topic_id,
                            parent_chapter_id=chapter_id,
                            class_level=class_level,
                            subject=subject,
                            display_name=topic_text.strip(),
                            chapter_name=chapter_name,
                            topic_text=topic_text.strip(),
                        )
                    )

    log.info(
        f"Enumerated {len(subtopics)} pedagogical subtopics "
        f"(skipped {skipped} structural items) for Class {class_level} {subject}"
    )
    return subtopics


# ── E1: data ingestion ────────────────────────────────────────────────────────
#
# WHY: The V2 pipeline is PYQ-grounded.  Both textbook prose and past board
# questions must be fetched up-front so that:
#   - E2 can map every PYQ to a concept (removes hallucination).
#   - E3A counts real question-type frequency from actual data.
#   - E3B reads real PYQ phrasing to reverse-engineer examiner traps.
#   - E4 can embed authentic PYQ samples into AAAK recipes.
#
# prose_text is a single string; pyq_chunks is the raw list of dicts from
# PageIndex so downstream steps can read .source, .page, .question_type, etc.

def _e1_ingest_data(subtopic: SubtopicInput) -> tuple[str, list[dict]]:
    """
    E1 — Data Ingestion.

    Fetch *two* corpora for this subtopic in parallel:
    1. textbook_prose  → the theoretical content the concepts come from.
    2. question_bank   → past board / sample questions (PYQs).

    If PageIndex has no Accountancy PDFs indexed yet, both calls return []
    and we fall back to a minimal prose stub so the pipeline can still run.
    """
    prose_chunks = page_index_search(
        class_level=subtopic.class_level,
        subject=subtopic.subject,
        chapter_ids=[subtopic.parent_chapter_id],
        subtopic_ids=[subtopic.subtopic_id],
        query=subtopic.display_name,
        content_kind="textbook_prose",
        top_k=6,
    )
    pyq_chunks = page_index_search(
        class_level=subtopic.class_level,
        subject=subtopic.subject,
        chapter_ids=[subtopic.parent_chapter_id],
        subtopic_ids=[subtopic.subtopic_id],
        query=subtopic.display_name,
        content_kind="question_bank",
        top_k=12,          # fetch more PYQs; E3A counts all of them
    )

    if prose_chunks:
        prose_text = "\n\n".join(c["content"] for c in prose_chunks)
    else:
        # Fallback when PageIndex has no indexed content for this subject yet
        prose_text = (
            f"Topic: {subtopic.display_name}\n"
            f"Chapter: {subtopic.chapter_name}\n"
            f"Subject: {subtopic.subject} Class {subtopic.class_level}"
        )

    return prose_text, pyq_chunks


# ── E2: concept tagger ────────────────────────────────────────────────────────
#
# WHY: In V2, concept extraction and PYQ mapping happen in the SAME agent call.
# The agent reads both prose and PYQs together so it can:
#   - Define concepts from the theory.
#   - Immediately tag which past question tests which concept.
#   - Assign stable kc_ IDs and tags used by the planner's key_concept_partition.
#
# This replaces the old "Concept Spotter" which only read prose.

_E2_INSTRUCTIONS = textwrap.dedent("""
    You are an expert NCERT curriculum analyst working for an AI exam system.

    You will receive:
    A) Textbook prose for ONE subtopic.
    B) A list of past board questions (PYQs) for that subtopic.

    Your two tasks:

    TASK 1 — Concept Extraction:
    Identify every atomic, assessable concept in the prose. Each concept must:
    - Be tight enough for ONE examination question.
    - Have a stable snake_case id: kc_<brief_slug>
    - Have a 2-6 word noun-phrase label.
    - Carry atomic=true if it cannot be meaningfully sub-divided further.
    - List up to 3 prerequisite concept IDs in depends_on (within this subtopic only).
    - Have 2-5 short tags (lower_snake) for planner partitioning, e.g.
      ["errors", "rectification", "suspense_account"].

    TASK 2 — PYQ Mapping:
    For each PYQ provided, assign it to the SINGLE concept it most directly tests.
    Infer its question_type from its structure:
      MCQ (4 options), AR (assertion+reason), VSAQ (<30 words answer),
      SAQ (1-3 sentences), LAQ (long/multi-point), Numerical (calculation),
      CaseBased (passage + questions).

    Return between 3 and 6 concepts.
    Every concept MUST be genuinely assessable.

    Return ONLY valid JSON matching this schema:
    {
      "concepts": [
        {
          "id": "kc_...",
          "label": "...",
          "atomic": true,
          "depends_on": [],
          "tags": ["tag1", "tag2"],
          "mapped_pyqs": [
            {
              "concept_id": "kc_...",
              "question_text": "<first 80 chars of the question>",
              "question_type": "SAQ",
              "source": "CBSE 2022"
            }
          ]
        }
      ]
    }
""").strip()


def _e2_tag_concepts(
    subtopic: SubtopicInput, prose: str, pyq_chunks: list[dict]
) -> TaggerOutput:
    """
    E2 — Concept Tagger.

    Single LLM call that both extracts concepts from prose AND maps every
    PYQ to a concept.  The combined call avoids two round-trips and ensures
    the concept vocabulary is stable before counting begins.
    """
    agent = Agent(
        model=Gemini(id=FAST_MODEL),
        instructions=_E2_INSTRUCTIONS,
        output_schema=TaggerOutput,
    )

    # Format PYQs for the prompt
    pyq_block = ""
    if pyq_chunks:
        pyq_lines = []
        for i, q in enumerate(pyq_chunks[:10], 1):   # cap at 10 to stay in context
            qtext = q.get("content", "")[:120]
            qsrc  = q.get("source", "")
            pyq_lines.append(f"  PYQ{i}: {qtext}  [src: {qsrc}]")
        pyq_block = "Past Board Questions (PYQs):\n" + "\n".join(pyq_lines)
    else:
        pyq_block = "Past Board Questions (PYQs): [none available — use theory only]"

    prompt = (
        f"Subtopic: {subtopic.display_name}\n"
        f"Chapter: {subtopic.chapter_name} "
        f"(Class {subtopic.class_level} {subtopic.subject})\n\n"
        f"Textbook excerpt:\n{prose[:3500]}\n\n"
        f"{pyq_block}"
    )
    resp = agent.run(prompt)
    return resp.content


# ── E3A: counter agent (pure Python — no LLM) ────────────────────────────────
#
# WHY (V2 Core Rule #2 — Unbiased Separation):
# Counting how many times a question type appeared in PYQs is a PURELY
# QUANTITATIVE operation.  Using an LLM to count would risk the model
# blending its knowledge of "hard" vs "easy" topics with the frequency data.
# Solution: count in Python from the already-typed mapped_pyqs, not from an LLM.
#
# Result: CounterOutput tells us the EMPIRICAL question-type distribution per
# concept, completely separate from any difficulty judgement.

def _e3a_count_qtypes(
    subtopic: SubtopicInput, tagger_out: TaggerOutput
) -> CounterOutput:
    """
    E3A — Counter Agent (pure Python, no LLM).

    Counts question types from mapped_pyqs for each concept.
    Deliberately isolated from the inference agent to prevent frequency bias
    from influencing difficulty assessment (V2 Core Rule #2).
    """
    counts_per_concept = []
    for concept in tagger_out.concepts:
        type_counts: dict[str, int] = {}
        for pyq in concept.mapped_pyqs:
            qt = (pyq.question_type or "Unknown").strip()
            type_counts[qt] = type_counts.get(qt, 0) + 1
        counts_per_concept.append(
            QTypeCountResult(concept_id=concept.id, counts=type_counts)
        )
    return CounterOutput(counts_per_concept=counts_per_concept)


# ── E3B: pedagogical inference agent ─────────────────────────────────────────
#
# WHY (V2 Core Rule #5 — AI-Inferred Teacher Notes):
# Instead of static examiner PDFs, we use a high-reasoning LLM to
# "Reverse-Engineer the Trap": compare the theory against PYQ edge-cases and
# deduce what mistake a student would make.  This inference drives the Trk:
# bracket of every AAAK recipe in E4.
#
# The agent receives ONLY prose + PYQ content — NOT the frequency counts from
# E3A.  This ensures qualitative judgement is not biased by raw numbers.

_E3B_INSTRUCTIONS = textwrap.dedent("""
    You are a Chief Examiner for NCERT-based Indian school examinations.

    You will receive textbook theory and past board questions (PYQs) for
    several concepts within ONE subtopic.

    For EACH concept, do two things:

    TASK 1 — Difficulty Assessment:
    Based solely on the cognitive complexity of the theory, determine which
    difficulty bands are genuinely supportable:
      E (Easy)   — recall or single-step application
      M (Medium) — multi-step application or interpretation
      H (Hard)   — synthesis, critical analysis, or edge-case application

    TASK 2 — Reverse-Engineer the Examiner's Trap:
    Compare the standard textbook rule against the PYQ phrasing. Ask:
      "What specific edge-case or exception is the examiner testing?"
      "What mistake does a student who only memorised the rule typically make?"
    Write this as 1-2 tight sentences — this becomes the Trk: token in AAAK.

    ALSO flag any (question_type, difficulty) pairs that this concept cannot
    realistically support, e.g. [["MCQ", "H"]] if deep analysis is impossible
    in MCQ format for this concept.

    Return ONLY valid JSON:
    {
      "inferences": [
        {
          "concept_id": "kc_...",
          "difficulties": ["M", "H"],
          "inferred_traps": "Students forget that undercast in purchases requires both debit and credit corrections on the same side, not a reversal.",
          "forbidden_combos": [["MCQ", "H"]]
        }
      ]
    }
""").strip()


def _e3b_infer_pedagogy(
    subtopic: SubtopicInput, prose: str, tagger_out: TaggerOutput
) -> PedagogyInferenceOutput:
    """
    E3B — Pedagogical Inference Agent (LLM, qualitative only).

    Runs AFTER E3A but is isolated from its counts.  Reads theory + PYQ
    content to infer difficulty bands and examiner traps per concept.
    These traps feed the Trk: bracket of every AAAK recipe in E4.
    """
    agent = Agent(
        model=Gemini(id=FAST_MODEL),
        instructions=_E3B_INSTRUCTIONS,
        output_schema=PedagogyInferenceOutput,
    )

    concepts_data = []
    for c in tagger_out.concepts:
        pyq_samples = [
            f"[{p.question_type}] {p.question_text[:100]}"
            for p in c.mapped_pyqs[:4]
        ]
        concepts_data.append({
            "concept_id": c.id,
            "label": c.label,
            "pyq_samples": pyq_samples,
        })

    prompt = (
        f"Subtopic: {subtopic.display_name} "
        f"(Class {subtopic.class_level} {subtopic.subject})\n\n"
        f"Theory excerpt:\n{prose[:2500]}\n\n"
        f"Concepts + PYQ samples:\n{json.dumps(concepts_data, indent=2)}"
    )
    resp = agent.run(prompt)
    return resp.content


# ── E4: AAAK recipe miner ─────────────────────────────────────────────────────
#
# WHY (V2 Core Rules #1, #4, #5):
# Rule #1  — Recipes are (qtype × difficulty × bloom) triples, not loose text.
# Rule #4  — AAAK compressed format: [Act:][Ctx:][Attr:][Trk:] — no English prose.
# Rule #5  — The Trk: bracket encodes the inferred examiner trap from E3B.
#
# The agent also has access to actual PYQ samples passed as context, fulfilling
# the "db tool for visiting sample questions" requirement.  If the model wants
# a reference question it picks one from the pyq_samples embedded in the prompt
# rather than hallucinating.
#
# Dynamic parts:
# The agent sets parts=1 for MCQ/AR/VSAQ, 1-2 for SAQ/Numerical, and 2-4 for
# LAQ, allowing questions like "4(a) Define X  4(b) Calculate Y  4(c) Analyse Z".

_E4_INSTRUCTIONS = textwrap.dedent("""
    You are a question-design architect for NCERT-based Indian school exams.

    You receive per concept:
    - label and id
    - valid question_types (from E3A empirical counts)
    - valid difficulty bands (from E3B inference)
    - inferred_traps (the examiner's edge-case to embed in the recipe)
    - sample PYQs for authentic phrasing reference

    Your job: produce 1-3 AAAK modulation recipes per concept covering diverse
    (bloom × question_type × difficulty) triples.

    AAAK FORMAT (mandatory — no conversational English):
      [Act:<Bloom-verb>][Ctx:<source/context>][Attr:<data-element>][Trk:<trap-or-key-trick>]

      Act:  The cognitive action verb matching the Bloom level.
            Remember→Define/State/List, Understand→Explain/Distinguish,
            Apply→Calculate/Prepare/Rectify, Analyse→Compare/Examine,
            Evaluate→Justify/Assess, Create→Design/Construct
      Ctx:  The source material or context (e.g. PurchBook, BRS, TradingAcc, JournalEntry)
      Attr: The specific data element, error, or scenario (e.g. Undercast, CashDisc, TradeDis)
      Trk:  The examiner trap embedded from inferred_traps (abbreviated to 3-5 tokens)

    PARTS (dynamic):
      MCQ/AR/VSAQ  → parts=1  (always)
      SAQ          → parts=1 or 2
      Numerical    → parts=1, 2, or 3 (one sub-calculation per part)
      LAQ          → parts=2, 3, or 4 (each part tests a distinct facet)
      CaseBased    → parts=3, 4, or 5

    BLOOM levels: Remember | Understand | Apply | Analyse | Evaluate | Create
    Only pick a bloom level supported by the question_type:
      MCQ/AR  → Remember, Understand, Apply only
      VSAQ    → Remember, Understand only
      SAQ     → Understand, Apply, Analyse
      LAQ     → Apply, Analyse, Evaluate, Create
      Numerical → Apply, Analyse
      CaseBased → Apply, Analyse, Evaluate

    Also provide one short example_seed question (or null).

    Return ONLY valid JSON:
    {
      "recipes": [
        {
          "concept_id": "kc_...",
          "bloom": "Apply",
          "question_type": "Numerical",
          "difficulty_calibration": "M",
          "aaak": "[Act:Calculate][Ctx:PurchBook][Attr:Undercast500][Trk:SameSideEntry]",
          "parts": 2,
          "example_seed": "The purchases book was undercast by Rs 500. Pass the rectifying entry."
        }
      ]
    }

    Ensure EVERY concept gets at least one recipe.
    Prefer recipes that target the inferred_trap in their Trk: bracket.
""").strip()


def _e4_mine_recipes(
    subtopic: SubtopicInput,
    tagger_out: TaggerOutput,
    counts: CounterOutput,
    inferences: PedagogyInferenceOutput,
) -> RecipeMinerOutput:
    """
    E4 — AAAK Recipe Miner.

    Merges E2 (concepts + PYQ samples), E3A (valid question types), and E3B
    (difficulty + examiner traps) into a single prompt and produces compressed
    AAAK recipes for each (bloom × qtype × difficulty) combo.

    PYQ samples from tagger_out are embedded in the prompt so the model has
    a real question bank to reference — satisfying the 'db tool for visiting
    sample questions' requirement without needing a separate runtime tool call.
    """
    agent = Agent(
        model=Gemini(id=FAST_MODEL),
        instructions=_E4_INSTRUCTIONS,
        output_schema=RecipeMinerOutput,
    )

    counts_map   = {r.concept_id: r.counts for r in counts.counts_per_concept}
    infer_map    = {r.concept_id: r for r in inferences.inferences}

    merged = []
    for c in tagger_out.concepts:
        ci      = infer_map.get(c.id)
        qt_dict = counts_map.get(c.id, {})
        # Valid question types = any type that appeared in PYQs OR top types
        valid_qtypes = list(qt_dict.keys()) if qt_dict else ["MCQ", "SAQ", "LAQ"]
        merged.append({
            "concept_id":    c.id,
            "label":         c.label,
            "valid_qtypes":  valid_qtypes,
            "pyq_counts":    qt_dict,
            "difficulties":  ci.difficulties if ci else ["E", "M"],
            "inferred_trap": ci.inferred_traps if ci else "",
            "pyq_samples": [
                f"[{p.question_type}] {p.question_text[:100]}"
                for p in c.mapped_pyqs[:3]
            ],
        })

    prompt = (
        f"Subtopic: {subtopic.display_name} "
        f"(Class {subtopic.class_level} {subtopic.subject})\n\n"
        f"Concepts + pedagogy data:\n{json.dumps(merged, indent=2)}"
    )
    resp = agent.run(prompt)
    out = resp.content

    # Post-process: fix any non-standard Bloom values
    bloom_fix = {
        "numerical": "Apply", "analysis": "Analyse", "synthesis": "Create",
        "knowledge": "Remember", "comprehension": "Understand",
        "evaluation": "Evaluate", "application": "Apply",
    }
    for r in out.recipes:
        if r.bloom not in VALID_BLOOM_LEVELS:
            r.bloom = bloom_fix.get(r.bloom.lower(), "Understand")
        # Clamp parts to valid range
        r.parts = max(1, min(r.parts, 6))

    return out


# ── E5: validator ─────────────────────────────────────────────────────────────
#
# WHY: V2 has stricter constraints than V1:
# - AAAK format compliance (must start with [Act:])
# - parts must be in the valid range for the question type
# - forbidden_combos now covers (qtype, difficulty) pairs too
# - depends_on DAG must be cycle-free and all ids must exist

_E5_INSTRUCTIONS = textwrap.dedent("""
    You are a strict quality-control judge for a V2 pedagogical analysis entry.
    Validate the following checks and return a concise verdict.

    V2 CHECKS:
    1. AAAK FORMAT: Every recipe's aaak field must start with [Act: and contain
       at least [Act:...][Ctx:...]. Flag any that are plain English sentences.
    2. COVERAGE: Every concept must have at least one recipe.
    3. PARTS RANGE:
       MCQ/AR/VSAQ → parts=1 only.
       SAQ/Numerical → parts 1-3.
       LAQ → parts 2-4.
       CaseBased → parts 3-5.
       Flag any recipe outside its valid range.
    4. FORBIDDEN COMBOS: No recipe uses a (question_type, difficulty) or
       (bloom, question_type) pair listed in the concept's forbidden_combos.
    5. DAG INTEGRITY: The depends_on graph has no cycles and every referenced
       concept id exists in the concept list.
    6. ID INTEGRITY: All concept_ids in recipes match a concept in the list.

    notes_for_planner must follow this template:
      "This subtopic supports up to {N} distinct question lines: {concept labels}.
      {Any ordering or adjacency advice.}"

    Return ONLY valid JSON:
    {
      "valid": true,
      "issues": [],
      "notes_for_planner": "This subtopic supports up to 3 distinct question lines..."
    }
""").strip()


def _e5_validate(
    subtopic: SubtopicInput,
    tagger_out: TaggerOutput,
    counts: CounterOutput,
    inferences: PedagogyInferenceOutput,
    recipes: RecipeMinerOutput,
) -> ValidatorOutput:
    """
    E5 — Validator.

    Checks AAAK format compliance, parts-range validity, forbidden-combo
    absence, DAG integrity, and ID consistency.  Issues are logged as warnings
    but do not halt the pipeline; they are forwarded to notes_for_planner so
    the downstream Planner agent is aware.
    """
    agent = Agent(
        model=Gemini(id=FAST_MODEL),
        instructions=_E5_INSTRUCTIONS,
        output_schema=ValidatorOutput,
    )
    payload = {
        "subtopic":   subtopic.display_name,
        "concepts":   [c.model_dump() for c in tagger_out.concepts],
        "inferences": [i.model_dump() for i in inferences.inferences],
        "recipes":    [r.model_dump() for r in recipes.recipes],
    }
    resp = agent.run(json.dumps(payload, indent=2))
    return resp.content


# ── E6: assembler ─────────────────────────────────────────────────────────────
#
# WHY: Pure Python — no LLM.  Stitches the outputs of E1-E5 into the final
# SubtopicAnalysis Pydantic model using the V2 schema:
#   - Supports has NO bloom field (removed in V2).
#   - ModulationRecipe uses aaak (not recipe) and has a parts field.
#   - KeyConcept carries tags for planner key_concept_partition.

def _e6_assemble(
    subtopic: SubtopicInput,
    pyq_chunks: list[dict],
    tagger_out: TaggerOutput,
    counts: CounterOutput,
    inferences: PedagogyInferenceOutput,
    recipes: RecipeMinerOutput,
    validation: ValidatorOutput,
) -> SubtopicAnalysis:
    """
    E6 — Assembler (pure Python).

    Merges all pipeline outputs into one SubtopicAnalysis.
    source_pages is populated from PYQ chunks (and prose chunks if available).
    """
    # Build source_pages from whatever PageIndex returned
    source_map: dict[str, list[int]] = {}
    for chunk in pyq_chunks:
        src = chunk.get("source", "unknown")
        pg  = chunk.get("page", 0)
        source_map.setdefault(src, []).append(pg)
    source_pages = [
        SourcePage(source=src, pages=sorted(set(pages)))
        for src, pages in source_map.items()
    ]

    # Build lookup maps
    infer_map  = {i.concept_id: i for i in inferences.inferences}
    recipe_map: dict[str, list] = {}
    for r in recipes.recipes:
        recipe_map.setdefault(r.concept_id, []).append(r)

    key_concepts: List[KeyConcept] = []
    for concept in tagger_out.concepts:
        inf = infer_map.get(concept.id)

        # V2 Supports: question_types come from inference; difficulty from inference;
        # forbidden_combos from inference.
        valid_qtypes   = list({
            p.question_type for p in concept.mapped_pyqs if p.question_type
        }) or ["MCQ", "SAQ"]
        difficulty_bands = inf.difficulties if inf else ["E", "M"]
        forbidden_combos = inf.forbidden_combos if inf else []

        supports = Supports(
            question_types=valid_qtypes,
            difficulty_bands=difficulty_bands,
            forbidden_combos=forbidden_combos,
        )

        # Build modulation recipes — each uses aaak (not recipe) and has parts
        mod_recipes: List[ModulationRecipe] = []
        for rd in recipe_map.get(concept.id, []):
            bloom_val = rd.bloom if rd.bloom in VALID_BLOOM_LEVELS else "Understand"
            # Validate parts range by question type
            parts = _clamp_parts(rd.question_type, rd.parts)
            mod_recipes.append(
                ModulationRecipe(
                    bloom=bloom_val,
                    question_type=rd.question_type,
                    difficulty_calibration=rd.difficulty_calibration,
                    aaak=rd.aaak,
                    parts=parts,
                    example_seed=rd.example_seed,
                )
            )

        key_concepts.append(
            KeyConcept(
                id=concept.id,
                label=concept.label,
                atomic=concept.atomic,
                depends_on=concept.depends_on,
                tags=concept.tags,
                supports=supports,
                modulation_recipes=mod_recipes,
            )
        )

    return SubtopicAnalysis(
        subtopic_id=subtopic.subtopic_id,
        parent_topic_id=subtopic.parent_topic_id,
        parent_chapter_id=subtopic.parent_chapter_id,
        class_level=subtopic.class_level,
        subject=subtopic.subject,
        display_name=subtopic.display_name,
        source_pages=source_pages,
        key_concepts=key_concepts,
        notes_for_planner=validation.notes_for_planner,
    )


def _clamp_parts(question_type: str, parts: int) -> int:
    """Ensure parts is within the valid range for the given question type."""
    qt = question_type.upper()
    if qt in ("MCQ", "AR", "VSAQ"):
        return 1
    if qt in ("SAQ", "NUMERICAL"):
        return max(1, min(parts, 3))
    if qt == "LAQ":
        return max(2, min(parts, 4))
    if qt == "CASEBASED":
        return max(3, min(parts, 5))
    return max(1, min(parts, 6))


# ── Per-subtopic orchestration ────────────────────────────────────────────────
#
# V2 orchestration flow:
#
#   E1  ingest data       → (prose_text, pyq_chunks)
#   E2  tag concepts      → TaggerOutput
#   E3A count qtypes      → CounterOutput        ┐ parallel
#   E3B infer pedagogy    → PedagogyInferenceOutput ┘ (ThreadPool, max_workers=2)
#   E4  mine AAAK recipes → RecipeMinerOutput
#   E5  validate          → ValidatorOutput
#   E6  assemble          → SubtopicAnalysis
#
# E3A is pure Python so it returns nearly instantly; E3B is an LLM call.
# Running them in a 2-worker ThreadPool means E3A finishes immediately and
# E3B runs concurrently while the main thread waits — no wasted time.

def process_single_subtopic(
    subtopic: SubtopicInput,
    dry_run: bool = False,
) -> Optional[SubtopicAnalysis]:
    """Run the full V2 E1-E6 pipeline for one subtopic."""
    log.info(f"Processing: {subtopic.subtopic_id}  ({subtopic.display_name})")

    if dry_run:
        return SubtopicAnalysis(
            subtopic_id=subtopic.subtopic_id,
            parent_topic_id=subtopic.parent_topic_id,
            parent_chapter_id=subtopic.parent_chapter_id,
            class_level=subtopic.class_level,
            subject=subtopic.subject,
            display_name=subtopic.display_name,
            source_pages=[],
            key_concepts=[],
            notes_for_planner="[dry_run]",
        )

    try:
        # ── E1: Ingest textbook prose + PYQs ──────────────────────────────
        prose, pyq_chunks = _e1_ingest_data(subtopic)

        # ── E2: Concept Tagger (prose + PYQs → concepts with PYQ mapping) ─
        tagger_out = _e2_tag_concepts(subtopic, prose, pyq_chunks)

        # ── E3A + E3B: Run in parallel (Counter is near-instant) ──────────
        with ThreadPoolExecutor(max_workers=2) as e3_pool:
            fut_counts = e3_pool.submit(_e3a_count_qtypes, subtopic, tagger_out)
            fut_infer  = e3_pool.submit(_e3b_infer_pedagogy, subtopic, prose, tagger_out)
            counts     = fut_counts.result()
            inferences = fut_infer.result()

        # ── E4: AAAK Recipe Miner ─────────────────────────────────────────
        recipes = _e4_mine_recipes(subtopic, tagger_out, counts, inferences)

        # ── E5: Validator ─────────────────────────────────────────────────
        validation = _e5_validate(subtopic, tagger_out, counts, inferences, recipes)
        if not validation.valid:
            log.warning(
                f"[E5] Validation issues for {subtopic.subtopic_id}: "
                f"{validation.issues}"
            )

        # ── E6: Assembler (pure Python) ───────────────────────────────────
        analysis = _e6_assemble(
            subtopic, pyq_chunks, tagger_out, counts, inferences, recipes, validation
        )
        log.info(f"Done: {subtopic.subtopic_id}")
        return analysis

    except Exception as exc:
        log.error(f"Failed {subtopic.subtopic_id}: {exc}", exc_info=True)
        return None



# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _checkpoint_path(subject: str, class_level: int) -> Path:
    return OUTPUT_DIR / f"checkpoint_{_slug(subject)}_class{class_level}.jsonl"


def _load_checkpoint(ckpt_path: Path) -> dict[str, SubtopicAnalysis]:
    """Load already-completed subtopics from the checkpoint file."""
    done: dict[str, SubtopicAnalysis] = {}
    if not ckpt_path.exists():
        return done
    with open(ckpt_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                analysis = SubtopicAnalysis(**data)
                done[analysis.subtopic_id] = analysis
            except Exception as e:
                log.warning(f"[Checkpoint] Skipping corrupt line: {e}")
    log.info(f"[Checkpoint] Loaded {len(done)} already-completed subtopics")
    return done


def _append_checkpoint(ckpt_path: Path, analysis: SubtopicAnalysis) -> None:
    """Append one completed subtopic to the checkpoint file (atomic append)."""
    with open(ckpt_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(analysis.model_dump(exclude_none=True)) + "\n")


# ── Main workflow ─────────────────────────────────────────────────────────────

def run_pedagogy_build_workflow(
    class_level: int,
    subject: str,
    dry_run: bool = False,
    concurrency: int = CONCURRENCY_LIMIT,
    resume: bool = False,
):
    """
    Main workflow.  Steps:
      E0  enumerate pedagogical subtopics (filtered)
      E1-E6 process each in parallel (with checkpoint)
      Write sorted YAML
    """
    # ── E0: enumerate ─────────────────────────────────────────────────────
    all_subtopics = enumerate_subtopics(class_level, subject)
    if not all_subtopics:
        log.warning(f"No subtopics found for Class {class_level} {subject}.")
        return

    ckpt_path = _checkpoint_path(subject, class_level)

    # ── Resume: load checkpoint ────────────────────────────────────────────
    analyses: dict[str, SubtopicAnalysis] = {}
    if resume:
        analyses = _load_checkpoint(ckpt_path)
    else:
        # Fresh run — remove any old checkpoint
        if ckpt_path.exists():
            ckpt_path.unlink()
            log.info("[Checkpoint] Cleared old checkpoint for fresh run")

    already_done = set(analyses.keys())
    pending = [st for st in all_subtopics if st.subtopic_id not in already_done]

    print(
        f"Total pedagogical subtopics : {len(all_subtopics)}\n"
        f"Already completed (checkpoint): {len(already_done)}\n"
        f"To process this run          : {len(pending)}"
    )

    if not pending:
        print("Nothing to process — all subtopics already in checkpoint.")
    else:
        # ── Process pending subtopics ──────────────────────────────────────
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {
                pool.submit(process_single_subtopic, st, dry_run): st
                for st in pending
            }
            for future in as_completed(futures):
                st = futures[future]
                result = future.result()
                if result is not None:
                    analyses[result.subtopic_id] = result
                    _append_checkpoint(ckpt_path, result)
                    print(f"  [OK] {st.subtopic_id}")
                else:
                    print(f"  [FAIL] {st.subtopic_id}")

    # ── Write YAML (sorted by subtopic_id for determinism) ────────────────
    sorted_analyses = sorted(analyses.values(), key=lambda a: a.subtopic_id)

    output_path = (
        OUTPUT_DIR
        / f"pedagogical_analysis_{_slug(subject)}_class{class_level}.yaml"
    )
    payload = {
        "metadata": {
            "class_level": class_level,
            "subject": subject,
            "total_subtopics": len(all_subtopics),
            "processed": len(sorted_analyses),
            "failed": len(all_subtopics) - len(sorted_analyses),
        },
        "subtopics": [a.model_dump(exclude_none=True) for a in sorted_analyses],
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        yaml.dump(
            payload, fh,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
    log.info(f"YAML written to {output_path}")
    print(
        f"\nDone. {len(sorted_analyses)}/{len(all_subtopics)} subtopics written.\n"
        f"Output : {output_path}\n"
        f"Checkpoint: {ckpt_path}"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Pedagogical Analysis build workflow."
    )
    parser.add_argument("--class_level", type=int, required=True)
    parser.add_argument("--subject", type=str, required=True)
    parser.add_argument("--dry_run", action="store_true",
                        help="Skip LLM calls; write skeleton YAML")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint, skipping already-done subtopics")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY_LIMIT,
                        help=f"Parallel subtopics (default {CONCURRENCY_LIMIT})")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pedagogy_build_workflow(
        class_level=args.class_level,
        subject=args.subject,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
        resume=args.resume,
    )
