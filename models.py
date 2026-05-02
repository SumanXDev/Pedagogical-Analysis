"""
Pydantic models for the Pedagogical Analysis YAML schema.

Implements the schema defined in Section 4.2 of the system design document,
plus intermediate agent-output models used by the E2–E5 build pipeline
(Section 6.4).

Stable-ID convention (kebab/snake-case, all lower):
  chapter_id  : ch_{class}_{subject_slug}_{chapter_num:03d}
  topic_id    : tp_{class}_{subject_slug}_{chapter_num:03d}
  subtopic_id : st_{class}_{subject_slug}_{chapter_num:03d}_{topic_idx:03d}
  key_concept : kc_{concept_slug}
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# ── Bloom / question-type / difficulty enumerations ──────────────────────────

BLOOM_LEVELS: List[str] = [
    "Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"
]
QUESTION_TYPES: List[str] = [
    "MCQ", "AR", "VSAQ", "SAQ", "LAQ", "Numerical", "CaseBased"
]
DIFFICULTY_BANDS: List[str] = ["E", "M", "H"]


# ══════════════════════════════════════════════════════════════════════════════
# ①  SCHEMA MODELS  (map 1-to-1 onto pedagogical_analysis.yaml entries)
# ══════════════════════════════════════════════════════════════════════════════

class SourcePage(BaseModel):
    """Back-reference to a page range in a named source document."""

    source: str = Field(
        description="Source identifier, e.g. 'ncert_class11_ac_ch01', 'rd_sharma_class11'"
    )
    pages: List[int] = Field(
        default=[],
        description="Page numbers in the source document",
    )


class Supports(BaseModel):
    """Pedagogical support capabilities of a key concept.

    V2: Bloom taxonomy removed from this level.  Bloom now appears inside each
    individual ModulationRecipe so every (bloom × qtype × difficulty) triple has
    its own AAAK recipe.  The supports block records only which question types
    and difficulty bands are valid for the concept overall.
    """

    question_types: List[str] = Field(
        description=(
            "Question types appropriate for this concept. "
            "Values: MCQ | AR | VSAQ | SAQ | LAQ | Numerical | CaseBased"
        )
    )
    difficulty_bands: List[str] = Field(
        description="Supportable difficulty bands: E (Easy) | M (Medium) | H (Hard)"
    )
    forbidden_combos: List[List[str]] = Field(
        default=[],
        description=(
            "[question_type, difficulty] or [bloom, question_type] pairs that must "
            "NEVER be combined for this concept, e.g. [['MCQ', 'H'], ['Create', 'MCQ']]"
        ),
    )


class ModulationRecipe(BaseModel):
    """
    Concrete generation instruction in AAAK compressed format.

    V2 changes:
    - ``recipe`` (conversational English) replaced with ``aaak`` (bracket format)
    - ``parts`` added: dynamic parts-per-question so LAQ can have 2-4 parts
      while MCQ/VSAQ always has 1.
    - The triple (bloom × question_type × difficulty_calibration) is the unique
      combo-key the section agent looks up before generating.

    AAAK bracket format::

        [Act:<verb>][Ctx:<source/context>][Attr:<data/error>][Trk:<examiner-trap>]

    Examples::

        [Act:Rectify][Ctx:PurchBook][Err:Undercast][Trk:SameSideEntry]
        [Act:Define][Ctx:Accounting][Attr:Objectives][Trk:3MainObjs]
        [Act:Prepare][Ctx:BRS][Attr:ChequeIssued][Trk:NotYetPresented]
    """

    bloom: str = Field(description="Bloom verb this recipe targets (one of the 6 Bloom levels)")
    question_type: str = Field(description="Question type this recipe produces")
    difficulty_calibration: Literal["E", "M", "H"] = Field(
        description="Expected difficulty of questions produced by this recipe"
    )
    aaak: str = Field(
        description=(
            "Ultra-compressed AAAK recipe string. Format: "
            "[Act:...][Ctx:...][Attr:...][Trk:...]. "
            "No conversational sentences — pure bracket tokens only."
        )
    )
    parts: int = Field(
        default=1,
        ge=1,
        le=6,
        description=(
            "Parts per question this recipe produces. Dynamic by question type: "
            "MCQ/AR/VSAQ → 1, SAQ/Numerical → 1-2, LAQ → 2-4, CaseBased → 3-5."
        ),
    )
    example_seed: Optional[str] = Field(
        default=None,
        description="One representative example question this recipe would produce",
    )


class KeyConcept(BaseModel):
    """
    An atomic or composite concept within a subtopic.

    This is the **atomic unit of question-content uniqueness** (design doc §4.2):
    two questions on different key_concept_ids are NOT duplicates;
    two questions on the same key_concept_id ARE duplicates regardless of phrasing.
    """

    id: str = Field(
        description=(
            "Stable snake-case ID, prefix kc_, "
            "e.g. kc_lsa_cuboid_formula, kc_double_entry_principle"
        )
    )
    label: str = Field(description="Human-readable concept label")
    atomic: bool = Field(
        description=(
            "True if this concept cannot be meaningfully split further "
            "at this class level; False if it is a composite of two or more atomics"
        )
    )
    depends_on: List[str] = Field(
        default=[],
        description=(
            "List of key_concept_ids this concept builds upon. "
            "The planner must not ask Apply-level questions on this concept "
            "before its prerequisites have been addressed in the paper."
        ),
    )
    tags: List[str] = Field(
        default=[],
        description=(
            "Short partition-friendly labels for this concept, e.g. "
            "['errors', 'rectification', 'suspense_account']. "
            "The planner uses these tags in key_concept_partition filtering "
            "so that parallel sections never share the same concept."
        ),
    )
    supports: Supports
    modulation_recipes: List[ModulationRecipe] = Field(default=[])


class SubtopicAnalysis(BaseModel):
    """
    Full pedagogical analysis for one leaf subtopic.
    One entry per subtopic in pedagogical_analysis.yaml  (design doc §4.2).
    """

    subtopic_id: str = Field(
        description="Stable ID: st_{class}_{subject_slug}_{chapter:03d}_{topic_idx:03d}"
    )
    parent_topic_id: str = Field(
        description="Parent topic ID: tp_{class}_{subject_slug}_{chapter:03d}"
    )
    parent_chapter_id: str = Field(
        description="Parent chapter ID: ch_{class}_{subject_slug}_{chapter:03d}"
    )
    class_level: int
    subject: str
    display_name: str = Field(description="Human-readable subtopic name")
    source_pages: List[SourcePage] = Field(default=[])
    key_concepts: List[KeyConcept] = Field(default=[])
    notes_for_planner: Optional[str] = Field(
        default=None,
        description=(
            "Free-text notes for the Planner agent: max distinct question lines "
            "without repetition, adjacency recommendations, curriculum-specific caveats."
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
# ②  WORKFLOW INPUT MODEL  (produced by the enumerate step, Step 1)
# ══════════════════════════════════════════════════════════════════════════════

class SubtopicInput(BaseModel):
    """
    Input record for the per-subtopic build pipeline (E1–E6).
    Produced by `enumerate_subtopics_fn` from educationData.json.
    """

    subtopic_id: str
    parent_topic_id: str
    parent_chapter_id: str
    class_level: int
    subject: str
    display_name: str      # The cleaned topic text used as the subtopic name
    chapter_name: str      # Parent chapter name (context for agents)
    topic_text: str        # Raw topic string from educationData.json


# ══════════════════════════════════════════════════════════════════════════════
# ③  INTERMEDIATE AGENT OUTPUT MODELS  (E2 – E6, V2 pipeline)
#
#  V2 pipeline steps:
#  E1  — Data Ingestion     : fetch textbook prose + PYQs from PageIndex
#  E2  — Concept Tagger     : extract concepts AND map each PYQ to a concept
#  E3A — Counter Agent      : count question types from PYQs (pure Python, no LLM)
#  E3B — Inference Agent    : infer difficulty + reverse-engineer examiner traps (LLM)
#  E4  — Recipe Miner       : build AAAK recipes for each (bloom×qtype×difficulty)
#  E5  — Validator          : schema + constraint checks (LLM judge)
#  E6  — Assembler          : pure Python → SubtopicAnalysis
# ══════════════════════════════════════════════════════════════════════════════


# ── E2 output ─────────────────────────────────────────────────────────────────

class MappedPYQ(BaseModel):
    """One past board question mapped to a specific concept."""

    concept_id: str = Field(description="kc_... id of the concept this question tests")
    question_text: str = Field(description="The actual past question text (abbreviated)")
    question_type: str = Field(
        description="Inferred type: MCQ | AR | VSAQ | SAQ | LAQ | Numerical | CaseBased"
    )
    source: Optional[str] = Field(default=None, description="Source reference, e.g. 'CBSE 2022'")


class ConceptWithPYQs(BaseModel):
    """A key concept with its prerequisite structure and all mapped PYQs."""

    id: str = Field(description="Stable kc_... identifier")
    label: str = Field(description="2-6 word noun phrase")
    atomic: bool
    depends_on: List[str] = Field(default=[])
    tags: List[str] = Field(
        default=[],
        description="Short labels for planner partitioning, e.g. ['errors', 'rectification']",
    )
    mapped_pyqs: List[MappedPYQ] = Field(default=[])


class TaggerOutput(BaseModel):
    """Output of the E2 Concept Tagger agent."""

    concepts: List[ConceptWithPYQs] = Field(
        min_length=1,
        description="All concepts with their PYQ mappings",
    )


# ── E3A output (pure Python counter — no LLM) ─────────────────────────────────

class QTypeCountResult(BaseModel):
    """Question-type frequency count for one concept from PYQ data."""

    concept_id: str
    counts: Dict[str, int] = Field(
        description="e.g. {'MCQ': 5, 'SAQ': 2, 'LAQ': 1}. Derived purely from PYQ mapping."
    )


class CounterOutput(BaseModel):
    """Output of the E3A Counter step (pure Python, not an LLM agent)."""

    counts_per_concept: List[QTypeCountResult]


# ── E3B output (LLM inference agent) ──────────────────────────────────────────

class InferenceResult(BaseModel):
    """Pedagogical inference for one concept — difficulty + examiner trap."""

    concept_id: str
    difficulties: List[str] = Field(
        description="Empirically supportable difficulty bands: E | M | H"
    )
    inferred_traps: str = Field(
        description=(
            "The examiner's intent: what edge-case or misconception is being tested? "
            "What do students most commonly get wrong? 1-2 sentences max."
        )
    )
    forbidden_combos: List[List[str]] = Field(
        default=[],
        description="[question_type, difficulty] pairs explicitly unsupportable for this concept",
    )


class PedagogyInferenceOutput(BaseModel):
    """Output of the E3B Pedagogical Inference agent."""

    inferences: List[InferenceResult] = Field(
        min_length=1,
        description="Difficulty + trap inference for each concept",
    )


# ── E4 output ─────────────────────────────────────────────────────────────────

class RecipeDraft(BaseModel):
    """Single AAAK modulation recipe as mined by E4."""

    concept_id: str = Field(description="Must match a concept id from TaggerOutput")
    bloom: str = Field(description="Bloom verb (one of 6 Bloom levels)")
    question_type: str
    difficulty_calibration: str = Field(description="E | M | H")
    aaak: str = Field(
        description="AAAK compressed recipe: [Act:...][Ctx:...][Attr:...][Trk:...]"
    )
    parts: int = Field(
        default=1,
        ge=1,
        le=6,
        description="Dynamic parts count: 1 for MCQ/VSAQ, 2-4 for LAQ, 3-5 for CaseBased",
    )
    example_seed: Optional[str] = Field(
        default=None, description="Representative example question"
    )


class RecipeMinerOutput(BaseModel):
    """Output of the E4 Recipe Miner agent."""

    recipes: List[RecipeDraft] = Field(
        min_length=1,
        description="AAAK recipes for every valid (bloom × qtype × difficulty) combo",
    )


# ── E5 output ─────────────────────────────────────────────────────────────────

class ValidatorOutput(BaseModel):
    """Output of the E5 Validator agent."""

    valid: bool = Field(
        description=(
            "True only if all V2 checks pass: AAAK format compliance, "
            "depends_on DAG integrity, forbidden_combo absence in recipes, "
            "parts within valid range per question type, all IDs kc_-prefixed."
        )
    )
    issues: List[str] = Field(
        default=[],
        description="Specific issues found; empty when valid=True",
    )
    notes_for_planner: Optional[str] = Field(
        default=None,
        description=(
            "Summary for the Planner: N distinct question lines supported, "
            "adjacency recommendations, dependency ordering hints."
        ),
    )
