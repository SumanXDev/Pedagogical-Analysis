# Pedagogical Analysis Pipeline — System Design & Flow

## Overview

The **Pedagogical Analysis Pipeline** is an offline AI build system that reads a structured curriculum definition (`educationData.json`), runs a 6-step LLM factory per subtopic, and emits `pedagogical_analysis_<subject>_class<N>.yaml` — the **"brain"** consumed downstream by the Assessli AI question-paper generation system.

---

## 1. Repository Layout

```
Pedagogical/
├── .env                          # GEMINI_API_KEY (root)
├── educationData.json            # Curriculum definition (input)
├── models.py                     # Pydantic schema models
├── page_index.py                 # PageIndex RAG tool wrapper
├── pedagogy.py                   # Main pipeline (E0–E6)
├── pedagogical_analysis_*.yaml   # Output artefact
└── PageIndex/                    # NCERT textbook RAG system
    ├── .env                      # PageIndex API keys
    ├── catalog.json              # Index of all indexed PDFs
    ├── ncert_rag.py              # Multi-PDF RAG pipeline
    ├── shared_rag_utils.py       # tree_search, build_node_map, …
    ├── text_rag.py               # Text-based RAG answer generator
    ├── data/                     # NCERT PDF source files
    └── trees/                    # Pre-built tree-index JSON caches
```

---

## 2. Input — `educationData.json`

```json
{
  "classes": [
    {
      "class": "11",
      "subjects": [
        {
          "subject": "Accountancy",
          "chapters": [
            {
              "chapter_number": 1,
              "chapter_name": "Introduction to Accounting",
              "Topic": [
                "1.1 Meaning of Accounting",
                "1.2 Accounting as a Source of Information",
                ...
              ]
            }
          ]
        }
      ]
    }
  ]
}
```

### How `Topic[]` entries become subtopics

`educationData.json` has **no separate "subtopic" key** — the `Topic[]` array _is_ the subtopic list. Each string in `Topic[]` (e.g. `"1.1 Meaning of Accounting"`) maps 1-to-1 to one leaf subtopic in the YAML. The pipeline treats every `Topic[]` entry as the atomic unit to analyse.

The ID-generation rule inside `enumerate_subtopics()`:

```
chapter_id  = ch_{class}_{subject_slug}_{chapter_number:03d}
topic_id    = tp_{class}_{subject_slug}_{chapter_number:03d}   ← one per chapter
subtopic_id = st_{class}_{subject_slug}_{chapter_number:03d}_{topic_index:03d}
```

Because there is one `topic_id` per chapter (no intermediate "section" level), every
subtopic in the same chapter shares the same `parent_topic_id`. This matches the design
doc §4.1 which treats the YAML as **per-leaf-subtopic** — the `Topic[]` strings are
already the leaves.

**Why no finer split?**  The design doc §4.2 says "per-subtopic, not per-topic: questions
get written about subtopic-level detail."  Breaking down further (e.g. splitting `"4.7 Balancing
the Accounts"` into sub-sub-topics) is the job of **E2: Concept Spotter** — the LLM
agent that produces `key_concepts[]` from the subtopic's prose. That is the real
atomisation step:

```
Topic[] entry  →  one SubtopicAnalysis record  →  3–6 key_concepts[]
  (from JSON)          (E0 enumeration)               (E2 LLM step)
```

Every `key_concept` in the YAML is the true atomic unit of question-content uniqueness
(design doc §4.2 — "two questions on different `key_concept_id`s are NOT duplicates").

---

## 3. Schema — `models.py`

All output structures are Pydantic v2 models, enforcing the §4.2 schema from the design document.

### 3.1 ID Convention

| Level     | Pattern                                     | Example                        |
|-----------|---------------------------------------------|-------------------------------|
| Chapter   | `ch_{class}_{subject_slug}_{num:03d}`       | `ch_11_accountancy_001`       |
| Topic     | `tp_{class}_{subject_slug}_{num:03d}`       | `tp_11_accountancy_001`       |
| Subtopic  | `st_{class}_{subject_slug}_{num:03d}_{idx:03d}` | `st_11_accountancy_001_002` |
| Key concept | `kc_{concept_slug}`                       | `kc_definition_of_accounting` |

### 3.2 YAML Output Schema

```
SubtopicAnalysis
├── subtopic_id           str       Stable ID (st_...)
├── parent_topic_id       str       Parent tp_...
├── parent_chapter_id     str       Parent ch_...
├── class_level           int       e.g. 11
├── subject               str       e.g. "Accountancy"
├── display_name          str       Human-readable subtopic name
├── source_pages          []        PageIndex back-references (source + page numbers)
├── notes_for_planner     str|null  Free-text hints for the downstream Planner agent
└── key_concepts[]
    ├── id                str       kc_...
    ├── label             str       Human-readable concept name
    ├── atomic            bool      True = cannot be split further
    ├── depends_on        [str]     Prerequisite kc_... IDs (DAG)
    ├── supports
    │   ├── bloom         [str]     Bloom levels: Remember|Understand|Apply|Analyse|Evaluate|Create
    │   ├── question_types[str]     MCQ|AR|VSAQ|SAQ|LAQ|Numerical|CaseBased
    │   ├── difficulty_bands[str]   E|M|H
    │   └── forbidden_combos[[str]] [[bloom, q_type], …] pairs to never combine
    └── modulation_recipes[]
        ├── bloom                   Target Bloom level
        ├── question_type           Target question type
        ├── recipe          str     Natural-language instruction for the question generator
        ├── difficulty_calibration  E|M|H
        └── example_seed    str     Seed example question (optional)
```

---

## 4. PageIndex Integration — `page_index.py`

PageIndex is an existing NCERT textbook RAG system that indexes PDFs as hierarchical tree structures. The `page_index_search()` function bridges the pipeline to it.

### Call Signature

```python
page_index_search(
    class_level: int,          # e.g. 11
    subject: str,              # e.g. "Accountancy"
    chapter_ids: list[str],    # e.g. ["ch_11_accountancy_001"]
    subtopic_ids: list[str],   # for query construction
    query: str,                # natural-language search query
    content_kind: str,         # "textbook_prose" | "question_bank" | "solved_example"
    top_k: int,                # max chunks to return
) -> list[dict]                # [{chunk_id, content, source, page, content_kind}]
```

### Internal Flow

```
catalog.json
    │
    ▼ filter_catalog(class_name, subject)
Matching chapter entries
    │
    ▼ (optional) narrow by chapter_number parsed from chapter_id
    │
    ▼ tree_search(query, tree_structure, model, subject)   [LLM call]
Relevant node_ids
    │
    ▼ get_page_tokens(pdf_path) + get_text_of_pdf_pages(node pages)
Text chunks  →  returned as list[dict]
```

> **Current limitation**: PageIndex only has Class 11 Chemistry, Math, and Physics indexed.
> Accountancy PDFs must be added to `PageIndex/data/` and re-run with `build_catalog.py` to
> populate `source_pages` in the YAML.

---

## 5. Main Pipeline — `pedagogy.py`

### CLI

```bash
# Full run
python pedagogy.py --class_level 11 --subject Accountancy

# Reduced parallelism (fewer API rate-limit errors)
python pedagogy.py --class_level 11 --subject Accountancy --concurrency 2

# Dry run (schema validation, no LLM calls)
python pedagogy.py --class_level 11 --subject Accountancy --dry_run
```

### High-Level Flow

```
educationData.json
       │
       ▼  E0: enumerate_subtopics()
List[SubtopicInput]  (57 subtopics for Class 11 Accountancy)
       │
       ▼  ThreadPoolExecutor(max_workers=concurrency)
       │         ┌────────────────────────────────────────┐
       │         │   process_single_subtopic(subtopic)    │
       │         │                                        │
       │         │  E1 → E2 → E3 → E4 → E5 → E6          │
       │         └────────────────────────────────────────┘
       │
List[SubtopicAnalysis]
       │
       ▼  yaml.dump()
pedagogical_analysis_accountancy_class11.yaml
```

---

## 6. The 6-Step Factory (E1–E6) — Per Subtopic

### E1 — Extract Prose

**Purpose**: Retrieve raw textbook content for the subtopic from PageIndex.

```
page_index_search(class=11, subject="Accountancy", query=display_name)
    → list of text chunks from NCERT PDFs
    → concatenated as a single prose string
```

Fallback (when no PageIndex hits): uses `"Topic: {display_name}\nChapter: {chapter_name}"`.

---

### E2 — Concept Spotter *(Agno Agent + Gemini)*

**Purpose**: Identify 2–8 atomic, assessable concepts from the prose.

**Input**: subtopic display name + chapter name + prose text (truncated to 4000 chars)

**Output** (`ConceptSpotterOutput`):
```python
class ConceptDraft(BaseModel):
    id: str          # kc_...
    label: str       # 2–6 word noun phrase
    atomic: bool
    depends_on: list[str]   # within this subtopic only

class ConceptSpotterOutput(BaseModel):
    concepts: list[ConceptDraft]
```

---

### E3 — Pedagogy Analyst *(Agno Agent + Gemini)*

**Purpose**: Map each concept to Bloom taxonomy, question types, difficulty bands, and forbidden combos.

**Input**: subtopic context + JSON of all concepts from E2

**Output** (`PedagogyAnalystOutput`):
```python
class ConceptSupportAnalysis(BaseModel):
    concept_id: str
    bloom: list[str]              # subset of 6 Bloom levels
    question_types: list[str]     # subset of 7 question types
    difficulty_bands: list[str]   # subset of E, M, H
    forbidden_combos: list[list[str]]

class PedagogyAnalystOutput(BaseModel):
    analyses: list[ConceptSupportAnalysis]
```

---

### E4 — Recipe Miner *(Agno Agent + Gemini)*

**Purpose**: Generate 1–3 concrete modulation recipes per concept — the actual instructions that the downstream question-generator agent will follow.

**Input**: subtopic context + merged concept + pedagogy support data

**Output** (`RecipeMinerOutput`):
```python
class RecipeDraft(BaseModel):
    concept_id: str
    bloom: str
    question_type: str
    difficulty_calibration: Literal["E", "M", "H"]
    recipe: str                   # 2–4 sentence generation instruction
    example_seed: Optional[str]   # seed example question

class RecipeMinerOutput(BaseModel):
    recipes: list[RecipeDraft]
```

---

### E5 — Validator *(Agno Agent + Gemini)*

**Purpose**: Quality-control check — enforces four rules before assembly.

| Check | Description |
|-------|-------------|
| Coverage | Every concept has ≥ 1 recipe |
| Forbidden combos | No recipe uses a (bloom, q_type) in forbidden_combos |
| Dependency DAG | Concept dependency graph has no cycles |
| ID integrity | All concept_ids in recipes exist in the concept list |

**Output** (`ValidatorOutput`):
```python
class ValidatorOutput(BaseModel):
    valid: bool
    issues: list[str]
    notes_for_planner: Optional[str]
```

Failed validations are **logged as warnings** but do not halt the pipeline — the subtopic is still assembled and written to YAML. The `notes_for_planner` field carries the issues forward.

---

### E6 — Assembler *(Pure Python)*

**Purpose**: Stitch E2–E5 outputs into the final `SubtopicAnalysis` Pydantic model.

```python
SubtopicAnalysis(
    subtopic_id, parent_topic_id, parent_chapter_id,
    class_level, subject, display_name,
    source_pages  ← from E1 PageIndex chunks (source + page)
    key_concepts  ← E2 concepts + E3 supports + E4 recipes
    notes_for_planner  ← from E5 validator
)
```

No LLM call. Pure data merging via lookup dictionaries.

---

## 7. Parallelism & Rate Limiting

```
ThreadPoolExecutor(max_workers=concurrency)
   ├── Default: 8 parallel subtopics
   └── Recommended for single API key: --concurrency 2
```

Each subtopic makes **4 LLM calls** (E2, E3, E4, E5). At concurrency=2: up to 8 simultaneous Gemini API calls.

The PageIndex system has its own internal key rotation (`_GeminiKeyManager`) using keys in `PageIndex/.env`.

---

## 8. Output YAML Review (Class 11 Accountancy)

### Statistics

| Metric | Value |
|--------|-------|
| Total subtopics in curriculum | 57 |
| Successfully processed | 57 |
| Chapters covered | 1–7 + BRS chapter |
| Key concepts generated | ~200+ |
| Recipes generated | ~200+ |
| Source pages populated | 0 (Accountancy PDFs not yet indexed) |

### Compliance with Design Schema

| Check | Status | Notes |
|-------|--------|-------|
| Correct ID conventions (ch_/tp_/st_/kc_) | ✅ Pass | All IDs follow the slug pattern |
| All subtopics have `key_concepts` | ✅ Pass | 3–6 per subtopic |
| All concepts have `supports` block | ✅ Pass | bloom, question_types, difficulty_bands, forbidden_combos present |
| All concepts have ≥ 1 `modulation_recipe` | ⚠️ 1 exception | `kc_credit_total_calculation` (§4.7) has empty recipes |
| Bloom levels are valid enum values | ⚠️ 1 violation | `kc_historical_cost_principle` (§2.2): LLM wrote `bloom: Numerical` (should be a Bloom level) |
| Dependency graph is a valid DAG | ✅ Pass | No cycles detected |
| `notes_for_planner` present | ✅ Most | ~3 subtopics missing (partial LLM output) |
| `source_pages` populated | ⚠️ Empty | Accountancy PDFs not in PageIndex — expected |

### Known Gaps & Next Steps

1. **Index Accountancy PDFs** — Add NCERT Class 11 Accountancy PDFs to `PageIndex/data/Class 11/Accountancy/` and run `build_catalog.py` to populate `source_pages`.

2. **Fix `bloom: Numerical` error** — In `st_11_accountancy_002_002`, concept `kc_historical_cost_principle` has an invalid Bloom level. Re-run that subtopic or add post-processing validation.

3. **Missing recipe** — `kc_credit_total_calculation` in `st_11_accountancy_004_007` has no modulation_recipes. The E5 validator flagged this.

4. **Incomplete `supports.bloom` lists** — A handful of concepts have an empty `bloom:` list under `supports`. These are partial LLM outputs. Addressed by re-running with a better E3 prompt or adding retry logic.

---

## 9. Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        OFFLINE BUILD PHASE                           │
│                                                                       │
│  educationData.json                                                   │
│         │                                                             │
│         ▼                                                             │
│   E0: enumerate_subtopics()  ─────────────────────────────────────┐  │
│         │                                                          │  │
│         │  [for each subtopic — parallel via ThreadPoolExecutor]   │  │
│         ▼                                                          │  │
│   E1: page_index_search()                                          │  │
│         │    └─ PageIndex/catalog.json                             │  │
│         │         └─ tree_search() [Gemini]                        │  │
│         │              └─ get_page_tokens() [PDF]                  │  │
│         │                   → prose text                           │  │
│         ▼                                                          │  │
│   E2: Concept Spotter Agent [Gemini]                               │  │
│         │    → ConceptSpotterOutput (kc_* ids, labels, DAG)        │  │
│         ▼                                                          │  │
│   E3: Pedagogy Analyst Agent [Gemini]                              │  │
│         │    → PedagogyAnalystOutput (Bloom, q-types, difficulty)  │  │
│         ▼                                                          │  │
│   E4: Recipe Miner Agent [Gemini]                                  │  │
│         │    → RecipeMinerOutput (recipes with instructions)       │  │
│         ▼                                                          │  │
│   E5: Validator Agent [Gemini]                                     │  │
│         │    → ValidatorOutput (valid?, issues, notes)             │  │
│         ▼                                                          │  │
│   E6: Assembler [Pure Python]                                      │  │
│         │    → SubtopicAnalysis (complete Pydantic model)          │  │
│         └──────────────────────────────────────────────────────────┘  │
│                                                                       │
│         ▼                                                             │
│   yaml.dump() → pedagogical_analysis_accountancy_class11.yaml        │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘

                              ▼  (consumed by)

┌─────────────────────────────────────────────────────────────────────┐
│                     ONLINE QUESTION GENERATION                       │
│                                                                       │
│  pedagogical_analysis.yaml                                           │
│         │                                                             │
│         ▼                                                             │
│   Planner Agent  ──reads──► key_concepts + supports + forbidden_combos│
│         │                   notes_for_planner                        │
│         ▼                                                             │
│   Section Agents ──follow──► modulation_recipes (recipe text)        │
│         │                                                             │
│         ▼                                                             │
│   Question Paper (PDF/DOCX)                                           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 10. Model

| Component | Model |
|-----------|-------|
| E2 Concept Spotter | `gemini-3.1-flash-lite-preview` |
| E3 Pedagogy Analyst | `gemini-3.1-flash-lite-preview` |
| E4 Recipe Miner | `gemini-3.1-flash-lite-preview` |
| E5 Validator | `gemini-3.1-flash-lite-preview` |
| PageIndex tree_search | `gemini-3.1-flash-lite-preview` |
| PageIndex chapter selection | `gemini-3.1-flash-lite-preview` |

All LLM calls use structured output (`output_schema=<PydanticModel>`) via the Agno framework with the Google GenAI SDK.
