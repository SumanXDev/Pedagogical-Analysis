# NCERT RAG System — Architecture & Operations Guide

A vectorless RAG (Retrieval-Augmented Generation) system for NCERT/CBSE textbooks.
Built on **PageIndex** — uses hierarchical tree indexing instead of vector embeddings.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Directory Structure](#directory-structure)
3. [API Tier Detection](#api-tier-detection)
4. [Pipeline 1 — Single PDF Text RAG](#pipeline-1--single-pdf-text-rag)
5. [Pipeline 2 — Single PDF Vision RAG](#pipeline-2--single-pdf-vision-rag)
6. [Pipeline 3 — Multi-PDF NCERT RAG (Text)](#pipeline-3--multi-pdf-ncert-rag-text-mode)
7. [Pipeline 4 — Multi-PDF NCERT RAG (Vision)](#pipeline-4--multi-pdf-ncert-rag-vision-mode)
8. [Catalog Builder](#catalog-builder)
9. [Shared Components](#shared-components)
10. [All Use Cases — Quick Reference](#all-use-cases--quick-reference)

---

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                       NCERT RAG System                          │
│                                                                 │
│   Student asks a question                                       │
│          │                                                      │
│          ▼                                                      │
│   ┌─────────────┐      ┌──────────────┐      ┌──────────────┐  │
│   │Single PDF?  │─Yes─▶│  text_rag.py │─────▶│  Text answer │  │
│   │             │      │vision_rag.py │      │  (formulas,  │  │
│   └──────┬──────┘      └──────────────┘      │   equations) │  │
│          │No                                  └──────────────┘  │
│          ▼                                                      │
│   ┌─────────────┐      ┌──────────────┐      ┌──────────────┐  │
│   │ ncert_rag.py│      │build_catalog │      │  Text answer │  │
│   │(multi-PDF)  │◀────▶│    .py       │─────▶│   or VLM     │  │
│   └─────────────┘      └──────────────┘      │    answer    │  │
│                                              └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

**Core design principle:** No vectors, no embeddings. The LLM reads section
titles/summaries and decides which parts of the document to retrieve — just like
a student uses a table of contents.

---

## Directory Structure

```
PageIndex/
│
├── data/                          ← Put your PDFs here (organized)
│   ├── class_11/
│   │   ├── physics/
│   │   │   ├── keph101.pdf
│   │   │   ├── keph102.pdf
│   │   │   └── keph103.pdf
│   │   ├── chemistry/
│   │   │   └── kech101.pdf
│   │   ├── maths/
│   │   └── biology/
│   └── class_12/
│       ├── physics/
│       └── chemistry/
│
├── trees/                         ← Auto-generated tree indexes (JSON cache)
│   ├── class_11_physics_keph103_tree.json
│   └── keph103_tree.json          ← (from single-PDF runs)
│
├── images/                        ← Auto-generated page images (Vision RAG)
│   └── class_11_physics_keph103/
│       ├── page_0001.jpg
│       ├── page_0002.jpg
│       └── ...
│
├── catalog.json                   ← Auto-generated master index (multi-PDF)
│
├── results/                       ← Query outputs saved here
│
├── text_rag.py                    ← Pipeline 1: Single PDF, text mode
├── vision_rag.py                  ← Pipeline 2: Single PDF, vision mode
├── ncert_rag.py                   ← Pipeline 3 & 4: Multi-PDF RAG
├── build_catalog.py               ← Catalog builder (one-time indexing)
├── shared_rag_utils.py            ← Shared: tree build, search, node map
└── pdf_image_extractor.py         ← PDF → JPEG page renderer
```

**Rule:** Only the `data/` directory needs manual setup. Everything else is auto-generated.

---

## API Tier Detection

Automatic — no configuration needed. The system counts keys in `.env`:

```
.env has 1 key   →  Paid tier   →  0.1s cooldown between requests
.env has N keys  →  Free tier   →  2.0s cooldown, rotates through all keys
```

```
┌─────────────────────────────────────────────────────────────────┐
│  .env file                                                      │
│  ─────────                                                      │
│  1 key:  GEMINI_PRO_API_KEY=...    → Paid  (fast,  no throttle) │
│  N keys: GOOGLE_API_KEY_1=...      → Free  (slow,  key rotate)  │
│          GOOGLE_API_KEY_2=...                                    │
│          ...                                                    │
└─────────────────────────────────────────────────────────────────┘
```

Free tier keys that are invalid (suspended/exhausted) are automatically
skipped and blacklisted for the session.

---

## Pipeline 1 — Single PDF Text RAG

**File:** `text_rag.py`
**Use case:** Question answering from a single PDF using extracted page text.

### Architecture

```
  PDF File
     │
     ▼
┌────────────────────────────────────────────────────────────────┐
│  SETUP  (runs once, results cached)                            │
│                                                                │
│  1. build_tree()                                               │
│     ├── Check trees/<pdf>_tree.json cache                      │
│     ├── If missing: PageIndex parses PDF, detects TOC,         │
│     │               builds hierarchical section tree           │
│     └── Saves JSON to trees/ for reuse                         │
│                                                                │
│  2. build_node_map()                                           │
│     └── Flat lookup: {node_id → {node, start_page, end_page}}  │
│                                                                │
│  3. get_page_tokens()                                          │
│     └── Extract all text from PDF, tokenize per page          │
└────────────────────────────────────────────────────────────────┘
                    │
                    ▼ (per query)
┌────────────────────────────────────────────────────────────────┐
│  QUERY PROCESSING  (3 LLM calls)                               │
│                                                                │
│  Stage 1 — tree_search()                           [1 LLM call]│
│  ├── Input:  query + tree structure (section titles/summaries) │
│  ├── LLM:    "Which sections are relevant to this question?"   │
│  └── Output: [node_id_1, node_id_2, ...]                       │
│                                                                │
│  Stage 2 — get_text_context_for_nodes()            [0 API call]│
│  ├── Input:  node_ids + node_map + page_tokens                 │
│  └── Output: concatenated text from all pages in those nodes   │
│                                                                │
│  Stage 3 — generate_text_answer()                  [1 LLM call]│
│  ├── Input:  query + retrieved text context                    │
│  ├── LLM:    reads text, generates structured answer           │
│  └── Output: answer string (with equations written in LaTeX)   │
└────────────────────────────────────────────────────────────────┘
                    │
                    ▼
           { query, thinking,
             retrieved_nodes,
             answer }
```

### How to Run

```bash
# Edit PDF_PATH and QUERIES inside text_rag.py, then:
python text_rag.py
```

```python
# Or import and call directly:
from text_rag import generate_text_answer
from shared_rag_utils import build_tree, build_node_map, tree_search, get_text_context_for_nodes
from pageindex.utils import get_page_tokens, get_number_of_pages

tree_result = build_tree("tests/pdfs/keph103.pdf", if_add_node_summary="yes")
tree_structure = tree_result["structure"]
total_pages = get_number_of_pages("tests/pdfs/keph103.pdf")
node_map = build_node_map(tree_structure, total_pages)
pdf_pages = get_page_tokens("tests/pdfs/keph103.pdf")

search = tree_search("What is projectile motion?", tree_structure, subject="Physics")
context = get_text_context_for_nodes(search["node_list"], node_map, pdf_pages)
answer = generate_text_answer("What is projectile motion?", context, subject="Physics")
```

### Output

```json
{
  "query": "What is projectile motion?",
  "thinking": "The question relates to projectile motion which is in section ...",
  "retrieved_nodes": [
    { "node_id": "0010", "title": "MOTION IN A PLANE WITH CONSTANT ACCELERATION",
      "start_page": 11, "end_page": 12 },
    { "node_id": "0011", "title": "PROJECTILE MOTION",
      "start_page": 12, "end_page": 14 }
  ],
  "answer": "Projectile motion is defined as ..."
}
```

Results auto-saved to `results/text_rag_results.json`.

---

## Pipeline 2 — Single PDF Vision RAG

**File:** `vision_rag.py`
**Use case:** Questions about diagrams, equations, or formatted tables in a single PDF.
The Gemini VLM reads actual page images — no OCR, no text extraction.

### Architecture

```
  PDF File
     │
     ▼
┌────────────────────────────────────────────────────────────────┐
│  SETUP  (runs once, results cached)                            │
│                                                                │
│  1. build_tree()          ← same as Pipeline 1                 │
│     └── Cached to trees/<pdf>_tree.json                        │
│                                                                │
│  2. extract_pdf_page_images()                                  │
│     ├── Renders each PDF page to JPEG at 200 DPI               │
│     ├── Uses PyMuPDF — preserves vector graphics, equations    │
│     ├── Saves to images/<pdf_stem>/page_NNNN.jpg               │
│     └── Cached on disk — skips re-render if files exist        │
│                                                                │
│  3. build_node_map()      ← same as Pipeline 1                 │
└────────────────────────────────────────────────────────────────┘
                    │
                    ▼ (per query)
┌────────────────────────────────────────────────────────────────┐
│  QUERY PROCESSING  (2 LLM calls)                               │
│                                                                │
│  Stage 1 — tree_search()                           [1 LLM call]│
│  └── Same as Pipeline 1 — returns node_ids                     │
│                                                                │
│  Stage 2 — get_page_images_for_nodes()             [0 API call]│
│  ├── Input:  node_ids + node_map + {page_num: jpg_path}        │
│  ├── Resolves page range for each node                         │
│  ├── Deduplicates overlapping pages                            │
│  └── Output: ordered list of JPEG paths                        │
│                                                                │
│  Stage 3 — generate_visual_answer()                [1 LLM call]│
│  ├── Input:  query + PIL Image objects                         │
│  ├── Sends: [text_prompt, image1, image2, ...]                 │
│  │   (multimodal — Gemini VLM reads images directly)           │
│  └── Output: answer — model SEES diagrams, tables, equations   │
└────────────────────────────────────────────────────────────────┘
                    │
                    ▼
           { query, thinking,
             retrieved_nodes,
             retrieved_pages,
             num_images_sent,
             answer }
```

### Key Difference from Pipeline 1

```
Pipeline 1 (Text):    PDF ──→ extracted text ──→ LLM reads text
Pipeline 2 (Vision):  PDF ──→ rendered images ──→ LLM sees images

Vision advantage: diagrams, handwritten equations, complex tables
                  are understood visually — not via text extraction
```

### How to Run

```bash
# Edit PDF_PATH and QUERIES inside vision_rag.py, then:
python vision_rag.py
```

```python
# Or import and call:
from vision_rag import vision_rag_query, generate_visual_answer
from shared_rag_utils import build_tree, build_node_map
from pdf_image_extractor import extract_pdf_page_images
from pageindex.utils import get_number_of_pages

tree_result = build_tree("tests/pdfs/keph103.pdf", if_add_node_summary="yes")
tree_structure = tree_result["structure"]
page_images, total_pages = extract_pdf_page_images("tests/pdfs/keph103.pdf", dpi=200)
node_map = build_node_map(tree_structure, total_pages)

result = vision_rag_query(
    "Explain the parallelogram law of vector addition with diagram.",
    tree_structure, node_map, page_images,
    subject="NCERT Physics"
)
```

### Output

```json
{
  "query": "Explain the parallelogram law of vector addition with diagram.",
  "thinking": "The parallelogram law is covered in the vectors section ...",
  "retrieved_nodes": [
    { "node_id": "0005", "title": "ADDITION AND SUBTRACTION OF VECTORS",
      "start_page": 4, "end_page": 6 }
  ],
  "retrieved_pages": [4, 5, 6],
  "num_images_sent": 3,
  "answer": "The parallelogram law states that if two vectors A and B ..."
}
```

Results auto-saved to `results/vision_rag_results.json`.

---

## Catalog Builder

**File:** `build_catalog.py`
**Use case:** One-time setup for multi-PDF RAG. Indexes all PDFs into `catalog.json`.

### Architecture

```
  data/ directory
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  scan_data_directory()                                         │
│  ├── Walks data/class_N/subject/*.pdf                          │
│  └── Produces: [{id, class_name, subject, pdf_path}, ...]      │
└────────────────────────────────────────────────────────────────┘
       │  for each PDF
       ▼
┌────────────────────────────────────────────────────────────────┐
│  Per-PDF Processing  (2 LLM calls per new PDF)                 │
│                                                                │
│  1. Check catalog.json — skip if already processed             │
│                                                                │
│  2. build_tree()                                               │
│     └── Builds + caches trees/class_N_subject_file_tree.json   │
│                                                                │
│  3. generate_chapter_info()                          [1 LLM call]│
│     ├── Input: tree structure (section titles + summaries)     │
│     ├── LLM infers: actual chapter title + one-line description│
│     └── Output: {"chapter_title": "...", "description": "..."}  │
│                                                                │
│  4. (Optional) extract_pdf_page_images()                       │
│     └── Pre-renders images for vision RAG (--extract-images)   │
│                                                                │
│  5. Append to catalog.json  (saved after every PDF — safe)     │
└────────────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  catalog.json                                                  │
│  [                                                             │
│    {                                                           │
│      "id":            "class_11_physics_keph103",              │
│      "class_name":    "11",                                    │
│      "subject":       "Physics",                               │
│      "chapter_title": "Motion in a Plane",                     │
│      "pdf_path":      "data/class_11/physics/keph103.pdf",     │
│      "tree_path":     "trees/class_11_physics_keph103_tree.json"│
│      "image_dir":     "images/class_11_physics_keph103",       │
│      "description":   "Covers motion in two dimensions ..."    │
│    },                                                          │
│    ...                                                         │
│  ]                                                             │
└────────────────────────────────────────────────────────────────┘
```

### How to Run

```bash
# Index all PDFs in data/
python build_catalog.py

# Index only a specific class
python build_catalog.py --only-class 11

# Index only a specific subject
python build_catalog.py --only-subject physics

# Index a specific class + subject
python build_catalog.py --only-class 11 --only-subject physics

# Also extract page images for Vision RAG
python build_catalog.py --extract-images

# Rebuild everything from scratch (ignores cache)
python build_catalog.py --force

# All options combined
python build_catalog.py --only-class 12 --only-subject chemistry --extract-images --force
```

**Incremental behavior:** Running `build_catalog.py` again after adding new PDFs
only processes the new ones. Existing entries in `catalog.json` are preserved.

---

## Pipeline 3 — Multi-PDF NCERT RAG (Text Mode)

**File:** `ncert_rag.py` → `ncert_text_rag()`
**Use case:** Answer a student question by automatically finding the right chapter
across all indexed NCERT textbooks, using text.

**Prerequisite:** Run `build_catalog.py` first.

### Architecture

```
Student question: "What is Ohm's Law?"
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  LEVEL 1 — Chapter Selection                       [1 LLM call]│
│                                                                │
│  Input:  query + compact catalog (id, class, subject,          │
│                                   chapter_title, description)  │
│                                                                │
│  LLM reads all chapter descriptions and picks the best match   │
│                                                                │
│  Output: { "thinking": "Ohm's Law is in Current Electricity.", │
│            "selected_ids": ["class_12_physics_keph214"] }      │
│                                                                │
│  Optimization: if only 1 chapter in catalog → skip this step  │
└────────────────────────────────────────────────────────────────┘
       │  for each selected chapter
       ▼
┌────────────────────────────────────────────────────────────────┐
│  LEVEL 2 — Tree Search within Chapter              [1 LLM call]│
│                                                                │
│  1. Load tree from trees/<id>_tree.json (cached, no re-build)  │
│  2. build_node_map()                                           │
│  3. tree_search()                                              │
│     └── LLM picks relevant sections within that chapter        │
│                                                                │
│  Output: node_ids → ["0005", "0006"]                           │
└────────────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  LEVEL 3 — Answer Generation                       [1 LLM call]│
│                                                                │
│  1. get_page_tokens()  → extract page text from PDF            │
│  2. get_text_context_for_nodes() → concatenate relevant text   │
│  3. generate_text_answer()                                     │
│     └── LLM reads text, produces structured answer             │
└────────────────────────────────────────────────────────────────┘
       │
       ▼
  { query, mode: "text",
    chapter_selection_thinking,
    selected_chapters,
    retrieved_nodes,        ← includes chapter_id + chapter_title
    answer }
```

### Total API Calls

| Scenario | LLM Calls | Approx Tokens |
|---|---|---|
| 1 chapter in catalog | 2 (skip Level 1) | ~10K |
| N chapters, 1 selected | 3 | ~15K |
| N chapters, 2 selected | 4 | ~20K |

### How to Run

```bash
# Search all chapters
python ncert_rag.py "What is Ohm's Law?"

# Filter to specific class
python ncert_rag.py "What is Ohm's Law?" --class 12

# Filter to specific class + subject
python ncert_rag.py "What is Ohm's Law?" --class 12 --subject Physics

# Save result to JSON
python ncert_rag.py "What is projectile motion?" --save results/q1.json

# Limit chapter selection to top 1
python ncert_rag.py "Explain Newton's laws" --max-chapters 1
```

```python
# Programmatic usage:
from ncert_rag import load_catalog, ncert_rag

catalog = load_catalog()   # loads catalog.json

result = ncert_rag(
    query="What is Ohm's Law?",
    catalog=catalog,
    mode="text",
    class_name="12",       # optional filter
    subject="Physics",     # optional filter
)
print(result["answer"])
```

---

## Pipeline 4 — Multi-PDF NCERT RAG (Vision Mode)

**File:** `ncert_rag.py` → `ncert_vision_rag()`
**Use case:** Same as Pipeline 3, but uses page images for the final answer —
better for diagram-heavy or formula-heavy questions.

**Prerequisites:**
- Run `build_catalog.py` first
- Either run `build_catalog.py --extract-images` OR let ncert_rag.py extract
  images automatically on first vision query for each chapter

### Architecture

```
Student question: "Explain the parallelogram law with diagram."
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  LEVEL 1 — Chapter Selection                       [1 LLM call]│
│  (identical to Pipeline 3)                                     │
└────────────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  LEVEL 2 — Tree Search within Chapter              [1 LLM call]│
│  (identical to Pipeline 3)                                     │
└────────────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  LEVEL 3 — Visual Answer Generation                [1 LLM call]│
│                                                                │
│  1. load_existing_images() OR extract_pdf_page_images()        │
│     └── {page_num: jpg_path} for each selected chapter         │
│                                                                │
│  2. get_page_images_for_nodes()                                │
│     └── Resolve node_ids → ordered JPEG paths                  │
│                                                                │
│  3. generate_visual_answer()                                   │
│     ├── Load JPEGs as PIL Image objects                        │
│     ├── Send: [text_prompt, PIL_image1, PIL_image2, ...]        │
│     └── Gemini VLM answers by LOOKING at the page images       │
└────────────────────────────────────────────────────────────────┘
       │
       ▼
  { query, mode: "vision",
    chapter_selection_thinking,
    selected_chapters,
    retrieved_nodes,
    retrieved_pages,
    num_images_sent,
    answer }               ← text answer, but based on visual reading
```

### Text vs Vision — When to Use Which

```
Use TEXT mode when:              Use VISION mode when:
─────────────────────            ──────────────────────────────
Factual questions                "...with diagram"
Definitions                      Questions about graphs/charts
Step-by-step derivations         Complex formatted equations
Faster (no image loading)        Tables with special formatting
Lower API cost                   Geometric proofs
                                 Chemistry structural formulas
```

### How to Run

```bash
# Vision mode query
python ncert_rag.py "Explain the parallelogram law with diagram." --mode vision

# Vision + class filter
python ncert_rag.py "Draw and explain the Bohr model." --mode vision --class 12 --subject Chemistry

# Vision + save result
python ncert_rag.py "Explain uniform circular motion." --mode vision --save results/ucm.json
```

```python
# Programmatic usage:
from ncert_rag import load_catalog, ncert_rag

catalog = load_catalog()

result = ncert_rag(
    query="Explain the parallelogram law with diagram.",
    catalog=catalog,
    mode="vision",
)
print(result["answer"])
print(f"Pages analyzed: {result['retrieved_pages']}")
```

---

## Shared Components

### `shared_rag_utils.py`

| Function | Description |
|---|---|
| `build_tree(pdf_path, tree_path, force)` | Build/load PageIndex tree. Caches JSON. |
| `build_node_map(tree_structure, total_pages)` | Flatten tree → `{node_id: {node, start_page, end_page}}` |
| `tree_search(query, tree_structure, model, subject)` | LLM picks relevant node_ids from tree |
| `get_text_context_for_nodes(node_ids, node_map, pdf_pages)` | Concatenate text for given nodes |
| `get_page_ranges_for_nodes(node_ids, node_map)` | Get sorted unique page numbers |
| `print_tree_summary(tree_structure)` | Print indented tree to console |

### `pdf_image_extractor.py`

| Function | Description |
|---|---|
| `extract_pdf_page_images(pdf_path, output_dir, dpi, force)` | Render PDF → JPEG pages. Cached on disk. |
| `load_existing_images(output_dir)` | Reload pre-extracted images dict. |

### `pageindex/utils.py` (key exports)

| Function | Description |
|---|---|
| `ChatGPT_API(model, prompt)` | Gemini API call with key rotation + retry |
| `extract_json(response)` | Parse JSON from LLM response safely |
| `get_page_tokens(pdf_path)` | Extract `[(text, token_count)]` per page |
| `get_number_of_pages(pdf_path)` | Total page count |
| `get_tier_info()` | Returns `{is_paid, num_keys, tier, interval}` |
| `create_clean_structure_for_description(structure)` | Strip heavy fields from tree for LLM prompts |

---

## All Use Cases — Quick Reference

### Setup for a new book

```bash
# 1. Place the PDF
mkdir -p data/class_11/physics
cp your_book.pdf data/class_11/physics/

# 2. Index it (builds tree + description)
python build_catalog.py

# 3. (Optional) Pre-extract images for vision RAG
python build_catalog.py --extract-images
```

### Single PDF queries

```bash
# Text RAG — edit PDF_PATH in text_rag.py then:
python text_rag.py

# Vision RAG — edit PDF_PATH in vision_rag.py then:
python vision_rag.py
```

### Multi-PDF queries

```bash
# Basic text query across all indexed books
python ncert_rag.py "What is Newton's second law?"

# Filter by class
python ncert_rag.py "What is ionic bonding?" --class 11

# Filter by subject
python ncert_rag.py "What is photosynthesis?" --subject Biology

# Filter by both
python ncert_rag.py "What is Faraday's law?" --class 12 --subject Physics

# Vision mode (better for diagrams)
python ncert_rag.py "Explain the structure of benzene." --mode vision

# Save answer to file
python ncert_rag.py "Derive equations of motion." --save results/answer.json

# Partial rebuild of catalog (new books added)
python build_catalog.py --only-class 12

# Full rebuild
python build_catalog.py --force
```

### Checking system state

```bash
# See all indexed chapters
python -c "import json; [print(e['class_name'], e['subject'], e['chapter_title']) for e in json.load(open('catalog.json'))]"

# Check tier detection
python -c "from pageindex.utils import get_tier_info; print(get_tier_info())"
```
