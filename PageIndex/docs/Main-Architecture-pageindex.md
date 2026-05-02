# PageIndex: Deep Analysis, Architecture, Pipelines & NCERT Integration Guide

## Executive Summary

PageIndex ([github.com/VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex)) is a **vectorless, reasoning-based RAG** framework. Instead of chunking documents and embedding them into a vector database, it builds a **hierarchical tree index** — essentially a machine-readable "Table of Contents" — and uses an LLM to *reason* its way through that tree to find relevant sections. There are **no embeddings, no vector DB, no chunking** involved anywhere in the core pipeline. The entire retrieval is driven purely by LLM reasoning over the tree structure.

***

## 1. Repository Architecture at a Glance

The repo has the following key structure:

```
PageIndex/
├── pageindex/
│   ├── __init__.py          ← Public API exports
│   ├── page_index.py        ← Core PDF pipeline (largest file, ~48K)
│   ├── page_index_md.py     ← Markdown pipeline
│   ├── utils.py             ← All shared utilities, LLM calls, parsers
│   └── config.yaml          ← Default configuration
├── run_pageindex.py         ← CLI entry point
├── cookbook/
│   ├── pageindex_RAG_simple.ipynb      ← Vectorless RAG demo
│   ├── vision_RAG_pageindex.ipynb      ← Vision-based RAG
│   ├── pageIndex_chat_quickstart.ipynb ← Chat integration
│   └── agentic_retrieval.ipynb         ← Agentic retrieval
├── tutorials/
│   ├── tree-search/         ← How to do LLM-based tree search
│   └── doc-search/
└── requirements.txt
```

The **only** dependencies required are: `openai`, `pymupdf`, `PyPDF2`, `python-dotenv`, `tiktoken`, and `pyyaml`. No vector database, no sentence-transformers, no FAISS.

***

## 2. The Two Core Pipelines

### 2.1 PDF Pipeline (`page_index.py`)

This is the primary, most complex pipeline. Its entry point is `page_index_main(doc, opt)` or the simplified wrapper `page_index(doc, **kwargs)`.

**Full call chain:**

```
page_index_main()
  └─ get_page_tokens()            → Extract all page texts + token counts
  └─ tree_parser()
       └─ check_toc()             → Detect Table of Contents pages
       └─ meta_processor()        → Core TOC-to-structure processor
            ├─ process_toc_with_page_numbers()    [Mode A]
            ├─ process_toc_no_page_numbers()       [Mode B]
            └─ process_no_toc()                    [Mode C]
       └─ verify_toc()            → Accuracy check via LLM
       └─ fix_incorrect_toc()     → Auto-correct wrong page indices
       └─ post_processing()       → list → tree conversion
       └─ process_large_node_recursively() → Recurse on large nodes
  └─ write_node_id()              → Assign sequential node IDs
  └─ add_node_text()              → Optionally attach raw page text
  └─ generate_summaries_for_structure() → Optionally add LLM summaries
```

### 2.2 Markdown Pipeline (`page_index_md.py`)

The markdown pipeline is simpler and deterministic for structure extraction:

```
md_to_tree()
  └─ extract_nodes_from_markdown()   → Parse # headings by level
  └─ extract_node_text_content()     → Assign text content to each heading
  └─ update_node_list_with_text_token_count()  [if thinning=True]
  └─ tree_thinning_for_index()       [if thinning=True] → Merge small nodes
  └─ build_tree_from_nodes()         → Level-based parent-child nesting
  └─ write_node_id()                 → Sequential IDs
  └─ generate_summaries_for_structure_md()  [if summaries=True]
```

***

## 3. Deep Dive: PDF → Node Tree (Full Flow)

This is the most important part to understand for your NCERT use case.

### Step 1 — PDF Parsing & Token Counting

```python
page_list = get_page_tokens(pdf_path, model="gpt-4o-2024-11-20", pdf_parser="PyPDF2")
```

Both `PyPDF2` and `PyMuPDF` are supported. Each page becomes a tuple `(page_text, token_count)`. For a 50-page NCERT PDF, this gives a list of 50 tuples.

**Key function:** `get_text_of_pdf_pages_with_labels()` wraps each page text in physical tags:
```
<physical_index_3>
[page 3 content here]
<physical_index_3>
```
These tags let the LLM know *which page* a piece of content comes from during downstream processing.

### Step 2 — Table of Contents Detection (`check_toc`)

The system scans the **first N pages** (default: 20, configurable via `toc_check_page_num`) and runs `toc_detector_single_page()` on each. This is an LLM call asking:

> "Is there a Table of Contents in this text? Return JSON: `{toc_detected: yes/no}`"

The function continues scanning until it finds and exhausts all TOC pages. For an NCERT textbook like `keph103.pdf` (Chapter 3: Motion in a Plane), the chapter itself has an embedded mini-TOC table listing sections 3.1–3.10 which would be detected.

**Result:** One of three modes is selected:

| Mode | Condition |
|------|-----------|
| `process_toc_with_page_numbers` | TOC found with page numbers |
| `process_toc_no_page_numbers` | TOC found but no page numbers |
| `process_no_toc` | No TOC found at all |

### Step 3 — TOC Extraction & Transformation (`toc_transformer`)

If a TOC is found, `toc_extractor()` reads the raw TOC text and `toc_transformer()` converts it to structured JSON via LLM:

```json
[
  {"structure": "3.1", "title": "Introduction", "page": 27},
  {"structure": "3.2", "title": "Scalars and Vectors", "page": 27},
  {"structure": "3.2.1", "title": "Position and Displacement Vectors", "page": 29}
]
```

The `structure` field uses a dotted numeric system (e.g., `3.2.1`) to represent hierarchy depth. If the LLM output was truncated (hit token limit), the system uses a multi-turn `continue` conversation to complete the JSON.

### Step 4 — Physical Page Index Mapping

This is the cleverness of the system. A PDF's *printed page number* (e.g., "Page 28") often differs from its *physical page index* in the file (e.g., physical page 3 if there are cover/TOC pages before it).

**`process_toc_with_page_numbers`** handles this offset:
1. Extracts `toc_with_page_number` (logical page numbers from TOC)
2. Runs `toc_index_extractor()` — asks LLM to identify which physical page each section actually *starts on* using the tagged page text
3. Calls `extract_matching_page_pairs()` + `calculate_page_offset()` to compute the **offset** between logical and physical indices
4. Applies `add_page_offset_to_toc_json()` to correct all entries

For NCERT books that usually start at "Chapter 1" at physical page ~5+, this offset calculation is critical.

**`process_no_toc`** (for NCERT chapters without explicit TOC):
- Splits all pages into groups of max `max_token_num_each_node` tokens (default: 20,000 tokens)
- Calls `generate_toc_init()` on the first group — LLM extracts structure from raw text
- Calls `generate_toc_continue()` for each subsequent group — LLM *extends* the structure
- Result: a flat list of `{structure, title, physical_index}` dicts

### Step 5 — TOC Verification & Auto-Correction

The system performs quality assurance — `verify_toc()` randomly samples N nodes and runs `check_title_appearance()` for each:

> "Does this section title appear on this page? Return `{answer: yes/no}`"

- If **accuracy ≥ 60%**: calls `fix_incorrect_toc_with_retries()` to correct wrong entries (up to 3 attempts)
- If **accuracy < 60%**: falls back to the next simpler mode (e.g., from `toc_with_page_numbers` → `toc_no_page_numbers` → `process_no_toc`)

This self-healing loop makes it robust against LLM errors.

### Step 6 — Tree Construction (`post_processing` + `list_to_tree`)

The flat list of `{structure, title, physical_index}` is converted to a hierarchical tree:

```python
# Input (flat):
[
  {"structure": "3", "title": "Motion in a Plane", "physical_index": 1},
  {"structure": "3.2", "title": "Scalars and Vectors", "physical_index": 3},
  {"structure": "3.2.1", "title": "Position Vectors", "physical_index": 5}
]

# Output (tree):
{
  "title": "Motion in a Plane",
  "start_index": 1,
  "end_index": 50,
  "nodes": [
    {
      "title": "Scalars and Vectors",
      "start_index": 3,
      "end_index": 7,
      "nodes": [
        {
          "title": "Position Vectors",
          "start_index": 5,
          "end_index": 7
        }
      ]
    }
  ]
}
```

`start_index` and `end_index` are **physical page numbers** of the PDF.

### Step 7 — Large Node Recursion

If any node spans more than `max_page_num_each_node` pages (default: 10) AND has more than `max_token_num_each_node` tokens (default: 20,000), the system calls `process_large_node_recursively()` — it re-runs the full `meta_processor` on just that node's page range to discover sub-sections. This handles textbook chapters with long, dense sections.

### Step 8 — Optional Enrichments

Three optional fields can be added to every node:

| Flag | Effect | Default |
|------|--------|---------|
| `if_add_node_id=yes` | Adds `"node_id": "0001"` (zero-padded sequential) | yes |
| `if_add_node_summary=yes` | Generates LLM summary of each node's text | yes |
| `if_add_node_text=yes` | Attaches raw extracted page text to each node | no |
| `if_add_doc_description=yes` | Generates one-sentence doc-level description | no |

**Final output structure (with all flags):**

```json
{
  "doc_name": "keph103.pdf",
  "doc_description": "NCERT Physics Chapter 3 covering 2D motion...",
  "structure": [
    {
      "title": "Scalars and Vectors",
      "node_id": "0002",
      "start_index": 3,
      "end_index": 8,
      "summary": "This section introduces scalars vs. vectors, defines position/displacement vectors, explains equality of vectors...",
      "nodes": [...]
    }
  ]
}
```

***

## 4. RAG & Embeddings: Does PageIndex Use Them?

**No — PageIndex is explicitly vectorless.**

| Feature | Traditional RAG | PageIndex |
|---------|----------------|-----------|
| Chunking | ✅ Fixed-size or semantic chunks | ❌ None — uses natural document sections |
| Embeddings | ✅ Sentence/passage embeddings | ❌ None |
| Vector DB | ✅ Faiss, Pinecone, Weaviate, etc. | ❌ None |
| Retrieval method | Cosine similarity search | LLM reasoning over tree structure |
| Index type | Flat vector index | Hierarchical tree (TOC) |
| Dependencies | sentence-transformers, FAISS, etc. | OpenAI API, tiktoken only |

The retrieval phase works by passing the **entire tree structure** (without page text — just titles, node_ids, summaries) to an LLM with a prompt like:

```python
prompt = f"""
You are given a query and the tree structure of a document.
Find all nodes likely to contain the answer.

Query: {query}
Document tree: {PageIndex_Tree}

Reply: {"thinking": ..., "node_list": ["0003", "0007"]}
"""
```

The LLM returns `node_id`s. The system then reads only the **corresponding pages** from the original PDF (using `start_index`, `end_index`) and feeds that focused text to the LLM for the final answer. This is exactly analogous to how a human expert *navigates* a textbook: read TOC → jump to relevant chapter → read that section.

The cookbook `pageindex_RAG_simple.ipynb` demonstrates a full end-to-end RAG example. The `agentic_retrieval.ipynb` shows a multi-step agentic variant with MCTS-style tree search. Vision-based RAG (using page images instead of OCR text) is in `vision_RAG_pageindex.ipynb`.

***

## 5. All Available Functions — Reference Table

### `pageindex/utils.py`

| Function | Purpose |
|----------|---------|
| `count_tokens(text, model)` | Token count using tiktoken |
| `ChatGPT_API(model, prompt, ...)` | Sync OpenAI API call with 10-retry logic |
| `ChatGPT_API_with_finish_reason(...)` | Same, but returns finish reason (for detecting truncation) |
| `ChatGPT_API_async(...)` | Async OpenAI call for concurrent execution |
| `extract_json(content)` | Robustly parse JSON from LLM response |
| `get_json_content(response)` | Strip ` ```json ``` ` delimiters |
| `write_node_id(data)` | Recursively assign sequential node IDs |
| `get_nodes(structure)` | Get all nodes (without children) as flat list |
| `structure_to_list(structure)` | Full flat list including parent nodes |
| `get_leaf_nodes(structure)` | Only leaf nodes (no children) |
| `is_leaf_node(data, node_id)` | Check if a node is a leaf |
| `get_text_of_pages(pdf_path, start, end)` | Extract raw text from page range |
| `get_page_tokens(pdf_path, model, parser)` | Per-page `(text, token_count)` list |
| `get_text_of_pdf_pages_with_labels(...)` | Page text wrapped in `<physical_index_X>` tags |
| `add_node_text(node, pdf_pages)` | Attach page text to each node in-place |
| `generate_node_summary(node, model)` | LLM-based async node summary |
| `generate_summaries_for_structure(...)` | Concurrently generate all node summaries |
| `generate_doc_description(structure, model)` | One-sentence doc-level description |
| `list_to_tree(data)` | Convert flat `structure`-indexed list → nested tree |
| `post_processing(structure, end_index)` | Build tree + compute `start_index`/`end_index` |
| `format_structure(structure, order)` | Reorder dict keys in output JSON |
| `print_toc(tree)` | Pretty-print tree as indented TOC |
| `check_token_limit(structure, limit)` | Debug: find nodes exceeding token limit |
| `ConfigLoader` | YAML config loader with key validation |

### `pageindex/page_index.py`

| Function | Purpose |
|----------|---------|
| `page_index(doc, **kwargs)` | **Main public API** — simplified wrapper |
| `page_index_main(doc, opt)` | Core orchestrator for PDF processing |
| `tree_parser(page_list, opt, ...)` | Async: full pipeline from pages to tree |
| `check_toc(page_list, opt)` | Detect TOC pages and index type |
| `toc_detector_single_page(content, model)` | LLM: does this page have a TOC? |
| `toc_extractor(page_list, toc_pages, model)` | Extract raw TOC text from pages |
| `toc_transformer(toc_content, model)` | LLM: raw TOC text → structured JSON |
| `meta_processor(page_list, mode, ...)` | Dispatcher: run appropriate TOC mode |
| `process_toc_with_page_numbers(...)` | Mode A: TOC + page numbers |
| `process_toc_no_page_numbers(...)` | Mode B: TOC, no page numbers |
| `process_no_toc(page_list, ...)` | Mode C: Generate structure from scratch |
| `generate_toc_init(part, model)` | LLM: extract TOC from first text group |
| `generate_toc_continue(toc, part, model)` | LLM: extend TOC with next text group |
| `verify_toc(page_list, list_result, ...)` | Random-sample verification of indices |
| `fix_incorrect_toc(...)` | Correct wrong physical indices |
| `fix_incorrect_toc_with_retries(...)` | Retry fix loop (max 3 attempts) |
| `check_title_appearance(item, pages, ...)` | LLM: does this title appear on this page? |
| `check_title_appearance_in_start(...)` | LLM: does title START at beginning of page? |
| `process_large_node_recursively(...)` | Recurse into oversized nodes |
| `page_list_to_group_text(...)` | Split pages into token-bounded groups |
| `calculate_page_offset(pairs)` | Compute logical→physical page offset |
| `validate_and_truncate_physical_indices(...)` | Safety: remove out-of-bounds indices |

### `pageindex/page_index_md.py`

| Function | Purpose |
|----------|---------|
| `md_to_tree(md_path, ...)` | **Main public API** for Markdown |
| `extract_nodes_from_markdown(content)` | Parse `#` headings from markdown |
| `extract_node_text_content(node_list, lines)` | Assign text spans to each heading |
| `update_node_list_with_text_token_count(...)` | Count tokens per node (for thinning) |
| `tree_thinning_for_index(node_list, min_token)` | Merge small nodes into parents |
| `build_tree_from_nodes(node_list)` | Stack-based level-hierarchy builder |
| `generate_summaries_for_structure_md(...)` | Async: summarize all MD nodes |
| `clean_tree_for_output(tree_nodes)` | Strip internal fields for final output |

***

## 6. Configuration Parameters

All defaults live in `pageindex/config.yaml`:

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `model` | `gpt-4o-2024-11-20` | OpenAI model for all LLM calls |
| `toc_check_page_num` | 20 | Max pages to scan for TOC |
| `max_page_num_each_node` | 10 | Trigger recursion if node > N pages |
| `max_token_num_each_node` | 20000 | Trigger recursion if node > N tokens |
| `if_add_node_id` | `yes` | Add sequential node IDs |
| `if_add_node_summary` | `yes` | Generate LLM summaries |
| `if_add_doc_description` | `no` | Generate doc-level description |
| `if_add_node_text` | `no` | Attach raw page text to nodes |

***

## 7. Setting Up PageIndex Locally

### Installation

```bash
git clone https://github.com/VectifyAI/PageIndex.git
cd PageIndex
pip install -r requirements.txt
```

Requirements:
```
openai==1.101.0
pymupdf==1.26.4
PyPDF2==3.0.1
python-dotenv==1.1.0
tiktoken==0.11.0
pyyaml==6.0.2
```

### Environment Setup

Create a `.env` file in the project root:

```bash
CHATGPT_API_KEY=sk-your-openai-key-here
```

Note: The code reads `CHATGPT_API_KEY` from environment (not `OPENAI_API_KEY`).

### CLI Usage for a PDF

```bash
python run_pageindex.py \
  --pdf_path keph103.pdf \
  --model gpt-4o-2024-11-20 \
  --if-add-node-summary yes \
  --if-add-node-id yes \
  --max-pages-per-node 10 \
  --max-tokens-per-node 20000
```

Output is saved to `./results/keph103_structure.json`.

***

## 8. Implementing PageIndex for NCERT Textbook Operations

The attached NCERT PDF (`keph103.pdf`) is **Chapter 3: Motion in a Plane** from the Class 11 Physics textbook. It has a visible mini-TOC table listing sections 3.1 through 3.10 (Introduction, Scalars and Vectors, Vector operations, Projectile motion, Uniform circular motion, etc.). This makes it ideal for PageIndex.

### 8.1 Programmatic Usage in Your Codebase

```python
import os
from pageindex import page_index, config
from pageindex.utils import (
    get_nodes, get_leaf_nodes, structure_to_list,
    get_page_tokens, get_text_of_pdf_pages, print_toc
)

os.environ["CHATGPT_API_KEY"] = "your-key"  # or use .env

# Build the PageIndex tree
result = page_index(
    doc="keph103.pdf",
    model="gpt-4o-2024-11-20",
    toc_check_page_num=20,
    max_page_num_each_node=10,
    max_token_num_each_node=20000,
    if_add_node_id="yes",
    if_add_node_summary="yes",
    if_add_doc_description="yes",
    if_add_node_text="no"   # Keep False to save tokens; retrieve on-demand
)

# result structure:
# {
#   "doc_name": "keph103.pdf",
#   "doc_description": "NCERT Physics textbook chapter 3...",
#   "structure": [ { "title": ..., "node_id": ..., ... } ]
# }

print_toc(result["structure"])  # Pretty-print the chapter outline
```

### 8.2 Building a QA/RAG System for NCERT Content

After building the tree, implement reasoning-based retrieval:

```python
import json
from pageindex.utils import get_page_tokens, get_text_of_pdf_pages, ChatGPT_API

pdf_path = "keph103.pdf"
tree = result["structure"]
page_list = get_page_tokens(pdf_path)

def ncert_qa(query: str, tree: list, page_list: list, model="gpt-4o-2024-11-20"):
    # Step 1: Tree Search — LLM selects relevant node_ids
    search_prompt = f"""
    You are a NCERT Physics expert. Given a student's question, identify the 
    document sections most likely to contain the answer.

    Question: {query}
    Document structure: {json.dumps(tree, indent=2)}

    Reply in JSON:
    {{
      "thinking": "<which sections cover this topic and why>",
      "node_list": ["0003", "0005"]
    }}
    """
    search_response = ChatGPT_API(model, search_prompt)
    selected_nodes_json = json.loads(search_response)
    node_ids = selected_nodes_json["node_list"]
    
    # Step 2: Retrieve page text for selected nodes
    def find_node_by_id(tree, node_id):
        for node in tree:
            if node.get("node_id") == node_id:
                return node
            if node.get("nodes"):
                found = find_node_by_id(node["nodes"], node_id)
                if found:
                    return found
        return None

    context = ""
    for nid in node_ids:
        node = find_node_by_id(tree, nid)
        if node:
            text = get_text_of_pdf_pages(
                page_list, node["start_index"], node["end_index"]
            )
            context += f"\n\n### {node['title']}\n{text}"
    
    # Step 3: Answer generation
    answer_prompt = f"""
    You are a NCERT Physics tutor. Answer the following student question using 
    ONLY the provided textbook content.

    Question: {query}
    
    Relevant textbook content:
    {context}
    
    Provide a clear, complete answer with relevant formulas and examples.
    """
    return ChatGPT_API(model, answer_prompt)

# Example:
answer = ncert_qa(
    "What is the difference between a scalar and a vector? Give examples.",
    tree, page_list
)
```

### 8.3 Building a Multi-Chapter NCERT System

For processing an entire NCERT textbook (multiple chapters), batch-process each chapter PDF and merge trees:

```python
import os, json
from pageindex import page_index

chapters = {
    "ch1": "keph101.pdf",
    "ch2": "keph102.pdf",
    "ch3": "keph103.pdf",
    # ...
}

all_trees = {}
for ch_name, pdf_path in chapters.items():
    if os.path.exists(pdf_path):
        result = page_index(
            doc=pdf_path,
            if_add_node_summary="yes",
            if_add_node_id="yes",
        )
        all_trees[ch_name] = result
        # Cache to disk
        with open(f"results/{ch_name}_tree.json", "w") as f:
            json.dump(result, f, indent=2)
```

### 8.4 Integration with Your Student Assessment Pipeline

Since you're building student recommendation and assessment systems at Assessli, PageIndex can be integrated as the **document intelligence layer**:

```python
# Mapping concept → relevant NCERT sections
def get_concept_nodes(concept: str, chapter_tree: dict, model="gpt-4o"):
    """Find all NCERT nodes relevant to a concept (e.g., 'projectile motion')"""
    prompt = f"""
    Find all sections in this NCERT chapter structure that cover the concept: '{concept}'
    
    Chapter: {json.dumps(chapter_tree['structure'])}
    
    Return JSON: {{"nodes": ["0003", "0007"], "relevance": "why these sections"}}
    """
    response = ChatGPT_API(model, prompt)
    return json.loads(response)

# For question generation targeting specific NCERT sections
def get_section_text(chapter_result: dict, pdf_path: str, section_title: str):
    """Retrieve raw text of a specific NCERT section by title"""
    page_list = get_page_tokens(pdf_path)
    nodes = structure_to_list(chapter_result["structure"])
    for node in nodes:
        if section_title.lower() in node["title"].lower():
            return get_text_of_pdf_pages(
                page_list, node["start_index"], node["end_index"]
            )
    return None
```

***

## 9. What PageIndex Does NOT Have (Intentionally)

| Feature | Available | Notes |
|---------|-----------|-------|
| Vector embeddings | ❌ | By design — "vectorless" |
| Semantic similarity search | ❌ | Replaced by LLM tree reasoning |
| Built-in vector DB | ❌ | No Chroma, Pinecone, Weaviate integration |
| Local LLM support | ⚠️ | Only OpenAI API — not Ollama/vLLM |
| Image/formula OCR | ⚠️ | Vision RAG cookbook uses GPT-4V separately |
| Streaming answers | ❌ | Not in current open-source release |
| Async PDF pipeline | ✅ | Full `asyncio` support in PDF pipeline |
| Concurrent summaries | ✅ | `asyncio.gather` for all summaries |

For NCERT textbooks with many math formulas and diagrams, the `vision_RAG_pageindex.ipynb` cookbook is more suitable since it works with page images instead of extracted text.

***

## 10. Expected Output for `keph103.pdf`

Based on the structure of the NCERT Chapter 3 PDF (Motion in a Plane), the generated tree would look approximately like:

```json
{
  "doc_name": "keph103.pdf",
  "doc_description": "NCERT Class 11 Physics Chapter 3 covering 2D motion, vectors, projectile motion, and uniform circular motion.",
  "structure": [
    {
      "title": "Motion in a Plane",
      "node_id": "0001",
      "start_index": 1,
      "end_index": 30,
      "summary": "Chapter 3 covering motion in 2D/3D using vectors...",
      "nodes": [
        {
          "title": "Introduction",
          "node_id": "0002",
          "start_index": 1,
          "end_index": 2,
          "summary": "Overview of 2D motion concepts..."
        },
        {
          "title": "Scalars and Vectors",
          "node_id": "0003",
          "start_index": 2,
          "end_index": 8,
          "summary": "Defines scalars vs vectors, position vectors...",
          "nodes": [
            {
              "title": "Position and Displacement Vectors",
              "node_id": "0004",
              "start_index": 3,
              "end_index": 5
            },
            {
              "title": "Equality of Vectors",
              "node_id": "0005",
              "start_index": 5,
              "end_index": 6
            }
          ]
        },
        { "title": "Projectile Motion", "node_id": "0009", "start_index": 16, "end_index": 22 },
        { "title": "Uniform Circular Motion", "node_id": "0010", "start_index": 22, "end_index": 30 }
      ]
    }
  ]
}
```

***

## 11. Cost Considerations

Every LLM call costs API tokens. For a 30-page NCERT chapter with summaries:

- TOC detection: ~5–10 calls × ~500 tokens each
- TOC transformation: ~1–3 calls × ~1,000 tokens each
- TOC verification: ~5–10 calls × ~1,000 tokens each
- Node summaries: 1 call per node × ~1,500 tokens each (if `if_add_node_summary=yes`)

Estimated total: **~50,000–100,000 tokens per chapter** with `gpt-4o`. Use `gpt-4o-mini` for cost reduction by changing the `model` parameter.

```bash
# Cost-optimized for NCERT processing
python run_pageindex.py \
  --pdf_path keph103.pdf \
  --model gpt-4o-mini \
  --if-add-node-summary no \
  --if-add-node-id yes
```