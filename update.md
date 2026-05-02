# System Design Spec: Pedagogical Analysis Pipeline (V2)
**Project:** Assessli AI · Adaptive Question Paper Generator
**Module:** Offline Pedagogical Build Workflow (Section 6)
**Framework:** Agno v2.x (Workflows, Agents, Parallel Execution)

## 1. Executive Summary
This document outlines the architecture for the **Offline Pedagogical Build Workflow**. This workflow acts as an automated "Knowledge Factory." It runs asynchronously across the curriculum map (`edudata.json`), analyzes Textbook Theory alongside Previous Year Questions (PYQs), and produces a highly compressed `pedagogical_analysis.yaml` (or `.md`) file. This output file acts as the immutable "Rulebook" for the Live Question Generator.

## 2. CTO Rectifications & Core Rules (The "Diff" from V1)
Based on executive review, the original theoretical design has been optimized for token-efficiency, empirical grounding, and zero-bias reasoning.

1. **PYQ-Driven Grounding:** We no longer extract concepts from theory alone. The system MUST parse actual CBSE/Board PYQs first, define `key_concept_id`s, and map the PYQs strictly to those concepts.
2. **Unbiased Separation of Analytics:** The AI must not assume a question is "Easy" just because it appears frequently. 
   * *Counting* (Quantitative) and *Difficulty Ranking* (Qualitative) must run in **two isolated parallel agents**.
3. **Removal of the "Bloom" Matrix:** Generating a recipe for every Bloom's Taxonomy level causes exponential token bloat. The schema is now strictly a **`[Question Type x Difficulty]`** matrix. (The generation model will natively infer the Bloom verb based on the QType and Difficulty).
4. **AAAK Recipe Compression:** Conversational English instructions (e.g., *"Ask the student to..."*) are banned in the final YAML. Recipes must use the ultra-compressed **AAAK (Action, Context/Asset, Attribute/Data, Knowledge/Trick)** bracket format to save runtime planner tokens.
5. **AI-Inferred Teacher Notes:** Instead of relying on locked CISCE/CBSE Examiner PDFs, the system uses a high-reasoning LLM (Gemini) to **Reverse-Engineer the Trap**. By comparing textbook rules against PYQ edge-cases, the AI infers the common student misconceptions and embeds them into the AAAK recipe.

---

## 3. Granular Step-by-Step Architecture

The workflow processes one `subtopic` at a time. Concurrency (L2 Semaphore) handles 8 subtopics in flight simultaneously to manage API rate limits.

### Step 1: Data Retrieval (The Inputs)
*   **Tool Used:** `pageIndex` (Existing Retrieval Pipeline)
*   **Action:** For a given subtopic (e.g., "Rectification of Errors"), the workflow fetches:
    1.  **Textbook Prose:** Raw theoretical paragraphs.
    2.  **Raw PYQs:** Past board questions associated with this topic.

### Step 2: Concept Extraction & Mapping (Tagger Agent)
*   **Agent Role:** Defines the atomic building blocks of the subtopic.
*   **Inputs:** `Textbook Prose` + `Raw PYQs`.
*   **Action:** 
    1. Reads the prose to identify distinct conceptual rules.
    2. Tags/maps every single fetched PYQ to the exact concept it tests.
*   **Output:** JSON array of `[{"concept_id": "...", "label": "...", "mapped_pyqs": [...]}]`

### Step 3: Unbiased Parallel Analysis (The Split)
*To prevent bias, the output from Step 2 is routed to two isolated agents running concurrently via `asyncio.gather`.*

*   **Step 3A: Counter Agent (Quantitative)**
    *   **Inputs:** `mapped_pyqs` ONLY.
    *   **Action:** Counts occurrences of Question Types (MCQ, VSAQ, SAQ, LAQ, CaseBased).
    *   **Output:** `{"MCQ": 5, "SAQ": 2, "LAQ": 0}`
    
*   **Step 3B: Pedagogical Inference Agent (Qualitative & Teacher Replacement)**
    *   **Inputs:** `Textbook Prose` + `mapped_pyqs` (Content only, no counts).
    *   **Action:** 
        1. Determines cognitive difficulty (`E`, `M`, `H`).
        2. Compares the standard theory against the PYQs to deduce the "Examiner's Trap" (e.g., *Why did the board ask this specific edge case? What do students usually get wrong here?*).
    *   **Output:** `{"difficulties": ["M", "H"], "inferred_traps": "Students forget dual impact on undercast errors."}`

### Step 4: Recipe Mining (AAAK Format)
*   **Agent Role:** The Prompt Engineer.
*   **Inputs:** Concept ID, valid `QTypes` (from 3A), valid `Difficulties` (from 3B), and `inferred_traps` (from 3B).
*   **Action:** Loops through every valid `[QType x Difficulty]` combination. Generates a telegraphic AAAK string injecting the inferred trap.
*   **Output:** `[Act:Rectify][Ctx:PurchBook][Err:Undercast][Trk:SameSideEntry]`

### Step 5: The Scribe (E6 - Pure Python)
*   **Action:** Aggregates the data and formats it into the final YAML/Markdown structure.
*   **Constraint:** NO LLM IS USED HERE. Standard Python `dict` to YAML/MD string writing.

---

## 4. Prompt Templates (Critical Logic)

### Prompt for Step 3B (Inference Agent)
```text
You are a Chief Examiner. I will provide Textbook Theory and Past Board Questions (PYQs) for a specific concept.
Task 1: Determine the inherent difficulty (E, M, H) based on the cognitive steps required in the theory.
Task 2: Reverse-engineer the examiner's intent. Looking at the PYQs, what specific exception, calculation trap, or edge-case is the examiner testing? What mistake is a student most likely to make?
Output format: JSON with keys "difficulties" (list) and "inferred_traps" (string).