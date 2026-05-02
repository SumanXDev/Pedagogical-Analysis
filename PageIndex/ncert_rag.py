"""
ncert_rag.py
Multi-PDF NCERT RAG query engine.

Three-level pipeline:
  Level 1: Chapter selection — LLM picks chapter(s) from catalog descriptions
  Level 2: Tree search — within selected chapter(s)
  Level 3: Answer generation — text or vision mode

Usage:
  python ncert_rag.py "What is Ohm's Law?"
  python ncert_rag.py "What is Ohm's Law?" --class 12 --subject Physics
  python ncert_rag.py "Explain parallelogram law" --mode vision
  python ncert_rag.py "What is photosynthesis?" --save results/q1.json
"""

import os
import sys
import json
import argparse
import logging

# Ensure .env is loaded before any genai imports
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from pageindex.utils import (
    ChatGPT_API,
    extract_json,
    get_page_tokens,
    get_number_of_pages,
    get_tier_info,
)
from shared_rag_utils import (
    DEFAULT_MODEL,
    build_tree,
    build_node_map,
    tree_search,
    get_text_context_for_nodes,
    get_page_ranges_for_nodes,
)
from text_rag import generate_text_answer

CATALOG_PATH = "catalog.json"

# Directory containing this file = PageIndex project root (trees/, data/, catalog.json)
_PAGEINDEX_ROOT = os.path.dirname(os.path.abspath(__file__))


def resolve_pageindex_path(path: str) -> str:
    """Turn catalog-relative paths (trees\\..., data\\...) into absolute paths.

    When EduBot runs uvicorn from `backend/`, relative paths would wrongly resolve
    against the CWD instead of the PageIndex folder — Level 2 then reports
    'Tree not found' even though the file exists under PageIndex/trees/.
    """
    if not path:
        return path
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(_PAGEINDEX_ROOT, path))


# ── Catalog Loading ───────────────────────────────────────────────────────────

def load_catalog(catalog_path=CATALOG_PATH):
    """Load catalog.json."""
    if not os.path.exists(catalog_path):
        raise FileNotFoundError(
            f"Catalog not found at '{catalog_path}'. "
            f"Run 'python build_catalog.py' first to index your PDFs."
        )
    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    if not catalog:
        raise ValueError("Catalog is empty. Add PDFs to data/ and run build_catalog.py.")
    return catalog


def filter_catalog(catalog, class_name=None, subject=None):
    """Optional hard pre-filter by class and/or subject.

    subject can be a single string or a list of strings.
    When a list is passed, uses prefix matching so that e.g.
    "Social Science" matches "Social Science_Economics".
    """
    filtered = catalog
    if class_name:
        filtered = [e for e in filtered if e["class_name"] == str(class_name)]
    if subject:
        if isinstance(subject, list):
            subject_set = {s.lower() for s in subject}
            filtered = [e for e in filtered
                        if any(e["subject"].lower().startswith(s)
                               for s in subject_set)]
        else:
            filtered = [e for e in filtered
                        if e["subject"].lower() == subject.lower()]
    return filtered


# ── Level 1: Chapter Selection ────────────────────────────────────────────────

def select_chapters(query, catalog, model=None, max_chapters=3):
    """
    LLM selects the most relevant chapter(s) from the catalog descriptions.

    Parameters
    ----------
    query        : student's question
    catalog      : list of catalog entries (each with id, description, etc.)
    model        : Gemini model name
    max_chapters : max chapters to select

    Returns
    -------
    dict : {"thinking": str, "selected_ids": [str]}
    """
    model = model or DEFAULT_MODEL

    # Build compact catalog for the prompt (only id, class, subject, chapter info, description)
    catalog_compact = []
    for entry in catalog:
        compact = {
            "id": entry["id"],
            "class": entry["class_name"],
            "subject": entry["subject"],
            "chapter_title": entry["chapter_title"],
            "description": entry["description"],
        }
        if entry.get("chapter_number"):
            compact["chapter_number"] = entry["chapter_number"]
        if entry.get("education_data_topics"):
            compact["topics"] = entry["education_data_topics"]
        catalog_compact.append(compact)

    catalog_json = json.dumps(catalog_compact, indent=2)

    prompt = f"""You are an expert NCERT textbook navigator. A student has asked a question,
and you must identify which textbook chapter(s) are most likely to contain the answer.

Rules:
1. Select 1 to {max_chapters} chapters maximum.
2. Prefer the single most relevant chapter. Only select multiple if the question
   clearly spans topics from different chapters.
3. If the question mentions a specific class or subject, prioritize those.

Student's question: {query}

Chapter catalog:
{catalog_json}

Reply in this exact JSON format:
{{
    "thinking": "<your reasoning about which chapter(s) are relevant>",
    "selected_ids": ["id1", "id2"]
}}
Return only the JSON. No other text."""

    response = ChatGPT_API(model, prompt)
    result = extract_json(response)

    if "selected_ids" not in result or not isinstance(result.get("selected_ids"), list):
        logging.warning(f"[ChapterSelect] Invalid response: {result}")
        result["selected_ids"] = []

    return result


# ── Level 2: Tree Search Within Chapter ───────────────────────────────────────

def search_within_chapter(query, chapter_entry, model=None, subject=None):
    """
    Load a chapter's tree and run tree_search.

    Returns
    -------
    dict : {"tree_structure", "node_map", "search_result", "total_pages"}
    """
    model = model or DEFAULT_MODEL
    tree_path = resolve_pageindex_path(chapter_entry["tree_path"])
    pdf_path = resolve_pageindex_path(chapter_entry["pdf_path"])
    subject = subject or chapter_entry["subject"]

    # Load cached tree
    if not os.path.exists(tree_path):
        raise FileNotFoundError(
            f"Tree not found at '{tree_path}'. Run build_catalog.py first."
        )

    with open(tree_path, "r", encoding="utf-8") as f:
        tree_result = json.load(f)

    # Extract structure
    if isinstance(tree_result, dict) and "structure" in tree_result:
        tree_structure = tree_result["structure"]
    elif isinstance(tree_result, list):
        tree_structure = tree_result
    else:
        tree_structure = tree_result

    # Build node map
    total_pages = get_number_of_pages(pdf_path)
    node_map = build_node_map(tree_structure, total_pages)

    # Run tree search
    search_result = tree_search(query, tree_structure, model, subject)

    return {
        "tree_structure": tree_structure,
        "node_map": node_map,
        "search_result": search_result,
        "total_pages": total_pages,
    }


# ── Full Pipelines ───────────────────────────────────────────────────────────

def ncert_text_rag(query, catalog, model=None, max_chapters=3,
                   class_name=None, subject=None, verbose=True):
    """
    Full text-mode RAG pipeline across multiple PDFs.

    Level 1: Select chapter(s) → Level 2: Tree search → Level 3: Text answer
    """
    model = model or DEFAULT_MODEL

    # Pre-filter catalog if class/subject specified
    working_catalog = filter_catalog(catalog, class_name, subject)
    if not working_catalog:
        return {"query": query, "error": "No chapters match the given filters."}

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  NCERT Text RAG — {len(working_catalog)} chapters in scope")
        print(f"{'=' * 60}")

    # Level 1: Chapter selection
    if len(working_catalog) == 1:
        # Only one chapter — skip LLM call
        selected_ids = [working_catalog[0]["id"]]
        thinking = "Only one chapter in catalog, selecting it directly."
        if verbose:
            print(f"\n[Level 1] Single chapter — skipping selection")
    else:
        if verbose:
            print(f"\n[Level 1] Selecting chapter(s) from {len(working_catalog)} options...")
        selection = select_chapters(query, working_catalog, model, max_chapters)
        selected_ids = selection.get("selected_ids", [])
        thinking = selection.get("thinking", "")

        # Hard-enforce max_chapters — the LLM may ignore the prompt limit
        if len(selected_ids) > max_chapters:
            if verbose:
                print(f"[Level 1] ⚠ LLM returned {len(selected_ids)} chapters (limit={max_chapters}). Truncating.")
            selected_ids = selected_ids[:max_chapters]

        if verbose:
            print(f"[Level 1] Reasoning: {thinking[:200]}...")
            print(f"[Level 1] Selected: {selected_ids}")

    if not selected_ids:
        return {"query": query, "error": "No chapters selected by the model."}

    # Build lookup
    catalog_lookup = {e["id"]: e for e in working_catalog}

    # Level 2 + 3: For each selected chapter, search and collect context
    all_retrieved_nodes = []
    all_context_parts = []

    for chapter_id in selected_ids:
        if chapter_id not in catalog_lookup:
            logging.warning(f"[NCERT] Selected id '{chapter_id}' not in catalog, skipping")
            continue

        chapter = catalog_lookup[chapter_id]
        if verbose:
            print(f"\n[Level 2] Searching: {chapter['chapter_title']} ({chapter_id})")

        try:
            result = search_within_chapter(query, chapter, model, subject)
        except FileNotFoundError as e:
            logging.warning(f"[NCERT] {e}")
            continue

        node_list = result["search_result"].get("node_list", [])
        node_map = result["node_map"]

        if verbose:
            print(f"[Level 2] Nodes: {node_list}")

        # Collect retrieved node info
        for nid in node_list:
            if nid in node_map:
                info = node_map[nid]
                all_retrieved_nodes.append({
                    "chapter_id": chapter_id,
                    "chapter_title": chapter["chapter_title"],
                    "node_id": nid,
                    "title": info["node"].get("title", "?"),
                    "start_page": info["start_index"],
                    "end_page": info["end_index"],
                })

        # Get text context (resolve PDF path — same CWD issue as tree_path)
        pdf_pages = get_page_tokens(resolve_pageindex_path(chapter["pdf_path"]))
        context = get_text_context_for_nodes(node_list, node_map, pdf_pages)
        if context.strip():
            header = f"## From: {chapter['chapter_title']} (Class {chapter['class_name']} {chapter['subject']})\n"
            all_context_parts.append(header + context)

    combined_context = "\n\n".join(all_context_parts)

    # Level 3: Generate answer
    if verbose:
        print(f"\n[Level 3] Generating answer ({len(combined_context)} chars of context)...")

    subject_str = subject or "NCERT"
    answer = generate_text_answer(query, combined_context, model, subject_str)

    if verbose:
        print(f"\n[Answer]\n{answer}")

    return {
        "query": query,
        "mode": "text",
        "chapter_selection_thinking": thinking,
        "selected_chapters": selected_ids,
        "retrieved_nodes": all_retrieved_nodes,
        "answer": answer,
    }


def ncert_vision_rag(query, catalog, model=None, max_chapters=3,
                     class_name=None, subject=None, verbose=True):
    """
    Full vision-mode RAG pipeline across multiple PDFs.

    Level 1: Select chapter(s) → Level 2: Tree search → Level 3: VLM answer
    """
    model = model or DEFAULT_MODEL

    # Lazy imports — vision deps (PIL) may not be installed for text-only usage
    from vision_rag import generate_visual_answer, get_page_images_for_nodes
    from pdf_image_extractor import extract_pdf_page_images, load_existing_images

    # Pre-filter
    working_catalog = filter_catalog(catalog, class_name, subject)
    if not working_catalog:
        return {"query": query, "error": "No chapters match the given filters."}

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  NCERT Vision RAG — {len(working_catalog)} chapters in scope")
        print(f"{'=' * 60}")

    # Level 1: Chapter selection
    if len(working_catalog) == 1:
        selected_ids = [working_catalog[0]["id"]]
        thinking = "Only one chapter in catalog, selecting it directly."
        if verbose:
            print(f"\n[Level 1] Single chapter — skipping selection")
    else:
        if verbose:
            print(f"\n[Level 1] Selecting chapter(s) from {len(working_catalog)} options...")
        selection = select_chapters(query, working_catalog, model, max_chapters)
        selected_ids = selection.get("selected_ids", [])
        thinking = selection.get("thinking", "")

        # Hard-enforce max_chapters — the LLM may ignore the prompt limit
        if len(selected_ids) > max_chapters:
            if verbose:
                print(f"[Level 1] ⚠ LLM returned {len(selected_ids)} chapters (limit={max_chapters}). Truncating.")
            selected_ids = selected_ids[:max_chapters]

        if verbose:
            print(f"[Level 1] Reasoning: {thinking[:200]}...")
            print(f"[Level 1] Selected: {selected_ids}")

    if not selected_ids:
        return {"query": query, "error": "No chapters selected by the model."}

    catalog_lookup = {e["id"]: e for e in working_catalog}

    # Level 2: Search and collect page images
    all_retrieved_nodes = []
    all_image_paths = []
    all_retrieved_pages = []

    for chapter_id in selected_ids:
        if chapter_id not in catalog_lookup:
            logging.warning(f"[NCERT] Selected id '{chapter_id}' not in catalog, skipping")
            continue

        chapter = catalog_lookup[chapter_id]
        if verbose:
            print(f"\n[Level 2] Searching: {chapter['chapter_title']} ({chapter_id})")

        try:
            result = search_within_chapter(query, chapter, model, subject)
        except FileNotFoundError as e:
            logging.warning(f"[NCERT] {e}")
            continue

        node_list = result["search_result"].get("node_list", [])
        node_map = result["node_map"]

        if verbose:
            print(f"[Level 2] Nodes: {node_list}")

        # Collect retrieved node info
        for nid in node_list:
            if nid in node_map:
                info = node_map[nid]
                all_retrieved_nodes.append({
                    "chapter_id": chapter_id,
                    "chapter_title": chapter["chapter_title"],
                    "node_id": nid,
                    "title": info["node"].get("title", "?"),
                    "start_page": info["start_index"],
                    "end_page": info["end_index"],
                })

        # Load or extract page images
        image_dir = chapter.get("image_dir", "")
        image_dir_abs = resolve_pageindex_path(image_dir) if image_dir else ""
        pdf_abs = resolve_pageindex_path(chapter["pdf_path"])
        if image_dir_abs and os.path.isdir(image_dir_abs):
            page_images, _ = load_existing_images(image_dir_abs)
        else:
            if verbose:
                print(f"  Extracting page images (first time)...")
            out_dir = resolve_pageindex_path(os.path.join("images", chapter_id))
            page_images, _ = extract_pdf_page_images(
                pdf_abs,
                output_dir=out_dir,
                dpi=200,
            )

        img_paths = get_page_images_for_nodes(node_list, node_map, page_images, verbose=verbose)
        all_image_paths.extend(img_paths)

        retrieved_pages = get_page_ranges_for_nodes(node_list, node_map)
        all_retrieved_pages.extend(retrieved_pages)

    # Level 3: Visual answer generation
    if verbose:
        print(f"\n[Level 3] Sending {len(all_image_paths)} image(s) to Gemini VLM...")

    subject_str = subject or "NCERT"
    answer = generate_visual_answer(query, all_image_paths, model, subject_str)

    if verbose:
        print(f"\n[Answer]\n{answer}")

    return {
        "query": query,
        "mode": "vision",
        "chapter_selection_thinking": thinking,
        "selected_chapters": selected_ids,
        "retrieved_nodes": all_retrieved_nodes,
        "retrieved_pages": sorted(set(all_retrieved_pages)),
        "num_images_sent": len(all_image_paths),
        "answer": answer,
    }


# ── Unified Dispatcher ───────────────────────────────────────────────────────

def ncert_rag(query, catalog, mode="text", model=None, max_chapters=3,
              class_name=None, subject=None, verbose=True):
    """
    Unified entry point for multi-PDF NCERT RAG.

    Parameters
    ----------
    query        : student's question
    catalog      : loaded catalog list
    mode         : "text" or "vision"
    model        : Gemini model name
    max_chapters : max chapters to select in Level 1
    class_name   : optional class filter (e.g. "11")
    subject      : optional subject filter (e.g. "Physics")
    verbose      : print progress
    """
    if mode == "vision":
        return ncert_vision_rag(
            query, catalog, model, max_chapters,
            class_name, subject, verbose,
        )
    else:
        return ncert_text_rag(
            query, catalog, model, max_chapters,
            class_name, subject, verbose,
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NCERT Multi-PDF RAG Query Engine")
    parser.add_argument("query", help="Student's question")
    parser.add_argument("--mode", choices=["text", "vision"], default="text",
                        help="RAG mode (default: text)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name")
    parser.add_argument("--class", dest="class_name", help="Filter by class (e.g. 11)")
    parser.add_argument("--subject", help="Filter by subject (e.g. Physics)")
    parser.add_argument("--max-chapters", type=int, default=3,
                        help="Max chapters to select (default: 3)")
    parser.add_argument("--catalog", default=CATALOG_PATH, help="Catalog JSON path")
    parser.add_argument("--save", help="Save result to JSON file")
    args = parser.parse_args()

    # Tier info
    tier = get_tier_info()
    if tier["is_paid"]:
        print(f"[Tier] Paid API key (1 key) — no rate limiting")
    else:
        print(f"[Tier] Free tier ({tier['num_keys']} keys) — {tier['interval']}s/request per key")

    # Load catalog
    catalog = load_catalog(args.catalog)
    print(f"[Catalog] Loaded {len(catalog)} chapters")

    # Run query
    result = ncert_rag(
        query=args.query,
        catalog=catalog,
        mode=args.mode,
        model=args.model,
        max_chapters=args.max_chapters,
        class_name=args.class_name,
        subject=args.subject,
    )

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  Result Summary")
    print(f"{'=' * 60}")
    print(f"Query: {result['query']}")
    print(f"Mode: {result.get('mode', 'text')}")
    print(f"Selected chapters: {result.get('selected_chapters', [])}")
    print(f"\nRetrieved nodes:")
    for rn in result.get("retrieved_nodes", []):
        print(f"  [{rn['chapter_id']}] [{rn['node_id']}] {rn['title']} "
              f"(p{rn['start_page']}-p{rn['end_page']})")
    print(f"\nAnswer:\n{result.get('answer', result.get('error', 'No answer'))}")

    # Save if requested
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nResult saved to {args.save}")
