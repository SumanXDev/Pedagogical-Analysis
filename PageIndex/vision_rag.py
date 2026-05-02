"""
vision_rag.py
Pipeline 2: Vision-based RAG using PageIndex tree search + Gemini VLM.

Flow:
  1. Build/load tree index from PDF (text-based, same as Pipeline 1)
  2. Extract/load PDF page images as JPEGs
  3. For each query: tree_search → retrieve page images → VLM answer

The key difference from text_rag.py: the final answer generation sends
page IMAGES to Gemini's vision model instead of extracted text. This
preserves diagrams, equations, tables, and formatting.

Usage:
  python vision_rag.py
"""

import os
import json
import logging
from PIL import Image

from google.genai import types
from pageindex.utils import (
    _generate_content_with_rotation,
    get_number_of_pages,
    get_tier_info,
)
from shared_rag_utils import (
    DEFAULT_MODEL,
    build_tree,
    build_node_map,
    tree_search,
    get_page_ranges_for_nodes,
    print_tree_summary,
)
from pdf_image_extractor import extract_pdf_page_images


def get_page_images_for_nodes(node_ids, node_map, page_images, verbose=True):
    """
    Convert node_ids to a deduplicated, ordered list of JPEG paths.

    Parameters
    ----------
    node_ids    : list of node_id strings from tree_search()
    node_map    : output of build_node_map()
    page_images : dict {page_num: image_path} from extract_pdf_page_images()
    verbose     : print retrieved page info

    Returns
    -------
    list of str : JPEG file paths in page order
    """
    image_paths = []
    seen_pages = set()

    for node_id in node_ids:
        if node_id not in node_map:
            logging.warning(f"[VisionRAG] node_id '{node_id}' not in node_map, skipping")
            continue

        info = node_map[node_id]
        s, e = info["start_index"], info["end_index"]

        for page_num in range(s, e + 1):
            if page_num not in seen_pages and page_num in page_images:
                image_paths.append(page_images[page_num])
                seen_pages.add(page_num)

        if verbose:
            title = info["node"].get("title", "?")
            print(f"[VisionRAG]   [{node_id}] '{title}'  pages {s}-{e}")

    return image_paths


def generate_visual_answer(query, image_paths, model=None, subject=""):
    """
    Send query + page images to Gemini VLM via native google-genai SDK.
    No OCR — the model reads diagrams, equations, and text directly from images.

    Parameters
    ----------
    query       : the user's question
    image_paths : list of JPEG file paths
    model       : Gemini model name
    subject     : domain context

    Returns
    -------
    str : the generated answer
    """
    model = model or DEFAULT_MODEL

    if not image_paths:
        return "No relevant pages found for this query."

    subject_line = f"You are an expert in {subject}. " if subject else ""

    prompt_text = (
        f"{subject_line}The following images are pages from a document.\n\n"
        f"Answer the question based ONLY on what you can see in these pages. "
        f"Look carefully at all diagrams, equations, graphs, tables, and formatted sections.\n\n"
        f"If the answer involves a formula or equation, write it clearly.\n\n"
        f"Question: {query}\n\n"
        f"Provide a clear, structured answer. If a diagram is relevant, describe what it shows."
    )

    # Load images as PIL objects — google-genai SDK accepts these natively
    pil_images = [Image.open(path) for path in image_paths]

    # Build multimodal contents: [text, image1, image2, ...]
    contents = [prompt_text] + pil_images

    response = _generate_content_with_rotation(
        model=model,
        contents=contents,
        generation_config=types.GenerateContentConfig(temperature=0),
    )

    return response.text


def vision_rag_query(query, tree_structure, node_map, page_images,
                     model=None, subject="", verbose=True):
    """
    End-to-end Vision RAG pipeline for a single query.

    Parameters
    ----------
    query          : the user's question
    tree_structure : the "structure" list from build_tree()
    node_map       : output of build_node_map()
    page_images    : dict {page_num: image_path} from extract_pdf_page_images()
    model          : Gemini model name
    subject        : domain context
    verbose        : print progress

    Returns
    -------
    dict with keys: query, thinking, retrieved_nodes, retrieved_pages,
                    num_images_sent, answer
    """
    model = model or DEFAULT_MODEL

    # Stage 1: Tree search (same as text RAG)
    if verbose:
        print(f"\n[VisionRAG] Running tree search...")
    search_result = tree_search(query, tree_structure, model, subject)
    node_list = search_result.get("node_list", [])

    if verbose:
        print(f"[VisionRAG] Reasoning: {search_result.get('thinking', '')[:200]}...")
        print(f"[VisionRAG] Selected nodes: {node_list}")

    # Stage 2: Get page images for retrieved nodes
    if verbose:
        print(f"\n[VisionRAG] Fetching page images for {len(node_list)} node(s)...")
    retrieved_images = get_page_images_for_nodes(
        node_list, node_map, page_images, verbose=verbose
    )

    if verbose:
        print(f"\n[VisionRAG] Sending {len(retrieved_images)} image(s) to Gemini VLM...")

    # Stage 3: Visual answer generation
    answer = generate_visual_answer(query, retrieved_images, model, subject)

    if verbose:
        print(f"\n[VisionRAG] Answer:\n{answer}")

    # Build result
    retrieved_nodes = []
    for nid in node_list:
        if nid in node_map:
            info = node_map[nid]
            retrieved_nodes.append({
                "node_id": nid,
                "title": info["node"].get("title", "?"),
                "start_page": info["start_index"],
                "end_page": info["end_index"],
            })

    retrieved_pages = get_page_ranges_for_nodes(node_list, node_map)

    return {
        "query": query,
        "thinking": search_result.get("thinking", ""),
        "retrieved_nodes": retrieved_nodes,
        "retrieved_pages": retrieved_pages,
        "num_images_sent": len(retrieved_images),
        "answer": answer,
    }


# ── Standalone Runner ────────────────────────────────────────────────────────

if __name__ == "__main__":
    PDF_PATH = "tests/pdfs/keph103.pdf"
    SUBJECT = "NCERT Physics"
    MODEL = DEFAULT_MODEL

    QUERIES = [
        "Explain the parallelogram law of vector addition with diagram."
    ]

    # Step 1: Build or load tree
    print("=" * 60)
    print("  Vision RAG Pipeline")
    print("=" * 60)

    # Tier detection
    tier = get_tier_info()
    if tier["is_paid"]:
        print(f"\n[Tier] Paid API key detected (1 key) — no rate limiting")
    else:
        print(f"\n[Tier] Free tier detected ({tier['num_keys']} keys) — rate limited at {tier['interval']}s/request per key")

    print("\nStep 1: Building tree index...")
    tree_result = build_tree(PDF_PATH, model=MODEL, if_add_node_summary="yes")
    tree_structure = tree_result if isinstance(tree_result, list) else tree_result.get("structure", tree_result)

    if isinstance(tree_structure, dict) and "structure" in tree_structure:
        tree_structure = tree_structure["structure"]

    print("\n-- Tree Structure --")
    print_tree_summary(tree_structure)

    # Step 2: Extract page images
    print("\nStep 2: Extracting page images...")
    page_images, total_pages = extract_pdf_page_images(PDF_PATH, dpi=200)

    # Step 3: Build node map
    node_map = build_node_map(tree_structure, total_pages)
    print(f"\nBuilt node map with {len(node_map)} nodes, {total_pages} pages")

    # Step 4: Run queries
    results = []
    for query in QUERIES:
        print(f"\n{'=' * 60}")
        print(f"  Query: {query}")
        print("=" * 60)

        result = vision_rag_query(
            query, tree_structure, node_map, page_images,
            model=MODEL, subject=SUBJECT,
        )
        results.append(result)

        print(f"\nRetrieved nodes:")
        for rn in result["retrieved_nodes"]:
            print(f"  [{rn['node_id']}] {rn['title']} (p{rn['start_page']}-p{rn['end_page']})")
        print(f"Pages sent as images: {sorted(result['retrieved_pages'])}")

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/vision_rag_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to results/vision_rag_results.json")
