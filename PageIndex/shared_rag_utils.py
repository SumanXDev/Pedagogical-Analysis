"""
shared_rag_utils.py
Shared components used by both text_rag.py and vision_rag.py pipelines.

Provides:
  - build_tree()               : build/cache the PageIndex tree from a PDF
  - build_node_map()           : flatten tree into {node_id: {node, start, end}} lookup
  - tree_search()              : LLM-based tree search returning relevant node_ids
  - get_page_ranges_for_nodes(): convert node_ids to sorted page numbers
  - get_text_context_for_nodes(): retrieve concatenated text for retrieved nodes
"""

import os
import json
import logging

from pageindex import page_index
from pageindex.utils import (
    ChatGPT_API,
    extract_json,
    remove_fields,
    get_page_tokens,
    get_text_of_pdf_pages,
    get_number_of_pages,
)

DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"


# ── Tree Building with Disk Cache ───────────────────────────────────────────

def build_tree(pdf_path, tree_path=None, force=False, **kwargs):
    """
    Build the PageIndex tree for a PDF, or load from cache.

    Parameters
    ----------
    pdf_path  : path to the PDF file
    tree_path : JSON cache path (default: trees/<pdf_stem>_tree.json)
    force     : rebuild even if cache exists
    **kwargs  : forwarded to page_index() (model, toc_check_page_num, etc.)

    Returns
    -------
    dict with keys "doc_name" and "structure"
    """
    if tree_path is None:
        stem = os.path.splitext(os.path.basename(pdf_path))[0]
        os.makedirs("trees", exist_ok=True)
        tree_path = os.path.join("trees", f"{stem}_tree.json")

    if os.path.exists(tree_path) and not force:
        print(f"[TreeBuilder] Loading cached tree from {tree_path}")
        with open(tree_path, "r", encoding="utf-8") as f:
            return json.load(f)

    defaults = {
        "model": DEFAULT_MODEL,
        "toc_check_page_num": 20,
        "max_page_num_each_node": 10,
        "max_token_num_each_node": 20000,
        "if_add_node_id": "yes",
        "if_add_node_summary": "yes",
        "if_add_doc_description": "no",
        "if_add_node_text": "yes",
    }
    defaults.update(kwargs)

    print(f"[TreeBuilder] Building tree for: {pdf_path}")
    print(f"[TreeBuilder] Model: {defaults['model']}")

    result = page_index(doc=pdf_path, **defaults)

    with open(tree_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[TreeBuilder] Tree saved to {tree_path}")

    return result


# ── Node Map: Flatten Tree for Fast Lookup ──────────────────────────────────

def build_node_map(tree_structure, total_pages):
    """
    Flatten the nested tree into a lookup dict.

    Parameters
    ----------
    tree_structure : list — the "structure" list from build_tree()
    total_pages    : int — total physical pages in the PDF

    Returns
    -------
    dict : {node_id_str: {"node": dict, "start_index": int, "end_index": int}}
    """
    node_map = {}

    def _traverse(nodes, parent_end):
        for i, node in enumerate(nodes):
            node_id = node.get("node_id")
            start = node.get("start_index")

            if node.get("end_index"):
                end = node["end_index"]
            elif i + 1 < len(nodes):
                sibling_start = nodes[i + 1].get("start_index")
                end = (sibling_start - 1) if sibling_start else parent_end
            else:
                end = parent_end

            if node_id and start:
                node_map[node_id] = {
                    "node": node,
                    "start_index": start,
                    "end_index": end,
                }

            if node.get("nodes"):
                _traverse(node["nodes"], parent_end=end)

    _traverse(tree_structure, parent_end=total_pages)
    return node_map


# ── Tree Search: LLM Selects Relevant Nodes ────────────────────────────────

def tree_search(query, tree_structure, model=None, subject=""):
    """
    Send tree structure (titles + summaries, no text) to Gemini.
    Returns the relevant node_ids via LLM reasoning.

    Parameters
    ----------
    query          : the user's question
    tree_structure : the "structure" list from the tree
    model          : Gemini model name
    subject        : domain context (e.g., "NCERT Physics")

    Returns
    -------
    dict : {"thinking": str, "node_list": ["0003", "0007", ...]}
    """
    model = model or DEFAULT_MODEL
    tree_clean = remove_fields(tree_structure, fields=["text"])
    tree_json_str = json.dumps(tree_clean, indent=2)

    subject_line = f"You are an expert in {subject}. " if subject else ""

    prompt = f"""{subject_line}You are given a question and the hierarchical tree structure of a document.

Each node contains:
- node_id: unique identifier
- title: section title
- summary: brief description of the section's content
- topics: curriculum topic(s) covered in this section (if available)
- nodes: child sections (if any)

Your task:
1. Read the question carefully.
2. Reason about which sections are most likely to contain the answer,
   considering the title, summary, and curriculum topics.
3. Select ALL node_ids that are relevant. Prefer leaf nodes when possible,
   but include parent nodes if the answer might span multiple subsections.

Question: {query}

Document tree:
{tree_json_str}

Reply in this exact JSON format:
{{
    "thinking": "<your reasoning about which sections are relevant>",
    "node_list": ["node_id_1", "node_id_2"]
}}
Return only the JSON. No other text."""

    response = ChatGPT_API(model, prompt)
    result = extract_json(response)

    if "node_list" not in result or not isinstance(result.get("node_list"), list):
        logging.warning(f"[TreeSearch] Invalid response, got: {result}")
        result["node_list"] = []

    return result


# ── Helpers: Page Ranges and Text Context ───────────────────────────────────

def get_page_ranges_for_nodes(node_ids, node_map):
    """Convert node_ids to a sorted, deduplicated list of page numbers."""
    pages = set()
    for node_id in node_ids:
        if node_id in node_map:
            info = node_map[node_id]
            for p in range(info["start_index"], info["end_index"] + 1):
                pages.add(p)
        else:
            logging.warning(f"[RAG] node_id '{node_id}' not found in node_map")
    return sorted(pages)


def get_text_context_for_nodes(node_ids, node_map, pdf_pages):
    """
    Retrieve concatenated text for the retrieved nodes.

    Parameters
    ----------
    node_ids  : list of node_id strings from tree_search()
    node_map  : output of build_node_map()
    pdf_pages : list of (text, token_count) from get_page_tokens()

    Returns
    -------
    str : concatenated text with section headers
    """
    context_parts = []
    for node_id in node_ids:
        if node_id not in node_map:
            logging.warning(f"[RAG] node_id '{node_id}' not found in node_map")
            continue
        info = node_map[node_id]
        title = info["node"].get("title", "Untitled")
        s, e = info["start_index"], info["end_index"]
        text = get_text_of_pdf_pages(pdf_pages, s, e)
        context_parts.append(f"### {title} (pages {s}-{e})\n{text}")
    return "\n\n".join(context_parts)


def print_tree_summary(tree_structure, indent=0):
    """Pretty-print the tree with node_ids and page ranges."""
    for node in tree_structure:
        prefix = "  " * indent
        nid = node.get("node_id", "????")
        title = node.get("title", "Untitled")
        si = node.get("start_index", "?")
        ei = node.get("end_index", "?")
        print(f"{prefix}[{nid}] {title}  (p{si}-p{ei})")
        if node.get("nodes"):
            print_tree_summary(node["nodes"], indent + 1)
