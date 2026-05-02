"""
PageIndex tool — integration with the PageIndex RAG pipeline.

Design doc reference: Section 4, Contract #2 (PageIndex tool).

Integrates the PageIndex directory (NCERT textbook tree-search RAG system)
to retrieve relevant textbook passages for any class/subject/chapter scope.

This function is intentionally NOT decorated with @tool so it can be called
directly from Python code AND passed to Agno agents via tools=[page_index_search].
Agno auto-wraps plain functions attached via `tools=[...]`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

# ── Locate the PageIndex directory and inject it into sys.path ──────────────
_PAGEINDEX_DIR = Path(__file__).parent / "PageIndex"

if str(_PAGEINDEX_DIR) not in sys.path:
    sys.path.insert(0, str(_PAGEINDEX_DIR))

# PageIndex imports — only attempted when the directory exists
_PAGEINDEX_AVAILABLE = _PAGEINDEX_DIR.is_dir()

if _PAGEINDEX_AVAILABLE:
    try:
        from pageindex.utils import get_page_tokens, get_number_of_pages, get_text_of_pdf_pages
        from shared_rag_utils import (
            DEFAULT_MODEL,
            build_node_map,
            tree_search,
            get_page_ranges_for_nodes,
            get_text_context_for_nodes,
        )
        from ncert_rag import filter_catalog, resolve_pageindex_path
    except ImportError as _e:
        logging.warning(
            f"[PageIndex] Import failed: {_e}. "
            "PageIndex search will return empty results."
        )
        _PAGEINDEX_AVAILABLE = False

_CATALOG_PATH = _PAGEINDEX_DIR / "catalog.json"


@lru_cache(maxsize=1)
def _load_catalog() -> list:
    """Load catalog.json once and cache it in memory."""
    if not _CATALOG_PATH.exists():
        logging.warning(f"[PageIndex] catalog.json not found at {_CATALOG_PATH}")
        return []
    with open(_CATALOG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _chapter_number_from_id(chapter_id: str) -> Optional[int]:
    """
    Extract chapter number from our stable ID convention.
    e.g. "ch_11_ac_001" -> 1,  "ch_11_accountancy_003" -> 3
    """
    try:
        return int(chapter_id.rsplit("_", 1)[-1])
    except (ValueError, IndexError):
        return None


def _search_one_chapter(
    entry: dict,
    query: str,
    top_k: int,
    content_kind: str,
) -> List[dict]:
    """Run tree-search on a single catalog entry, returning our chunk format."""
    tree_path = resolve_pageindex_path(entry["tree_path"])
    pdf_path = resolve_pageindex_path(entry["pdf_path"])

    if not os.path.exists(tree_path):
        logging.warning(f"[PageIndex] tree not found: {tree_path}")
        return []

    # Load cached tree
    with open(tree_path, "r", encoding="utf-8") as fh:
        tree_result = json.load(fh)

    if isinstance(tree_result, dict) and "structure" in tree_result:
        tree_structure = tree_result["structure"]
    elif isinstance(tree_result, list):
        tree_structure = tree_result
    else:
        tree_structure = tree_result

    total_pages = get_number_of_pages(pdf_path)
    node_map = build_node_map(tree_structure, total_pages)

    search_result = tree_search(query, tree_structure, DEFAULT_MODEL, entry["subject"])
    node_list = search_result.get("node_list", [])

    if not node_list:
        return []

    pdf_pages = get_page_tokens(pdf_path)

    chunks: List[dict] = []
    for node_id in node_list:
        if len(chunks) >= top_k:
            break
        if node_id not in node_map:
            continue
        info = node_map[node_id]
        s, e = info["start_index"], info["end_index"]
        title = info["node"].get("title", "Untitled")

        text = get_text_of_pdf_pages(pdf_pages, s, e)
        if not text.strip():
            continue

        mid_page = (s + e) // 2

        chunks.append({
            "chunk_id": f"{entry['id']}_{node_id}",
            "content": f"{title}\n{text}",
            "source": entry["id"],
            "page": mid_page,
            "content_kind": content_kind,
        })

    return chunks


def page_index_search(
    class_level: int,
    subject: str,
    chapter_ids: Optional[List[str]] = None,
    topic_ids: Optional[List[str]] = None,
    subtopic_ids: Optional[List[str]] = None,
    key_concept_ids: Optional[List[str]] = None,
    query: str = "",
    content_kind: str = "textbook_prose",
    top_k: int = 8,
) -> List[dict]:
    """
    Retrieve chunks from the PageIndex corpus.

    Pre-filtration is applied in this strict order before semantic search:
      1. class_level + subject          (always required — never broadened)
      2. content_kind                   (textbook_prose | question_bank | solved_example)
         Catalog entries without a content_kind field are treated as textbook_prose.
         Question-bank entries with chapter_number="0" are all-chapter PYQ files and
         are included regardless of the chapter_ids filter.
      3. chapter_ids                    (optional narrowing by chapter number;
         skipped for all-chapter question-bank entries)
      4. Tree-search over remaining candidates -> return top_k

    Returns
    -------
    list[dict] with keys: chunk_id, content, source, page, content_kind
    """
    if not _PAGEINDEX_AVAILABLE:
        logging.debug("[PageIndex] Not available — returning empty results")
        return []

    catalog = _load_catalog()
    if not catalog:
        return []

    # ── Step 1: filter by class + subject ────────────────────────────────────
    working = filter_catalog(catalog, class_name=str(class_level), subject=subject)

    # ── Step 2: filter by content_kind ───────────────────────────────────────
    # Legacy catalog entries without the field default to textbook_prose
    working = [
        e for e in working
        if e.get("content_kind", "textbook_prose") == content_kind
    ]

    # ── Step 3: optionally narrow to specific chapter numbers ─────────────────
    if chapter_ids:
        chapter_nums = {
            _chapter_number_from_id(cid)
            for cid in chapter_ids
            if _chapter_number_from_id(cid) is not None
        }
        if chapter_nums:
            filtered = []
            for e in working:
                ch_num_raw = e.get("chapter_number")
                # All-chapter entries (chapter_number="0") are always included
                # for question_bank so a single PYQ file covers every chapter.
                if str(ch_num_raw) == "0" and content_kind == "question_bank":
                    filtered.append(e)
                elif ch_num_raw is not None:
                    try:
                        if int(ch_num_raw) in chapter_nums:
                            filtered.append(e)
                    except (ValueError, TypeError):
                        pass
            working = filtered

    if not working:
        logging.info(
            f"[PageIndex] No catalog entries for class={class_level} "
            f"subject={subject} content_kind={content_kind} chapters={chapter_ids}"
        )
        return []

    # ── Step 4: build effective query ─────────────────────────────────────────
    if not query:
        scope_parts: List[str] = []
        for id_list in (subtopic_ids, topic_ids, key_concept_ids):
            if id_list:
                scope_parts.extend(id_list)
        query = " ".join(scope_parts) if scope_parts else subject

    # ── Step 4: tree-search each matching chapter ────────────────────────────
    results: List[dict] = []
    remaining_k = top_k

    for entry in working:
        if remaining_k <= 0:
            break
        chunks = _search_one_chapter(entry, query, remaining_k, content_kind)
        results.extend(chunks)
        remaining_k -= len(chunks)

    return results[:top_k]
