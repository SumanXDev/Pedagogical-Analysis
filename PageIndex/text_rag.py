"""
text_rag.py
Pipeline 1: Text-based RAG using PageIndex tree search.

Flow:
  1. Build/load tree index from PDF
  2. For each query: tree_search → retrieve page text → generate answer

Usage:
  python text_rag.py
"""

import os
import json

from pageindex.utils import (
    ChatGPT_API,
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
    print_tree_summary,
)


def generate_text_answer(query, context, model=None, subject=""):
    """
    Send query + retrieved text context to Gemini for answer generation.

    Parameters
    ----------
    query   : the user's question
    context : concatenated text from retrieved nodes
    model   : Gemini model name
    subject : domain context

    Returns
    -------
    str : the generated answer
    """
    model = model or DEFAULT_MODEL

    if not context.strip():
        return "No relevant content found for this query."

    subject_line = f"You are an expert in {subject}. " if subject else ""

    prompt = f"""{subject_line}Answer the following question using ONLY the provided document content.

Question: {query}

Relevant document content:
{context}

Provide a clear, complete answer. If the answer involves a formula or equation,
write it clearly. If the content does not contain enough information to answer
the question, say so."""

    return ChatGPT_API(model, prompt)


def text_rag_query(query, tree_structure, node_map, pdf_pages,
                   model=None, subject="", verbose=True):
    """
    End-to-end Text RAG pipeline for a single query.

    Parameters
    ----------
    query          : the user's question
    tree_structure : the "structure" list from build_tree()
    node_map       : output of build_node_map()
    pdf_pages      : list of (text, token_count) from get_page_tokens()
    model          : Gemini model name
    subject        : domain context
    verbose        : print progress

    Returns
    -------
    dict with keys: query, thinking, retrieved_nodes, answer
    """
    model = model or DEFAULT_MODEL

    # Stage 1: Tree search
    if verbose:
        print(f"\n[TextRAG] Running tree search...")
    search_result = tree_search(query, tree_structure, model, subject)
    node_list = search_result.get("node_list", [])

    if verbose:
        print(f"[TextRAG] Reasoning: {search_result.get('thinking', '')[:200]}...")
        print(f"[TextRAG] Selected nodes: {node_list}")

    # Stage 2: Retrieve text context
    context = get_text_context_for_nodes(node_list, node_map, pdf_pages)

    if verbose:
        print(f"[TextRAG] Retrieved {len(context)} chars of text context")

    # Stage 3: Generate answer
    if verbose:
        print(f"[TextRAG] Generating answer...")
    answer = generate_text_answer(query, context, model, subject)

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

    return {
        "query": query,
        "thinking": search_result.get("thinking", ""),
        "retrieved_nodes": retrieved_nodes,
        "answer": answer,
    }


# ── Standalone Runner ────────────────────────────────────────────────────────

if __name__ == "__main__":
    PDF_PATH = "tests/pdfs/keph103.pdf"
    SUBJECT = "NCERT Physics"
    MODEL = DEFAULT_MODEL

    QUERIES = [
        "What is the difference between a scalar and a vector?",
        "Explain projectile motion with the formula for range.",
        "What is uniform circular motion?",
    ]

    # Step 1: Build or load tree
    print("=" * 60)
    print("  Text RAG Pipeline")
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

    # Handle both formats: list or {"structure": list}
    if isinstance(tree_structure, dict) and "structure" in tree_structure:
        tree_structure = tree_structure["structure"]

    print("\n-- Tree Structure --")
    print_tree_summary(tree_structure)

    # Step 2: Build node map
    total_pages = get_number_of_pages(PDF_PATH)
    node_map = build_node_map(tree_structure, total_pages)
    print(f"\nBuilt node map with {len(node_map)} nodes, {total_pages} pages")

    # Step 3: Load page text
    print("Loading page text...")
    pdf_pages = get_page_tokens(PDF_PATH)

    # Step 4: Run queries
    results = []
    for query in QUERIES:
        print(f"\n{'=' * 60}")
        print(f"  Query: {query}")
        print("=" * 60)

        result = text_rag_query(
            query, tree_structure, node_map, pdf_pages,
            model=MODEL, subject=SUBJECT,
        )
        results.append(result)

        print(f"\nRetrieved nodes:")
        for rn in result["retrieved_nodes"]:
            print(f"  [{rn['node_id']}] {rn['title']} (p{rn['start_page']}-p{rn['end_page']})")
        print(f"\nAnswer:\n{result['answer']}")

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/text_rag_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to results/text_rag_results.json")
