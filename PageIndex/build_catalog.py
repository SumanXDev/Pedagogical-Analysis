"""
build_catalog.py
One-time indexing script that scans data/ directory, builds trees for each PDF,
generates chapter descriptions, and writes catalog.json for multi-PDF RAG.

Directory layout:
  data/
    Class 11/
      Physics/
        3.Motion In A Plane/
          keph103.pdf

Usage:
  python build_catalog.py                                         # Build everything
  python build_catalog.py --only-class 11 --only-subject Physics  # Partial
  python build_catalog.py --extract-images                        # Also prep vision RAG
  python build_catalog.py --force                                 # Rebuild all trees
  python build_catalog.py --education-data ../educationData.json  # With topic tagging
  python build_catalog.py --tag-topics --education-data ../e.json # Backfill topics only
"""

import os
import re
import sys
import json
import argparse
import logging
from difflib import SequenceMatcher

# Ensure .env is loaded before any genai imports
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from pageindex.utils import (
    ChatGPT_API,
    extract_json,
    remove_fields,
    create_clean_structure_for_description,
    get_tier_info,
)
from shared_rag_utils import DEFAULT_MODEL, build_tree
from pdf_image_extractor import extract_pdf_page_images

CATALOG_PATH = "catalog.json"


def _sanitize_id(text):
    """Convert a string to a lowercase underscore-separated ID."""
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _parse_chapter_folder(folder_name):
    """
    Parse chapter folder name like:
      '3.Motion In A Plane'         → ("3",   "Motion In A Plane")
      '10.Thermal Properties'       → ("10",  "Thermal Properties")
      'rs1.The Portrait of a Lady'  → ("rs1", "The Portrait of a Lady")
      'po7.Hawk Roosting'           → ("po7", "Hawk Roosting")

    Returns
    -------
    (chapter_number, chapter_title) : (str, str)
    """
    match = re.match(r"^([A-Za-z]*\d+)\s*[.\-_]\s*(.+)$", folder_name)
    if match:
        return match.group(1), match.group(2).strip()
    return "", folder_name.strip()


# ── Education Data: Loading & Fuzzy Matching ──────────────────────────────────

def load_education_data(path):
    """Load educationData.json and return the parsed dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_string(s):
    """Lowercase, strip punctuation, collapse whitespace."""
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _string_similarity(a, b):
    """Sequence-based similarity using difflib (0.0 to 1.0)."""
    return SequenceMatcher(None, _normalize_string(a), _normalize_string(b)).ratio()


def _chapter_names_score(dir_chapters_info, edu_subject):
    """
    Score how well a list of directory chapter (number, title) pairs
    match against an educationData subject's chapters.

    Uses chapter-number alignment first, then name similarity.
    Returns average best-match similarity across all dir chapters.
    """
    edu_chapters = edu_subject.get("chapters", [])
    if not edu_chapters or not dir_chapters_info:
        return 0.0

    total_sim = 0.0
    for ch_num, ch_title in dir_chapters_info:
        num_only = re.sub(r"[^0-9]", "", str(ch_num))
        best_sim = 0.0

        for ech in edu_chapters:
            # If chapter numbers align, compare names directly
            if num_only and str(ech.get("chapter_number", "")) == num_only:
                sim = _string_similarity(ch_title, ech.get("chapter_name", ""))
                best_sim = max(best_sim, sim)
                break  # number matched, use this
            else:
                # Also check by name in case numbering differs
                sim = _string_similarity(ch_title, ech.get("chapter_name", ""))
                best_sim = max(best_sim, sim)

        total_sim += best_sim

    return total_sim / len(dir_chapters_info)


def find_matching_chapter(class_name, subject, chapter_number, chapter_title,
                          education_data, all_dir_chapters=None):
    """
    Fuzzy match a folder-based chapter to educationData.json.

    Uses a two-pass strategy:
      1. Score subjects by name similarity (difflib SequenceMatcher).
      2. If top candidates are close (within 0.15), use chapter-name
         verification as a tiebreaker.

    Parameters
    ----------
    class_name       : e.g. "9"
    subject          : directory subject name, e.g. "Social Science_Democratic Politics"
    chapter_number   : e.g. "1"
    chapter_title    : e.g. "What Is Democracy_ Why Democracy_"
    education_data   : parsed educationData.json
    all_dir_chapters : list of (chapter_number, chapter_title) for ALL chapters
                       in this directory subject — used for tiebreaking

    Returns
    -------
    list or None : the Topic list from educationData, or None if no match
    """
    # Find the matching class
    target_class = None
    for cls in education_data.get("classes", []):
        if str(cls.get("class", "")) == str(class_name):
            target_class = cls
            break
    if not target_class:
        return None

    # --- Pass 1: Score each subject by name similarity ---
    subject_scores = []
    for subj in target_class.get("subjects", []):
        edu_subject_name = subj.get("subject", "")
        score = _string_similarity(subject, edu_subject_name)
        subject_scores.append((subj, score))

    subject_scores.sort(key=lambda x: -x[1])

    if not subject_scores or subject_scores[0][1] < 0.45:
        return None

    # --- Pass 2: Chapter-name verification as tiebreaker ---
    # Always use chapter verification when available — subject names alone
    # are unreliable for subjects like Social Science with many sub-branches
    best_score = subject_scores[0][1]

    if all_dir_chapters:
        # Score ALL candidates (above minimum threshold) using combined metric
        candidates = [(subj, sc) for subj, sc in subject_scores if sc >= 0.45]

        best_combined = None
        best_combined_score = -1

        for subj, name_score in candidates:
            ch_score = _chapter_names_score(all_dir_chapters, subj)
            # Combined: 30% subject name + 70% chapter names
            combined = 0.3 * name_score + 0.7 * ch_score
            if combined > best_combined_score:
                best_combined_score = combined
                best_combined = subj

        best_subject_match = best_combined
    else:
        best_subject_match = subject_scores[0][0]

    if not best_subject_match:
        return None

    # Within the matched subject, find the chapter
    # Extract just the numeric part from chapter_number (e.g., "rs1" -> "1", "3" -> "3")
    num_only = re.sub(r"[^0-9]", "", str(chapter_number))

    for ch in best_subject_match.get("chapters", []):
        edu_ch_num = str(ch.get("chapter_number", ""))

        # Primary: match by chapter number
        if num_only and edu_ch_num == num_only:
            return ch.get("Topic", [])

    # Fallback: match by chapter name similarity
    best_ch_score = 0.0
    best_ch = None
    for ch in best_subject_match.get("chapters", []):
        score = _string_similarity(chapter_title, ch.get("chapter_name", ""))
        if score > best_ch_score:
            best_ch_score = score
            best_ch = ch

    if best_ch and best_ch_score >= 0.4:
        return best_ch.get("Topic", [])

    return None


def generate_book_name(class_name, subject, chapter_number, chapter_title):
    """Generate the standardized book name. No LLM call."""
    num_only = re.sub(r"[^0-9]", "", str(chapter_number))
    ch_label = num_only if num_only else chapter_number
    return f"NCERT class {class_name} {subject.lower()} chapter {ch_label} {chapter_title}.pdf"


# ── Topic Assignment ──────────────────────────────────────────────────────────

def assign_topics_to_tree(tree_structure, topics_list, class_name, subject,
                          chapter_title, model=None):
    """
    Use LLM to assign curriculum topics to each tree node. 1 LLM call.

    Mutates tree_structure in-place, adding 'topics' to each node.
    """
    model = model or DEFAULT_MODEL

    # Build compact tree for the prompt (no text, keep summaries)
    tree_clean = remove_fields(tree_structure, fields=["text"])
    tree_json_str = json.dumps(tree_clean, indent=2)
    topics_json = json.dumps(topics_list)

    prompt = f"""You are given the tree structure of an NCERT textbook chapter and a list of
curriculum topics for this chapter.

For each tree node (identified by node_id), assign the topic(s) from the
provided list that are covered in that node's content.

Rules:
1. Use ONLY topics from the provided list EXACTLY as written. Do not modify or rephrase them.
2. Every node MUST have at least one topic assigned.
3. If a node covers multiple topics, list all that apply.
4. If a node does not introduce a new topic (e.g. exercises, summary, review sections),
   assign the same topic as the most recent preceding content node.
5. Match topics based on the node title, summary, and page range.

Class: {class_name} | Subject: {subject} | Chapter: {chapter_title}

Topic list: {topics_json}

Tree structure:
{tree_json_str}

Reply in this exact JSON format:
{{
    "assignments": {{
        "0000": ["topic_name"],
        "0001": ["topic_name_1", "topic_name_2"]
    }}
}}
Return only the JSON. No other text."""

    response = ChatGPT_API(model, prompt)
    result = extract_json(response)
    assignments = result.get("assignments", {})

    # Validate: ensure assigned topics exist in the provided list
    topics_set = set(topics_list)
    validated = {}
    for node_id, node_topics in assignments.items():
        valid = [t for t in node_topics if t in topics_set]
        if valid:
            validated[node_id] = valid
        else:
            # Try fuzzy match for each invalid topic
            for t in node_topics:
                best_match = None
                best_score = 0.0
                for ref_t in topics_list:
                    score = _string_similarity(t, ref_t)
                    if score > best_score:
                        best_score = score
                        best_match = ref_t
                if best_match and best_score >= 0.5:
                    validated.setdefault(node_id, []).append(best_match)

    # Apply assignments to tree, with continuation for unassigned nodes
    _apply_topic_assignments(tree_structure, validated)


def _apply_topic_assignments(tree_structure, assignments):
    """Recursively apply topic assignments to tree nodes. Unassigned nodes
    inherit the last seen topic (continuation model)."""
    last_topics = []

    def _traverse(nodes):
        nonlocal last_topics
        for node in nodes:
            nid = node.get("node_id")
            if nid and nid in assignments:
                node["topics"] = assignments[nid]
                last_topics = assignments[nid]
            elif nid and last_topics:
                node["topics"] = last_topics
            elif nid:
                node["topics"] = ["General"]

            if node.get("nodes"):
                _traverse(node["nodes"])

    _traverse(tree_structure)


# ── Directory Scanner ─────────────────────────────────────────────────────────

# Recognised content-kind folder names inside a subject directory.
# When a subject folder contains any of these sub-folders the scanner switches
# to "split-layout" mode, setting content_kind per sub-folder.
_CONTENT_KIND_DIRS = {
    "textbooks": "textbook_prose",
    "textbook":  "textbook_prose",
    "books":     "textbook_prose",
    "questionpapers": "question_bank",
    "questionpaper":  "question_bank",
    "question papers": "question_bank",
    "question bank":   "question_bank",
    "pyq":            "question_bank",
    "past papers":    "question_bank",
    "solved":         "solved_example",
    "solved examples": "solved_example",
}


def _detect_content_kind_layout(subject_path: str):
    """
    Return a dict mapping sub-folder name → content_kind if the subject directory
    uses the split TextBooks/QuestionPapers layout.  Returns {} otherwise.

    Example
    -------
    subject_path/
        TextBooks/      → "textbook_prose"
        QuestionPapers/ → "question_bank"
    """
    mapping = {}
    for name in os.listdir(subject_path):
        if os.path.isdir(os.path.join(subject_path, name)):
            kind = _CONTENT_KIND_DIRS.get(name.lower().strip())
            if kind:
                mapping[name] = kind
    return mapping


def scan_data_directory(data_dir="data"):
    """
    Walk the data/ directory and collect all PDF entries.

    Supports two layouts:

    Classic layout (one level of chapter folders):
      data/Class 11/Physics/3.Motion In A Plane/keph103.pdf
          → content_kind = "textbook_prose"  (default)

    Split layout (TextBooks / QuestionPapers sub-folders):
      data/Class 12/Accountancy/TextBooks/1.Accounting for Partnership/leac101.pdf
          → content_kind = "textbook_prose"
      data/Class 12/Accountancy/QuestionPapers/67-S-1-Accountancy.pdf
          → content_kind = "question_bank"   (flat PDFs allowed here)
      data/Class 12/Accountancy/QuestionPapers/1.Chapter 1 PYQ/paper.pdf
          → content_kind = "question_bank"   (chapter sub-folder also allowed)

    Returns
    -------
    list of dicts with keys: id, class_name, subject, chapter_number,
                             chapter_title, pdf_path, content_kind
    """
    entries = []

    if not os.path.isdir(data_dir):
        print(f"[Catalog] Data directory '{data_dir}' not found.")
        return entries

    for class_dir in sorted(os.listdir(data_dir)):
        class_path = os.path.join(data_dir, class_dir)
        if not os.path.isdir(class_path):
            continue

        # Extract class number: "Class 11" → "11", "Class 6" → "6"
        class_match = re.search(r"(\d+)", class_dir)
        class_name = class_match.group(1) if class_match else class_dir

        for subject_dir in sorted(os.listdir(class_path)):
            subject_path = os.path.join(class_path, subject_dir)
            if not os.path.isdir(subject_path):
                continue

            subject = subject_dir  # Keep original casing: "Physics", "Math", etc.

            # Detect whether this subject uses the split TextBooks/QuestionPapers layout
            kind_layout = _detect_content_kind_layout(subject_path)

            if kind_layout:
                # ── Split layout: iterate over content-kind sub-folders ──────
                for ck_dir, content_kind in kind_layout.items():
                    ck_path = os.path.join(subject_path, ck_dir)

                    for item in sorted(os.listdir(ck_path)):
                        item_path = os.path.join(ck_path, item)

                        if os.path.isdir(item_path):
                            # Chapter sub-folder: e.g. "1.Accounting for Partnership"
                            chapter_number, chapter_title = _parse_chapter_folder(item)
                            for pdf_file in sorted(os.listdir(item_path)):
                                if not pdf_file.lower().endswith(".pdf"):
                                    continue
                                pdf_stem = os.path.splitext(pdf_file)[0]
                                entry_id = (
                                    f"class_{class_name}_{_sanitize_id(subject)}"
                                    f"_{_sanitize_id(content_kind)}_{pdf_stem}"
                                )
                                entries.append({
                                    "id": entry_id,
                                    "class_name": class_name,
                                    "subject": subject,
                                    "chapter_number": chapter_number,
                                    "chapter_title": chapter_title,
                                    "pdf_path": os.path.join(item_path, pdf_file),
                                    "content_kind": content_kind,
                                })

                        elif item.lower().endswith(".pdf"):
                            # Flat PDF directly inside the content-kind folder
                            # (common for question papers — no chapter sub-folder)
                            pdf_stem = os.path.splitext(item)[0]
                            entry_id = (
                                f"class_{class_name}_{_sanitize_id(subject)}"
                                f"_{_sanitize_id(content_kind)}_{pdf_stem}"
                            )
                            entries.append({
                                "id": entry_id,
                                "class_name": class_name,
                                "subject": subject,
                                "chapter_number": "0",   # covers all chapters
                                "chapter_title": "Question Papers",
                                "pdf_path": item_path,
                                "content_kind": content_kind,
                            })
            else:
                # ── Classic layout: chapters directly under subject ───────────
                for chapter_dir in sorted(os.listdir(subject_path)):
                    chapter_path = os.path.join(subject_path, chapter_dir)
                    if not os.path.isdir(chapter_path):
                        continue

                    chapter_number, chapter_title = _parse_chapter_folder(chapter_dir)

                    for pdf_file in sorted(os.listdir(chapter_path)):
                        if not pdf_file.lower().endswith(".pdf"):
                            continue

                        pdf_stem = os.path.splitext(pdf_file)[0]
                        entry_id = (
                            f"class_{class_name}_{_sanitize_id(subject)}_{pdf_stem}"
                        )
                        entries.append({
                            "id": entry_id,
                            "class_name": class_name,
                            "subject": subject,
                            "chapter_number": chapter_number,
                            "chapter_title": chapter_title,
                            "pdf_path": os.path.join(chapter_path, pdf_file),
                            "content_kind": "textbook_prose",  # classic = prose
                        })

    return entries


# ── Chapter Title Extraction ──────────────────────────────────────────────────

def generate_chapter_description(tree_structure, class_name, subject, chapter_title, model=None):
    """
    Use LLM to generate a one-sentence chapter description from the tree structure.
    The chapter_title is already known from the folder name, so we only need
    the description here.

    Returns
    -------
    str : one-sentence description
    """
    model = model or DEFAULT_MODEL
    clean_tree = create_clean_structure_for_description(tree_structure)
    tree_json_str = json.dumps(clean_tree, indent=2)

    prompt = f"""You are given the table of contents structure of an NCERT textbook chapter
for Class {class_name} {subject}. The chapter is titled "{chapter_title}".

Generate a one-sentence description that names the main topic and lists 2-3 key sub-topics covered.

Document tree structure:
{tree_json_str}

Return ONLY the one-sentence description, no other text."""

    return ChatGPT_API(model, prompt)


# ── Catalog Builder ───────────────────────────────────────────────────────────

def load_catalog(catalog_path=CATALOG_PATH):
    """Load existing catalog.json, or return empty list."""
    if os.path.exists(catalog_path):
        with open(catalog_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            return []
        return json.loads(content)
    return []


def save_catalog(catalog, catalog_path=CATALOG_PATH):
    """Write catalog.json to disk."""
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)
    print(f"\n[Catalog] Saved {len(catalog)} entries to {catalog_path}")


def build_catalog(data_dir="data", model=None, force=False,
                  extract_images=False, only_class=None, only_subject=None,
                  education_data_path=None, tag_topics_only=False):
    """
    Main orchestrator: scan data/, build trees, generate descriptions.

    Parameters
    ----------
    data_dir            : root data directory
    model               : Gemini model name
    force               : rebuild trees even if cached
    extract_images      : also extract page images for vision RAG
    only_class          : filter to specific class (e.g. "11")
    only_subject        : filter to specific subject (e.g. "physics")
    education_data_path : path to educationData.json for topic tagging
    tag_topics_only     : only run topic tagging on existing entries (no tree rebuild)
    """
    model = model or DEFAULT_MODEL

    # Load education data for topic tagging (if provided)
    education_data = None
    if education_data_path and os.path.exists(education_data_path):
        education_data = load_education_data(education_data_path)
        class_count = len(education_data.get("classes", []))
        print(f"[Catalog] Loaded educationData.json ({class_count} classes)")
    elif education_data_path:
        print(f"[Catalog] Warning: educationData.json not found at '{education_data_path}'")

    # Scan for PDFs
    entries = scan_data_directory(data_dir)
    if not entries:
        print(f"[Catalog] No PDFs found in {data_dir}/")
        print(f"[Catalog] Expected layout: {data_dir}/Class 11/Physics/3.Motion In A Plane/*.pdf")
        return []

    # Apply filters
    if only_class:
        entries = [e for e in entries if e["class_name"] == str(only_class)]
    if only_subject:
        entries = [e for e in entries
                   if e["subject"].lower() == only_subject.lower()]

    print(f"[Catalog] Found {len(entries)} PDF(s) to process")

    # Load existing catalog for incremental builds
    existing_catalog = load_catalog()
    existing_ids = {entry["id"] for entry in existing_catalog}

    # Build a lookup for updating existing entries
    catalog_lookup = {entry["id"]: entry for entry in existing_catalog}

    new_count = 0
    skip_count = 0

    # Pre-build chapter lists per subject for tiebreaker matching
    subject_chapters_lookup = {}
    for e in entries:
        key = (e["class_name"], e["subject"])
        if key not in subject_chapters_lookup:
            subject_chapters_lookup[key] = []
        subject_chapters_lookup[key].append((e["chapter_number"], e["chapter_title"]))

    for i, entry in enumerate(entries):
        entry_id = entry["id"]
        pdf_path = entry["pdf_path"]

        print(f"\n{'-' * 60}")
        print(f"  [{i+1}/{len(entries)}] {entry_id}")
        print(f"  PDF: {pdf_path}")
        print(f"{'-' * 60}")

        # Skip if already processed (unless force or tag-topics-only)
        if entry_id in existing_ids and not force and not tag_topics_only:
            print(f"  [Skip] Already in catalog")
            skip_count += 1
            continue

        if not os.path.exists(pdf_path):
            print(f"  [Error] PDF not found: {pdf_path}")
            continue

        try:
            # Build tree path (temporary — will rename to book_name after Stage 3)
            tree_dir = "trees"
            os.makedirs(tree_dir, exist_ok=True)
            temp_tree_path = os.path.join(tree_dir, f"{entry_id}_tree.json")

            if tag_topics_only:
                # Tag-topics mode: load existing tree, skip tree build + description
                existing_entry = catalog_lookup.get(entry_id, {})
                tree_path = existing_entry.get("tree_path", temp_tree_path)
                if not os.path.exists(tree_path):
                    print(f"  [Skip] No tree found at {tree_path}")
                    skip_count += 1
                    continue
                with open(tree_path, "r", encoding="utf-8") as f:
                    tree_result = json.load(f)
                if isinstance(tree_result, dict) and "structure" in tree_result:
                    tree_structure = tree_result["structure"]
                elif isinstance(tree_result, list):
                    tree_structure = tree_result
                else:
                    tree_structure = tree_result
                chapter_title = existing_entry.get("chapter_title", entry["chapter_title"])
                description = existing_entry.get("description", "")
            else:
                # Stage 1: Build tree (saved to temp path initially)
                print(f"  Building tree index...")
                tree_result = build_tree(
                    pdf_path, tree_path=temp_tree_path, force=force,
                    model=model, if_add_node_summary="yes", if_add_node_text="yes",
                )

                # Extract tree structure
                if isinstance(tree_result, dict) and "structure" in tree_result:
                    tree_structure = tree_result["structure"]
                elif isinstance(tree_result, list):
                    tree_structure = tree_result
                else:
                    tree_structure = tree_result

                # Stage 2: Chapter title (from folder name) + LLM description
                chapter_title = entry["chapter_title"]
                print(f"  Chapter: {chapter_title}")
                print(f"  Generating description...")
                description = generate_chapter_description(
                    tree_structure, entry["class_name"], entry["subject"],
                    chapter_title, model
                )
                print(f"  Description: {description[:100]}...")

            # Stage 3: Metadata (deterministic, no LLM cost)
            book_name = generate_book_name(
                entry["class_name"], entry["subject"],
                entry["chapter_number"], chapter_title
            )

            # Rename tree file to book_name and update doc_name
            book_name_stem = os.path.splitext(book_name)[0]  # strip .pdf
            tree_path = os.path.join(tree_dir, f"{book_name_stem}.json")

            # Update doc_name inside tree result (matches the tree JSON filename)
            tree_filename = f"{book_name_stem}.json"
            if isinstance(tree_result, dict):
                tree_result["doc_name"] = tree_filename

            # Save tree with updated doc_name (and rename file)
            # Remove old temp file if it exists and is different
            if not tag_topics_only and os.path.exists(temp_tree_path) and \
               os.path.abspath(temp_tree_path) != os.path.abspath(tree_path):
                os.remove(temp_tree_path)

            with open(tree_path, "w", encoding="utf-8") as f:
                json.dump(tree_result, f, indent=2, ensure_ascii=False)
            print(f"  Book name: {book_name}")

            # Stage 4: Topic tagging from educationData.json
            education_data_topics = []
            if education_data:
                all_dir_chs = subject_chapters_lookup.get(
                    (entry["class_name"], entry["subject"]), [])
                matched_topics = find_matching_chapter(
                    entry["class_name"], entry["subject"],
                    entry["chapter_number"], chapter_title,
                    education_data, all_dir_chapters=all_dir_chs
                )
                if matched_topics:
                    education_data_topics = matched_topics
                    print(f"  Topics matched: {len(education_data_topics)} topics from educationData")
                    print(f"  Assigning topics to tree nodes...")
                    assign_topics_to_tree(
                        tree_structure, education_data_topics,
                        entry["class_name"], entry["subject"],
                        chapter_title, model
                    )
                    # Save updated tree with topic tags
                    if isinstance(tree_result, dict) and "structure" in tree_result:
                        tree_result["structure"] = tree_structure
                    with open(tree_path, "w", encoding="utf-8") as f:
                        json.dump(tree_result, f, indent=2, ensure_ascii=False)
                    print(f"  Tree saved with topic tags")
                else:
                    print(f"  [Warn] No educationData match found, skipping topic tagging")

            # Stage 5: Extract images (optional)
            image_dir = os.path.join("images", entry_id)
            if extract_images and not tag_topics_only:
                print(f"  Extracting page images...")
                extract_pdf_page_images(pdf_path, output_dir=image_dir, dpi=200)

            # Build catalog entry
            catalog_entry = {
                "id": entry_id,
                "class_name": entry["class_name"],
                "subject": entry["subject"],
                "chapter_number": entry["chapter_number"],
                "chapter_title": chapter_title,
                "content_kind": entry.get("content_kind", "textbook_prose"),
                "book_name": book_name,
                "board": "NCERT",
                "education_data_topics": education_data_topics,
                "pdf_path": pdf_path,
                "tree_path": tree_path,
                "image_dir": image_dir,
                "description": description,
            }

            catalog_lookup[entry_id] = catalog_entry
            new_count += 1

            # Save after each successful entry (incremental safety)
            save_catalog(list(catalog_lookup.values()))

        except Exception as e:
            logging.error(f"  [Error] Failed to process {pdf_path}: {e}")
            continue

    # Final save
    final_catalog = list(catalog_lookup.values())
    save_catalog(final_catalog)

    print(f"\n{'=' * 60}")
    print(f"  Catalog build complete")
    print(f"  New: {new_count} | Skipped: {skip_count} | Total: {len(final_catalog)}")
    print(f"{'=' * 60}")

    return final_catalog


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build NCERT chapter catalog")
    parser.add_argument("--data-dir", default="data", help="Data directory (default: data/)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name")
    parser.add_argument("--force", action="store_true", help="Rebuild all trees")
    parser.add_argument("--extract-images", action="store_true", help="Also extract page images")
    parser.add_argument("--only-class", help="Filter to specific class (e.g. 11)")
    parser.add_argument("--only-subject", help="Filter to specific subject (e.g. physics)")
    parser.add_argument("--education-data", help="Path to educationData.json for topic tagging")
    parser.add_argument("--tag-topics", action="store_true",
                        help="Only run topic tagging on existing entries (no tree rebuild)")
    args = parser.parse_args()

    # Tier info
    tier = get_tier_info()
    if tier["is_paid"]:
        print(f"[Tier] Paid API key (1 key) — no rate limiting")
    else:
        print(f"[Tier] Free tier ({tier['num_keys']} keys) — {tier['interval']}s/request per key")

    build_catalog(
        data_dir=args.data_dir,
        model=args.model,
        force=args.force,
        extract_images=args.extract_images,
        only_class=args.only_class,
        only_subject=args.only_subject,
        education_data_path=args.education_data,
        tag_topics_only=args.tag_topics,
    )
