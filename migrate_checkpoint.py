"""
migrate_checkpoint.py
---------------------
One-time migration: reads the existing (partial) YAML file and writes every
subtopic that is already complete into the checkpoint JSONL so that
`pedagogy.py --resume` will skip them and only process the missing ones.

Also reports exactly which subtopics are missing vs the full curriculum.

Usage:
    python migrate_checkpoint.py --class_level 11 --subject Accountancy
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import yaml

OUTPUT_DIR = Path(__file__).parent
EDUCATION_DATA_PATH = Path(__file__).parent / "educationData.json"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


_NON_CONTENT_PATTERNS = re.compile(
    r"^\s*("
    r"learning obj|test your understanding|questions for practice|"
    r"key terms|summary|checklist|introduction\b|activities|exercise|"
    r"do you know|things to do|project work|viva voce"
    r")",
    re.IGNORECASE,
)


def _is_pedagogical(topic_text: str) -> bool:
    stripped = topic_text.strip()
    if re.match(r"^\d+\.\d+", stripped):
        return True
    if _NON_CONTENT_PATTERNS.match(stripped):
        return False
    return True


def main(class_level: int, subject: str):
    subj_slug = _slug(subject)
    yaml_path = OUTPUT_DIR / f"pedagogical_analysis_{subj_slug}_class{class_level}.yaml"
    ckpt_path = OUTPUT_DIR / f"checkpoint_{subj_slug}_class{class_level}.jsonl"

    # ── Load existing YAML ────────────────────────────────────────────────
    print(f"Reading: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as fh:
        ydata = yaml.safe_load(fh)
    existing = ydata.get("subtopics", [])
    print(f"  Found {len(existing)} subtopics in existing YAML")

    # ── Build expected subtopic ID list from educationData.json ───────────
    with open(EDUCATION_DATA_PATH, "r", encoding="utf-8") as fh:
        edu_data = json.load(fh)

    cls = next(c for c in edu_data["classes"] if str(c["class"]) == str(class_level))
    subj = next(s for s in cls["subjects"] if s["subject"].lower() == subject.lower())

    expected_ids: list[str] = []
    for chap in subj["chapters"]:
        ch_num = int(chap["chapter_number"])
        idx = 0
        for topic_text in chap.get("Topic", []):
            if not _is_pedagogical(topic_text):
                continue
            idx += 1
            st_id = f"st_{class_level}_{subj_slug}_{ch_num:03d}_{idx:03d}"
            expected_ids.append(st_id)

    print(f"\nExpected pedagogical subtopics (after filtering): {len(expected_ids)}")

    # ── Check what's in the existing YAML ────────────────────────────────
    existing_ids = {st["subtopic_id"] for st in existing}

    missing_ids = [sid for sid in expected_ids if sid not in existing_ids]
    extra_ids   = [sid for sid in existing_ids if sid not in set(expected_ids)]

    print(f"Already in YAML   : {len(existing_ids)}")
    print(f"Missing from YAML : {len(missing_ids)}")
    if extra_ids:
        print(f"Extra in YAML (not in curriculum): {extra_ids}")
    if missing_ids:
        print("\nMissing subtopics:")
        for sid in missing_ids:
            print(f"  {sid}")

    # ── Write checkpoint from existing YAML entries ───────────────────────
    if ckpt_path.exists():
        print(f"\nCheckpoint already exists at {ckpt_path}")
        print("Remove it manually if you want to overwrite, then re-run.")
        return

    count = 0
    with open(ckpt_path, "w", encoding="utf-8") as fh:
        for st in existing:
            fh.write(json.dumps(st) + "\n")
            count += 1

    print(f"\nCheckpoint written: {ckpt_path}")
    print(f"  {count} subtopics migrated")
    print(f"\nNext step — run the pipeline to fill in the missing {len(missing_ids)} subtopics:")
    print(f"  python pedagogy.py --class_level {class_level} --subject {subject} --resume --concurrency 2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--class_level", type=int, default=11)
    ap.add_argument("--subject", type=str, default="Accountancy")
    args = ap.parse_args()
    main(args.class_level, args.subject)
