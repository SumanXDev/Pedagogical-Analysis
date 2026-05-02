"""
run_build_catalog.py
====================
Wrapper around build_catalog.py that processes **one PDF at a time** in an
isolated subprocess.

WHY THIS EXISTS
---------------
`pageindex.page_index_main` calls `asyncio.run(page_index_builder())`.
Each `asyncio.run()` creates *and destroys* an event loop on exit.  When
build_catalog.py tries to process a second PDF in the same process the Gemini
httpx async client is bound to the now-closed loop and every call fails with:

    "Cannot send a request, as the client has been closed."

Running each PDF in a fresh subprocess gives it a clean event loop, solving
the problem without touching the pageindex library.

USAGE
-----
    # Index all Class 12 Accountancy PDFs (textbooks + question papers)
    python run_build_catalog.py --only-class 12 --only-subject Accountancy

    # With educationData topic tagging
    python run_build_catalog.py --only-class 12 --only-subject Accountancy \\
        --education-data ../educationData.json

    # Force-rebuild even if tree already exists
    python run_build_catalog.py --only-class 12 --only-subject Accountancy --force

    # All classes / subjects
    python run_build_catalog.py
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

# ── Helpers ───────────────────────────────────────────────────────────────────

_HERE = Path(__file__).parent
_BUILD_SCRIPT = str(_HERE / "build_catalog.py")
_CATALOG_PATH = _HERE / "catalog.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _load_catalog():
    if not _CATALOG_PATH.exists():
        return []
    content = _CATALOG_PATH.read_text(encoding="utf-8").strip()
    return json.loads(content) if content else []


def _scan_pdfs(only_class=None, only_subject=None):
    """Use build_catalog's own scanner (imported directly) to list PDFs."""
    # We import here so sys.path adjustments inside the module don't leak
    sys.path.insert(0, str(_HERE))
    from build_catalog import scan_data_directory, _sanitize_id  # noqa

    entries = scan_data_directory(str(_HERE / "data"))
    if only_class:
        entries = [e for e in entries if e["class_name"] == str(only_class)]
    if only_subject:
        entries = [
            e for e in entries
            if e["subject"].lower() == only_subject.lower()
        ]
    return entries


def _build_one(entry, extra_args):
    """
    Call build_catalog.py in a fresh subprocess for a single PDF.
    Uses --only-class / --only-subject / --force flags so the subprocess
    can still skip already-processed entries.
    """
    cmd = [
        sys.executable, _BUILD_SCRIPT,
        "--only-class",   entry["class_name"],
        "--only-subject", entry["subject"],
    ] + extra_args

    log.info(
        f"[subprocess] Processing {entry['id']}  "
        f"({entry['content_kind']})  PDF: {entry['pdf_path']}"
    )
    result = subprocess.run(
        cmd,
        capture_output=False,   # let stdout/stderr pass through
        cwd=str(_HERE),
    )
    return result.returncode == 0


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build PageIndex catalog one PDF at a time (asyncio-safe)"
    )
    parser.add_argument("--only-class",   help="Filter to specific class (e.g. 12)")
    parser.add_argument("--only-subject", help="Filter to specific subject (e.g. Accountancy)")
    parser.add_argument("--force",  action="store_true", help="Rebuild all trees")
    parser.add_argument("--education-data", help="Path to educationData.json")
    args = parser.parse_args()

    entries = _scan_pdfs(
        only_class=args.only_class,
        only_subject=args.only_subject,
    )
    if not entries:
        log.warning("No PDFs found matching the filter. Nothing to do.")
        return

    # Build extra args to pass through to the subprocess
    extra_args = []
    if args.force:
        extra_args.append("--force")
    if args.education_data:
        extra_args += ["--education-data", args.education_data]

    log.info(f"Found {len(entries)} PDF(s) to process (one subprocess each)")

    existing_ids = {e["id"] for e in _load_catalog()}

    ok = 0
    skip = 0
    fail = 0

    for entry in entries:
        if entry["id"] in existing_ids and not args.force:
            log.info(f"[skip] Already in catalog: {entry['id']}")
            skip += 1
            continue

        success = _build_one(entry, extra_args)
        if success:
            ok += 1
        else:
            log.error(f"[fail] {entry['id']}")
            fail += 1

        # Refresh existing_ids after each run so we don't re-process entries
        # that the subprocess just added.
        existing_ids = {e["id"] for e in _load_catalog()}

    print("\n" + "=" * 60)
    print(f"  Catalog build complete")
    print(f"  OK: {ok}  |  Skipped: {skip}  |  Failed: {fail}")
    print("=" * 60)


if __name__ == "__main__":
    main()
