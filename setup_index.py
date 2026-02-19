"""
setup_index.py — Idempotent Meilisearch index setup for ÉTS publications.

Run once before Phase 2 (OAI-PMH harvester).
Safe to re-run: index creation is skipped if index already exists.

Usage:
    cp .env.example .env   # fill in MEILI_KEY and OPENAI_API_KEY
    python setup_index.py
"""

import meilisearch
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
from dotenv import load_dotenv

load_dotenv()

# --- Constants ---
MEILI_URL = os.environ.get("MEILI_URL", "http://localhost:7700")
MEILI_KEY = os.environ["MEILI_KEY"]           # fail fast if missing
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]  # fail fast if missing
OAI_ENDPOINT = os.environ.get("OAI_ENDPOINT", "https://espace.etsmtl.ca/cgi/oai2")
INDEX_NAME = "publications"

client = meilisearch.Client(MEILI_URL, MEILI_KEY)


def wait(task_info, label: str, timeout_ms: int = 30000):
    """Wait for a Meilisearch task; exit(1) on failure, print OK on success."""
    task = client.wait_for_task(task_info.task_uid, timeout_in_ms=timeout_ms)
    if task.status != "succeeded":
        print(f"ERROR: {label} failed — {task.error}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: {label}")
    return task


def setup_index():
    """Configure the publications index with schema, embedder, and verify with test document."""

    # Step 1 — Create index (idempotent)
    try:
        client.get_index(INDEX_NAME)
        print(f"Index '{INDEX_NAME}' already exists — skipping create")
    except meilisearch.errors.MeilisearchApiError as e:
        if e.code == "index_not_found":
            task_info = client.create_index(INDEX_NAME, {"primaryKey": "identifier"})
            wait(task_info, f"create_index({INDEX_NAME}, primaryKey=identifier)")
        else:
            raise

    index = client.index(INDEX_NAME)

    # Step 2 — Update all settings in one batched call (atomic configuration)
    task_info = index.update_settings({
        "searchableAttributes": [
            "creator_name",    # FIRST = highest BM25 ranking priority (person-centric queries)
            "title",
            "abstract",
            "subject"
        ],
        "filterableAttributes": [
            "year",
            "document_type",
            "affiliation",
            "research_group",
            "creator_name"     # also filterable for exact author browsing
        ],
        "sortableAttributes": ["year"],
        "typoTolerance": {
            "minWordSizeForTypos": {"oneTypo": 4, "twoTypos": 8}
        }
    })
    wait(task_info, "update_settings")

    # Step 3 — Configure OpenAI built-in embedder
    # NOTE: source must be "openAi" (capital A) — Meilisearch API requirement
    task_info = index.update_embedders({
        "openai": {
            "source": "openAi",
            "apiKey": OPENAI_API_KEY,
            "model": "text-embedding-3-small",
            "dimensions": 1536,
            "documentTemplate": (
                "{{doc.creator_name}}: {{doc.title}}. "
                "{{doc.abstract|truncatewords: 80}}"
            )
        }
    })
    wait(task_info, "update_embedders (openai, text-embedding-3-small)")

    # Step 4 — Verify embedder with test document (60s timeout for OpenAI latency)
    test_doc = [{
        "identifier": "oai:setup-test:0001",
        "title": "Embedder Verification Test",
        "creator_name": "Setup Test Author",
        "abstract": "This test document verifies that the OpenAI embedder is configured correctly and vectors are being stored.",
        "year": 2026,
        "document_type": "test"
    }]
    task_info = index.add_documents(test_doc)
    wait(task_info, "add_documents (embedding verification)", timeout_ms=60000)
    print("Embedder verified: OpenAI was called and vectors were stored")

    # Clean up test document
    task_info = index.delete_document("oai:setup-test:0001")
    wait(task_info, "delete_document (cleanup test doc)")

    # Step 5 — Probe OAI-PMH Identify endpoint (informational — does not exit on failure)
    probe_oai_identify()


def probe_oai_identify():
    """
    Probe ÉTS OAI-PMH ?verb=Identify and log deletedRecord policy.

    This is informational — a failure logs a WARNING but does not exit(1).
    The deletedRecord policy determines Phase 2 incremental deletion strategy.
    """
    url = f"{OAI_ENDPOINT}?verb=Identify"
    print(f"\nProbing OAI-PMH endpoint: {url}")
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            xml_data = resp.read()

        root = ET.fromstring(xml_data)
        ns = {"oai": "http://www.openarchives.org/OAI/2.0/"}
        identify = root.find("oai:Identify", ns)

        if identify is None:
            print("WARNING: No <Identify> element in OAI-PMH response", file=sys.stderr)
            return

        repo_name = identify.find("oai:repositoryName", ns)
        deleted_record = identify.find("oai:deletedRecord", ns)
        granularity = identify.find("oai:granularity", ns)

        print(f"  repositoryName:  {repo_name.text if repo_name is not None else 'N/A'}")
        print(f"  deletedRecord:   {deleted_record.text if deleted_record is not None else 'N/A'}")
        print(f"  granularity:     {granularity.text if granularity is not None else 'N/A'}")

        if deleted_record is not None:
            if deleted_record.text == "persistent":
                print(
                    "\nPhase 2 implication: deletedRecord=persistent "
                    "-> incremental deletion tracking works natively (sickle status=deleted)"
                )
            elif deleted_record.text == "transient":
                print(
                    "\nPhase 2 implication: deletedRecord=transient "
                    "-> deleted records flagged but not guaranteed; add full re-harvest fallback"
                )
            else:
                print(
                    "\nPhase 2 implication: deletedRecord=no "
                    "-> no deletion tracking; full re-harvest + diff required"
                )

    except Exception as e:
        print(f"WARNING: OAI-PMH Identify probe failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    # Health check — fail fast with clear message if Meilisearch is not running
    try:
        client.health()
    except meilisearch.errors.MeilisearchCommunicationError:
        print(
            f"ERROR: Cannot connect to Meilisearch at {MEILI_URL}\n"
            "Start the Meilisearch daemon first:\n"
            "  meilisearch --master-key=masterKey\n"
            "or:\n"
            "  brew services start meilisearch",
            file=sys.stderr
        )
        sys.exit(1)

    setup_index()
    print("\nPhase 1 complete. Ready for Phase 2 (OAI-PMH harvester).")
