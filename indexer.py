"""
indexer.py — Batch indexer for OAI-PMH harvested records to Meilisearch.

Consumes the Phase 2 harvester generator, normalizes Dublin Core metadata to the
canonical Meilisearch schema, batches records into 100-document chunks, and pushes
to Meilisearch with deleted record removal.

Usage:
    # Ensure .env has MEILI_URL, MEILI_KEY, OAI_ENDPOINT set
    python indexer.py

Module usage (for Phase 4 Sync CLI):
    from indexer import index_records, normalize_metadata
    from harvester import harvest_records

    stats = index_records(harvest_records(), progress=True)
    print(f"Indexed: {stats['indexed']}, Deleted: {stats['deleted']}, Errors: {stats['errors']}")
"""

import meilisearch
import os
import sys
from itertools import islice
from typing import Generator, Optional

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

MEILI_URL = os.environ.get("MEILI_URL", "http://localhost:7700")
MEILI_KEY = os.environ["MEILI_KEY"]
INDEX_NAME = "publications"

# Document type normalization mapping
# Maps common variations to canonical lowercase values
DOC_TYPE_MAP = {
    'thesis': 'thesis',
    'doctoral thesis': 'thesis',
    'phd thesis': 'thesis',
    'master thesis': 'thesis',
    'article': 'article',
    'journal article': 'article',
    'conference paper': 'conference paper',
    'conference': 'conference paper',
    'report': 'report',
    'technical report': 'report',
}


def sanitize_identifier(oai_id):
    """
    Sanitize OAI identifier to meet Meilisearch requirements.

    Meilisearch identifiers can only contain: a-z A-Z 0-9 - _
    OAI identifiers contain colons (:) and dots (.) which must be replaced.

    Args:
        oai_id: Original OAI identifier (e.g., "oai:espace.etsmtl.ca:1234")

    Returns:
        str: Sanitized identifier (e.g., "oai-espace-etsmtl-ca-1234")

    Example:
        >>> sanitize_identifier("oai:espace.etsmtl.ca:1234")
        'oai-espace-etsmtl-ca-1234'
    """
    return oai_id.replace(':', '-').replace('.', '-')


def batch_records(iterable, batch_size=100):
    """
    Batch iterator for Python < 3.12 compatibility.

    Groups records from generator into fixed-size batches for Meilisearch bulk API.
    Uses itertools.islice recipe (Python 3.11 compatible).

    Args:
        iterable: Generator or iterable to batch
        batch_size: Number of records per batch (default 100)

    Yields:
        list: Batch of records (size <= batch_size)
    """
    iterator = iter(iterable)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def normalize_metadata(dc_metadata):
    """
    Normalize Dublin Core metadata to canonical Meilisearch schema.

    Dublin Core fields arrive as lists from oaipmh-scythe. This function
    extracts/transforms them to typed fields for Meilisearch indexing.

    Field transformations:
        - dc:title (list) → title (string) - extract first element
        - dc:creator (list) → authors (list) + creator_name (string) - keep list, also join for search
        - dc:date (list) → year (integer) - extract first 4 chars, convert to int
        - dc:type (list) → document_type (string) - normalize to lowercase canonical values
        - dc:subject (list) → subject (string) - join with "; " for searchability
        - dc:description (list) → abstract (string) - extract first element

    Args:
        dc_metadata: Dict of Dublin Core fields (all values are lists)

    Returns:
        dict: Normalized document with typed fields

    Example:
        Input:
            {
                'title': ['Machine Learning Thesis'],
                'creator': ['John Doe', 'Jane Smith'],
                'date': ['2023-05-15'],
                'type': ['Doctoral Thesis'],
                'subject': ['AI', 'Neural Networks'],
                'description': ['This thesis explores...']
            }

        Output:
            {
                'title': 'Machine Learning Thesis',
                'creator_name': 'John Doe; Jane Smith',
                'authors': ['John Doe', 'Jane Smith'],
                'year': 2023,
                'document_type': 'thesis',
                'subject': 'AI; Neural Networks',
                'abstract': 'This thesis explores...'
            }
    """
    # Extract fields from Dublin Core (all are lists)
    title = dc_metadata.get('title', [''])[0]
    creators = dc_metadata.get('creator', [])
    date_str = dc_metadata.get('date', [''])[0]
    doc_type = dc_metadata.get('type', [''])[0]
    subjects = dc_metadata.get('subject', [])
    description = dc_metadata.get('description', [''])[0]
    relations = dc_metadata.get('relation', [])

    # Extract year from ISO 8601 date string (YYYY, YYYY-MM-DD, etc.)
    year = None
    if date_str and len(date_str) >= 4:
        try:
            # ISO 8601 guarantees year is first 4 characters
            year = int(date_str[:4])
        except ValueError:
            # Log warning to stderr for unparseable dates
            print(f"Warning: Could not parse year from date '{date_str}'", file=sys.stderr)

    # Normalize document type to lowercase canonical value
    doc_type_lower = doc_type.lower() if doc_type else 'unknown'
    doc_type_normalized = DOC_TYPE_MAP.get(doc_type_lower, doc_type_lower)

    # Extract URL from relation field (first element, typically the canonical URL)
    url = relations[0] if relations else None

    return {
        'title': title,
        'creator_name': '; '.join(creators),  # Searchable concatenated string
        'authors': creators,                   # List for filtering/display
        'year': year,                          # Integer for sorting/filtering
        'document_type': doc_type_normalized,  # Normalized lowercase string
        'subject': '; '.join(subjects),        # Searchable concatenated string
        'abstract': description,               # Full text abstract
        'url': url,                            # Publication URL from dc:relation
    }


def index_records(harvester_generator, progress=True):
    """
    Index records from harvester generator to Meilisearch.

    Consumes Phase 2 harvester output, normalizes Dublin Core metadata,
    batches into 100-document chunks, and pushes to Meilisearch. Handles
    deleted records by removing them from the index.

    Args:
        harvester_generator: Generator yielding dicts with {identifier, deleted, metadata, datestamp}
        progress: Whether to show progress output to stderr (default True)

    Returns:
        dict: Statistics with keys:
            - indexed: Number of documents successfully indexed
            - deleted: Number of documents successfully deleted
            - errors: Number of records that failed processing

    Raises:
        Exception: Fatal errors (Meilisearch unreachable, auth failure)

    Example:
        from harvester import harvest_records
        from indexer import index_records

        stats = index_records(harvest_records())
        print(f"Indexed: {stats['indexed']}, Deleted: {stats['deleted']}")
    """
    # Initialize Meilisearch client
    client = meilisearch.Client(MEILI_URL, MEILI_KEY)

    # Health check: verify Meilisearch is reachable
    try:
        health = client.health()
        if progress:
            print(f"Connected to Meilisearch: {MEILI_URL}", file=sys.stderr)
    except Exception as e:
        print(f"Error: Meilisearch unreachable at {MEILI_URL}: {e}", file=sys.stderr)
        raise

    index = client.index(INDEX_NAME)

    # Statistics tracking
    stats = {'indexed': 0, 'deleted': 0, 'errors': 0}

    # Accumulators for batching
    documents = []
    deleted_ids = []

    # Process records in 100-record batches
    for batch in batch_records(harvester_generator, batch_size=100):
        for record in batch:
            try:
                if record['deleted']:
                    # Collect deleted record IDs for batch deletion
                    # Sanitize identifier: Meilisearch only allows a-z A-Z 0-9 - _
                    deleted_ids.append(sanitize_identifier(record['identifier']))
                else:
                    # Normalize metadata and prepare document
                    normalized = normalize_metadata(record['metadata'])
                    doc = {
                        # Sanitize identifier: Meilisearch only allows a-z A-Z 0-9 - _
                        'identifier': sanitize_identifier(record['identifier']),
                        'datestamp': record['datestamp'],
                        **normalized
                    }
                    documents.append(doc)
            except Exception as e:
                # Log individual record errors, continue processing
                print(f"Error processing record {record.get('identifier')}: {e}", file=sys.stderr)
                stats['errors'] += 1

        # Index documents batch (every 100 accumulated)
        if len(documents) >= 100:
            try:
                task = index.add_documents(documents, primary_key='identifier')
                # Wait for task completion with 120s timeout (for OpenAI embeddings)
                client.wait_for_task(task.task_uid, timeout_in_ms=120000)
                stats['indexed'] += len(documents)
                if progress:
                    print(f"Indexed batch: {len(documents)} documents (total: {stats['indexed']})", file=sys.stderr)
                documents = []
            except Exception as e:
                print(f"Error indexing batch: {e}", file=sys.stderr)
                stats['errors'] += len(documents)
                documents = []

        # Delete documents batch (every 100 accumulated)
        if len(deleted_ids) >= 100:
            try:
                task = index.delete_documents(deleted_ids)
                client.wait_for_task(task.task_uid)
                stats['deleted'] += len(deleted_ids)
                if progress:
                    print(f"Deleted batch: {len(deleted_ids)} documents (total: {stats['deleted']})", file=sys.stderr)
                deleted_ids = []
            except Exception as e:
                print(f"Error deleting batch: {e}", file=sys.stderr)
                deleted_ids = []

    # Process remaining documents (incomplete final batch)
    if documents:
        try:
            task = index.add_documents(documents, primary_key='identifier')
            client.wait_for_task(task.task_uid, timeout_in_ms=120000)
            stats['indexed'] += len(documents)
            if progress:
                print(f"Indexed final batch: {len(documents)} documents (total: {stats['indexed']})", file=sys.stderr)
        except Exception as e:
            print(f"Error indexing final batch: {e}", file=sys.stderr)
            stats['errors'] += len(documents)

    # Process remaining deletions (incomplete final batch)
    if deleted_ids:
        try:
            task = index.delete_documents(deleted_ids)
            client.wait_for_task(task.task_uid)
            stats['deleted'] += len(deleted_ids)
            if progress:
                print(f"Deleted final batch: {len(deleted_ids)} documents (total: {stats['deleted']})", file=sys.stderr)
        except Exception as e:
            print(f"Error deleting final batch: {e}", file=sys.stderr)

    return stats


def verify_indexing():
    """
    Verify Phase 3 success criteria: hybrid search and typo tolerance.

    Tests 4 verification checks:
        1. Normalized field types (year=int, authors=list, document_type=str)
        2. Typo tolerance (correct vs. misspelled author names)
        3. Hybrid search with semanticRatio variations (0.0, 1.0, 0.5)
        4. Deleted records absence (noted for Phase 4 sync.py integration)

    Prints verification results to stdout with clear section headers.
    Handles errors gracefully (empty index, OpenAI embedder not configured, etc.).

    Raises:
        Exception: If Meilisearch is unreachable
    """
    # Initialize Meilisearch client
    client = meilisearch.Client(MEILI_URL, MEILI_KEY)
    index = client.index(INDEX_NAME)

    print("\n=== Verification ===")

    # Check 1: Normalized field types
    print("✓ Check 1: Normalized field types")
    try:
        result = index.get_documents({"limit": 1})
        if not result.results:
            print("  Warning: No documents in index - run indexing first")
            print("=== Verification Incomplete ===")
            return

        doc = result.results[0]
        # Convert document object to dict for easier access
        doc_dict = doc.__dict__ if hasattr(doc, '__dict__') else doc

        print(f"  Sample document fields:")
        print(f"    - year: {type(doc_dict.get('year')).__name__} = {doc_dict.get('year')}")
        print(f"    - authors: {type(doc_dict.get('authors')).__name__} = {doc_dict.get('authors')}")
        print(f"    - document_type: {type(doc_dict.get('document_type')).__name__} = {doc_dict.get('document_type')}")

        # Validate types
        year_ok = isinstance(doc_dict.get('year'), (int, type(None)))
        authors_ok = isinstance(doc_dict.get('authors'), list)
        doc_type_ok = isinstance(doc_dict.get('document_type'), str)

        if not (year_ok and authors_ok and doc_type_ok):
            print(f"  ERROR: Field types incorrect (year={year_ok}, authors={authors_ok}, doc_type={doc_type_ok})")
            return
    except Exception as e:
        print(f"  ERROR: Could not fetch documents: {e}")
        return

    # Check 2: Typo tolerance
    print("✓ Check 2: Typo tolerance")
    try:
        # Search for correct spelling
        correct_results = index.search("Manel Abdellatif", {"limit": 10})
        correct_count = len(correct_results['hits'])
        correct_ids = {hit['identifier'] for hit in correct_results['hits']}

        # Search for typo (one character deletion)
        typo_results = index.search("Manel Abdelatif", {"limit": 10})
        typo_count = len(typo_results['hits'])
        typo_ids = {hit['identifier'] for hit in typo_results['hits']}

        # Calculate overlap
        overlap_ids = correct_ids & typo_ids
        overlap_pct = (len(overlap_ids) / max(correct_count, 1)) * 100 if correct_count > 0 else 0

        print(f"  Correct spelling: {correct_count} results")
        print(f"  Typo spelling: {typo_count} results")
        print(f"  Overlap: {len(overlap_ids)} documents ({overlap_pct:.1f}%)")

        if overlap_pct < 80:
            print(f"  WARNING: Overlap below 80% - typo tolerance may not be working")
    except Exception as e:
        print(f"  ERROR: Typo tolerance test failed: {e}")

    # Check 3: Hybrid search with semanticRatio variations
    print("✓ Check 3: Hybrid search")
    try:
        query = "machine learning thesis"

        # Keyword search (BM25 only)
        keyword_results = index.search(query, {
            "hybrid": {"semanticRatio": 0.0, "embedder": "openai"},
            "limit": 3
        })
        keyword_count = len(keyword_results['hits'])
        keyword_top = keyword_results['hits'][0]['identifier'] if keyword_count > 0 else None

        # Semantic search (vector only)
        semantic_results = index.search(query, {
            "hybrid": {"semanticRatio": 1.0, "embedder": "openai"},
            "limit": 3
        })
        semantic_count = len(semantic_results['hits'])
        semantic_top = semantic_results['hits'][0]['identifier'] if semantic_count > 0 else None

        # Hybrid search (balanced)
        hybrid_results = index.search(query, {
            "hybrid": {"semanticRatio": 0.5, "embedder": "openai"},
            "limit": 3
        })
        hybrid_count = len(hybrid_results['hits'])
        hybrid_top = hybrid_results['hits'][0]['identifier'] if hybrid_count > 0 else None

        print(f"  Query: \"{query}\"")
        print(f"  Keyword (semanticRatio=0.0): {keyword_count} results, top={keyword_top}")
        print(f"  Semantic (semanticRatio=1.0): {semantic_count} results, top={semantic_top}")
        print(f"  Hybrid (semanticRatio=0.5): {hybrid_count} results, top={hybrid_top}")

        # Check that results differ (ranking variation)
        if keyword_top == semantic_top == hybrid_top:
            print(f"  WARNING: All modes return same top result - check embedder configuration")
    except Exception as e:
        print(f"  ERROR: Hybrid search test failed: {e}")
        print(f"  NOTE: If OpenAI embedder not configured, semantic search will fail")

    # Check 4: Deleted records absent
    print("✓ Check 4: Deleted records")
    print("  NOTE: Full validation requires knowing a deleted ID from harvest")
    print("  This will be tested during sync.py integration in Phase 4")

    print("=== Verification Complete ===")


if __name__ == "__main__":
    """Main entry point for CLI execution."""
    from harvester import harvest_records

    # Get OAI-PMH endpoint from environment
    OAI_ENDPOINT = os.environ.get("OAI_ENDPOINT", "https://espace.etsmtl.ca/cgi/oai2")

    print("Starting indexing...", file=sys.stderr)

    try:
        # Run indexer on harvester generator
        stats = index_records(harvest_records(OAI_ENDPOINT))

        # Print final stats to stdout
        print(f"\nIndexing complete: {stats['indexed']} indexed, {stats['deleted']} deleted, {stats['errors']} errors")

        # Run verification
        verify_indexing()
    except KeyboardInterrupt:
        print("\nIndexing interrupted by user", file=sys.stderr)
        sys.exit(0)
    except Exception as e:
        print(f"\nIndexing failed: {e}", file=sys.stderr)
        sys.exit(1)
