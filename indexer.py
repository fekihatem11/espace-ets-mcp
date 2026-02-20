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

    return {
        'title': title,
        'creator_name': '; '.join(creators),  # Searchable concatenated string
        'authors': creators,                   # List for filtering/display
        'year': year,                          # Integer for sorting/filtering
        'document_type': doc_type_normalized,  # Normalized lowercase string
        'subject': '; '.join(subjects),        # Searchable concatenated string
        'abstract': description,               # Full text abstract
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
                    deleted_ids.append(record['identifier'])
                else:
                    # Normalize metadata and prepare document
                    normalized = normalize_metadata(record['metadata']['dc'])
                    doc = {
                        'identifier': record['identifier'],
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
    except KeyboardInterrupt:
        print("\nIndexing interrupted by user", file=sys.stderr)
        sys.exit(0)
    except Exception as e:
        print(f"\nIndexing failed: {e}", file=sys.stderr)
        sys.exit(1)
