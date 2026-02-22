"""
harvester.py — OAI-PMH harvester for Espace ÉTS research metadata.

Fetches all records from the ÉTS OAI-PMH endpoint via resumption token pagination,
detects deleted records, and yields normalized dictionaries for Phase 3 Indexer consumption.

Usage:
    # Ensure .env has OAI_ENDPOINT set
    python harvester.py

Module usage (for Phase 4 Sync CLI):
    from harvester import harvest_records
    for record in harvest_records(show_progress=False):
        # Process record dict: {identifier, datestamp, deleted, metadata}
"""

import logging
import os
import sys
import time
from typing import Generator, Optional

from dotenv import load_dotenv
from oaipmh_scythe import Scythe
from tqdm import tqdm

# Configure logging: INFO to stdout, WARNING/ERROR to stderr
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def harvest_records(
    endpoint_url: Optional[str] = None,
    show_progress: bool = True,
    from_date: Optional[str] = None
) -> Generator[dict, None, None]:
    """
    Harvest all OAI-PMH records from ÉTS endpoint as generator.

    Yields normalized record dictionaries one at a time for memory efficiency.
    Automatically handles resumption token pagination.

    Args:
        endpoint_url: OAI-PMH endpoint URL (defaults to OAI_ENDPOINT env var)
        show_progress: Whether to display progress indicators (default True)
        from_date: Harvest only records with datestamp >= from_date (ISO 8601 format: YYYY-MM-DD or YYYY-MM-DDThh:mm:ssZ). If None, harvest all records from beginning.

    Yields:
        dict: Normalized record with structure:
            {
                'identifier': str,      # OAI identifier (e.g., oai:espace.etsmtl.ca:12345)
                'datestamp': str,       # Last modification date (YYYY-MM-DD format)
                'deleted': bool,        # True if status="deleted"
                'metadata': dict|None   # Dublin Core dict (None if deleted)
            }

    Raises:
        Exception: Fatal harvest errors (network failures after retries, endpoint unreachable)
    """
    # Load environment variables if not already loaded
    load_dotenv()

    if endpoint_url is None:
        endpoint_url = os.environ.get("OAI_ENDPOINT")
        if not endpoint_url:
            raise ValueError(
                "OAI_ENDPOINT not set. Set in .env file or pass endpoint_url parameter."
            )

    logger.info(f"Initializing OAI-PMH harvester for: {endpoint_url}")

    # Create Scythe client with production retry configuration
    scythe = Scythe(
        endpoint_url,
        max_retries=3,                      # Retry up to 3 times
        retry_status_codes=(503, 504, 502),  # Service errors: unavailable, timeout, bad gateway
        default_retry_after=60,              # Wait 60s if no Retry-After header
        timeout=120                          # 2 minute timeout per request
    )

    # Health check: Identify verb to fail fast if endpoint unreachable
    try:
        identify = scythe.identify()
        logger.info(f"Connected to repository: {identify.repositoryName}")
        logger.info(f"Deleted record policy: {identify.deletedRecord}")
    except Exception as e:
        logger.error(f"Health check failed - endpoint unreachable: {e}")
        raise

    # Fetch all records with automatic resumption token pagination
    # DO NOT use ignore_deleted=True - Phase 3 needs deletion tracking
    try:
        # Note: OAI-PMH uses 'from' parameter, but it's a Python keyword
        # oaipmh-scythe uses 'from_' as the parameter name
        kwargs = {'metadata_prefix': 'oai_dc'}
        if from_date:
            kwargs['from_'] = from_date

        records = scythe.list_records(**kwargs)

        if from_date:
            logger.info(f"Starting incremental harvest from {from_date}")
        else:
            logger.info("Starting full harvest (metadata_prefix=oai_dc)")

        # Wrap iterator with tqdm for progress tracking (if enabled)
        # No total parameter because OAI-PMH doesn't report total count upfront
        # tqdm outputs to stderr by default (keeps stdout clean for data piping)
        if show_progress:
            records = tqdm(records, desc="Harvesting Espace ÉTS", unit="rec")

        for record in records:
            try:
                # Normalize record to dict structure
                yield {
                    'identifier': record.header.identifier,
                    'datestamp': record.header.datestamp,
                    'deleted': record.deleted,
                    'metadata': record.metadata if not record.deleted else None
                }
            except Exception as e:
                # Log and skip individual malformed records, don't abort entire harvest
                logger.warning(f"Skipping malformed record {record.header.identifier}: {e}")
                continue

    except Exception as e:
        logger.error(f"Fatal harvest error: {e}")
        raise


def main():
    """Main entry point for CLI execution."""
    load_dotenv()

    # Track statistics
    start_time = time.time()
    total_records = 0
    deleted_count = 0

    try:
        # Create progress bar manually to update postfix with deleted count
        records = harvest_records(show_progress=False)
        progress = tqdm(records, desc="Harvesting Espace ÉTS", unit="rec")

        for record in progress:
            total_records += 1
            if record['deleted']:
                deleted_count += 1

            # Update progress bar with deleted count every 100 records
            if total_records % 100 == 0:
                progress.set_postfix(deleted=deleted_count)

    except KeyboardInterrupt:
        logger.info("\nHarvest interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Harvest failed: {e}")
        sys.exit(1)

    # Print completion summary (one-liner format)
    duration = time.time() - start_time
    print(f"Harvest complete: {total_records} records ({deleted_count} deleted) in {duration:.1f}s")


if __name__ == '__main__':
    main()
