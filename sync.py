"""
sync.py — CLI orchestrator for incremental harvest + index pipeline.

Integrates Phase 2 harvester and Phase 3 indexer into a single command-line tool
with state persistence for incremental syncing. Supports full and incremental modes.

Usage:
    # First run (full harvest):
    python sync.py

    # Subsequent runs (incremental from last datestamp):
    python sync.py

    # Force full harvest (ignore state.json):
    python sync.py --full

Environment:
    Requires .env with OAI_ENDPOINT, MEILI_URL, MEILI_KEY, OPENAI_API_KEY
"""

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime
from dotenv import load_dotenv
from harvester import harvest_records
from indexer import index_records

STATE_FILE = 'state.json'


def load_state():
    """
    Load state.json, return None if doesn't exist (first run).

    Returns:
        dict | None: State dict with 'last_harvest_datestamp' key, or None if missing/corrupt

    Example:
        >>> state = load_state()
        >>> if state:
        ...     print(state['last_harvest_datestamp'])
        '2026-02-20T08:15:30Z'
    """
    if not os.path.exists(STATE_FILE):
        return None

    try:
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f"Warning: Corrupt state.json, performing full sync: {e}", file=sys.stderr)
        return None


def save_state(last_datestamp):
    """
    Atomically write state.json with last harvest datestamp.

    Uses tempfile + os.replace() pattern for atomic write to prevent corruption
    if process is interrupted during write.

    Args:
        last_datestamp: ISO 8601 datestamp string (e.g., '2026-02-20T08:15:30Z')

    Raises:
        IOError: If unable to write state file
    """
    state_data = {
        'last_harvest_datestamp': last_datestamp,
        'last_sync_completed': datetime.utcnow().isoformat() + 'Z'
    }

    # Write to temp file in same directory (required for atomic rename)
    with tempfile.NamedTemporaryFile(
        mode='w',
        dir='.',
        delete=False,
        suffix='.tmp'
    ) as tmp:
        json.dump(state_data, tmp, indent=2)
        tmp_name = tmp.name

    # Atomic rename (POSIX guarantees atomicity)
    os.replace(tmp_name, STATE_FILE)


def main():
    """Main entry point for sync.py CLI."""
    parser = argparse.ArgumentParser(
        description='Sync Espace ÉTS records to Meilisearch index'
    )
    parser.add_argument(
        '--full',
        action='store_true',
        help='Perform full harvest from beginning (ignore state.json)'
    )
    args = parser.parse_args()

    # Load environment variables
    load_dotenv()

    # Determine sync mode
    state = load_state()

    if args.full or state is None:
        # Full sync
        print("Performing full harvest...", file=sys.stderr)
        from_date = None
    else:
        # Incremental sync
        from_date = state['last_harvest_datestamp']
        print(f"Performing incremental harvest from {from_date}...", file=sys.stderr)

    # Track max datestamp during harvest (Pitfall 2 avoidance)
    max_datestamp = None
    records_with_datestamp = []

    try:
        for record in harvest_records(from_date=from_date, show_progress=True):
            records_with_datestamp.append(record)
            if max_datestamp is None or record['datestamp'] > max_datestamp:
                max_datestamp = record['datestamp']

        # Index all records (let exceptions propagate - Pitfall 4 avoidance)
        stats = index_records(iter(records_with_datestamp), progress=True)

        # Save state ONLY after successful indexing (Pitfall 1 avoidance)
        if max_datestamp:
            save_state(max_datestamp)
            print(f"State updated: last_harvest_datestamp={max_datestamp}", file=sys.stderr)

        # Print summary to stdout
        print(f"Sync complete: {stats['indexed']} indexed, {stats['deleted']} deleted, {stats['errors']} errors")

    except KeyboardInterrupt:
        print("\nSync interrupted by user", file=sys.stderr)
        sys.exit(0)
    except Exception as e:
        print(f"\nSync failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
