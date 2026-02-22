"""
query.py — Query layer for Meilisearch-backed ÉTS publications.

Exposes three functions that translate MCP tool parameters into Meilisearch API calls:
- browse(category, value, limit): Browse by dimension or list distinct values
- hybrid_search(q, filters, limit): Hybrid (keyword + semantic) search with filters
- aggregate_trends(subject, filters, group_by, limit): Aggregation by dimension

Phase 5 library layer consumed by Phase 6 MCP server.

Usage:
    from query import browse, hybrid_search, aggregate_trends

    # List all professors
    professors = browse(category="professors")

    # Get publications by a specific professor
    pubs = browse(category="professors", value="Abdellatif", limit=10)

    # Hybrid search with filters
    results = hybrid_search(
        q="reinforcement learning",
        year_from=2020,
        document_type="thesis",
        limit=5
    )

    # Aggregate trends
    trends = aggregate_trends(
        subject="LLM",
        year_from=2021,
        group_by="creator_name",
        limit=5
    )
"""

import meilisearch
import meilisearch.errors
import os
import sys
from typing import List, Optional, Union, Dict
from dotenv import load_dotenv

load_dotenv()

# --- Constants ---
MEILI_URL = os.environ.get("MEILI_URL", "http://localhost:7700")
MEILI_KEY = os.environ["MEILI_KEY"]
INDEX_NAME = "publications"

# Category-to-field mapping
# Maps user-facing category names to Meilisearch filterable field names
# Only includes fields configured as filterable in setup_index.py Phase 1
CATEGORY_FIELD_MAP = {
    "professors": "creator_name",
    "years": "year",
    "document_types": "document_type",
    "affiliations": "affiliation",
    "research_groups": "research_group",
}


def get_index():
    """
    Initialize Meilisearch client and return publications index.

    Returns:
        meilisearch.index.Index: Meilisearch publications index

    Raises:
        ConnectionError: If Meilisearch is unreachable
    """
    try:
        client = meilisearch.Client(MEILI_URL, MEILI_KEY)
        return client.index(INDEX_NAME)
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")


def _validate_category(category: str) -> None:
    """
    Validate that category is supported and indexed.

    Args:
        category: Category name (e.g., "professors", "years")

    Raises:
        ValueError: If category is invalid or not yet indexed
    """
    if category not in CATEGORY_FIELD_MAP:
        supported = ", ".join(CATEGORY_FIELD_MAP.keys())
        raise ValueError(
            f"Invalid category '{category}'. "
            f"Supported categories: {supported}"
        )


def _cap_limit(limit: Optional[int]) -> int:
    """
    Enforce limit ceiling of 25 (TOOL-04 requirement).

    Silently caps limit at 25 maximum. Default is 10 if None provided.

    Args:
        limit: User-requested limit (or None)

    Returns:
        int: Validated limit (10 if None, max 25)
    """
    return min(limit or 10, 25)


def _clean_result(hit: dict) -> dict:
    """
    Transform Meilisearch hit to clean dict with essential fields only.

    Removes Meilisearch internal fields (_formatted, _vectors, etc.).
    Keeps essential publication metadata + relevance score.

    Args:
        hit: Raw Meilisearch document hit

    Returns:
        dict: Clean publication record with essential fields
    """
    return {
        "identifier": hit.get("identifier"),
        "title": hit.get("title"),
        "authors": hit.get("authors"),
        "year": hit.get("year"),
        "document_type": hit.get("document_type"),
        "abstract": hit.get("abstract"),
        "score": hit.get("_rankingScore"),
    }


def browse(
    category: str,
    value: Optional[str] = None,
    limit: int = 10
) -> Union[List[str], List[dict]]:
    """
    Browse publications by category dimension.

    When value=None: Returns list of distinct values for category (e.g., all professor names).
    When value provided: Returns publications filtered to that value.

    Args:
        category: One of: professors, years, document_types, affiliations, research_groups
        value: Optional filter value (e.g., "Abdellatif" for professors category)
        limit: Max results (default 10, capped at 25)

    Returns:
        - If value=None: List[str] of distinct category values
        - If value provided: List[dict] of publication records

    Raises:
        ValueError: If category invalid or not yet indexed, or if Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        # List all professors
        professors = browse(category="professors")
        # Returns: ["John Doe", "Jane Smith", "Manel Abdellatif", ...]

        # Get publications by a specific professor
        pubs = browse(category="professors", value="Abdellatif", limit=10)
        # Returns: [{"identifier": "...", "title": "...", ...}, ...]
    """
    _validate_category(category)
    limit = _cap_limit(limit)
    field_name = CATEGORY_FIELD_MAP[category]
    index = get_index()

    try:
        if value is None:
            # List distinct values using facetDistribution
            result = index.search("", {
                "facets": [field_name],
                "limit": 0  # Don't need document hits, just facet data
            })
            # Extract distinct values from facetDistribution
            distinct_values = list(result["facetDistribution"][field_name].keys())
            return distinct_values
        else:
            # Filter to specific value
            # String values require single quotes, numeric values don't
            if isinstance(value, str):
                filter_str = f"{field_name} = '{value}'"
            else:
                filter_str = f"{field_name} = {value}"

            result = index.search("", {
                "filter": filter_str,
                "limit": limit
            })

            # Transform hits to clean dicts
            return [_clean_result(hit) for hit in result["hits"]]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")
