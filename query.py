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


def hybrid_search(
    q: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    document_type: Optional[str] = None,
    affiliation: Optional[str] = None,
    research_group: Optional[str] = None,
    limit: int = 10
) -> List[dict]:
    """
    Perform hybrid (keyword + semantic) search with multiple filter dimensions.

    Combines text query with AND-combined filters. Year ranges are inclusive both ends.
    Empty filter values (None, empty string) are ignored.

    Args:
        q: Search query string (keywords for BM25 + semantic matching)
        year_from: Minimum year (inclusive), e.g., 2020
        year_to: Maximum year (inclusive), e.g., 2023
        document_type: Filter by type (e.g., "thesis", "article")
        affiliation: Filter by affiliation
        research_group: Filter by research group
        limit: Max results (default 10, capped at 25)

    Returns:
        List[dict]: Clean publication records with relevance scores

    Raises:
        ValueError: If filters invalid or Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        results = hybrid_search(
            q="reinforcement learning",
            year_from=2020,
            year_to=2023,
            document_type="thesis",
            limit=5
        )
        # Returns: [{"identifier": "...", "title": "...", "score": 0.95}, ...]
    """
    limit = _cap_limit(limit)

    # Empty query returns empty list (per CONTEXT.md decision)
    if not q or q.strip() == "":
        return []

    # Build filter string with AND logic
    filter_parts = []
    if year_from is not None:
        filter_parts.append(f"year >= {year_from}")
    if year_to is not None:
        filter_parts.append(f"year <= {year_to}")
    if document_type:
        filter_parts.append(f"document_type = '{document_type}'")
    if affiliation:
        filter_parts.append(f"affiliation = '{affiliation}'")
    if research_group:
        filter_parts.append(f"research_group = '{research_group}'")

    filter_str = " AND ".join(filter_parts) if filter_parts else None

    index = get_index()

    try:
        result = index.search(q, {
            "filter": filter_str,
            "hybrid": {"semanticRatio": 0.5, "embedder": "openai"},
            "limit": limit,
            "showRankingScore": True
        })

        # Transform hits to clean dicts
        return [_clean_result(hit) for hit in result["hits"]]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")


def aggregate_trends(
    subject: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    group_by: str = "creator_name",
    limit: int = 10
) -> List[dict]:
    """
    Aggregate publications by dimension, ranked by document count.

    Uses facetDistribution to count documents per group_by value.
    No native GROUP BY in Meilisearch - this is a facet-based workaround.

    Args:
        subject: Topic query (keyword search for filtering corpus)
        year_from: Minimum year (inclusive)
        year_to: Maximum year (inclusive)
        group_by: Dimension to group by (e.g., "creator_name", "document_type")
        limit: Max groups to return (default 10, capped at 25)

    Returns:
        List[dict]: Top N groups with counts, e.g., [{"name": "John Doe", "count": 12}, ...]

    Raises:
        ValueError: If group_by field not filterable or Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        trends = aggregate_trends(
            subject="LLM",
            year_from=2021,
            group_by="creator_name",
            limit=5
        )
        # Returns: [{"name": "Jane Smith", "count": 12}, {"name": "John Doe", "count": 8}, ...]
    """
    limit = _cap_limit(limit)

    # Empty subject returns empty list (per CONTEXT.md decision)
    if not subject or subject.strip() == "":
        return []

    # Validate group_by is a filterable field
    if group_by not in CATEGORY_FIELD_MAP.values():
        valid_fields = ", ".join(CATEGORY_FIELD_MAP.values())
        raise ValueError(
            f"Invalid group_by field '{group_by}'. "
            f"Must be one of: {valid_fields}"
        )

    # Build filter string for year range
    filter_parts = []
    if year_from is not None:
        filter_parts.append(f"year >= {year_from}")
    if year_to is not None:
        filter_parts.append(f"year <= {year_to}")

    filter_str = " AND ".join(filter_parts) if filter_parts else None

    index = get_index()

    try:
        result = index.search(subject, {
            "filter": filter_str,
            "facets": [group_by],
            "limit": 0  # Only need facet data, not document hits (optimization)
        })

        # Extract facetDistribution counts
        counts = result["facetDistribution"][group_by]

        # Sort by count descending and take top N
        top_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:limit]

        # Format as list of dicts
        return [{"name": name, "count": count} for name, count in top_items]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")
