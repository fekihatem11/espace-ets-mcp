"""
query.py — Query layer for Meilisearch-backed ÉTS publications.

Exposes six use-case-driven functions that answer natural language questions:
- get_latest_publications(subject, year_from, year_to, limit)
- get_publications_by_type(subject, document_type, year_from, year_to, limit)
- get_professors_by_subject(subject, year_from, year_to, limit)
- get_professor_interests(professor_name)
- get_professor_publications(professor_name, year_from, year_to, limit)
- get_top_professors_by_subject(subject, year_from, year_to, limit)

All functions use hybrid search (keyword + semantic) for subject matching.
Professor name matching uses typo tolerance on creator_name field.
Results include: title, authors, abstract (full), year, document_type, affiliation, identifier.

Phase 5 library layer consumed by Phase 6 MCP server.

Usage:
    from query import (
        get_latest_publications,
        get_publications_by_type,
        get_professors_by_subject,
        get_professor_interests,
        get_professor_publications,
        get_top_professors_by_subject
    )

    # Latest papers about a subject
    papers = get_latest_publications("machine learning", limit=5)

    # Theses about a subject in a year range
    theses = get_publications_by_type(
        "deep learning",
        document_type="thesis",
        year_from=2020,
        limit=3
    )

    # Professors who published about a subject recently
    profs = get_professors_by_subject("NLP", year_from=2020, limit=3)

    # Domain interests of a professor
    interests = get_professor_interests("Abdellatif")

    # Latest papers by a professor
    papers = get_professor_publications("Abdellatif", limit=3)

    # Top professors on a subject
    top_profs = get_top_professors_by_subject("computer vision", limit=5)
"""

import meilisearch
import meilisearch.errors
import os
import sys
from typing import List, Optional, Dict
from dotenv import load_dotenv

load_dotenv()

# --- Constants ---
MEILI_URL = os.environ.get("MEILI_URL", "http://localhost:7700")
MEILI_KEY = os.environ["MEILI_KEY"]
INDEX_NAME = "publications"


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


def _cap_limit(limit: Optional[int]) -> int:
    """
    Enforce limit ceiling of 20 (max cap).

    Silently caps limit at 20 maximum. Default is 5 if None provided.

    Args:
        limit: User-requested limit (or None)

    Returns:
        int: Validated limit (5 if None, max 20)
    """
    return min(limit or 5, 20)


def _clean_result(hit: dict) -> dict:
    """
    Transform Meilisearch hit to clean dict with standard fields.

    Returns publication metadata in standard format:
    title, authors, abstract (full), year, document_type, affiliation, identifier, url.

    Args:
        hit: Raw Meilisearch document hit

    Returns:
        dict: Clean publication record with standard fields
    """
    return {
        "title": hit.get("title"),
        "authors": hit.get("authors", []),
        "abstract": hit.get("abstract", ""),
        "year": hit.get("year"),
        "document_type": hit.get("document_type"),
        "affiliation": hit.get("affiliation"),
        "identifier": hit.get("identifier"),
        "url": hit.get("url"),
    }


def _build_year_filter(year_from: Optional[int], year_to: Optional[int]) -> Optional[str]:
    """
    Build year range filter string for Meilisearch.

    Args:
        year_from: Minimum year (inclusive)
        year_to: Maximum year (inclusive)

    Returns:
        Filter string or None if no year filters
    """
    filter_parts = []
    if year_from is not None:
        filter_parts.append(f"year >= {year_from}")
    if year_to is not None:
        filter_parts.append(f"year <= {year_to}")

    return " AND ".join(filter_parts) if filter_parts else None


def get_latest_publications(
    subject: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    limit: int = 5
) -> List[dict]:
    """
    Get latest publications about a subject.

    Uses hybrid search (keyword + semantic) across title, abstract, subject fields.
    Results sorted by year descending (most recent first).

    Args:
        subject: Subject to search for (e.g., "machine learning")
        year_from: Minimum year (inclusive), optional
        year_to: Maximum year (inclusive), optional
        limit: Max results (default 5, capped at 20)

    Returns:
        List[dict]: Publication records with standard fields, sorted by year desc

    Raises:
        ValueError: If Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        papers = get_latest_publications("deep learning", year_from=2020, limit=5)
    """
    limit = _cap_limit(limit)

    if not subject or subject.strip() == "":
        return []

    year_filter = _build_year_filter(year_from, year_to)
    index = get_index()

    try:
        result = index.search(subject, {
            "filter": year_filter,
            "hybrid": {"semanticRatio": 0.5, "embedder": "openai"},
            "sort": ["year:desc"],
            "limit": limit,
        })

        return [_clean_result(hit) for hit in result["hits"]]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")


def get_publications_by_type(
    subject: str,
    document_type: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    limit: int = 5
) -> List[dict]:
    """
    Get publications of a specific type about a subject.

    Uses hybrid search with document_type filter.
    Results sorted by year descending.

    Args:
        subject: Subject to search for (e.g., "reinforcement learning")
        document_type: Type of publication (e.g., "thesis", "article", "conference")
        year_from: Minimum year (inclusive), optional
        year_to: Maximum year (inclusive), optional
        limit: Max results (default 5, capped at 20)

    Returns:
        List[dict]: Publication records with standard fields, sorted by year desc

    Raises:
        ValueError: If Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        theses = get_publications_by_type(
            "natural language processing",
            document_type="thesis",
            year_from=2020,
            limit=3
        )
    """
    limit = _cap_limit(limit)

    if not subject or subject.strip() == "":
        return []

    # Build filter: year range AND document_type
    filter_parts = []
    year_filter = _build_year_filter(year_from, year_to)
    if year_filter:
        filter_parts.append(year_filter)
    filter_parts.append(f"document_type = '{document_type}'")

    combined_filter = " AND ".join(filter_parts)
    index = get_index()

    try:
        result = index.search(subject, {
            "filter": combined_filter,
            "hybrid": {"semanticRatio": 0.5, "embedder": "openai"},
            "sort": ["year:desc"],
            "limit": limit,
        })

        return [_clean_result(hit) for hit in result["hits"]]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")


def get_professors_by_subject(
    subject: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    limit: int = 5
) -> List[dict]:
    """
    Get professors who published about a subject.

    Uses hybrid search with facetDistribution to aggregate by creator_name.
    Returns professors ranked by publication count.

    Args:
        subject: Subject to search for (e.g., "computer vision")
        year_from: Minimum year (inclusive), optional
        year_to: Maximum year (inclusive), optional
        limit: Max professors to return (default 5, capped at 20)

    Returns:
        List[dict]: Professor records with {name, publication_count}, sorted by count desc

    Raises:
        ValueError: If Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        profs = get_professors_by_subject("LLM", year_from=2021, limit=3)
        # Returns: [{"name": "Jane Smith", "publication_count": 12}, ...]
    """
    limit = _cap_limit(limit)

    if not subject or subject.strip() == "":
        return []

    year_filter = _build_year_filter(year_from, year_to)
    index = get_index()

    try:
        result = index.search(subject, {
            "filter": year_filter,
            "hybrid": {"semanticRatio": 0.5, "embedder": "openai"},
            "facets": ["creator_name"],
            "limit": 0,  # Only need facet data, not document hits
        })

        # Extract facetDistribution counts
        counts = result["facetDistribution"]["creator_name"]

        # Sort by count descending and take top N
        top_profs = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:limit]

        return [{"name": name, "publication_count": count} for name, count in top_profs]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")


def get_professor_interests(professor_name: str) -> List[dict]:
    """
    Get domain interests of a specific professor.

    Retrieves all publications by the professor and aggregates their subjects.
    Returns top 5 most frequent subjects.
    Filters out false positives by verifying professor name appears in authors.

    Args:
        professor_name: Professor's name (e.g., "Abdellatif" or "Mohammed Sayagh")

    Returns:
        List[dict]: Top 5 subjects with {subject, publication_count}, sorted by count desc

    Raises:
        ValueError: If Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        interests = get_professor_interests("Abdellatif")
        # Returns: [{"subject": "deep learning", "publication_count": 15}, ...]
    """
    if not professor_name or professor_name.strip() == "":
        return []

    index = get_index()

    try:
        # Search for professor with typo tolerance (default Meilisearch behavior)
        # Note: No filter - rely on search to find professor in creator_name field
        # Get more results to post-filter false positives
        result = index.search(professor_name, {
            "limit": 100,  # Get enough results for accurate interest aggregation
            "attributesToRetrieve": ["subject", "authors"],
        })

        # Post-filter: Remove false positives
        name_words = set(professor_name.lower().split())
        filtered_hits = []

        for hit in result["hits"]:
            authors_text = ' '.join(hit.get("authors", [])).lower()
            if all(word in authors_text for word in name_words):
                filtered_hits.append(hit)

        # Aggregate subjects from filtered results
        subject_counts = {}
        for hit in filtered_hits:
            subjects = hit.get("subject", [])
            if isinstance(subjects, list):
                for subj in subjects:
                    subject_counts[subj] = subject_counts.get(subj, 0) + 1
            elif isinstance(subjects, str) and subjects:
                subject_counts[subjects] = subject_counts.get(subjects, 0) + 1

        # Sort by count descending and take top 5
        top_subjects = sorted(subject_counts.items(), key=lambda x: x[1], reverse=True)[:5]

        return [{"subject": subj, "publication_count": count} for subj, count in top_subjects]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")


def get_professor_publications(
    professor_name: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    limit: int = 5
) -> List[dict]:
    """
    Get latest publications by a specific professor.

    Uses typo tolerance on creator_name field.
    Results sorted by year descending.
    Filters out false positives by verifying professor name appears in authors list.

    Args:
        professor_name: Professor's name (e.g., "Abdellatif" or "Mohammed Sayagh")
        year_from: Minimum year (inclusive), optional
        year_to: Maximum year (inclusive), optional
        limit: Max results (default 5, capped at 20)

    Returns:
        List[dict]: Publication records with standard fields, sorted by year desc

    Raises:
        ValueError: If Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        papers = get_professor_publications("Abdellatif", year_from=2020, limit=3)
    """
    limit = _cap_limit(limit)

    if not professor_name or professor_name.strip() == "":
        return []

    # Build filter for year range only (no creator_name filter - rely on search query)
    year_filter = _build_year_filter(year_from, year_to)
    index = get_index()

    try:
        # Use professor name as query for typo tolerance
        # Note: No creator_name filter - search query finds professor in creator_name field
        # Use larger limit to capture all publications (Meilisearch ranks first-author matches higher)
        # Then sort by year in Python
        search_params = {
            "limit": 100,  # Increased to capture co-author publications
        }
        if year_filter:
            search_params["filter"] = year_filter

        result = index.search(professor_name, search_params)

        # Post-filter: Remove false positives by checking if ANY word from professor_name
        # appears in the authors list (case-insensitive, handles multi-word names)
        name_words = set(professor_name.lower().split())
        filtered_hits = []

        for hit in result["hits"]:
            # Check if professor name words appear in the authors list
            authors_text = ' '.join(hit.get("authors", [])).lower()
            # Require ALL words from the query to appear in authors (e.g., "Mohammed" AND "Sayagh")
            if all(word in authors_text for word in name_words):
                filtered_hits.append(hit)

        # Sort results by year descending in Python (after Meilisearch relevance filtering)
        hits = sorted(filtered_hits, key=lambda x: x.get("year", 0), reverse=True)

        # Return only requested limit
        return [_clean_result(hit) for hit in hits[:limit]]

    except meilisearch.errors.MeilisearchApiError as e:
        raise ValueError(f"Meilisearch API error: {e}")
    except meilisearch.errors.MeilisearchCommunicationError as e:
        raise ConnectionError(f"Cannot reach Meilisearch at {MEILI_URL}: {e}")


def get_top_professors_by_subject(
    subject: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    limit: int = 5
) -> List[dict]:
    """
    Get professors ranked by publication count on a subject.

    Identical to get_professors_by_subject but with clearer naming for "top" context.
    Uses hybrid search with facetDistribution to aggregate by creator_name.

    Args:
        subject: Subject to search for (e.g., "robotics")
        year_from: Minimum year (inclusive), optional
        year_to: Maximum year (inclusive), optional
        limit: Max professors to return (default 5, capped at 20)

    Returns:
        List[dict]: Professor records with {name, publication_count}, sorted by count desc

    Raises:
        ValueError: If Meilisearch API error
        ConnectionError: If Meilisearch unreachable

    Example:
        top_profs = get_top_professors_by_subject("AI", year_from=2020, limit=5)
        # Returns: [{"name": "Jane Smith", "publication_count": 25}, ...]
    """
    # Delegate to get_professors_by_subject (same implementation)
    return get_professors_by_subject(subject, year_from, year_to, limit)
