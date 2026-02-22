"""
server.py — FastMCP server exposing Espace ÉTS research query layer as MCP tools.

Provides 6 MCP tools for Claude Desktop to query ÉTS research metadata:
1. ets_search_latest_publications — Latest publications about a topic
2. ets_search_publications_by_type — Publications by document type
3. ets_find_professors_by_subject — Professors who published on a topic
4. ets_get_professor_interests — Research domains of a professor
5. ets_get_professor_publications — Publications by a professor
6. ets_find_top_professors — Top professors ranked by publication count

Uses stdio transport with retry logic for connection resilience.
Phase 6 MCP server layer consuming Phase 5 query.py library.
"""

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.utilities.logging import get_logger
from typing import Annotated, Optional
from pydantic import Field
import sys
import time

from query import (
    get_latest_publications,
    get_publications_by_type,
    get_professors_by_subject,
    get_professor_interests,
    get_professor_publications,
    get_top_professors_by_subject
)

# --- Server initialization ---
mcp = FastMCP(name="Espace ÉTS Research Server")
logger = get_logger(name="espace-ets-mcp")


# --- Retry wrapper ---
def with_retry(func, max_retries=3):
    """
    Retry wrapper for transient connection errors with exponential backoff.

    Retries only ConnectionError exceptions (network issues).
    Uses exponential backoff: 1s, 2s, 4s.

    Args:
        func: Function to execute
        max_retries: Maximum retry attempts (default 3)

    Returns:
        Result from func() if successful

    Raises:
        ToolError: On final failure with friendly message
    """
    for attempt in range(max_retries):
        try:
            return func()
        except ConnectionError as e:
            if attempt < max_retries - 1:
                delay = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                logger.warning(f"Connection error (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {delay}s...", file=sys.stderr)
                time.sleep(delay)
            else:
                logger.error(f"Connection failed after {max_retries} attempts: {e}", file=sys.stderr)
                raise ToolError("Search service temporarily unavailable. Please try again later.")
        except ValueError as e:
            # Invalid parameters — don't retry, fail immediately
            logger.error(f"Invalid parameters: {e}", file=sys.stderr)
            raise ToolError(f"Invalid parameters: {e}")
        except Exception as e:
            # Unexpected error — don't retry
            logger.error(f"Unexpected error: {e}", file=sys.stderr)
            raise ToolError("An error occurred while searching. Please try again.")


# --- MCP Tools ---

@mcp.tool()
def ets_search_latest_publications(
    topic: Annotated[str, Field(description="Research topic to search for (e.g., 'machine learning', 'robotics')")],
    since_year: Annotated[Optional[int], Field(description="Minimum publication year (inclusive)")] = None,
    until_year: Annotated[Optional[int], Field(description="Maximum publication year (inclusive)")] = None,
    max_results: Annotated[int, Field(ge=1, le=20, description="Maximum number of results to return (1-20)")] = 5
) -> list[dict]:
    """Search for the latest publications about a specific topic."""
    return with_retry(lambda: get_latest_publications(
        subject=topic,
        year_from=since_year,
        year_to=until_year,
        limit=max_results
    ))


@mcp.tool()
def ets_search_publications_by_type(
    topic: Annotated[str, Field(description="Research topic to search for")],
    document_type: Annotated[str, Field(description="Type of publication (e.g., 'thesis', 'article', 'conference', 'report')")],
    since_year: Annotated[Optional[int], Field(description="Minimum publication year (inclusive)")] = None,
    until_year: Annotated[Optional[int], Field(description="Maximum publication year (inclusive)")] = None,
    max_results: Annotated[int, Field(ge=1, le=20, description="Maximum number of results to return (1-20)")] = 5
) -> list[dict]:
    """Search for publications of a specific type about a topic."""
    return with_retry(lambda: get_publications_by_type(
        subject=topic,
        document_type=document_type,
        year_from=since_year,
        year_to=until_year,
        limit=max_results
    ))


@mcp.tool()
def ets_find_professors_by_subject(
    topic: Annotated[str, Field(description="Research topic to search for")],
    since_year: Annotated[Optional[int], Field(description="Minimum publication year (inclusive)")] = None,
    until_year: Annotated[Optional[int], Field(description="Maximum publication year (inclusive)")] = None,
    max_results: Annotated[int, Field(ge=1, le=20, description="Maximum number of results to return (1-20)")] = 5,
    include_counts: Annotated[bool, Field(description="Include publication counts in results")] = True
) -> list[dict] | list[str]:
    """Find professors who published about a specific topic."""
    results = with_retry(lambda: get_professors_by_subject(
        subject=topic,
        year_from=since_year,
        year_to=until_year,
        limit=max_results
    ))

    # Return format based on include_counts parameter
    if include_counts:
        return results  # list[dict] with {name, publication_count}
    else:
        return [prof["name"] for prof in results]  # list[str] — names only


@mcp.tool()
def ets_get_professor_interests(
    professor_name: Annotated[str, Field(description="Professor's name (supports typo tolerance)")]
) -> list[dict]:
    """Get the top 5 research interests of a specific professor."""
    return with_retry(lambda: get_professor_interests(
        professor_name=professor_name
    ))


@mcp.tool()
def ets_get_professor_publications(
    professor_name: Annotated[str, Field(description="Professor's name (supports typo tolerance)")],
    since_year: Annotated[Optional[int], Field(description="Minimum publication year (inclusive)")] = None,
    until_year: Annotated[Optional[int], Field(description="Maximum publication year (inclusive)")] = None,
    max_results: Annotated[int, Field(ge=1, le=20, description="Maximum number of results to return (1-20)")] = 5
) -> list[dict]:
    """Get the latest publications by a specific professor."""
    return with_retry(lambda: get_professor_publications(
        professor_name=professor_name,
        year_from=since_year,
        year_to=until_year,
        limit=max_results
    ))


@mcp.tool()
def ets_find_top_professors(
    topic: Annotated[str, Field(description="Research topic to search for")],
    since_year: Annotated[Optional[int], Field(description="Minimum publication year (inclusive)")] = None,
    until_year: Annotated[Optional[int], Field(description="Maximum publication year (inclusive)")] = None,
    max_results: Annotated[int, Field(ge=1, le=20, description="Maximum number of results to return (1-20)")] = 5,
    include_counts: Annotated[bool, Field(description="Include publication counts in results")] = True
) -> list[dict] | list[str]:
    """Find top professors ranked by publication count on a specific topic."""
    results = with_retry(lambda: get_top_professors_by_subject(
        subject=topic,
        year_from=since_year,
        year_to=until_year,
        limit=max_results
    ))

    # Return format based on include_counts parameter
    if include_counts:
        return results  # list[dict] with {name, publication_count}
    else:
        return [prof["name"] for prof in results]  # list[str] — names only


# --- Main entry point ---
if __name__ == "__main__":
    mcp.run()  # stdio transport by default
