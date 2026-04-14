# Espace ETS MCP

AI-powered access to ETS research publications via the Model Context Protocol.

## Problem

ETS (Ecole de technologie superieure) hosts 20,000+ research publications in its [Espace](https://espace.etsmtl.ca/) institutional repository, but the search interface is limited to basic keyword matching. There's no easy way to discover which professors work on a given topic, explore research trends, or get curated answers from the publication data.

## Solution

An MCP server that:
1. **Harvests** all publication metadata from Espace via OAI-PMH (Dublin Core)
2. **Indexes** into Meilisearch with hybrid search (BM25 + OpenAI vector embeddings)
3. **Exposes 6 search tools** over MCP for AI assistants like Claude Desktop

## Architecture

```
Espace ETS (OAI-PMH)
        |
    Harvester         harvester.py — OAI-PMH client with resumption tokens
        |
    Indexer            indexer.py — normalize Dublin Core → Meilisearch docs
        |
    Meilisearch        hybrid search: BM25 + vector (OpenAI embeddings)
        |
    Query Layer        query.py — 6 use-case-driven search functions
        |
    MCP Server         server.py — FastMCP stdio transport + retry logic
        |
    Claude Desktop     AI assistant with full access to ETS research
```

## MCP Tools

| Tool | Description |
|------|-------------|
| `ets_search_latest_publications` | Search for the latest publications about a topic |
| `ets_search_publications_by_type` | Filter publications by document type (thesis, article, conference, etc.) |
| `ets_find_professors_by_subject` | Find professors who published on a specific topic |
| `ets_get_professor_interests` | Get the top 5 research interests of a professor |
| `ets_get_professor_publications` | List a professor's recent publications |
| `ets_find_top_professors` | Rank professors by publication count on a topic |

All tools support optional year range filtering and return 1-20 results.

## Demo

**Browsing a professor's publications:**

![Professor publications demo](assets/demo-professor-publications.png)

**Finding top ML researchers at ETS:**

![Top professors demo](assets/demo-top-professors.png)

**Searching for papers on a specific topic:**

![Topic search demo](assets/demo-topic-search.png)

## Tech Stack

- **Meilisearch** — full-text + vector search engine
- **FastMCP** — MCP server framework (stdio transport)
- **oaipmh-scythe** — OAI-PMH harvesting client
- **OpenAI embeddings** — vector representations via Meilisearch's built-in embedder
- **Python 3.11+**

## Getting Started

### Prerequisites

- Python 3.11+
- [Meilisearch](https://www.meilisearch.com/docs/learn/getting_started/installation) installed locally
- OpenAI API key (for vector embeddings)

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Configure

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

### Setup and Sync

```bash
make meili          # Start Meilisearch
make setup          # Create index schema + configure embedder
make sync           # Harvest and index all publications (~20k records)
```

### Run the MCP Server

```bash
make server         # stdio transport
```

Or test interactively:

```bash
mcp dev server.py
```

## Claude Desktop Integration

Add this to your Claude Desktop MCP config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "espace-ets": {
      "command": "/path/to/.venv/bin/python3",
      "args": ["/path/to/server.py"]
    }
  }
}
```

Replace `/path/to/` with the actual path to this project.
