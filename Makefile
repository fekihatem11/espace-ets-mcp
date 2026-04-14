PYTHON := .venv/bin/python3
MEILI_KEY ?= masterKey
MEILI_DB  := $(shell pwd)/data.ms

.PHONY: meili setup sync sync-full server help

## Start Meilisearch with the local data directory
meili:
	meilisearch --master-key=$(MEILI_KEY) --db-path=$(MEILI_DB)

## Create/update the Meilisearch index schema and embedder
setup:
	$(PYTHON) setup_index.py

## Incremental sync (only new records since last run)
sync:
	$(PYTHON) sync.py

## Full harvest and re-index from scratch
sync-full:
	$(PYTHON) sync.py --full

## Run the MCP server (stdio — for testing outside Claude Desktop)
server:
	$(PYTHON) server.py

help:
	@grep -E '^##' Makefile | sed 's/## //'
