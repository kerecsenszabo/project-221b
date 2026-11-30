# Project 221B

A local, evidence-grounded knowledge engine for readers of Sherlock Holmes.
Project 221B retrieves passages from a fixed collection of Arthur Conan Doyle
texts and is being built to return cited answers or `insufficient_evidence`.

## Current status

Implemented:

- checksum-verified Project Gutenberg ingestion;
- cleaning, chapter/story-aware chunking and SQLite indexing;
- local `nomic-embed-text` embeddings through Ollama;
- cosine-similarity passage retrieval with book and title filters;
- tests and a corpus/index audit.

The cited answer CLI and evaluation benchmark are not implemented yet. At
present, `sherlock-ai-retrieve` returns supporting passages rather than a
generated answer.

## Prerequisites

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally
- the `nomic-embed-text` model

```bash
ollama pull nomic-embed-text
uv sync --locked
```

## Build the index

Download and index the 17 works listed in `data/corpus.json`:

```bash
uv run sherlock-ai-ingest
```

Or rebuild from existing checksum-verified files under `data/books/`:

```bash
uv run sherlock-ai-ingest --skip-download
```

The generated index is written to `data/index/passages.sqlite3`.

## Retrieve passages

```bash
uv run sherlock-ai-retrieve "Where did Holmes first meet Watson?" -k 5
```

Restrict retrieval to a work:

```bash
uv run sherlock-ai-retrieve \
  "What does Doyle say about his early life?" \
  --book-id memories-and-adventures
```

## Verify

```bash
uv run --group dev ruff check src tests
uv run --group dev pytest
uv run python scripts/audit_index.py
```

## Corpus boundary

`data/corpus.json` is the source of truth. It pins the 17 Project Gutenberg
sources and their SHA-256 checksums: four Sherlock Holmes novels, four story
collections, eight individual stories and Doyle's *Memories and Adventures*.

The corpus mixes fiction and Doyle biography. Future answers must keep those
types of evidence distinct, cite stable passage IDs and refuse unsupported
claims. Adaptations, fan theories and other external material are outside the
corpus.

See [docs/architecture.md](docs/architecture.md) for the planned answering
pipeline and [docs/corpus-audit.md](docs/corpus-audit.md) for the current index
audit.
