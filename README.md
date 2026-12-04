# Project 221B

A local, evidence-grounded knowledge engine for readers of Sherlock Holmes.
Project 221B retrieves passages from a fixed collection of Arthur Conan Doyle
texts and returns cited answers or `insufficient_evidence`.

## Current status

Implemented:

- checksum-verified Project Gutenberg ingestion;
- cleaning, chapter/story-aware chunking and SQLite indexing;
- local `nomic-embed-text` embeddings through Ollama;
- hybrid dense and BM25 passage retrieval with book and section hints;
- structured answer generation with `granite4.2:3b` through Ollama;
- deterministic citation and answer validation with controlled refusal;
- SQLite request traces containing model, evidence, verification and latency;
- tests, a corpus/index audit and a reproducible 30-case benchmark;
- three documented runs of benchmark 1.3, from the dense baseline through two
  focused retrieval and citation iterations, with before/after metrics.

## Prerequisites

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally
- the `nomic-embed-text` embedding model
- the `granite4.2:3b` generation model

```bash
ollama pull nomic-embed-text
ollama pull granite4.2:3b
uv sync --locked
```

## Build the index

Download and index the 17 works listed in `data/corpus.json`:

```bash
uv run project-221b-ingest
```

Or rebuild from existing checksum-verified files under `data/books/`:

```bash
uv run project-221b-ingest --skip-download
```

The generated index is written to `data/index/passages.sqlite3`.

## Ask a cited question

```bash
uv run project-221b "Who is Sherlock Holmes?"
```

The human-readable response shows the answer, a **Sources** section with the
work, chapter or story, stable passage ID and a verbatim excerpt, relevant
limitations, and compact retrieval/model metadata. The prompt and full structured
response are not printed in this mode.

For machine-readable output, including the structured response and trace metadata:

```bash
uv run project-221b --json "Who is Sherlock Holmes?"
```

Run the five built-in demo cases:

```bash
uv run project-221b --demo
```

The demo covers a factual canon question, a character question, a question about
Doyle's autobiography, a cross-story question, and a safe refusal. Use
`uv run project-221b --demo --json` for the structured form. The legacy
`project-221b-ask` and `python -m project_221b` entry points remain available.

```bash
uv run project-221b-ask "Who is Sherlock Holmes?"
```

The pipeline validates the request, retrieves up to five ranked passages,
asks the local model for structured JSON, and verifies every citation against
the retrieved set. Missing, malformed or invented citations produce a controlled
`insufficient_evidence` response. Answered responses contain one to three
verified source passages.

Ollama keeps models loaded for up to five minutes after an inference request so
nearby questions can reuse them. The benchmark keeps models available during the
run and then explicitly attempts to unload its generation and embedding models.

Each request is recorded in `data/traces.sqlite3`, including the generation and
embedding models, retrieved and cited passage IDs, verification outcome,
fallback state and end-to-end latency.

## Retrieve passages

```bash
uv run project-221b-retrieve "Where did Holmes first meet Watson?" -k 5
```

Restrict retrieval to a work:

```bash
uv run project-221b-retrieve \
  "What does Doyle say about his early life?" \
  --book-id memories-and-adventures
```

## Verify

```bash
uv run --group dev ruff check src tests
uv run --group dev pytest
uv run python scripts/audit_index.py
```

## Run the benchmark

The benchmark validates its exact local evidence before invoking the answering
pipeline. It reports status accuracy, answerable-question answer rate, refusal
accuracy, whether gold evidence was retrieved and cited, and latency.

```bash
uv run project-221b-eval \
  --output evals/results-new-run.json
```

Benchmark labels, metrics and result files are documented in
[`evals/README.md`](evals/README.md).

## Corpus boundary

`data/corpus.json` is the source of truth. It pins the 17 Project Gutenberg
sources and their SHA-256 checksums: four Sherlock Holmes novels, four story
collections, eight individual stories and Doyle's *Memories and Adventures*.

The corpus mixes fiction and Doyle biography. Future answers must keep those
types of evidence distinct, cite stable passage IDs and refuse unsupported
claims. Adaptations, fan theories and other external material are outside the
corpus.

See [docs/architecture.md](docs/architecture.md) for the implemented answering
pipeline and [docs/corpus-audit.md](docs/corpus-audit.md) for the current index
audit.
