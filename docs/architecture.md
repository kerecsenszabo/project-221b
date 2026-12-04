# Project 221B Architecture

## Objective

Project 221B is a local retrieval-augmented question-answering application for a
fixed Sherlock Holmes corpus. It returns cited answers or
`insufficient_evidence`. Retrieval, citation validation and refusal are
deterministic application behavior; `granite4.2:3b` is the writing layer.

## System context

```mermaid
flowchart LR
    Reader -->|question| CLI[Project 221B CLI]
    CLI -->|answer or refusal| Reader
    Manifest[data/corpus.json] --> Ingest[Corpus ingestion]
    Sources[Pinned Gutenberg sources] --> Ingest
    Ingest --> DB[(SQLite index and traces)]
    CLI <--> Ollama[Local Ollama]
    CLI --> DB
```

The application runs locally. Its only inference dependency is Ollama.

## Runtime flow

```mermaid
flowchart LR
    Validate --> Retrieve --> Generate --> Verify --> Respond
    Validate --> Trace[(SQLite trace)]
    Retrieve --> Trace
    Verify --> Trace
```

1. **Validate** the question and apply the length boundary.
2. **Retrieve** up to five passages with dense, BM25 and section or phrase hints.
3. **Generate** a strict JSON answer containing one to three passage IDs.
4. **Verify** that every cited ID is unique and came from the retrieved context.
5. **Respond** with the cited passages, or refuse when evidence or citations are
   invalid. Every completed request is traced.

## Components

| Component | Responsibility |
| --- | --- |
| `ingest.py` | Verify sources, clean text, split by chapter or story, embed and build SQLite |
| `retrieval.py` | Query Ollama embeddings and rank passages with dense and BM25 signals |
| `generation.py` | Request structured JSON from `granite4.2:3b` |
| `verification.py` | Reject missing, duplicate, malformed or invented citations |
| `pipeline.py` | Orchestrate retrieval, generation, refusal and traces |
| `__main__.py` | Provide the CLI, JSON mode and demo |
| `tracing.py` | Persist models, passage IDs, verification state and latency |

## Data model

`data/corpus.json` is the source of truth. It pins 17 Gutenberg sources and their
SHA-256 checksums. The SQLite index stores works, chapter or story metadata,
passages, vectors and corpus build metadata. Request traces are stored separately.
Generated indexes and traces are local artifacts and are not committed.

The four Sherlock Holmes novels, four collections and eight individual stories
are fiction. *Memories and Adventures* is Doyle biography. The source type stays
visible in the prompt and response evidence.

## Run locally

```bash
ollama pull nomic-embed-text
ollama pull granite4.2:3b
uv sync --locked
uv run project-221b-ingest
uv run project-221b "Who is Sherlock Holmes?"
```

Use `--skip-download` after checksum-verified files exist under `data/books/`.
Add `--json` to the question command for the structured response and trace.

```bash
uv run project-221b --demo
uv run --group dev ruff check src tests
uv run --group dev pytest
uv run python scripts/audit_index.py
uv run project-221b-eval --output evals/results-new-run.json
```

## Evaluation and limits

The 30-case benchmark measures status accuracy, answer and refusal rates, gold
evidence retrieval and citation, and latency. The recorded runs improve from
9/30 status matches for dense retrieval to 30/30 for the focused-context run.

Verification proves citation provenance and response structure; it does not
prove natural-language entailment. Benchmark evidence labels provide the
relevance check. Query rewriting, reranking, web access and autonomous tools are
outside this baseline.
