# Project 221B

A local, evidence-grounded question-answering application for Sherlock Holmes
readers. It answers only from a fixed corpus and cites the passages supporting
each answer.

## Problem

General-purpose language models can answer canon questions confidently without
showing reliable evidence. Project 221B restricts answers to 17 checksum-pinned
Project Gutenberg works: the Sherlock Holmes stories and Doyle's *Memories and
Adventures*. The stories are labelled as fiction, the autobiography as
non-fiction. Unsupported questions return `insufficient_evidence`.

## How it works

1. `data/corpus.json` defines the corpus, source URLs and SHA-256 checksums.
2. Ingestion cleans each text, splits it by chapter or story and stores passages
   and Ollama embeddings in SQLite.
3. Hybrid dense and BM25 retrieval selects up to five passages.
4. `granite4.2:3b` returns structured JSON with one to three passage IDs.
5. Application code rejects missing, malformed or invented citations.
6. Each request records its models, evidence, verification result and latency.

The model writes the answer. Retrieval, citation checks and refusal decisions are
explicit application behavior. See [architecture](docs/architecture.md) for the
component boundaries and request flow.

## Quick start

Requires Python 3.12, `uv`, and local Ollama.

```bash
ollama pull nomic-embed-text
ollama pull granite4.2:3b
uv sync --locked
uv run project-221b-ingest
uv run project-221b "Who is Sherlock Holmes?"
```

Build from existing checksum-verified sources with
`uv run project-221b-ingest --skip-download`.

Other entry points:

```bash
uv run project-221b --json "Who is Sherlock Holmes?"
uv run project-221b --demo
uv run project-221b-retrieve "Where did Holmes first meet Watson?" -k 5
```

## Verification and evaluation

```bash
uv run --group dev ruff check src tests
uv run --group dev pytest
uv run python scripts/audit_index.py
uv run project-221b-eval --output evals/results-new-run.json
```

The benchmark has 30 source-verified cases across plot, character, quotation,
cross-story, Doyle biography and refusal questions. Three recorded iterations
show the improvement:

| Run | Status matches | Gold evidence cited | Average latency |
| --- | ---: | ---: | ---: |
| Baseline | 9/30 | 15.4% | 10.1 s |
| Hybrid retrieval | 21/30 | 46.2% | 15.1 s |
| Focused context | 30/30 | 88.5% | 13.2 s |

Detailed labels, metrics and outputs are in [`evals/README.md`](evals/README.md).

## Scope

Adaptations, fan theories, interviews, unpublished material, web search and
open-domain knowledge are outside the corpus. Answers must keep fictional and
biographical evidence distinct. Deterministic verification proves citation
provenance and response structure; the benchmark checks evidence relevance.
