# Project 221B Agent Instructions

## Product

Project 221B is a local, evidence-grounded knowledge engine for general readers
of Sherlock Holmes.

The fixed corpus contains:

- the four Sherlock Holmes novels;
- the canonical Sherlock Holmes story collections;
- the remaining canonical stories supplied as individual Gutenberg texts;
- Arthur Conan Doyle's autobiography, *Memories and Adventures*.

The application must answer from this corpus, cite the passages supporting every
answer, distinguish fiction from Doyle's real-life autobiography, and return
`insufficient_evidence` when the corpus does not support a reliable answer.

## Technical Direction

- Use Python 3.12 and `uv` for all local commands.
- Use Ollama for generation and embeddings.
- Use embedded SQLite for passages, vectors, search and traces.
- Keep the model as the writing layer. Retrieval, citation checks and refusal
  decisions remain explicit application behavior.
- Keep the initial pipeline short and testable. Add agent tools only after the
  cited answering baseline works.
- Treat adaptations, fan theories, interviews and unpublished material as
  outside the corpus unless they are added deliberately and labelled.

## Corpus Rules

- `data/corpus.json` is the source of truth for the fixed corpus.
- Keep Gutenberg IDs, source URLs and SHA-256 checksums pinned.
- Keep source texts in `data/books/`.
- Generated indexes under `data/index/` may be rebuilt and should remain ignored.
- Update the corpus version and benchmark when a source changes.
- Never silently replace a source text whose checksum no longer matches.

## Response Rules

- Cite stable passage IDs from the retrieval results.
- Reject answers with missing, malformed or invented citations.
- Keep fictional evidence separate from Doyle biography evidence.
- State limitations when the evidence is partial or ambiguous.
- Record the model, retrieval method, sources, fallback state and latency.

## Repository Practice

- Reusable application code belongs under `src/project_221b/`.
- Benchmarks, labels and result files belong under `evals/`.
- Exploratory work belongs under `scratch/`.
- Tests belong under `tests/`.
- Export coding-agent conversations as Markdown under `conversations/`.
- Preserve the assessment README until the application README is ready.

## Useful Commands

```bash
uv sync --locked
uv run python -m project_221b.ingest --skip-download
uv run --group dev ruff check src
```

The question-answering CLI and evaluation harness are still to be implemented.
Do not claim an application or benchmark result exists until its command has
been run. Once tests are added, also run `uv run --group dev pytest`.
