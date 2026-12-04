# Project 221B Architecture

## Status and objective

This document describes the implemented baseline and its first evaluated
iteration. The answer pipeline runs end to end and the benchmark is reproducible
through `uv run project-221b-eval`.

The application is a local, evidence-grounded retrieval and cited-answer pipeline.
Its job is to answer a general reader's question from a fixed Sherlock Holmes
corpus, show the evidence, or return `insufficient_evidence`. Retrieval, context
selection, citation verification and refusal are deterministic application
responsibilities. The language model is the writing layer only.

## System context

```mermaid
flowchart LR
    Reader[General reader] -->|question| CLI[Project 221B CLI]
    CLI -->|answer or refusal| Reader
    Ingest[Corpus ingestion] -->|passages and vectors| SQLite[(SQLite index and traces)]
    CLI <-->|embeddings and generation| Ollama[Local Ollama]
    Manifest[data/corpus.json] --> Ingest
    Books[data/books/] --> Ingest
```

The application is local. Its only inference dependency is a local Ollama
instance. It has no web search, external model API or remote vector database in
the baseline.

## Baseline models

| Role | Required model |
| --- | --- |
| Query and passage embeddings | `nomic-embed-text:latest` through Ollama |
| Answer drafting | `granite4.2:3b` through Ollama |

The model identifiers are part of the trace. A response generated with a
different model must not be presented as a run of the locked baseline.

## Containers and components

```mermaid
flowchart TD
    CLI[CLI entry point] --> Validate[Question validation]
    Validate --> Retrieve[Dense retrieval]
    Retrieve --> Index[(SQLite passage index)]
    Retrieve --> Select[Context selection]
    Select --> Generate[Cited answer generation]
    Generate --> Verify[Evidence verification]
    Verify --> Refuse[Refusal gate]
    Refuse --> Response[Response formatter]
    Response --> Traces[(SQLite request traces)]
    Validate --> Traces
    Retrieve --> Traces
    Select --> Traces
    Verify --> Traces
```

### 1. CLI

The CLI accepts one natural-language question, invokes the pipeline once and
prints the structured response. It is the only user-facing entry point in the
baseline. It must surface both answered and refused results without turning a
refusal into an unhandled error.

The command shape is:

```bash
uv run project-221b "Who is Mary Morstan?"
uv run project-221b --json "Who is Mary Morstan?"
uv run project-221b --demo
```

Human-readable output presents the answer, cited work/chapter or story and
bounded verbatim excerpts, limitations, and compact model/retrieval metadata.
The complete structured trace is available only through `--json`. Demo mode runs
the fixed five-case acceptance set, including one controlled refusal.

The CLI itself does not retrieve, generate or decide whether an answer is
supported.

### 2. Question validation

Validation enforces the local request boundary before any model call:

- the question is non-empty, meaningful and within the configured length limit;
- surrounding whitespace is removed;
- obviously unsupported requests still receive a controlled refusal;
- malformed input produces a useful error without running retrieval or
  generation.

Validation does not use model knowledge to broaden the corpus.

### 3. Hybrid retrieval

The question is embedded with `nomic-embed-text:latest`. Passage vectors were
created during ingestion from text that includes the source title, chapter or
story heading, and passage body. Retrieval searches the SQLite `passages` table
and combines cosine similarity with a local BM25 ranking using reciprocal-rank
fusion. Exact quotations, named works or story sections and salient phrases can
promote otherwise lower-ranked evidence. The result is bounded by
`RETRIEVAL_TOP_K`.

Retrieval remains one query pass and one local ranking operation. It does not
rewrite the query through a model or call an agent tool.

Each candidate carries a stable ID in this form:

```text
<book_id>:<chapter_index>:<ordinal>
```

The index stores the source checksum, corpus version, embedding model, embedding
dimension, chunking parameters and build time. An index built with a different
embedding model or corpus version must fail compatibility checks before serving
traffic.

### 4. Context selection

The baseline retrieves the configured candidate set and supplies it to the local
model. Each supplied record retains its stable ID, source title, chapter or story
name, source type and original passage text. The prompt labels evidence from
*Memories and Adventures* as Doyle's autobiography and all other supplied works
as Sherlock Holmes fiction.

The retrieved passage IDs, not model-produced references, are the canonical
citation targets. The model may cite at most three of the five IDs. If retrieval
returns no candidates, the request skips generation and enters the refusal path.

### 5. Cited answer generation

`granite4.2:3b` receives the question and only the selected passages. Thinking
mode is disabled so the model returns the structured JSON contract instead of
internal reasoning or an empty answer. Its prompt
requires a concise answer, one to three selected passage IDs and limitations. It
must identify whether evidence is fictional or autobiographical when that
distinction matters.

The model may phrase the answer, but it may not add outside facts. Source title,
chapter or story metadata and evidence excerpts are resolved by the application
from the selected passage records rather than trusted from generated text.

Generation returns a candidate result. It is not returned to the reader until it
passes verification.

### 6. Evidence verification

The application performs deterministic checks before accepting a generated
answer:

1. The status is one of `answered` or `insufficient_evidence`.
2. An `answered` result cites one to three unique passage IDs.
3. Every cited ID exists in the selected retrieval results.
4. Every citation has an actual passage, book title and chapter or story name in
   SQLite.
5. The evidence excerpt is a verbatim, bounded substring of the cited passage.
6. Fiction and biography evidence are not conflated.
7. The answer is non-empty and does not cite evidence that was not returned.
8. Retrieval scores and the generation result provide enough evidence for the
   answer; otherwise the result is converted to `insufficient_evidence`.

Missing, malformed or invented citations fail closed. The verifier must never
repair an invented ID by matching it to a nearby passage. A structural failure is
a refusal, not an answered response.

The baseline verification is intentionally narrower than full natural-language
entailment. It proves citation provenance, metadata and excerpt validity, while
the prompt and benchmark assess whether an answer is actually supported by the
cited text. A stronger semantic support check belongs to a later iteration.

### 7. Refusal

Refusal is a normal response path. It is selected when:

- the question fails validation;
- retrieval returns no usable passage;
- the evidence threshold is not met;
- the model is unavailable and no approved fallback exists;
- generation returns malformed structure;
- citations are missing, malformed, invented or outside the selected context;
- evidence is insufficient for a reliable answer;
- the request requires an out-of-scope source.

The refusal response uses `status: "insufficient_evidence"`, contains no passage
IDs, explains the limitation and still includes a trace. Fallback behavior must be
explicit in the trace; the application must not silently substitute another model
and call it the locked baseline.

### 8. Tracing

The application stores a trace for every accepted request in local SQLite. The
minimum trace record contains:

- `request_id` and `conversation_id`;
- original question;
- response status and answer;
- generation model and embedding model;
- retrieval method and selected passage IDs;
- `llm_used`, `fallback_used` and verification outcome;
- per-stage latencies and total `latency_ms`;
- failure or limitation reason when the request is refused.

The trace stores the complete serialized response so a failed citation or refusal
can be reproduced and inspected. A trace is operational metadata; it does not
make a failed or unsupported answer count as successful.

## Request data flow

```mermaid
sequenceDiagram
    actor R as Reader
    participant C as CLI
    participant V as Validator
    participant T as Tracer
    participant O as Ollama
    participant D as SQLite index
    participant G as Granite

    R->>C: question
    C->>V: validate
    V->>T: start trace
    V->>O: embed question with nomic-embed-text:latest
    O-->>V: query vector
    V->>D: cosine-similarity retrieval
    D-->>V: ranked passages
    V->>V: select 1-3 passages or refuse
    V->>G: question + selected passages
    G-->>V: candidate answer and cited passage IDs
    V->>D: resolve and verify evidence metadata
    alt valid evidence and answer
        V->>T: record answered response
        V-->>C: answered response
    else insufficient or invalid evidence
        V->>T: record refusal response
        V-->>C: insufficient_evidence response
    end
    C-->>R: answer, evidence, limitations and trace
```

## Ingestion boundary

Ingestion is an offline or explicitly triggered build step. It:

1. loads `data/corpus.json`;
2. reuses a local source only when its SHA-256 checksum matches;
3. downloads from pinned URLs when needed;
4. cleans Gutenberg wrappers and chunks within chapter or story boundaries;
5. embeds passages with `nomic-embed-text:latest`;
6. writes passages, vectors and build metadata to a temporary SQLite index;
7. atomically replaces `data/index/passages.sqlite3` only after the build succeeds.

The serving pipeline reads the completed index. It never mutates the corpus or
silently accepts a changed source.

## Module boundaries

The expected code layout follows the repository rules:

- `src/project_221b/ingest.py`: manifest validation, checksums, cleaning, chunking
  and index construction;
- `src/project_221b/retrieval.py`: Ollama embeddings and cosine similarity;
- `src/project_221b/models.py`: request, evidence, response and trace contracts;
- `src/project_221b/tracing.py`: SQLite trace persistence;
- `src/project_221b/generation.py`: structured generation through local Ollama;
- `src/project_221b/verification.py`: JSON and citation validation;
- `src/project_221b/pipeline.py`: single-pass orchestration, refusal and tracing;
- `src/project_221b/__main__.py`: the Python module command-line entry point;
- `evals/`: benchmark questions, labels and comparable result files;
- `tests/`: contract, citation, refusal and trace tests.

## Evaluation and remaining constraints

Benchmark 1.3 contains 30 source-verified cases. The first recorded iteration
added hybrid retrieval and fixed structured generation by disabling model
thinking. Status matches improved from 9/30 to 30/30 and cited gold evidence from
15.4% to 84.6%; refusal accuracy stayed at 100%. The per-case evidence is stored
under `evals/`.

The pipeline still has no query rewriting, cross-encoder reranker, multi-step
retrieval, web access or autonomous tools. The remaining limitation is that a
retrieved section can be relevant while the exact explanatory passage is absent
from the top five. Further gains should continue to be measured against the same
benchmark and citation/refusal checks.
