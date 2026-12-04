# Project 221B Product Scope

## Product definition

Project 221B is a local, passage-grounded knowledge engine for a general reader
of Sherlock Holmes. It answers natural-language questions from a fixed corpus and
supports each answer with passages from that corpus.

The product is a reading companion, not an open-domain chatbot. The model writes
the response, while retrieval, citation validation and refusal remain explicit
application behavior.

## Intended user

The primary user is a general reader who knows some Sherlock Holmes stories and
wants to find, understand or compare information in the original texts. The user
does not need to know passage IDs, story order or retrieval terminology.

## Corpus boundary

Project 221B answers only from `data/corpus.json` and its checked-in source texts
under `data/books/`. The fixed corpus consists of:

- the four Sherlock Holmes novels;
- the canonical Sherlock Holmes story collections;
- the remaining canonical stories supplied as individual Project Gutenberg
  texts;
- Arthur Conan Doyle's autobiography, *Memories and Adventures*.

The manifest is the source of truth for Gutenberg IDs, source URLs, checksums and
corpus version. A source whose checksum does not match its pinned value is never
silently replaced.

The Sherlock stories are fiction. *Memories and Adventures* is Doyle's real-life
autobiography. Evidence from these two kinds of source must remain distinguishable
in retrieval, generation, verification and the returned response.

## Supported questions

Project 221B should support the following question classes:

1. **Case, character and event questions.** For example: what happened in a case,
   who did something, where an event occurred, or why a character acted in a
   particular way.
2. **Story and passage identification.** The reader can provide a clue, quotation
   or character and ask which story contains it. Exact quotation lookup is
   supported in principle by the same pipeline, although retrieval quality for
   this class must be measured separately.
3. **Character and relationship explanations across stories.** The engine can
   combine evidence from multiple stories to explain who a character is, how
   characters know one another, or how a relationship develops.
4. **Comparisons between cases and stories.** The engine can compare events,
   characters, clues or outcomes when the corpus contains evidence for each side
   of the comparison.
5. **Questions about Doyle's life and writing career.** These are answered from
   *Memories and Adventures* and must not be presented as evidence about the
   fictional Sherlock Holmes world.
6. **Controlled refusal.** If the corpus does not contain enough evidence for a
   reliable answer, the engine returns `insufficient_evidence` and explains the
   limitation.

Questions may be conversational, but the answer must remain grounded in the
selected passages. A helpful response may explain ambiguity, but it must not fill
gaps from model knowledge.

## Out of scope

The baseline does not support:

- adaptations, films, television, games, fan fiction or fan theories;
- author interviews, unpublished material or other external sources;
- biography claims that are not supported by *Memories and Adventures*;
- open-domain history, publishing or literary-criticism questions outside the
  autobiography;
- recommendation, summarisation or free-form creative writing over the corpus;
- web browsing or dynamic expansion of the corpus;
- multi-step tools, autonomous research or a general agent loop;
- claims that a source outside the fixed manifest supports an answer.

If a request needs one of these capabilities, the engine should explain that the
fixed corpus cannot answer it and return `insufficient_evidence`.

## Baseline

The baseline is one pass through a local hybrid retrieval pipeline:

1. Embed the question with
   `ollama/nomic-embed-text:latest`.
2. Search the local SQLite passage index with dense and BM25 rankings, then fuse
   them and apply exact section or phrase hints.
3. Select a small context of relevant passages.
4. Ask `ollama/granite4.2:3b` to write a concise answer using only those passages.
5. Verify the answer and its citations in application code.
6. Return the answer or refuse with `insufficient_evidence`.

No tool loop, model-generated query expansion or autonomous follow-up retrieval
is part of the baseline. The current iteration has been evaluated against the
same source-verified benchmark as the dense baseline.

## Response contract

Every request returns one response with the following fields.

| Field | Contract |
| --- | --- |
| `request_id` | Stable identifier for the individual request and stored trace. |
| `status` | Exactly `answered` or `insufficient_evidence`. |
| `answer` | A concise answer grounded in the returned evidence. For a refusal, a concise explanation that the corpus does not supply enough evidence. |
| `evidence` | Zero to three supporting passages. An `answered` response has one to three unique passage IDs; a refusal has no supporting passage IDs. |
| `evidence[].passage_id` | Stable passage ID taken from the retrieval result, never invented by the model. |
| `evidence[].metadata` | The source book title and the chapter or story name. Source metadata is resolved by the application. |
| `evidence[].excerpt` | A short verbatim excerpt from the cited passage that makes the support visible to the reader. |
| `limitations` | Zero or more explicit limitations, such as partial evidence, ambiguity, source type or a refusal reason. |
| `trace` | The model, embedding model, retrieval method, status, fallback state and latency. The trace may include additional operational fields. |

At least the following trace information is mandatory:

- generation model;
- embedding model;
- retrieval method;
- whether the model was used;
- whether a fallback path was used;
- end-to-end latency in milliseconds;
- retrieved passage IDs after context selection;
- citation verification outcome.

The evidence list is canonical. If the generated answer includes a citation that
is not present in the verified evidence list, or if the verified evidence list is
empty, the application must reject the answer and apply the refusal path.

## Answering rules

An `answered` response must:

- use only the selected corpus passages as factual support;
- stay within the question and the reader's likely need;
- cite one to three stable passage IDs;
- include the source metadata and a short excerpt for every cited passage;
- flag partial, ambiguous or conflicting evidence in `limitations`;
- distinguish fictional evidence from autobiographical evidence when both are
  relevant.

An `insufficient_evidence` response must:

- return no supporting passage IDs;
- avoid presenting unsupported facts as if they came from the corpus;
- explain the specific evidence gap or verification failure in `limitations`;
- retain the trace so the failure can be inspected.

## Success criteria

The scope is met when a reader can ask each supported question class through one
local CLI and receive either a concise, correctly cited answer or a justified
refusal. The benchmark must measure answer quality, citation validity, evidence
relevance and appropriate refusal behavior separately. A fluent answer without
valid corpus citations does not count as a successful answer.
