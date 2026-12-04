# Project 221B benchmark

`benchmark.json` contains 30 manually labelled cases for corpus version
`sherlock-canon-v1`. Benchmark version `1.3` completed an evidence audit that
corrected unsupported premises, strengthened weak quotations and made questions
ask for the specific facts supported by their labelled evidence. Case IDs and
the category distribution remain stable. It has exactly the requested category
mix:

| Category | Cases |
| --- | ---: |
| `case_plot_clue` | 8 |
| `character_relationship` | 5 |
| `quotation_story_identification` | 5 |
| `cross_story_comparison` | 4 |
| `doyle_autobiography` | 4 |
| `refusal` | 4 |

Each case has a stable `id`, category, question, expected status, expected
claims, rationale, and `gold_evidence`. Each evidence item names a manifest
`work_id`, human-readable story/chapter location, and short exact quotation.
Evidence is deliberately stored as source text and a work/location pair, never
as an index passage ID; rebuilding the retrieval index therefore does not
change benchmark labels.

## Evidence labelling

Answerable claims are grounded in the local pinned source files under
`data/books/`. Quotations were checked as exact substrings of those files and
were selected to be short enough to find again by searching the work. Location
labels identify the story or chapter for a reader; they are not machine passage
IDs. Doyle autobiography cases use only `memories-and-adventures`, keeping
biographical evidence distinct from fictional works. Refusal cases have
`expected_status: insufficient_evidence` and no gold evidence, because they ask
for information outside the fixed corpus or facts the corpus does not establish.

## Adding cases

1. Add a new case object with a never-before-used ID. Do not renumber or reuse
   existing IDs.
2. Use one of the six category strings above and keep the established category
   labels and existing case wording, claims, quotations, locations, and
   rationales unchanged. Corrections should be made as a deliberate benchmark
   versioned change, not silently folded into an unrelated addition.
3. For an answerable case, verify every quote by searching the corresponding
   manifest source file in `data/books/`; copy its exact spelling and
   punctuation. Give the relevant work ID and story/chapter location, and make
   sure the quoted passage actually supports the expected claim.
4. For a refusal, ask for a fact absent from the fixed corpus, set status to
   `insufficient_evidence`, use an empty evidence list, and explain why the
   corpus cannot support the answer.
5. Keep `corpus_version` aligned with `data/corpus.json`. If a pinned source
   changes, follow the corpus rules: verify the source/checksum and update the
   corpus version and benchmark intentionally.

## Running and scoring

The benchmark validates the schema, work IDs and exact source quotations before
calling the answer pipeline. Run it with:

```bash
uv run project-221b-eval --output evals/results-new-run.json
```

The result file records each answer, citation and failure type. Aggregate metrics
are kept separate so they answer different questions:

- **status accuracy** checks whether the pipeline answered or refused as labelled;
- **answerable answer rate** measures how often supported questions were answered;
- **refusal accuracy** protects the four out-of-corpus cases;
- **gold evidence case rate** checks whether a retrieved passage contains one of
  the labelled quotations;
- **citation gold case rate** applies the same check to passages cited in the
  final response;
- **latency** provides a practical baseline for later iterations.

Gold evidence matching normalizes line wrapping for index passages but preserves
word order and punctuation. Label validation still checks every benchmark quote
as an exact substring of the corresponding raw local source.

## Recorded runs and iteration

The original dense-retrieval and one-shot generation pipeline was evaluated
against benchmark 1.3. It was then re-run after successive focused changes:

- hybrid dense/BM25 retrieval, reciprocal-rank fusion, section hints and exact
  phrase matching;
- generic JSON output with Ollama thinking disabled, which prevents the local
  `granite4.2:3b` model from returning empty structured answers or leaking its
  reasoning into the response.
- deduplicating identical extracted answer candidates while retaining the first
  ranked source, which prevents redundant citations from adjacent passages.

| Metric | Run 1: baseline | Run 2: hybrid | Run 3: focused context |
| --- | ---: | ---: | ---: |
| Expected status matches | 9/30 | 21/30 | 30/30 |
| Status accuracy | 30.0% | 70.0% | 100.0% |
| Answerable answer rate | 19.2% | 65.4% | 100.0% |
| Refusal accuracy | 100.0% | 100.0% | 100.0% |
| Gold evidence retrieved | 38.5% | 57.7% | 92.3% |
| Gold evidence cited | 15.4% | 46.2% | 88.5% |
| Average latency | 10.1 s | 15.1 s | 13.2 s |

Run 1 is the original dense-retrieval baseline. Run 2 adds hybrid dense/BM25
retrieval, reciprocal-rank fusion, section hints, exact phrase matching and
generation changes. Run 3 adds ordinal story metadata, local section fusion,
focused evidence spans, answer candidates and deduplicated candidate values.
These are three runs of benchmark 1.3, not three benchmark versions. The full
per-case outputs are
`benchmark-run-1-baseline.json`, `benchmark-run-2-hybrid.json` and
`benchmark-run-3-focused-context.json`.
