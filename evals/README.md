# Project 221B benchmark

`benchmark.json` contains 30 manually labelled cases for corpus version
`sherlock-canon-v1`. It has exactly the requested category mix:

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
