# Corpus and index audit

Run the complete audit from the repository root:

```bash
uv run python scripts/audit_index.py
```

The command exits non-zero if any required check fails. It validates source and
index checksums, manifest/index work parity, passage IDs and foreign keys,
section and passage counts, Gutenberg wrapper leakage, content types, and the
required novel, collection-story and His Last Bow representation. It also
prints counts per work and content type, passages below 100 characters, and
possible duplicate stories.

## Current result

The audited index has 17 works, 3,457 passages, four novels with 55 chapters,
four collections with 48 stories, eight individual His Last Bow stories, and
one Doyle biography with 725 passages. The biography is labelled `biography`
in `data/corpus.json` and `books.content_type`; all Sherlock fiction uses a
fiction content type.

The audit passes with two warnings:

- `hound-of-the-baskervilles:009:0029` is 75 characters long. Its complete text
  is the concluding sentence of Dr. Watson's ninth report and does not indicate
  a parsing defect.
- Six unlisted Gutenberg texts are present under `data/books/` but excluded
  from the manifest and index: Alice in Wonderland, Count of Monte Cristo,
  Dracula, Frankenstein, The Great Gatsby, and Pride and Prejudice.

No duplicate or near-duplicate stories were detected.

## Parsing corrections

The audit exposed legacy Gutenberg material inside the modern wrapper. Older
sources contain inner `Produced by...` credits and trailers such as
`End of Project Gutenberg's...`; previously these were parsed as book text.
Cleaning now removes those blocks. Removing His Last Bow's credit block reduced
that work from 25 to 24 passages.

Chapter parsing now ends a chapter before a following `PART` divider, preventing
part headings and titles from being attached to the previous story or chapter.
It also preserves legitimate one-word titles such as *Danger* and *Darkness*.

The manifest now pins `expected_section_count` and `content_type` for every
work. Index schema version 2 stores `books.content_type`, allowing the memoir
to be distinguished from fiction by application code.

These fixes did not change chunk sizes or embeddings. Ingestion still uses
1,800-character passages with 240 characters of overlap and the configured
`nomic-embed-text` 768-dimensional embedding model.
