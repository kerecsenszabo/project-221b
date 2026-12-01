"""Audit the pinned Project 221B corpus and generated SQLite index."""

from __future__ import annotations

import argparse
import hashlib
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project_221b.config import settings
from project_221b.corpus import BookSpec, load_corpus
from project_221b.ingest import (
    SCHEMA_VERSION,
    canonical_text_sha256,
    clean_gutenberg_text,
    find_chapters,
)

NOVEL_IDS = {
    "study-in-scarlet",
    "sign-of-the-four",
    "hound-of-the-baskervilles",
    "valley-of-fear",
}
COLLECTION_IDS = {
    "adventures-of-sherlock-holmes",
    "memoirs-of-sherlock-holmes",
    "return-of-sherlock-holmes",
    "case-book-of-sherlock-holmes",
}
HIS_LAST_BOW_STORY_IDS = {
    "wisteria-lodge",
    "cardboard-box",
    "red-circle",
    "bruce-partington-plans",
    "dying-detective",
    "lady-frances-carfax",
    "devils-foot",
    "his-last-bow",
}
MEMOIR_ID = "memories-and-adventures"
PASSAGE_ID = re.compile(r"^(?P<book>.+):(?P<chapter>\d{3}):(?P<ordinal>\d{4})$")
GUTENBERG_BOILERPLATE = re.compile(
    r"(?im)(?:"
    r"^\s*this ebook is for the use of anyone|"
    r"^\s*produced by(?::|\s)|"
    r"^\s*end of (?:the )?project gutenberg|"
    r"^\s*project gutenberg-tm|"
    r"\*{3}.*project gutenberg.*\*{3}"
    r")"
)


@dataclass(frozen=True)
class ParsedSection:
    index: int
    title: str
    text: str
    tokens: tuple[str, ...]
    vocabulary: frozenset[str]
    normalized_sha256: str


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def check(self, condition: bool, message: str, detail: str | None = None) -> None:
        if condition:
            print(f"PASS  {message}")
            return
        text = message if detail is None else f"{message}: {detail}"
        self.errors.append(text)
        print(f"FAIL  {text}")

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"WARN  {message}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.corpus_manifest_path,
        help="corpus manifest (default: data/corpus.json)",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=settings.index_path,
        help="SQLite index (default: data/index/passages.sqlite3)",
    )
    parser.add_argument(
        "--short-passage-chars",
        type=int,
        default=100,
        help="report passages shorter than this (default: 100)",
    )
    return parser.parse_args(argv)


def table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}


def parse_source(spec: BookSpec, path: Path) -> tuple[int, tuple[ParsedSection, ...]]:
    _, paragraphs = clean_gutenberg_text(path.read_bytes())
    if spec.chapter_style == "whole":
        chapters = ((1, spec.title, paragraphs),)
    else:
        chapters = tuple(
            (chapter.index, chapter.title, chapter.paragraphs)
            for chapter in find_chapters(paragraphs, spec.chapter_style)
        )

    sections: list[ParsedSection] = []
    for section_index, title, section_paragraphs in chapters:
        text = "\n\n".join(section_paragraphs)
        tokens = tuple(re.findall(r"[a-z0-9]+", text.lower()))
        normalized = " ".join(tokens)
        sections.append(
            ParsedSection(
                index=section_index,
                title=title,
                text=text,
                tokens=tokens,
                vocabulary=frozenset(tokens),
                normalized_sha256=hashlib.sha256(normalized.encode()).hexdigest(),
            )
        )
    return len(paragraphs), tuple(sections)


def possible_duplicate_sections(
    sections: Sequence[tuple[str, ParsedSection]],
) -> list[tuple[str, str, float]]:
    matches: list[tuple[str, str, float]] = []
    normalized_groups: dict[str, list[str]] = defaultdict(list)
    for book_id, section in sections:
        label = f"{book_id}:{section.index:03d} {section.title}"
        normalized_groups[section.normalized_sha256].append(label)
    for labels in normalized_groups.values():
        if len(labels) > 1:
            for index, label in enumerate(labels[1:], start=1):
                matches.append((labels[0], label, 1.0))

    for left_index, (left_book, left) in enumerate(sections):
        if len(left.tokens) < 100:
            continue
        for right_book, right in sections[left_index + 1 :]:
            if len(right.tokens) < 100:
                continue
            union_size = len(left.vocabulary | right.vocabulary)
            if not union_size:
                continue
            overlap = len(left.vocabulary & right.vocabulary)
            containment = overlap / min(len(left.vocabulary), len(right.vocabulary))
            jaccard = overlap / union_size
            if containment >= 0.98 and jaccard >= 0.80:
                left_label = f"{left_book}:{left.index:03d} {left.title}"
                right_label = f"{right_book}:{right.index:03d} {right.title}"
                matches.append((left_label, right_label, jaccard))
    return sorted(set(matches), key=lambda item: (-item[2], item[0], item[1]))


def audit(
    manifest_path: Path, index_path: Path, short_passage_chars: int
) -> Report:
    report = Report()
    manifest = load_corpus(manifest_path)
    specs = {book.book_id: book for book in manifest.books}

    print(f"Manifest: {manifest_path.resolve()} ({manifest.version})")
    print(f"Index:    {index_path.resolve()}")
    print()

    report.check(index_path.exists(), "SQLite index exists", str(index_path))
    if not index_path.exists():
        return report

    parsed_sections: dict[str, tuple[int, tuple[ParsedSection, ...]]] = {}
    source_hashes: dict[str, str] = {}
    for spec in manifest.books:
        source_path = settings.books_dir / spec.raw_filename
        if not source_path.exists():
            report.check(False, "source file exists", f"{spec.book_id}: {source_path}")
            continue
        digest = canonical_text_sha256(source_path.read_bytes())
        source_hashes[spec.book_id] = digest
        report.check(
            digest == spec.source_sha256,
            f"source checksum {spec.book_id}",
            f"expected {spec.source_sha256}, got {digest}",
        )
        try:
            parsed_sections[spec.book_id] = parse_source(spec, source_path)
        except (OSError, ValueError) as exc:
            report.check(False, f"source parses {spec.book_id}", str(exc))

    expected_files = {spec.raw_filename for spec in manifest.books}
    actual_files = {
        path.name
        for path in settings.books_dir.glob("*.txt")
        if path.is_file()
    }
    unexpected_files = sorted(actual_files - expected_files)
    if unexpected_files:
        report.warn(
            "unlisted source files are present but excluded from the index: "
            + ", ".join(unexpected_files)
        )

    connection = sqlite3.connect(f"file:{index_path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        required_tables = {"index_metadata", "books", "chapters", "passages"}
        existing_tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        missing_tables = sorted(required_tables - existing_tables)
        report.check(not missing_tables, "required index tables exist", ", ".join(missing_tables))
        if missing_tables:
            return report

        book_columns = table_columns(connection, "books")
        content_type_column = "content_type" if "content_type" in book_columns else "NULL"
        report.check(
            "content_type" in book_columns,
            "books table distinguishes content type",
            "run ingestion to rebuild with schema version 2",
        )
        rows = list(
            connection.execute(
                f"""
                SELECT book_id, gutenberg_id, title, author, {content_type_column}
                    AS content_type, source_sha256, chapter_count, passage_count
                FROM books
                ORDER BY book_id
                """
            )
        )
        books_by_id = {row["book_id"]: row for row in rows}
        chapters = list(
            connection.execute(
                """
                SELECT book_id, chapter_index, title, passage_count
                FROM chapters
                ORDER BY book_id, chapter_index
                """
            )
        )
        chapters_by_book: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for chapter in chapters:
            chapters_by_book[chapter["book_id"]].append(chapter)
        passages = list(
            connection.execute(
                """
                SELECT passage_id, book_id, chapter_index, chapter, ordinal, text
                FROM passages
                ORDER BY book_id, chapter_index, ordinal
                """
            )
        )
        metadata = {
            row["key"]: row["value"]
            for row in connection.execute("SELECT key, value FROM index_metadata")
        }
        schema_version = connection.execute("PRAGMA user_version").fetchone()[0]

        expected_ids = set(specs)
        indexed_ids = set(books_by_id)
        report.check(
            indexed_ids == expected_ids,
            "all and only manifest works are indexed",
            f"missing={sorted(expected_ids - indexed_ids)}, "
            f"unexpected={sorted(indexed_ids - expected_ids)}",
        )
        report.check(
            metadata.get("book_count") == str(len(specs)),
            "metadata book count matches manifest",
            f"expected {len(specs)}, got {metadata.get('book_count')}",
        )
        report.check(
            metadata.get("corpus_version") == manifest.version,
            "index corpus version matches manifest",
            f"expected {manifest.version}, got {metadata.get('corpus_version')}",
        )
        report.check(
            metadata.get("max_chars") == str(manifest.chunking.max_chars)
            and metadata.get("overlap_chars") == str(manifest.chunking.overlap_chars),
            "chunk configuration matches manifest",
        )
        report.check(
            metadata.get("schema_version") == str(SCHEMA_VERSION)
            and schema_version == SCHEMA_VERSION,
            "index schema version is current",
            f"code {SCHEMA_VERSION}, metadata {metadata.get('schema_version')}, "
            f"pragma {schema_version}",
        )

        indexed_hashes_match = all(
            book_id in books_by_id
            and books_by_id[book_id]["source_sha256"] == specs[book_id].source_sha256
            for book_id in expected_ids
        )
        report.check(indexed_hashes_match, "index checksums match manifest")

        passage_ids = [row["passage_id"] for row in passages]
        report.check(
            len(passage_ids) == len(set(passage_ids)),
            "passage IDs are unique",
            f"{len(passage_ids)} rows, {len(set(passage_ids))} unique",
        )
        malformed_ids: list[str] = []
        orphan_passages: list[str] = []
        title_mismatches: list[str] = []
        chapter_lookup = {
            (chapter["book_id"], chapter["chapter_index"]): chapter for chapter in chapters
        }
        ordinals_by_section: dict[tuple[str, int], list[int]] = defaultdict(list)
        for passage in passages:
            match = PASSAGE_ID.fullmatch(passage["passage_id"])
            if (
                match is None
                or match.group("book") != passage["book_id"]
                or int(match.group("chapter")) != passage["chapter_index"]
                or int(match.group("ordinal")) != passage["ordinal"]
            ):
                malformed_ids.append(passage["passage_id"])
            chapter = chapter_lookup.get((passage["book_id"], passage["chapter_index"]))
            if passage["book_id"] not in books_by_id or chapter is None:
                orphan_passages.append(passage["passage_id"])
            elif passage["chapter"] != chapter["title"]:
                title_mismatches.append(passage["passage_id"])
            ordinals_by_section[(passage["book_id"], passage["chapter_index"])].append(
                passage["ordinal"]
            )
        report.check(not malformed_ids, "passage IDs match their work/chapter/ordinal")
        report.check(
            not orphan_passages,
            "every passage belongs to a valid work and chapter or story",
            ", ".join(orphan_passages[:10]),
        )
        report.check(
            not title_mismatches,
            "passage chapter titles match chapter rows",
            ", ".join(title_mismatches[:10]),
        )
        bad_ordinals = [
            f"{book_id}:{chapter_index}"
            for (book_id, chapter_index), ordinals in ordinals_by_section.items()
            if sorted(ordinals) != list(range(1, len(ordinals) + 1))
        ]
        report.check(not bad_ordinals, "passage ordinals are contiguous")

        actual_chapter_passages = Counter(
            (passage["book_id"], passage["chapter_index"]) for passage in passages
        )
        chapter_count_mismatches = [
            f"{chapter['book_id']}:{chapter['chapter_index']}"
            for chapter in chapters
            if chapter["passage_count"]
            != actual_chapter_passages[(chapter["book_id"], chapter["chapter_index"])]
        ]
        actual_book_passages = Counter(passage["book_id"] for passage in passages)
        book_count_mismatches = [
            book_id
            for book_id, row in books_by_id.items()
            if row["passage_count"] != actual_book_passages[book_id]
        ]
        report.check(
            not chapter_count_mismatches,
            "chapter passage counts match indexed passages",
            ", ".join(chapter_count_mismatches),
        )
        report.check(
            not book_count_mismatches,
            "work passage counts match indexed passages",
            ", ".join(book_count_mismatches),
        )
        report.check(
            metadata.get("passage_count") == str(len(passages)),
            "metadata passage count matches passages table",
            f"expected {len(passages)}, got {metadata.get('passage_count')}",
        )

        section_count_errors: list[str] = []
        title_errors: list[str] = []
        for book_id, spec in specs.items():
            parsed = parsed_sections.get(book_id)
            indexed_chapters = chapters_by_book.get(book_id, [])
            indexed_book = books_by_id.get(book_id)
            parsed_count = len(parsed[1]) if parsed else -1
            indexed_count = indexed_book["chapter_count"] if indexed_book else -1
            table_count = len(indexed_chapters)
            distinct_index_count = len(
                {
                    passage["chapter_index"]
                    for passage in passages
                    if passage["book_id"] == book_id
                }
            )
            if {
                parsed_count,
                indexed_count,
                table_count,
                distinct_index_count,
                spec.expected_section_count,
            } != {spec.expected_section_count}:
                section_count_errors.append(
                    f"{book_id}: expected {spec.expected_section_count}, "
                    f"parsed {parsed_count}, books {indexed_count}, "
                    f"chapters {table_count}, indexed sections {distinct_index_count}"
                )
            if parsed:
                parsed_titles = [section.title for section in parsed[1]]
                indexed_titles = [chapter["title"] for chapter in indexed_chapters]
                if parsed_titles != indexed_titles:
                    title_errors.append(book_id)
        report.check(
            not section_count_errors,
            "chapter and story counts match parsed source",
            "; ".join(section_count_errors),
        )
        report.check(
            not title_errors,
            "chapter and story titles match parsed source",
            ", ".join(title_errors),
        )

        boilerplate_hits: list[str] = []
        for passage in passages:
            match = GUTENBERG_BOILERPLATE.search(passage["text"])
            if match:
                excerpt = " ".join(match.group(0).split())[:120]
                boilerplate_hits.append(f"{passage['passage_id']}: {excerpt}")
        report.check(
            not boilerplate_hits,
            "indexed passages contain no Gutenberg boilerplate",
            "; ".join(boilerplate_hits[:10]),
        )

        memoir_spec = specs.get(MEMOIR_ID)
        memoir_row = books_by_id.get(MEMOIR_ID)
        memoir_is_distinct = (
            memoir_spec is not None
            and memoir_spec.content_type == "biography"
            and memoir_row is not None
            and memoir_row["content_type"] == "biography"
            and all(
                row["content_type"] != "biography"
                for book_id, row in books_by_id.items()
                if book_id != MEMOIR_ID
            )
        )
        report.check(
            memoir_is_distinct,
            "Doyle memoir is explicitly distinguished from Sherlock fiction",
            "expected one biography content type for memories-and-adventures",
        )

        novel_ids = {spec.book_id for spec in manifest.books if spec.content_type == "novel"}
        collection_ids = {
            spec.book_id
            for spec in manifest.books
            if spec.content_type == "short_story_collection"
        }
        individual_ids = {
            spec.book_id
            for spec in manifest.books
            if spec.content_type == "individual_story"
        }
        report.check(novel_ids == NOVEL_IDS, "all four Sherlock novels are represented")
        report.check(
            collection_ids == COLLECTION_IDS,
            "all Sherlock story collections are represented",
        )
        report.check(
            individual_ids == HIS_LAST_BOW_STORY_IDS,
            "all eight individual His Last Bow stories are represented",
        )
        collection_sections = sum(
            len(parsed_sections[book_id][1])
            for book_id in COLLECTION_IDS
            if book_id in parsed_sections
        )
        report.check(
            collection_sections > 0,
            "collection stories are parsed into citable sections",
            f"{collection_sections} stories",
        )

        print("\nCounts by work")
        print(
            f"{'work':36} {'type':24} {'sections':>8} {'passages':>8} "
            f"{'source':>6} {'index':>5}"
        )
        for spec in manifest.books:
            row = books_by_id.get(spec.book_id)
            parsed_count = len(parsed_sections.get(spec.book_id, (-1, ()))[1])
            passage_count = actual_book_passages[spec.book_id]
            source_status = "OK" if source_hashes.get(spec.book_id) == spec.source_sha256 else "FAIL"
            index_status = "OK" if row is not None else "MISS"
            print(
                f"{spec.book_id:36} {spec.content_type:24} {parsed_count:8d} "
                f"{passage_count:8d} {source_status:>6} {index_status:>5}"
            )

        print("\nSummary by content type")
        content_types = sorted({spec.content_type for spec in manifest.books})
        print(f"{'content type':24} {'works':>6} {'sections':>9} {'passages':>9}")
        for content_type in content_types:
            type_specs = [spec for spec in manifest.books if spec.content_type == content_type]
            type_sections = sum(
                len(parsed_sections.get(spec.book_id, (-1, ()))[1]) for spec in type_specs
            )
            type_passages = sum(actual_book_passages[spec.book_id] for spec in type_specs)
            print(
                f"{content_type:24} {len(type_specs):6d} {type_sections:9d} "
                f"{type_passages:9d}"
            )

        print(f"\nSuspiciously short passages (< {short_passage_chars} characters)")
        short_passages = [
            passage for passage in passages if len(passage["text"].strip()) < short_passage_chars
        ]
        if short_passages:
            for passage in short_passages:
                preview = " ".join(passage["text"].split())[:120]
                report.warn(
                    f"short passage {passage['passage_id']} "
                    f"({len(passage['text'].strip())} chars): {preview}"
                )
        else:
            print("None")

        print("\nPossible duplicated stories")
        all_sections = [
            (book_id, section)
            for book_id, (_, sections) in parsed_sections.items()
            for section in sections
        ]
        duplicates = possible_duplicate_sections(all_sections)
        if duplicates:
            for left, right, similarity in duplicates:
                report.warn(
                    f"possible duplicate story ({similarity:.3f} vocabulary overlap): "
                    f"{left} <> {right}"
                )
        else:
            print("None")

        embedding_models = {
            row["embedding_model"]
            for row in connection.execute("SELECT DISTINCT embedding_model FROM passages")
        }
        embedding_dimensions = {
            row["embedding_dimension"]
            for row in connection.execute("SELECT DISTINCT embedding_dimension FROM passages")
        }
        report.check(
            embedding_models
            <= {metadata.get("embedding_model"), settings.embedding_model},
            "passages use the configured embedding model",
            f"index models={sorted(embedding_models)}, configured={settings.embedding_model}",
        )
        report.check(
            embedding_dimensions
            <= {int(metadata.get("embedding_dimension", "0"))},
            "passages use one embedding dimension",
            f"dimensions={sorted(embedding_dimensions)}",
        )
    finally:
        connection.close()

    print()
    if report.errors:
        print(f"Audit FAILED: {len(report.errors)} error(s), {len(report.warnings)} warning(s)")
    else:
        print(f"Audit PASSED: {len(report.warnings)} warning(s)")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = audit(args.manifest, args.index, args.short_passage_chars)
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
