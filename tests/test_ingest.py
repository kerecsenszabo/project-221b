from project_221b.corpus import load_corpus
from project_221b.ingest import clean_gutenberg_text, find_chapters


def test_clean_gutenberg_text_removes_legacy_header_and_footer() -> None:
    raw = b"""Header outside the body
*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***

Produced by A Volunteer

Example Story

The actual story begins here.

Second paragraph.

Third paragraph.

Fourth paragraph.

Fifth paragraph.

Sixth paragraph.

Seventh paragraph.

Eighth paragraph.

Ninth paragraph.

End of Project Gutenberg's Example Story, by Arthur Conan Doyle

*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***
License outside the body
"""

    cleaned, paragraphs = clean_gutenberg_text(raw)

    assert paragraphs[0:2] == ("Example Story", "The actual story begins here.")
    assert paragraphs[-1] == "Ninth paragraph."
    assert "Produced by" not in cleaned
    assert "Project Gutenberg" not in cleaned


def test_find_chapters_excludes_part_separators_and_keeps_one_word_titles() -> None:
    paragraphs = (
        "PART I.",
        "First Part",
        "Chapter 1",
        "Danger",
        "The first story beats.",
        "PART II.",
        "Second Part",
        "Chapter 1",
        "The Return",
        "The second story beats.",
    )

    chapters = find_chapters(paragraphs, "chapter")

    assert [chapter.title for chapter in chapters] == [
        "Chapter 1 — Danger",
        "Chapter 1 — The Return",
    ]
    assert chapters[0].paragraphs == ("The first story beats.",)
    assert chapters[1].paragraphs == ("The second story beats.",)


def test_manifest_pins_section_counts_and_distinguishes_memoir() -> None:
    manifest = load_corpus()
    books = {book.book_id: book for book in manifest.books}

    assert books["study-in-scarlet"].expected_section_count == 14
    assert books["valley-of-fear"].expected_section_count == 14
    assert books["memories-and-adventures"].content_type == "biography"
    assert sum(book.content_type == "biography" for book in manifest.books) == 1
