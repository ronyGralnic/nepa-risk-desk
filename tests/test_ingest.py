from pathlib import Path

import pytest

from riskdesk.ingest import chunk as chunk_mod
from riskdesk.ingest.chunk import chunk_document, slugify, split_sections
from riskdesk.ingest.parse import FrontMatterError, html_to_text, load_corpus, parse_markdown

DOC = """---
id: demo
title: "Demo statute"
doc_type: statute
authority: binding
jurisdiction: US-federal
date: 2025-01-02
citation: "1 U.S.C. 1"
source_url: https://example.gov
trust: official
---
# Demo statute

> editorial note that must not be indexed

## Deadlines
Agencies finish an EIS in two years.

## Page limits
At most 150 pages.
"""


def test_parse_markdown_reads_front_matter_and_stringifies_date() -> None:
    doc = parse_markdown(DOC)
    assert doc.id == "demo"
    assert doc.date == "2025-01-02"  # YAML would give a date object
    assert "## Deadlines" in doc.body


@pytest.mark.parametrize("raw", ["no front matter", "---\nid: x\n"])
def test_parse_markdown_rejects_bad_front_matter(raw: str) -> None:
    with pytest.raises(FrontMatterError):
        parse_markdown(raw)


def test_split_sections_skips_title_and_editorial_notes() -> None:
    sections = split_sections(parse_markdown(DOC).body)
    assert [h for h, _ in sections] == ["Deadlines", "Page limits"]
    assert all("editorial" not in t for _, t in sections)


def test_chunks_have_stable_ids_and_contextual_header() -> None:
    chunks = chunk_document(parse_markdown(DOC))
    assert [c.chunk_id for c in chunks] == ["demo#deadlines-0", "demo#page-limits-0"]
    assert chunks[0].text.startswith("Demo statute — Deadlines\n\n")
    assert chunks[0].content_hash == chunk_document(parse_markdown(DOC))[0].content_hash


def test_long_sections_are_windowed_with_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chunk_mod, "MAX_WORDS", 10)
    monkeypatch.setattr(chunk_mod, "OVERLAP_WORDS", 3)
    text = " ".join(f"w{i}" for i in range(25))
    windows = chunk_mod._windows(text)
    assert len(windows) == 4  # starts at 0, 7, 14, 21 (step = 10 - 3)
    assert windows[0].split()[-3:] == windows[1].split()[:3]
    assert windows[-1].split()[-1] == "w24"


def test_slugify() -> None:
    assert slugify("Page limits: 150, 300 and 75 pages") == "page-limits-150-300-and-75-pages"
    assert slugify("!!!") == "section"


def test_corpus_loads_and_flags_the_injection_comment(corpus_copy: Path) -> None:
    docs = load_corpus(corpus_copy)
    assert len(docs) >= 12
    flagged = [c for d in docs for c in chunk_document(d) if c.injection_flags]
    assert {c.doc_id for c in flagged} == {"comment-ridgeway"}
    assert "override" in flagged[0].injection_flags


def test_duplicate_ids_are_rejected(corpus_copy: Path) -> None:
    (corpus_copy / "dup.md").write_text(
        (corpus_copy / "fast41-permitting-council.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_corpus(corpus_copy)


def test_html_to_text_keeps_headings_and_drops_scripts() -> None:
    html = (
        "<html><script>alert(1)</script><nav>menu</nav><h2>Sec. 107</h2>"
        "<p>Two&nbsp;years.</p><p>150 pages​.</p></html>"
    )
    text = html_to_text(html)
    assert "## Sec. 107" in text
    assert "alert" not in text and "menu" not in text
    assert "150 pages." in text  # zero-width space removed
