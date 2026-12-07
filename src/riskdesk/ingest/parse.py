"""Turn source files into Document objects.

Two input formats:
- Markdown with YAML front matter (the curated corpus and everything the fetchers write).
- HTML (official pages such as govinfo), converted to Markdown-ish text with headings kept.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

import yaml

from riskdesk.models import Document
from riskdesk.security import sanitize


class FrontMatterError(ValueError):
    pass


def parse_markdown(raw: str, *, origin: str = "<string>") -> Document:
    if not raw.startswith("---\n"):
        raise FrontMatterError(f"{origin}: missing front matter")
    try:
        _, header, body = raw.split("---\n", 2)
    except ValueError as exc:
        raise FrontMatterError(f"{origin}: unterminated front matter") from exc
    meta = yaml.safe_load(header) or {}
    # YAML turns 2025-05-29 into a date object; the model wants strings.
    meta = {k: (str(v) if k == "date" else v) for k, v in meta.items()}
    return Document(**meta, body=sanitize(body).strip())


def load_corpus(directory: Path) -> list[Document]:
    docs = [
        parse_markdown(p.read_text(encoding="utf-8"), origin=p.name)
        for p in sorted(directory.rglob("*.md"))
    ]
    ids = [d.id for d in docs]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate document ids: {sorted(duplicates)}")
    return docs


class _HTMLToText(HTMLParser):
    """Keeps headings as '## ' lines and paragraphs as blank-line separated text."""

    _BLOCK: ClassVar[frozenset[str]] = frozenset({"p", "div", "li", "br", "tr", "section"})
    _SKIP: ClassVar[frozenset[str]] = frozenset(
        {"script", "style", "nav", "header", "footer", "noscript"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip_depth = 0
        self._in_heading = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in {"h1", "h2", "h3", "h4"}:
            self.out.append("\n\n## ")
            self._in_heading = True
        elif tag in self._BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in {"h1", "h2", "h3", "h4"}:
            self.out.append("\n")
            self._in_heading = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = " ".join(data.split())
        if text:
            self.out.append(text + ("" if self._in_heading else " "))


def html_to_text(html: str) -> str:
    parser = _HTMLToText()
    parser.feed(html)
    lines = [line.rstrip() for line in "".join(parser.out).splitlines()]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return sanitize(text).strip()
