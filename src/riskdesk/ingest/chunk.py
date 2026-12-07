"""Structure-aware chunking for legal text.

Rule: never cut across a '## ' section, because a legal section is the unit people cite.
Long sections are split on paragraph boundaries into windows of at most MAX_WORDS, with a
small overlap so a sentence near the cut is still retrievable from both sides.
Every chunk starts with a contextual header (document title + section) so the embedding
and BM25 see what the chunk is about even when the body never repeats it.
"""

from __future__ import annotations

import hashlib
import re

from riskdesk.models import Chunk, Document
from riskdesk.security import injection_signals

MAX_WORDS = 220
OVERLAP_WORDS = 40


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "section"


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return (heading, text) pairs. Text before the first '## ' is the 'overview'."""
    sections: list[tuple[str, str]] = []
    heading = "Overview"
    buf: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line[3:].strip(), []
        elif line.startswith("# ") or line.startswith("> "):
            continue  # document title and editorial notes are not content
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def _windows(text: str) -> list[str]:
    """Sliding word windows. Short sections stay whole (the common case)."""
    words = text.split()
    if len(words) <= MAX_WORDS:
        return [text]
    step = MAX_WORDS - OVERLAP_WORDS
    starts = range(0, len(words) - OVERLAP_WORDS, step)
    return [" ".join(words[i : i + MAX_WORDS]) for i in starts]


def chunk_document(doc: Document) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, text in split_sections(doc.body):
        slug = slugify(heading)
        for n, window in enumerate(_windows(text)):
            stored = f"{doc.title} — {heading}\n\n{window}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.id}#{slug}-{n}",
                    doc_id=doc.id,
                    section=heading,
                    text=stored,
                    title=doc.title,
                    doc_type=doc.doc_type,
                    authority=doc.authority,
                    trust=doc.trust,
                    date=doc.date,
                    citation=doc.citation,
                    source_url=doc.source_url,
                    content_hash=hashlib.sha256(stored.encode()).hexdigest()[:16],
                    injection_flags=injection_signals(window),
                )
            )
    return chunks
