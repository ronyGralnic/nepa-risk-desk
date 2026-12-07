"""Corpus -> chunks -> Qdrant. Idempotent: running it twice embeds nothing the second time."""

from __future__ import annotations

from pathlib import Path

from riskdesk.index.store import QdrantStore
from riskdesk.ingest.chunk import chunk_document
from riskdesk.ingest.parse import load_corpus
from riskdesk.models import Chunk


def build_chunks(corpus_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in load_corpus(corpus_dir):
        chunks.extend(chunk_document(doc))
    return chunks


def ingest(store: QdrantStore, corpus_dir: Path, *, recreate: bool = False) -> dict[str, int]:
    store.ensure_collection(recreate=recreate)
    chunks = build_chunks(corpus_dir)
    stats = store.upsert(chunks)
    stats["flagged"] = sum(1 for c in chunks if c.injection_flags)
    return stats
