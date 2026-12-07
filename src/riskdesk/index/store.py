"""Qdrant collection: one point per chunk, two named vectors, filterable payload.

- "dense": cosine vector from the embedder (semantic similarity).
- "bm25":  sparse vector with Modifier.IDF (keyword relevance, IDF computed by Qdrant).
Hybrid search runs both as `prefetch` sub-queries and fuses them server-side with weighted
Reciprocal Rank Fusion, in a single request.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from riskdesk.config import Settings
from riskdesk.index import sparse
from riskdesk.index.embed import Embedder
from riskdesk.models import Chunk

NAMESPACE = uuid.UUID("6f1d3c52-2b1e-4f8e-9a57-0c6c1b0e7d11")


def point_id(chunk_id: str) -> str:
    # Qdrant ids must be ints or UUIDs. uuid5 is deterministic, so re-ingesting overwrites.
    return str(uuid.uuid5(NAMESPACE, chunk_id))


def make_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30
        )
    return (
        QdrantClient(location=":memory:")
        if settings.qdrant_path == ":memory:"
        else QdrantClient(path=settings.qdrant_path)
    )


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.avgdl = 1.0

    # ---------- schema ----------
    def ensure_collection(self, *, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                self.collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.embedder.dim,
                        distance=models.Distance.COSINE,
                        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
                metadata={"embedder": self.embedder.name, "avgdl": 1.0},
            )
            for key in ("doc_type", "authority", "trust", "doc_id"):
                self.client.create_payload_index(
                    self.collection, key, models.PayloadSchemaType.KEYWORD
                )
        self._load_meta()

    def _load_meta(self) -> None:
        # Collection metadata travels with the collection (local file or Qdrant Cloud).
        meta = self.client.get_collection(self.collection).config.metadata or {}
        self.avgdl = float(meta.get("avgdl", 1.0))
        stored = meta.get("embedder")
        if stored and stored != self.embedder.name:
            raise RuntimeError(
                f"collection was built with {stored}, but the embedder is "
                f"{self.embedder.name}; re-run ingest with --recreate"
            )

    # ---------- writes ----------
    def existing_hashes(self) -> dict[str, str]:
        hashes: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=256,
                offset=offset,
                with_payload=["chunk_id", "content_hash"],
                with_vectors=False,
            )
            for p in points:
                if p.payload and "chunk_id" in p.payload:
                    hashes[p.payload["chunk_id"]] = p.payload["content_hash"]
            if offset is None:
                return hashes

    def upsert(self, chunks: Sequence[Chunk], *, batch_size: int = 64) -> dict[str, int]:
        """Incremental: only changed chunks are embedded; chunks that disappeared are deleted.

        Unchanged chunks keep BM25 weights computed with the previous avgdl. That drift is
        small for incremental updates; run with recreate=True after large corpus changes.
        """
        all_texts = [c.text for c in chunks]
        self.avgdl = sparse.average_length(all_texts)
        before = self.existing_hashes()
        changed = [c for c in chunks if before.get(c.chunk_id) != c.content_hash]
        current_ids = {c.chunk_id for c in chunks}
        stale = [cid for cid in before if cid not in current_ids]

        for start in range(0, len(changed), batch_size):
            batch = changed[start : start + batch_size]
            dense = self.embedder.embed_documents([c.text for c in batch])
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=point_id(c.chunk_id),
                        vector={"dense": d, "bm25": sparse.doc_vector(c.text, self.avgdl)},
                        payload=c.model_dump(),
                    )
                    for c, d in zip(batch, dense, strict=True)
                ],
            )
        if stale:
            self.client.delete(
                self.collection,
                points_selector=models.PointIdsList(points=[point_id(s) for s in stale]),
            )
        self.client.update_collection(
            self.collection, metadata={"avgdl": self.avgdl, "embedder": self.embedder.name}
        )
        return {"total": len(chunks), "embedded": len(changed), "deleted": len(stale)}

    # ---------- reads ----------
    @staticmethod
    def build_filter(
        doc_types: Sequence[str] | None = None, exclude_untrusted: bool = False
    ) -> models.Filter:
        must: list[Any] = []
        must_not: list[Any] = []
        if doc_types:
            must.append(
                models.FieldCondition(key="doc_type", match=models.MatchAny(any=list(doc_types)))
            )
        if exclude_untrusted:
            must_not.append(
                models.FieldCondition(key="trust", match=models.MatchValue(value="public_comment"))
            )
        return models.Filter(must=must or None, must_not=must_not or None)

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int = 10,
        doc_types: Sequence[str] | None = None,
        exclude_untrusted: bool = False,
        weights: tuple[float, float] = (1.0, 1.0),
    ) -> list[tuple[Chunk, float]]:
        flt = self.build_filter(doc_types, exclude_untrusted)
        dense_q = self.embedder.embed_query(query)
        sparse_q = sparse.query_vector(query)
        if mode == "dense":
            res = self.client.query_points(
                self.collection,
                query=dense_q,
                using="dense",
                query_filter=flt,
                limit=limit,
                with_payload=True,
            )
        elif mode == "sparse":
            res = self.client.query_points(
                self.collection,
                query=sparse_q,
                using="bm25",
                query_filter=flt,
                limit=limit,
                with_payload=True,
            )
        elif mode == "hybrid":
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=dense_q, using="dense", filter=flt, limit=limit * 3),
                    models.Prefetch(query=sparse_q, using="bm25", filter=flt, limit=limit * 3),
                ],
                query=models.RrfQuery(rrf=models.Rrf(k=60, weights=list(weights))),
                limit=limit,
                with_payload=True,
            )
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return [(Chunk(**p.payload), float(p.score)) for p in res.points if p.payload]

    def get_document_chunks(self, doc_id: str) -> list[Chunk]:
        points, _ = self.client.scroll(
            self.collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            ),
            limit=200,
            with_payload=True,
        )
        chunks = [Chunk(**p.payload) for p in points if p.payload]
        return sorted(chunks, key=lambda c: c.chunk_id)
