"""Retrieval = Qdrant hybrid search + rerank + evidence gate.

The gate is what lets the answer layer say "I don't know": if the best evidence does not
share enough meaningful terms with the question, we return no hits instead of weak ones.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from riskdesk.index import sparse
from riskdesk.index.store import QdrantStore
from riskdesk.models import AUTHORITY_RANK, Chunk, Hit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, chunks: Sequence[Chunk]) -> list[float]: ...


class LexicalReranker:
    """Offline reranker: weighted query-term coverage of section title and body.

    Not a substitute for a cross-encoder; it exists so CI exercises the rerank stage
    deterministically. Section-title matches count double because legal headings are dense.
    """

    name = "lexical"

    def rerank(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        q = set(sparse.tokenize(query))
        if not q:
            return [0.0] * len(chunks)
        scores = []
        for c in chunks:
            head = set(sparse.tokenize(c.section + " " + c.title))
            body = set(sparse.tokenize(c.text))
            scores.append((2 * len(q & head) + len(q & body)) / (3 * len(q)))
        return scores


class CrossEncoderReranker:
    """Local cross-encoder (ONNX) via fastembed: reads query and passage together."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model)
        self.name = model

    def rerank(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, [c.text for c in chunks])]


def make_reranker(kind: str) -> Reranker | None:
    if kind == "none":
        return None
    if kind == "lexical":
        return LexicalReranker()
    if kind == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError(f"unknown reranker {kind!r}")


class Retriever:
    def __init__(
        self, store: QdrantStore, reranker: Reranker | None = None, min_overlap: float = 0.3
    ) -> None:
        self.store = store
        self.reranker = reranker
        self.min_overlap = min_overlap

    def evidence_is_weak(self, query: str, hits: Sequence[Hit]) -> bool:
        """True when even the best of the top 5 hits shares too few of the question's words."""
        q = set(sparse.tokenize(query))
        if not q or not hits:
            return True
        best = max(len(q & set(sparse.tokenize(h.chunk.text))) / len(q) for h in hits[:5])
        return best < self.min_overlap

    def search(
        self,
        query: str,
        *,
        k: int = 6,
        mode: str = "hybrid",
        doc_types: Sequence[str] | None = None,
        exclude_untrusted: bool = False,
        candidates: int = 20,
        gate: bool = True,
    ) -> list[Hit]:
        pairs = self.store.search(
            query,
            mode=mode,
            limit=max(candidates, k),
            doc_types=doc_types,
            exclude_untrusted=exclude_untrusted,
        )
        if self.reranker and pairs:
            rr = self.reranker.rerank(query, [c for c, _ in pairs])
            # Tie-break by authority so a statute beats a comment with the same score.
            order = sorted(
                range(len(pairs)),
                key=lambda i: (-rr[i], -AUTHORITY_RANK.get(pairs[i][0].authority, 0), -pairs[i][1]),
            )
            pairs = [(pairs[i][0], rr[i]) for i in order]
        hits = [Hit(chunk=c, score=s, rank=r) for r, (c, s) in enumerate(pairs[:k], start=1)]
        if gate and self.evidence_is_weak(query, hits):
            return []
        return hits
