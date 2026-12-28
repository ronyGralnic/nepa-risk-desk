import math
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from riskdesk.index import sparse
from riskdesk.index.embed import HashingEmbedder, make_embedder
from riskdesk.index.store import QdrantStore, point_id
from riskdesk.ingest.pipeline import ingest
from riskdesk.retrieve import LexicalReranker, Retriever, make_reranker


def test_tokenize_folds_plurals_and_drops_stopwords() -> None:
    assert sparse.tokenize("The agencies review challenges and boxes") == [
        "agency",
        "review",
        "challenge",
        "box",
    ]
    assert sparse.tokenize("42 U.S.C. 4336a") == ["42", "u.s.c", "4336a"]


def test_sparse_vectors_are_deterministic_and_saturate() -> None:
    a = sparse.doc_vector("deadline deadline deadline page", avgdl=4)
    assert a == sparse.doc_vector("deadline deadline deadline page", avgdl=4)
    weights = dict(zip(a.indices, a.values, strict=True))
    tf3 = weights[sparse.term_index("deadline")]
    assert 1.0 < tf3 < sparse.K1 + 1  # BM25 saturation: 3x the term is not 3x the weight
    q = sparse.query_vector("deadline deadline")
    assert q.values == [1.0]


def test_hashing_embedder_is_normalised_and_similar_for_similar_text() -> None:
    e = HashingEmbedder(dim=256)
    v = e.embed_query("environmental impact statement page limits")
    assert math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-9)
    near = e.embed_query("page limits for an environmental impact statement")
    far = e.embed_query("cost allocation for interregional transmission")
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert dot(v, near) > dot(v, far)


def test_make_embedder_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        make_embedder("nope")
    with pytest.raises(ValueError):
        make_reranker("nope")
    assert make_reranker("none") is None


def _store() -> QdrantStore:
    return QdrantStore(QdrantClient(":memory:"), "t", HashingEmbedder())


def test_ingest_is_incremental(corpus_copy: Path) -> None:
    store = _store()
    first = ingest(store, corpus_copy)
    assert first["embedded"] == first["total"] > 30
    assert first["flagged"] >= 1
    assert ingest(store, corpus_copy)["embedded"] == 0
    p = corpus_copy / "fast41-permitting-council.md"
    p.write_text(
        p.read_text(encoding="utf-8").replace("200 million", "250 million"), encoding="utf-8"
    )
    assert ingest(store, corpus_copy)["embedded"] == 1
    (corpus_copy / "comment-ridgeway-solar.md").unlink()
    assert ingest(store, corpus_copy)["deleted"] == 2


def test_collection_remembers_embedder(corpus_copy: Path) -> None:
    client = QdrantClient(":memory:")
    ingest(QdrantStore(client, "t", HashingEmbedder()), corpus_copy)
    with pytest.raises(RuntimeError, match="re-run ingest"):
        QdrantStore(client, "t", HashingEmbedder(dim=128)).ensure_collection()


def test_point_ids_are_deterministic() -> None:
    assert point_id("a#b-0") == point_id("a#b-0") != point_id("a#b-1")


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_search_modes_find_the_page_limit_section(corpus_copy: Path, mode: str) -> None:
    store = _store()
    ingest(store, corpus_copy)
    ids = [c.chunk_id for c, _ in store.search("EIS page limits 150 pages", mode=mode, limit=5)]
    assert "nepa-4336a#page-limits-150-300-and-75-pages-0" in ids


def test_filters(corpus_copy: Path) -> None:
    store = _store()
    ingest(store, corpus_copy)
    cases = store.search("court deference", doc_types=["case"], limit=10)
    assert cases and all(c.doc_type == "case" for c, _ in cases)
    trusted = store.search("solar glare runoff comment", exclude_untrusted=True, limit=20)
    assert all(c.trust != "public_comment" for c, _ in trusted)
    with pytest.raises(ValueError):
        store.search("x", mode="bogus")


def test_retriever_reranks_and_gates(corpus_copy: Path) -> None:
    store = _store()
    ingest(store, corpus_copy)
    r = Retriever(store, LexicalReranker())
    hits = r.search("FAST-41 two-year statute of limitations", k=3)
    assert hits[0].chunk.chunk_id == "fast41#two-year-statute-of-limitations-0"
    assert [h.rank for h in hits] == [1, 2, 3]
    assert r.search("recipe for chocolate cake with frosting") == []
    assert r.search("recipe for chocolate cake", gate=False)  # gate off -> weak hits returned


def test_gate_understands_permitting_acronyms(corpus_copy: Path) -> None:
    # Regression (golden a13): the statute says "environmental impact statement", the analyst
    # types "EIS", and the gate used to refuse the question although the answer was top-ranked.
    store = _store()
    ingest(store, corpus_copy)
    r = Retriever(store, LexicalReranker())
    hits = r.search("What is the maximum length of an EIS in pages?")
    assert any(h.chunk.chunk_id.startswith("nepa-4336a#page-limits") for h in hits)
    assert r.search("EIS recipe for chocolate cake frosting") == []


def test_get_document_chunks(corpus_copy: Path) -> None:
    store = _store()
    ingest(store, corpus_copy)
    chunks = store.get_document_chunks("nepa-4336a")
    assert len(chunks) == 5 and all(c.doc_id == "nepa-4336a" for c in chunks)
