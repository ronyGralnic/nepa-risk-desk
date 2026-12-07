"""BM25 as Qdrant sparse vectors.

Qdrant stores sparse vectors (index -> weight). With `Modifier.IDF` on the collection,
Qdrant computes inverse document frequency itself, at query time, from the live collection.
So we only send the term-frequency half of BM25 for documents, and plain 1.0 weights for
query terms. Result: real BM25 scoring inside the vector DB, with no separate keyword engine.

doc weight(t) = tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avgdl))
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client import models

K1 = 1.2
B = 0.75

_TOKEN = re.compile(r"[a-z0-9§]+(?:[.-][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an and are as at be by for from has have if in into is it its of on or that the
    their there these this to was were will with would can could may must should does do not
    no than then so such what which who whom when where why how about say tell give me my i
    we our you your any all also just get make""".split()  # noqa: SIM905
)


def _stem(token: str) -> str:
    """Plural folding only: 'reviews'->'review', 'agencies'->'agency', 'boxes'->'box'.

    A full stemmer (Porter) would also merge 'litigation'/'litigate'; we keep it tiny so the
    behaviour is predictable and testable, and let the dense vector handle morphology.
    """
    if len(token) <= 3 or token.isdigit():
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith(("sses", "xes", "zes", "ches", "shes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def term_index(term: str) -> int:
    # Stable across processes and machines (Python's hash() is salted per process).
    return zlib.crc32(term.encode()) & 0x7FFFFFFF


def doc_vector(text: str, avgdl: float) -> models.SparseVector:
    tokens = tokenize(text)
    counts = Counter(tokens)
    length = len(tokens) or 1
    weights: dict[int, float] = {}
    for term, tf in counts.items():
        w = tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / avgdl))
        idx = term_index(term)
        weights[idx] = weights.get(idx, 0.0) + w  # crc32 collisions are summed
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


def query_vector(text: str) -> models.SparseVector:
    indices = sorted({term_index(t) for t in tokenize(text)})
    return models.SparseVector(indices=indices, values=[1.0] * len(indices))


def average_length(texts: list[str]) -> float:
    lengths = [len(tokenize(t)) for t in texts]
    return (sum(lengths) / len(lengths)) if lengths else 1.0
