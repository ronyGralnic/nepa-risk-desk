# 1. Hybrid search inside Qdrant (dense + BM25 sparse, server-side RRF)

- Status: accepted
- Date: 2026-12-05

## Context and problem statement
Legal questions mix exact terms ("4336a", "150 pages", "FAST-41") with paraphrase ("how long
can they sue?"). Keyword search finds the first kind, embeddings the second. We need both,
plus metadata filters (document type, trust level), in one service we can run locally and in
the cloud for free.

## Considered options
1. Qdrant with a dense named vector and a BM25 sparse vector, fused with the Query API.
2. pgvector + Postgres full-text search, fused in Python.
3. A vector DB for embeddings plus a separate Elasticsearch/OpenSearch for BM25.
4. SQLite FTS5 + sqlite-vec (what project 01 used).

## Decision outcome
Option 1. One request runs both searches as `prefetch` sub-queries and fuses them with
weighted Reciprocal Rank Fusion on the server. With `Modifier.IDF`, Qdrant computes IDF from the
live collection, so we only send term frequencies. The same code runs embedded (`:memory:` or a
folder), in Docker, and on Qdrant Cloud's free tier.

### Consequences
- Good: one store, one query, filters applied inside both sub-searches; new skill vs project 01.
- Good: collection metadata stores the embedder name and avgdl, so a mismatched re-index fails
  loudly instead of silently returning garbage.
- Bad: our BM25 tokenizer is ours (plural folding only); Elasticsearch analyzers are richer.
- Bad: embedded mode ignores payload indexes (it scans). Fine for this corpus size.
- Measured (offline, hashing embedder): BM25 alone beat hybrid on our golden set. That is a
  property of the toy embedder, which is why the weekly live eval re-measures with bge-small.
