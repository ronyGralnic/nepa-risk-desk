# Changelog

All notable changes are documented here. From the first release on, release-please writes
this file from Conventional Commits.

## [0.1.0] - unreleased
### Added
- Corpus ingestion with structure-aware chunking and injection flags; official-source fetchers.
- Qdrant hybrid search (dense + BM25 sparse, weighted RRF), evidence gate, optional reranking.
- Cited answers with Claude search-result blocks, streaming over SSE.
- DuckDB timeline statistics (synthetic, labelled) with SQL quality checks and a bill scenario.
- LangGraph planner-executor risk-memo agent with verification and human approval.
- MCP server (stdio and authenticated Streamable HTTP); WebMCP tools in the UI.
- Offline eval gate, Inspect AI task, red-team suite, OpenTelemetry tracing.
### Fixed
- Requests failing with FastAPI's OpenTelemetry log bridge (postmortem 0001).
- DuckDB connection shared across threads (postmortem 0002).
- UI dropped `Content-Type` when sending the reviewer token.
