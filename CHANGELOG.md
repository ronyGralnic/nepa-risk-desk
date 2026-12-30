# Changelog

All notable changes are documented here. From the first release on, release-please writes
this file from Conventional Commits.

## [0.1.7](https://github.com/ronyGralnic/nepa-risk-desk/compare/v0.1.6...v0.1.7) (2026-12-30)


### Documentation

* live eval after the dependency updates ([#43](https://github.com/ronyGralnic/nepa-risk-desk/issues/43)) ([6da4351](https://github.com/ronyGralnic/nepa-risk-desk/commit/6da43513003676523c0cea819d195aa4a36cf3d7))

## [0.1.6](https://github.com/ronyGralnic/nepa-risk-desk/compare/v0.1.5...v0.1.6) (2026-12-29)


### Bug Fixes

* **agent:** count rates written as percentages as grounded; keep scope limits in answers ([dcabb3e](https://github.com/ronyGralnic/nepa-risk-desk/commit/dcabb3ec19e6f24a3706ef256177ced95455d154))
* **eval:** show the judge the same source titles the model saw ([dcabb3e](https://github.com/ronyGralnic/nepa-risk-desk/commit/dcabb3ec19e6f24a3706ef256177ced95455d154))


### Documentation

* four live eval runs and what each change did ([dcabb3e](https://github.com/ronyGralnic/nepa-risk-desk/commit/dcabb3ec19e6f24a3706ef256177ced95455d154))

## [0.1.5](https://github.com/ronyGralnic/nepa-risk-desk/compare/v0.1.4...v0.1.5) (2026-12-28)


### Bug Fixes

* **eval:** act on the first live eval run ([#35](https://github.com/ronyGralnic/nepa-risk-desk/issues/35)) ([16592b1](https://github.com/ronyGralnic/nepa-risk-desk/commit/16592b1b5f38ab2791ea3efce35933fdd35514f6))

## [0.1.4](https://github.com/ronyGralnic/nepa-risk-desk/compare/v0.1.3...v0.1.4) (2026-12-24)


### Bug Fixes

* **answer:** require native citations and plain text on Claude 5.x ([#33](https://github.com/ronyGralnic/nepa-risk-desk/issues/33)) ([38a9f35](https://github.com/ronyGralnic/nepa-risk-desk/commit/38a9f35441148ca07601b5398367e8b1dbfde9e7))

## [0.1.3](https://github.com/ronyGralnic/nepa-risk-desk/compare/v0.1.2...v0.1.3) (2026-12-22)


### Bug Fixes

* **llm:** reserve output budget for adaptive thinking; report thinking-only replies ([#30](https://github.com/ronyGralnic/nepa-risk-desk/issues/30)) ([99457a7](https://github.com/ronyGralnic/nepa-risk-desk/commit/99457a71ab0378627680673a3e137da8a3d281f9))

## [0.1.2](https://github.com/ronyGralnic/nepa-risk-desk/compare/v0.1.1...v0.1.2) (2026-12-21)


### Bug Fixes

* **ci:** correct release job indentation; ignore .env, var and logs ([#26](https://github.com/ronyGralnic/nepa-risk-desk/issues/26)) ([cbb2be6](https://github.com/ronyGralnic/nepa-risk-desk/commit/cbb2be6cf3c32fe26756cf7439180030bcb3cf01))
* **release:** keep uv.lock in step with releases; plain semver tags ([#27](https://github.com/ronyGralnic/nepa-risk-desk/issues/27)) ([ff9e027](https://github.com/ronyGralnic/nepa-risk-desk/commit/ff9e027a8fbd0eaa35741eba9ff55dde1046fe44))


### Documentation

* **postmortem:** DuckDB connection shared across threads ([#12](https://github.com/ronyGralnic/nepa-risk-desk/issues/12)) ([b69d5df](https://github.com/ronyGralnic/nepa-risk-desk/commit/b69d5df7e3b6efb3bb5e0a679f7a0f363105f357)), closes [#13](https://github.com/ronyGralnic/nepa-risk-desk/issues/13)
* README, release automation and AI-usage review ([#23](https://github.com/ronyGralnic/nepa-risk-desk/issues/23)) ([745960c](https://github.com/ronyGralnic/nepa-risk-desk/commit/745960ccf774e634ac527d0b99aaee404af6f0d5))

## [0.1.1](https://github.com/ronyGralnic/nepa-risk-desk/compare/nepa-risk-desk-v0.1.0...nepa-risk-desk-v0.1.1) (2026-12-21)


### Bug Fixes

* **ci:** correct release job indentation; ignore .env, var and logs ([#26](https://github.com/ronyGralnic/nepa-risk-desk/issues/26)) ([cbb2be6](https://github.com/ronyGralnic/nepa-risk-desk/commit/cbb2be6cf3c32fe26756cf7439180030bcb3cf01))


### Documentation

* **postmortem:** DuckDB connection shared across threads ([#12](https://github.com/ronyGralnic/nepa-risk-desk/issues/12)) ([b69d5df](https://github.com/ronyGralnic/nepa-risk-desk/commit/b69d5df7e3b6efb3bb5e0a679f7a0f363105f357)), closes [#13](https://github.com/ronyGralnic/nepa-risk-desk/issues/13)
* README, release automation and AI-usage review ([#23](https://github.com/ronyGralnic/nepa-risk-desk/issues/23)) ([745960c](https://github.com/ronyGralnic/nepa-risk-desk/commit/745960ccf774e634ac527d0b99aaee404af6f0d5))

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
