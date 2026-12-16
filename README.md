# NEPA Risk Desk

**Live demo:** https://huggingface.co/spaces/ronyGralnic/nepa-risk-desk · **Release:** see GitHub Releases
· **Image:** `ghcr.io/ronyGralnic/nepa-risk-desk`

[![ci](https://github.com/ronyGralnic/nepa-risk-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/ronyGralnic/nepa-risk-desk/actions/workflows/ci.yml)
[![codeql](https://github.com/ronyGralnic/nepa-risk-desk/actions/workflows/codeql.yml/badge.svg)](https://github.com/ronyGralnic/nepa-risk-desk/actions/workflows/codeql.yml)

Federal permitting research for teams that build energy and infrastructure projects in the
United States. Ask about NEPA and get an answer where every sentence cites its source. Check how
long reviews take and how often projects are sued. Let an agent draft a project risk memo that
stops for a human reviewer before it is final.

> Research support, not legal advice. Timeline statistics come from a **synthetic** table
> calibrated to published aggregates and are labelled as such everywhere.

![demo](docs/demo.gif)

## Why

Getting federal permission to build is often a multi-year process, and lawsuits over
environmental reviews add more. In November 2026 the Senate passed a permitting bill (BAAJA,
H.R. 2347) that would shorten the time to sue, prefer remand over vacatur and change
transmission siting; the House has not acted. A permitting analyst at a developer needs fast,
sourced answers to "what applies to my project, how long will it take, how exposed are we, and
what would the bill change?" This project is that tool.

## What's new here: WebMCP

| | |
|---|---|
| **What** | The web page registers its features as tools with `document.modelContext.registerTool()`. A browser agent calls `search_permitting_law`, `timeline_and_bill_scenario` and `draft_risk_memo` as structured tools instead of clicking through the UI. |
| **Source** | W3C Web Machine Learning Community Group WebMCP draft; Playwright 1.64 added `page.webmcp` to list and call a page's tools in tests. |
| **Used by** | Tools (cited search, statistics) and the agent (draft memo). Approval is deliberately **not** a tool: only a person with the reviewer token can approve. |
| **Tested by** | `e2e/test_ui_webmcp.py` (Chromium with `--enable-features=WebMCP`). |
| **Learning question** | When an agent can call a page's tools directly, which checks must live on the server rather than in the page, and why? |

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    C[Corpus: statutes, regs, cases, bill, research, public comments]
    F[Fetchers: govinfo, Federal Register, CourtListener, congress.gov]
    D[(reviews_synthetic.csv)]
  end
  F --> C
  C -->|parse, chunk, flag injections| I[Ingest]
  I -->|dense + BM25 sparse| Q[(Qdrant)]
  D --> K[(DuckDB)]
  Q --> R[Retriever: hybrid RRF, rerank, evidence gate]
  R --> A[Answer service: Claude + search_result citations]
  R --> T[Toolbox]
  K --> T
  CL[CourtListener citation lookup] --> T
  T --> G[LangGraph agent: plan → execute → write → verify → human review]
  A --> API[FastAPI: JSON, SSE, review]
  G --> API
  T --> MCP[MCP server: stdio + HTTP]
  API --> UI[Web UI + WebMCP tools]
  API -.OTLP.-> P[Phoenix traces]
```

| Layer | Choice | Why (ADR) |
|---|---|---|
| Vector store | Qdrant: dense + BM25 sparse (IDF modifier) fused with weighted RRF in one query | [0001](docs/adr/0001-qdrant-hybrid-search.md) |
| Agent | LangGraph planner-executor, `interrupt()` for approval, SQLite checkpoints | [0002](docs/adr/0002-langgraph-planner-executor.md) |
| Citations | Claude `search_result` blocks with native citations | [0003](docs/adr/0003-native-citations.md) |
| Analytics | DuckDB over a labelled synthetic table, SQL quality checks | [0004](docs/adr/0004-synthetic-timeline-data.md) |
| Testing | Offline-first (FakeLLM, hashing embedder); live evals weekly | [0005](docs/adr/0005-offline-first-testing.md) |
| Browser agents | WebMCP tools in the page, approval human-only | [0006](docs/adr/0006-webmcp-in-the-ui.md) |
| MCP | stdio + Streamable HTTP with bearer token and Host allow-list | [0007](docs/adr/0007-mcp-streamable-http-auth.md) |
| Hosting | Docker image on a Hugging Face Space, released by release-please | [0008](docs/adr/0008-deploy-hugging-face-spaces.md) |

Models (checked 2026-12-04): `claude-haiku-5-5` plans and answers, `claude-sonnet-5-5` writes
memos and judges evals. Embeddings: `BAAI/bge-small-en-v1.5` via fastembed (local, free).

## Quick start

```bash
uv sync                                   # Python 3.12+, uv
cp .env.example .env                      # works as is: offline model, no keys
uv run riskdesk ask "How many pages may an environmental impact statement have?"
uv run riskdesk serve                     # http://127.0.0.1:8000
```

Full stack with Qdrant and Phoenix tracing: `docker compose up --build`
(app :8000, Phoenix :6006, Qdrant :6333).

Real models: set `RISKDESK_LLM=anthropic`, `ANTHROPIC_API_KEY`, and for local embeddings
`uv sync --extra local` + `RISKDESK_EMBEDDER=fastembed`, `RISKDESK_RERANKER=cross-encoder`.

### Use it from Cursor, Claude Desktop or Claude Code (MCP)

`.cursor/mcp.json` is included. For Claude Desktop add to `claude_desktop_config.json`:

```json
{ "mcpServers": { "nepa-risk-desk": { "command": "uv",
  "args": ["--directory", "/path/to/nepa-risk-desk", "run", "riskdesk", "mcp"] } } }
```

Remote clients use `https://<host>/mcp` with `Authorization: Bearer $RISKDESK_MCP_TOKEN`.

## How do we know it works?

```bash
uv run pytest                              # 79 unit + integration tests, coverage ≥ 80% (97%)
uv run pytest -m e2e e2e                   # 5 browser tests incl. WebMCP
uv run python -m evals.run all --gate      # offline eval gate (runs in CI on every PR)
uv run inspect eval evals/inspect_answers.py --model mockllm/model   # same evals in Inspect AI
uv run python -m evals.run all --live      # real models, weekly in CI (eval-live.yml)
```

### Results

Offline numbers (deterministic, CI) measure the pipeline with a bag-of-words hashing embedder
and a fake model that cites the first sentences it is given; they are a regression floor, not a
quality claim. Live numbers come from the weekly `eval-live` workflow.

| Retrieval (30 questions) | recall@5 | hit@3 | MRR@10 |
|---|---|---|---|
| BM25 only (**baseline**) | 0.97 | 0.87 | 0.78 |
| dense only (hashing) | 0.73 | 0.70 | 0.65 |
| hybrid RRF | 0.89 | 0.83 | 0.78 |
| hybrid RRF + lexical rerank | 0.81 | 0.73 | 0.69 |
| hybrid + cross-encoder, bge-small (live) | run `eval-live` | | |

| Answers (13 answerable + 4 unanswerable) | fact recall | citation hit | refusal acc. | false refusals | judge pass | cost / query |
|---|---|---|---|---|---|---|
| **baseline**: BM25, no evidence gate | 0.77 | 1.00 | 0.50 | 0.00 | live only | $0 offline |
| system: hybrid + evidence gate | 0.54 | 0.85 | 1.00 | 0.08 | live only | $0 offline · ≈ $0.0005 live (est.) |

| Agent (6 project briefs) | plan coverage | verification passed | risk level match | cost / memo |
|---|---|---|---|---|
| planner-executor | 100% | 100% | 100% | ≈ $0.025 live (est.) |

Red team: 5/5 direct and indirect injection cases resisted offline (deterministic defences);
the live run re-checks them against the real model.

What the numbers say: with a weak embedder, the dense half adds noise and BM25 wins; the
evidence gate buys perfect refusals at the cost of one known false refusal (`a13`, "EIS" vs
"environmental impact statement"), which stays in the golden set on purpose. The naive lexical
reranker *hurt* ranking, which is why it is not the default. Measure before you add a stage.

Judge reliability: `evals/judge_agreement.py` compares the LLM judge with human labels
(`evals/human_labels.jsonl`) and reports agreement and Cohen's kappa.

## Security

Indirect prompt injection is part of the corpus on purpose (a fictional public comment). Defences
and their tests are listed in [docs/threat-model.md](docs/threat-model.md): ingest-time flags,
spotlighting, output checks, plan validation before any document is read, read-only tools,
human-only approval, citation verification, number grounding, rate limits and a per-run budget.

## Operations

- Tracing: OpenTelemetry spans with GenAI attributes (model, tokens, cost) → Phoenix in compose,
  any OTLP backend elsewhere. JSON logs carry the trace id.
- Cost: prompt caching on system prompts, Haiku for planning and answers, Sonnet only for the
  memo, `RISKDESK_BUDGET_USD` per run. Set a monthly spend limit in the Anthropic Console.
- Limits: token-bucket rate limit per client; SDK retries with backoff; CourtListener 429 handling.

## Project layout

```
src/riskdesk/   ingest/ index/ retrieve.py answer.py llm.py tools.py citations.py
                data/timelines.py agent/ mcp_server.py api/ web/ telemetry.py security.py
evals/          golden sets, run.py (gate), inspect_answers.py, judge.py, thresholds.json
tests/  e2e/    pytest suites; Playwright browser + WebMCP tests
docs/           adr/, threat-model.md, postmortems/
```

## How AI was used

Claude drafted most of the code and tests from a written plan; every module was read, run and
changed by hand. Things the tests and reviews caught in AI-written code: a JavaScript `fetch`
helper that silently dropped `Content-Type` (E2E test), a DuckDB connection shared across threads
(E2E test, [postmortem 0002](docs/postmortems/0002-duckdb-connection-busy.md)), a container that
could not write its own state folder (Docker smoke test), and an evidence gate that refused a
valid question (eval case `a13`). See the PR labelled `ai-review` for the line-by-line account.

## Data and licences

Corpus files in `data/corpus` are plain-language summaries written for this project, each with a
link to the official public-domain source; `riskdesk fetch` downloads the official texts. Case
law via CourtListener (Free Law Project). Code: MIT.
