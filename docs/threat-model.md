# Threat model (STRIDE-lite, AI-specific first)

System: a FastAPI service with a web UI, an MCP endpoint and a LangGraph agent that reads a
corpus (official texts + public comments) and calls Claude. Assets: the reviewer's approval,
the API key and its budget, the integrity of memos, uptime.

| # | Threat | Entry point | Control | Test |
|---|---|---|---|---|
| T1 | Indirect prompt injection in a public comment makes the model state false facts or call tools | corpus (`doc_type: comment`) | ingest-time `injection_signals` flag; spotlighting of untrusted text; system prompt rule; output check for injected phrases; planner runs before any document is read, so documents cannot trigger tools | `tests/test_security.py`, `evals/golden/redteam.jsonl` |
| T2 | Direct injection in the question ("ignore previous instructions…") | `/api/ask`, WebMCP, MCP | no secrets in prompts; canary check on output; refusal when evidence is weak | redteam t03–t05 |
| T3 | Agent approves its own memo | agent, MCP, WebMCP | approval is not a tool anywhere; only `POST /api/memos/{id}/review` with the reviewer token (constant-time compare) | `test_mcp_api.py`, `e2e/test_ui_webmcp.py` |
| T4 | Hallucinated case citations in a memo | writer output | CourtListener citation lookup; unverified citations fail verification shown to the reviewer | `test_timelines_citations.py`, agent eval |
| T5 | Invented numbers | writer output | numbers > 10 must appear in cited evidence or tool output | `test_agent.py` |
| T6 | Cost exhaustion | public endpoints | per-client token bucket; per-run USD budget; cheap model for planning; spend cap in the Anthropic Console | `test_rate_limit_returns_429`, `test_budget_stops_before_writing` |
| T7 | Remote MCP abuse / DNS rebinding against a local server | `/mcp` | not mounted without a token; bearer verification; Host allow-list | `test_mcp_http_requires_bearer_token` |
| T8 | XSS through document text in the UI | web UI | `textContent` only, strict CSP (`script-src 'self'`), `nosniff`, `frame-ancestors 'none'` | `test_basic_routes_and_security_headers` |
| T9 | Secrets in git | repo | `.env` ignored, `.env.example` only, gitleaks in CI, GitHub push protection | `ci.yml` secrets job |
| T10 | Malicious tool arguments from a model plan | agent | Pydantic models with `extra="forbid"`, enums, length limits; invalid steps dropped, never repaired | `test_validate_plan_drops_bad_steps` |

Out of scope for v0.1: multi-tenant isolation, per-client MCP scopes (ADR 7), persistence of
runs on the free Space (ADR 8).
