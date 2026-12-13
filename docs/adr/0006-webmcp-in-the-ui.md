# 6. Expose UI features as WebMCP tools; keep approval human-only

- Status: accepted
- Date: 2026-12-05

## Context and problem statement
Browser agents operate pages by clicking. WebMCP lets a page register structured tools
(`document.modelContext.registerTool`) that an in-browser agent calls directly. Playwright 1.64
can list and call them (`page.webmcp`), which makes the tools testable in CI.

## Decision outcome
The page registers three tools (cited search, statistics + scenario, draft memo). Each calls the
same HTTP API as the buttons, so server-side validation, rate limits and auth apply equally.
Approve/revise/reject is not a tool: it needs the reviewer token typed by a person.

### Consequences
- Good: agent access with the same guarantees as human access; E2E tests cover both paths.
- Bad: WebMCP is an early draft behind a Chrome flag; the API name differs between the draft
  (`navigator.modelContext`) and Chrome (`document.modelContext`), so we feature-detect both.
