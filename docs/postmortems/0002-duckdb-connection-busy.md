# Postmortem 0002: statistics panel failed with HTTP 500 in the browser only

- Date: 2026-12-05 · Severity: major · Status: fixed

## What happened
Unit and API tests passed, but the Playwright test of the WebMCP tool
`timeline_and_bill_scenario` failed: `OperationError: Tool execution failed`. Server log:
`duckdb.ResourceInUseException: connection is busy with another call`.

## Cause
The page requests `/api/stats` and `/api/scenario` in parallel (`Promise.all`). FastAPI runs
sync endpoints in a thread pool, so two threads used the single DuckDB connection at once.
DuckDB refuses instead of waiting. The API tests called the endpoints one after another, so
they never overlapped.

## Fix
Every query opens `con.cursor()` (a cheap per-call connection to the same in-memory database).
Regression test: 40 queries from 8 threads (`test_concurrent_queries_do_not_collide`).

## Lessons
- Concurrency bugs hide from sequential tests; the browser is a concurrent client by nature.
- Shared connections in a thread pool need a lock, a pool, or per-call cursors.
