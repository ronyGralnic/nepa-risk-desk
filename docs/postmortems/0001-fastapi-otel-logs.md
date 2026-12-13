# Postmortem 0001: every request returned 500 after adding OpenTelemetry

- Date: 2026-12-05 · Severity: blocker (local) · Status: fixed

## What happened
After adding `opentelemetry-sdk` 1.46, every HTTP request failed with
`TypeError: get_logger() takes 1 positional argument but 3 positional arguments ... were given`.

## Cause
FastAPI 0.16x ships native OpenTelemetry support and turns it on when OpenTelemetry is
installed. Its log bridge calls `opentelemetry._logs.get_logger()` with positional arguments that
the 1.46 API no longer accepts (the `_logs` module is deprecated in 1.46).

## Fix
`FastAPI(..., telemetry={"logs": False})`: keep FastAPI's server spans (useful: our spans nest
under them) and turn off only the broken log bridge. Our structured JSON logs already carry the
trace id.

## Lessons
- Installing an observability package can change runtime behaviour of another library.
- An integration test that boots the real app (TestClient) caught it immediately.
- Re-check when FastAPI or OpenTelemetry is upgraded (Dependabot PRs run the same tests).
