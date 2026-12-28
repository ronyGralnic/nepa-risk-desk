"""HTTP API + web UI + MCP endpoint, in one FastAPI app.

Routes
  GET  /healthz                      liveness + running version
  GET  /api/info                     which models/backends are active (shown in the UI)
  POST /api/ask                      cited answer as JSON
  GET  /api/ask/stream?q=...         same, as Server-Sent Events (hits, delta..., answer)
  GET  /api/stats/{project_type}     DuckDB timeline statistics (synthetic)
  GET  /api/scenario/{project_type}  current law vs Senate bill what-if
  POST /api/memos                    start the agent; returns when it waits for review
  GET  /api/memos/{run_id}           state of a run
  POST /api/memos/{run_id}/review    approve / revise / reject (reviewer token required)
  /mcp                               MCP Streamable HTTP (bearer token; only if configured)
  /                                  the single-page UI (registers WebMCP tools)
"""

from __future__ import annotations

import hmac
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from riskdesk import telemetry
from riskdesk.mcp_server import build_mcp
from riskdesk.models import ProjectBrief, ProjectType, ReviewLevel
from riskdesk.runtime import Runtime, build_runtime

try:
    _VERSION = version("riskdesk")
except PackageNotFoundError:  # running from a source tree that was never installed
    _VERSION = "unknown"

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    doc_types: (
        list[Literal["statute", "regulation", "case", "bill", "research", "comment"]] | None
    ) = None


class ReviewRequest(BaseModel):
    decision: Literal["approve", "revise", "reject"]
    note: str = Field(default="", max_length=1000)
    reviewer: str = Field(min_length=2, max_length=80)


class TokenBucket:
    """Per-client rate limit: `rate` requests per minute, bursts up to `rate`."""

    def __init__(self, rate_per_minute: int) -> None:
        self.capacity = float(rate_per_minute)
        self.refill_per_s = rate_per_minute / 60.0
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            tokens, last = self.buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_s)
            allowed = tokens >= 1.0
            self.buckets[key] = (tokens - 1.0 if allowed else tokens, now)
            return allowed


def create_app(rt: Runtime | None = None) -> FastAPI:
    runtime = rt or build_runtime()
    s = runtime.settings
    telemetry.setup(s.otel_exporter)
    mcp = build_mcp(runtime, http_token=s.mcp_token) if s.mcp_token else None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if mcp is None:
            yield
            return
        async with mcp.session_manager.run():  # MCP HTTP sessions live as long as the app
            yield

    # FastAPI >= 0.16x creates OpenTelemetry server spans itself, so our api.*/agent.* spans
    # become children of the HTTP request span. Its log bridge is off: with
    # opentelemetry-api 1.46 it calls get_logger() with an old signature and crashes every
    # request (found while building this; see docs/postmortems/0001-fastapi-otel-logs.md).
    app = FastAPI(
        title="NEPA Risk Desk", version="0.1.0", lifespan=lifespan, telemetry={"logs": False}
    )
    app.state.runtime = runtime
    limiter = TokenBucket(s.rate_per_minute)

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def rate_limited(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(429, "rate limit exceeded; try again in a minute")

    def reviewer(authorization: Annotated[str, Header()] = "") -> None:
        token = authorization.removeprefix("Bearer ").strip()
        if not s.reviewer_token or not hmac.compare_digest(
            token.encode(), s.reviewer_token.encode()
        ):
            raise HTTPException(401, "reviewer token required")

    limited = [Depends(rate_limited)]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        # The version lets the deploy job tell the new release from the old one, which
        # keeps answering during a zero-downtime deploy.
        return {"status": "ok", "version": _VERSION}

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "llm": s.llm_backend,
            "model_fast": s.model_fast,
            "model_writer": s.model_writer,
            "embedder": runtime.store.embedder.name,
            "reranker": s.reranker,
            "citations": s.citations_backend,
            "statistics": "synthetic",
            "mcp_http": mcp is not None,
        }

    @app.post("/api/ask", dependencies=limited)
    def ask(req: AskRequest) -> dict[str, Any]:
        with telemetry.span("api.ask"):
            answer, hits = runtime.answers.ask(req.question, req.doc_types)
        return {
            "answer": answer.model_dump(),
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "title": h.chunk.title,
                    "section": h.chunk.section,
                    "source_url": h.chunk.source_url,
                }
                for h in hits
            ],
        }

    @app.get("/api/ask/stream", dependencies=limited)
    def ask_stream(q: Annotated[str, Query(min_length=3, max_length=500)]) -> EventSourceResponse:
        def events() -> Iterator[dict[str, str]]:
            for ev in runtime.answers.ask_stream(q):
                yield {"event": ev["event"], "data": json.dumps(ev["data"])}

        return EventSourceResponse(events())

    @app.get("/api/stats/{project_type}")
    def stats(project_type: ProjectType, review_level: ReviewLevel = "EIS") -> dict[str, Any]:
        return runtime.stats.stats(project_type, review_level)

    @app.get("/api/scenario/{project_type}")
    def scenario(project_type: ProjectType, review_level: ReviewLevel = "EIS") -> dict[str, Any]:
        return runtime.stats.baaja_scenario(project_type, review_level)

    @app.post("/api/memos", dependencies=limited)
    def start_memo(brief: ProjectBrief) -> dict[str, Any]:
        run_id = uuid.uuid4().hex[:12]
        return runtime.agent.start(run_id, brief)

    @app.get("/api/memos/{run_id}")
    def get_memo(run_id: str) -> dict[str, Any]:
        try:
            return runtime.agent.snapshot(run_id)
        except KeyError as exc:
            raise HTTPException(404, "no such run") from exc

    @app.post("/api/memos/{run_id}/review", dependencies=[Depends(reviewer)])
    def review(run_id: str, req: ReviewRequest) -> dict[str, Any]:
        try:
            return runtime.agent.resume(run_id, req.model_dump())
        except KeyError as exc:
            raise HTTPException(404, "no such run") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.exception_handler(ValueError)
    def value_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    if mcp is not None:
        # The SDK rejects unknown Host headers so a malicious web page cannot reach a local
        # MCP server through DNS rebinding. List every host name the server is reached by.
        security = TransportSecuritySettings(
            allowed_hosts=list(s.allowed_hosts),
            allowed_origins=[f"https://{h.split(':')[0]}" for h in s.allowed_hosts]
            + [f"http://{h}" for h in s.allowed_hosts],
        )
        app.mount(
            "/mcp", mcp.streamable_http_app(streamable_http_path="/", transport_security=security)
        )

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    return app
