"""OpenTelemetry tracing and a per-run cost ledger.

Spans follow the OpenTelemetry GenAI semantic conventions (gen_ai.* attributes), so any
OTLP backend (Arize Phoenix in compose, Langfuse, Jaeger, Grafana Tempo) can show model,
tokens and cost per call without custom parsing.

Exporters (RISKDESK_OTEL): none | console | otlp (endpoint from OTEL_EXPORTER_OTLP_ENDPOINT).
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)

from riskdesk.llm import LLMResponse

_configured = False
tracer = trace.get_tracer("riskdesk")
log = logging.getLogger("riskdesk")

# Cost of the current request/run, without passing a ledger through every function.
_run_cost: contextvars.ContextVar[float] = contextvars.ContextVar("run_cost", default=0.0)


def setup(exporter: str = "none", extra: SpanExporter | None = None) -> None:
    """Idempotent. `extra` lets tests attach an InMemorySpanExporter."""
    global _configured
    provider = trace.get_tracer_provider()
    if not _configured:
        provider = TracerProvider(resource=Resource.create({"service.name": "nepa-risk-desk"}))
        if exporter == "console":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        elif exporter == "otlp":
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)
        _setup_logging()
        _configured = True
    if extra is not None and isinstance(provider, TracerProvider):
        provider.add_span_processor(SimpleSpanProcessor(extra))


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span().get_span_context()
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "msg": record.getMessage(),
            "logger": record.name,
        }
        if span.is_valid:  # lets you jump from a log line to its trace
            payload["trace_id"] = format(span.trace_id, "032x")
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload)


def _setup_logging() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter())
    log.handlers[:] = [handler]
    log.setLevel(logging.INFO)
    log.propagate = False


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[trace.Span]:
    with tracer.start_as_current_span(name) as s:
        for k, v in attrs.items():
            if v is not None:
                s.set_attribute(k, v if isinstance(v, str | int | float | bool) else str(v))
        start = time.perf_counter()
        try:
            yield s
        finally:
            s.set_attribute("duration_ms", round((time.perf_counter() - start) * 1000, 1))


def record_llm(s: trace.Span, resp: LLMResponse, *, operation: str) -> None:
    s.set_attribute("gen_ai.operation.name", operation)
    s.set_attribute("gen_ai.system", "anthropic")
    s.set_attribute("gen_ai.request.model", resp.model)
    s.set_attribute("gen_ai.usage.input_tokens", resp.input_tokens)
    s.set_attribute("gen_ai.usage.output_tokens", resp.output_tokens)
    s.set_attribute("riskdesk.cache_read_tokens", resp.cache_read_tokens)
    s.set_attribute("riskdesk.cost_usd", round(resp.cost_usd, 6))
    _run_cost.set(_run_cost.get() + resp.cost_usd)
    log.info(
        "llm call",
        extra={
            "fields": {
                "op": operation,
                "model": resp.model,
                "in": resp.input_tokens,
                "out": resp.output_tokens,
                "cost_usd": round(resp.cost_usd, 6),
            }
        },
    )


def run_cost() -> float:
    return _run_cost.get()


def reset_run_cost() -> contextvars.Token[float]:
    return _run_cost.set(0.0)
