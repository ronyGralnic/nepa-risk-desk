from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from riskdesk import telemetry
from riskdesk.llm import LLMResponse


def test_spans_carry_genai_attributes() -> None:
    exporter = InMemorySpanExporter()
    telemetry.setup("none", extra=exporter)
    token = telemetry.reset_run_cost()
    with telemetry.span("test.llm", tool="x") as s:
        telemetry.record_llm(
            s,
            LLMResponse([], "claude-haiku-5-5", input_tokens=1000, output_tokens=100),
            operation="answer",
        )
    span = next(sp for sp in exporter.get_finished_spans() if sp.name == "test.llm")
    assert span.attributes["gen_ai.request.model"] == "claude-haiku-5-5"
    assert span.attributes["gen_ai.usage.input_tokens"] == 1000
    assert span.attributes["riskdesk.cost_usd"] > 0
    assert "duration_ms" in span.attributes
    assert telemetry.run_cost() > 0
    telemetry._run_cost.reset(token)
