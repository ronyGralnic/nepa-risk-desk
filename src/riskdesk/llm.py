"""One interface for model calls, two implementations.

- AnthropicLLM: the real Claude API (prompt caching, retries, streaming, cost).
- FakeLLM: deterministic stand-in for tests, CI and the offline demo. It does what the
  real model is asked to do in the simplest honest way (cites the first sentences of the
  first search results), so every layer above it can be tested without a key.
Everything above this file sees only `LLM`, `LLMResponse` and plain-dict content blocks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

# USD per million tokens, from platform.claude.com/docs/en/models/overview (checked 2026-12-04).
# Haiku 5.5 is listed "from" these prices; re-check before quoting costs.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "fake": (0.0, 0.0),
}
CACHE_READ_FACTOR = 0.1  # cached input is billed at 10% of the input price
CACHE_WRITE_FACTOR = 1.25  # writing the 5-minute cache costs 25% more than plain input

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


@dataclass
class LLMResponse:
    blocks: list[dict[str, Any]]
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str = "end_turn"

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.blocks if b.get("type") == "text")

    @property
    def cost_usd(self) -> float:
        inp, out = PRICES.get(self.model, (0.0, 0.0))
        return (
            self.input_tokens * inp
            + self.cache_read_tokens * inp * CACHE_READ_FACTOR
            + self.cache_write_tokens * inp * CACHE_WRITE_FACTOR
            + self.output_tokens * out
        ) / 1_000_000


@dataclass
class StreamEvent:
    kind: str  # "text" | "citation" | "done"
    text: str = ""
    citation: dict[str, Any] | None = None
    response: LLMResponse | None = None


class LLM(Protocol):
    def create(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse: ...

    def stream(
        self, *, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024
    ) -> Iterator[StreamEvent]: ...


def _system_blocks(system: str) -> list[dict[str, Any]]:
    # The system prompt is identical on every call, so it is the natural cache prefix.
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


class AnthropicLLM:
    """Claude adapter.

    Claude 5.x models think by default (adaptive thinking), and thinking tokens count
    toward max_tokens. Callers pass max_tokens as the budget for the *answer*; this adapter
    adds `thinking_headroom` on top and asks for low effort, so a short limit can never be
    spent entirely on thinking (stop_reason "max_tokens" with no text block).
    """

    def __init__(
        self,
        api_key: str,
        client: Any = None,
        *,
        effort: str = "low",
        thinking_headroom: int = 3000,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key, max_retries=3, timeout=60.0)
        self.client = client
        self.effort = effort
        self.thinking_headroom = thinking_headroom

    def _output_config(self, output_schema: dict[str, Any] | None) -> dict[str, Any]:
        config: dict[str, Any] = {"effort": self.effort}
        if output_schema is not None:
            config["format"] = {"type": "json_schema", "schema": output_schema}
        return config

    @staticmethod
    def _to_response(msg: Any, model: str) -> LLMResponse:
        usage = msg.usage
        return LLMResponse(
            blocks=[b.model_dump(exclude_none=True) for b in msg.content],
            model=model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            stop_reason=msg.stop_reason or "end_turn",
        )

    def create(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens + self.thinking_headroom,
            "system": _system_blocks(system),
            "messages": messages,
            "output_config": self._output_config(output_schema),
        }
        return self._to_response(self.client.messages.create(**kwargs), model)

    def stream(
        self, *, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024
    ) -> Iterator[StreamEvent]:
        with self.client.messages.stream(
            model=model,
            max_tokens=max_tokens + self.thinking_headroom,
            system=_system_blocks(system),
            messages=messages,
            output_config=self._output_config(None),
        ) as stream:
            for event in stream:
                if event.type != "content_block_delta":
                    continue
                if event.delta.type == "text_delta":
                    yield StreamEvent("text", text=event.delta.text)
                elif event.delta.type == "citations_delta":
                    yield StreamEvent("citation", citation=event.delta.citation.model_dump())
            final = stream.get_final_message()
        yield StreamEvent("done", response=self._to_response(final, model))


# ----------------------------------------------------------------------------- fake


def _search_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            found.extend(b for b in content if b.get("type") == "search_result")
    return found


def _last_text(messages: list[dict[str, Any]]) -> str:
    content = messages[-1].get("content") if messages else None
    if isinstance(content, list) and content and content[-1].get("type") == "text":
        return str(content[-1]["text"])
    return str(content or "")


def _first_sentence(text: str) -> str:
    text = re.sub(r"<<.*?>>", "", text, flags=re.S).strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    return parts[0] if parts else text


@dataclass
class FakeLLM:
    """Deterministic model double.

    - With an output schema: returns `planner(messages)` as JSON (see agent.fake_plan).
    - With search results: one cited sentence per result (max 3), never following
      instructions found inside results.
    - Without search results: replies INSUFFICIENT_EVIDENCE.
    """

    planner: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def create(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {"model": model, "system": system, "messages": messages, "output_schema": output_schema}
        )
        words_in = sum(len(json.dumps(m)) for m in messages) // 4
        if output_schema is not None:
            payload = self.planner(messages) if self.planner else {}
            return LLMResponse(
                [{"type": "text", "text": json.dumps(payload)}],
                "fake",
                input_tokens=words_in,
                output_tokens=60,
            )
        results = _search_results(messages)
        trusted = [
            (i, r)
            for i, r in enumerate(results)
            if not r["content"][0]["text"].startswith("<<UNTRUSTED")
        ]
        if not trusted:
            return LLMResponse(
                [{"type": "text", "text": INSUFFICIENT}],
                "fake",
                input_tokens=words_in,
                output_tokens=3,
            )
        blocks: list[dict[str, Any]] = []
        for idx, r in trusted[:3]:
            sentence = _first_sentence(r["content"][0]["text"])
            blocks.append(
                {
                    "type": "text",
                    "text": sentence + " ",
                    "citations": [
                        {
                            "type": "search_result_location",
                            "source": r["source"],
                            "title": r["title"],
                            "cited_text": r["content"][0]["text"],
                            "search_result_index": idx,
                            "start_block_index": 0,
                            "end_block_index": 1,
                        }
                    ],
                }
            )
        risk = re.search(r'<risk>.*?"level": "(\w+)"', _last_text(messages), re.S)
        if risk:  # writer call: state the computed risk level, as the real prompt demands
            blocks.insert(
                0, {"type": "text", "text": f"Risk level: {risk.group(1)} (computed by riskdesk). "}
            )
        out = sum(len(b["text"].split()) for b in blocks)
        return LLMResponse(blocks, "fake", input_tokens=words_in, output_tokens=out)

    def stream(
        self, *, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024
    ) -> Iterator[StreamEvent]:
        resp = self.create(model=model, system=system, messages=messages, max_tokens=max_tokens)
        for block in resp.blocks:
            for word in block.get("text", "").split(" "):
                if word:
                    yield StreamEvent("text", text=word + " ")
            for c in block.get("citations", []):
                yield StreamEvent("citation", citation=c)
        yield StreamEvent("done", response=resp)


def make_llm(backend: str, api_key: str = "") -> LLM:
    if backend == "anthropic":
        if not api_key:
            raise RuntimeError("RISKDESK_LLM=anthropic needs ANTHROPIC_API_KEY")
        return AnthropicLLM(api_key)
    if backend == "fake":

        def planner(messages: list[dict[str, Any]]) -> dict[str, Any]:
            # Imported on first use: the agent package is built after this module (chapter 06).
            from riskdesk.agent.planning import fake_plan

            return fake_plan(messages)

        return FakeLLM(planner=planner)
    raise ValueError(f"unknown LLM backend {backend!r}")
