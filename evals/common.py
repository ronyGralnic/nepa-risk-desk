"""Shared helpers for the evaluation scripts."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from riskdesk.agent.planning import fake_plan
from riskdesk.config import Settings, get_settings
from riskdesk.llm import FakeLLM
from riskdesk.runtime import Runtime, build_runtime

EVALS = Path(__file__).resolve().parent
GOLDEN = EVALS / "golden"
RESULTS = EVALS / "results"


def load_jsonl(name: str) -> list[dict[str, Any]]:
    path = GOLDEN / name if not Path(name).is_absolute() else Path(name)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def make_runtime(live: bool, **overrides: Any) -> Runtime:
    """Offline: FakeLLM + hashing embeddings (deterministic, free). Live: settings from .env."""
    base: Settings = get_settings()
    if not live:
        base = replace(
            base,
            llm_backend="fake",
            embedder="hashing",
            qdrant_url="",
            qdrant_path=":memory:",
            citations_backend="offline",
        )
    s = replace(base, **overrides)
    llm = FakeLLM(planner=fake_plan) if not live else None
    return build_runtime(s, llm=llm, checkpointer=InMemorySaver())


# ------------------------------------------------------------------ retrieval metrics
def recall_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def hit_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & set(relevant) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Sequence[str], k: int = 10) -> float:
    for i, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(p * len(ordered)))], 1)


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    box: dict[str, float] = {}
    start = time.perf_counter()
    yield box
    box["ms"] = (time.perf_counter() - start) * 1000


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Agreement between two binary raters, corrected for agreement by chance."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two equal-length, non-empty label lists")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else round((observed - expected) / (1 - expected), 4)
