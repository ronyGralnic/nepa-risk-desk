"""Shared fixtures. Everything runs offline: FakeLLM, hashing embeddings, in-memory Qdrant."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from riskdesk.config import ROOT, Settings

if TYPE_CHECKING:
    from riskdesk.runtime import Runtime

CORPUS = ROOT / "data" / "corpus"


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    var = tmp_path_factory.mktemp("var")
    return replace(
        Settings(),
        llm_backend="fake",
        embedder="hashing",
        reranker="none",
        qdrant_url="",
        qdrant_path=":memory:",
        citations_backend="offline",
        var_dir=var,
        reviewer_token="rev-token",
        mcp_token="mcp-token",
        allowed_hosts=("testserver", "127.0.0.1:*"),
        otel_exporter="none",
        rate_per_minute=1000,
        corpus_dir=CORPUS,
    )


@pytest.fixture(scope="session")
def runtime(settings: Settings) -> Runtime:
    """Built once per test session: ingesting the corpus is the slow part.

    Imported inside the fixture so test files for early layers (ingest, index) run before
    the agent and runtime modules exist.
    """
    from langgraph.checkpoint.memory import InMemorySaver

    from riskdesk.agent.planning import fake_plan
    from riskdesk.llm import FakeLLM
    from riskdesk.runtime import build_runtime

    return build_runtime(settings, llm=FakeLLM(planner=fake_plan), checkpointer=InMemorySaver())


@pytest.fixture
def corpus_copy(tmp_path: Path) -> Path:
    target = tmp_path / "corpus"
    target.mkdir()
    for p in CORPUS.glob("*.md"):
        (target / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    return target
