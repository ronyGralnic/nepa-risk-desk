"""Composition root: the one place that wires settings into concrete components.

CLI, API, MCP server, evals and tests all call build_runtime(), passing overrides
(a FakeLLM, an in-memory checkpointer) instead of patching globals.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver

from riskdesk.agent.graph import MemoAgent, sqlite_checkpointer
from riskdesk.answer import AnswerService
from riskdesk.citations import Verifier, make_verifier
from riskdesk.config import Settings, get_settings
from riskdesk.data.timelines import ReviewStats
from riskdesk.index.embed import make_embedder
from riskdesk.index.store import QdrantStore, make_client
from riskdesk.ingest.pipeline import ingest
from riskdesk.llm import LLM, make_llm
from riskdesk.retrieve import Retriever, make_reranker
from riskdesk.tools import Toolbox


@dataclass
class Runtime:
    settings: Settings
    store: QdrantStore
    retriever: Retriever
    llm: LLM
    answers: AnswerService
    stats: ReviewStats
    verifier: Verifier
    toolbox: Toolbox
    agent: MemoAgent


def build_runtime(
    settings: Settings | None = None,
    *,
    llm: LLM | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    ingest_corpus: bool = True,
) -> Runtime:
    s = settings or get_settings()
    store = QdrantStore(make_client(s), s.collection, make_embedder(s.embedder))
    if ingest_corpus:
        with warnings.catch_warnings():
            # Local mode ignores payload indexes (it scans); the server uses them.
            warnings.filterwarnings("ignore", message="Payload indexes have no effect")
            ingest(store, s.corpus_dir)
    else:
        store.ensure_collection()
    retriever = Retriever(store, make_reranker(s.reranker))
    model = llm or make_llm(s.llm_backend, s.anthropic_api_key)
    stats = ReviewStats(s.reviews_csv)
    verifier = make_verifier(s.citations_backend, s.courtlistener_token)
    toolbox = Toolbox(retriever, stats, verifier)
    agent = MemoAgent(
        toolbox,
        model,
        planner_model=s.model_fast,
        writer_model=s.model_writer,
        budget_usd=s.budget_usd_per_run,
        checkpointer=checkpointer or sqlite_checkpointer(s.var_dir / "checkpoints.sqlite"),
    )
    return Runtime(
        s,
        store,
        retriever,
        model,
        AnswerService(retriever, model, s.model_fast),
        stats,
        verifier,
        toolbox,
        agent,
    )
