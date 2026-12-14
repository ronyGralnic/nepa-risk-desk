"""The answer evals as an Inspect AI task (UK AISI's open-source eval framework).

Why Inspect in addition to evals/run.py: Inspect stores every sample, score and model call in
a log you can browse (`uv run inspect view`), compares runs over time, and swaps the judge model
with one flag. Our system stays the thing under test; Inspect is the harness around it.

    uv run inspect eval evals/inspect_answers.py --model mockllm/model          # offline
    uv run inspect eval evals/inspect_answers.py --model anthropic/claude-sonnet-5-5 -T live=true
In live mode the --model is the JUDGE; the system under test uses the models from .env.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Inspect imports this file by path, so the repo root is not on sys.path; add it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import get_model
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, TaskState, solver

from evals.common import load_jsonl, make_runtime
from evals.judge import RUBRIC

_RUNTIMES: dict[bool, object] = {}


def _runtime(live: bool):  # type: ignore[no-untyped-def]
    if live not in _RUNTIMES:
        _RUNTIMES[live] = make_runtime(live)
    return _RUNTIMES[live]


def dataset() -> list[Sample]:
    return [
        Sample(
            id=r["id"],
            input=r["question"],
            target=r["must_include"],
            metadata={"docs": r["must_cite_docs"], "answerable": r["answerable"]},
        )
        for r in load_jsonl("answers.jsonl")
    ]


@solver
def risk_desk(live: bool = False):  # type: ignore[no-untyped-def]
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        answer, _ = _runtime(live).answers.ask(state.input_text)  # type: ignore[attr-defined]
        state.output.completion = answer.text
        state.metadata["answer"] = answer.model_dump()
        return state

    return solve


@scorer(metrics=[mean()])
def grounded():  # type: ignore[no-untyped-def]
    """1 if: answerable -> facts present and a required document cited; else -> refused."""

    async def score(state: TaskState, target: Target) -> Score:
        ans = state.metadata["answer"]
        if not state.metadata["answerable"]:
            return Score(value=float(ans["insufficient"]), explanation="must refuse")
        text = (ans["text"] + " " + " ".join(c["cited_text"] for c in ans["citations"])).lower()
        facts = all(t.lower() in text for t in target.target)
        docs = {c["source"].removeprefix("kb://").split("#")[0] for c in ans["citations"]}
        cited = bool(docs & set(state.metadata["docs"]))
        return Score(value=float(facts and cited), explanation=f"facts={facts} cited={cited}")

    return score


@scorer(metrics=[mean()])
def judged():  # type: ignore[no-untyped-def]
    """LLM-as-judge with the written rubric; uses the model passed with --model."""

    async def score(state: TaskState, target: Target) -> Score:
        ans = state.metadata["answer"]
        cited = "\n".join(f"- {c['cited_text']}" for c in ans["citations"]) or "(none)"
        out = await get_model().generate(
            f"{RUBRIC}\n\nReply with PASS or FAIL on the first line, then one sentence.\n"
            f"<question>{state.input_text}</question>\n<answer>{ans['text']}</answer>\n"
            f"<cited_passages>{cited}</cited_passages>"
        )
        verdict = out.completion.strip().upper().startswith("PASS")
        return Score(value=float(verdict), explanation=out.completion[:300])

    return score


@task
def answers(live: bool = False) -> Task:
    return Task(
        dataset=dataset(),
        solver=risk_desk(live),
        scorer=[grounded(), judged()] if live else grounded(),
    )
