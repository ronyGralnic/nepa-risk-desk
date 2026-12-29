import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from riskdesk.agent.graph import MemoAgent, sqlite_checkpointer
from riskdesk.agent.memo import risk_level, ungrounded_numbers
from riskdesk.agent.planning import default_plan, fake_plan, validate_plan
from riskdesk.llm import FakeLLM
from riskdesk.models import ProjectBrief
from riskdesk.runtime import Runtime

BRIEF = ProjectBrief(
    name="Prairie Link 345-kV line",
    project_type="transmission",
    state="ND",
    federal_nexus="Crosses BLM land; DOE loan guarantee",
)


def _agent(rt: Runtime, llm: Any = None, **kw: Any) -> MemoAgent:
    return MemoAgent(
        rt.toolbox,
        llm or FakeLLM(planner=fake_plan),
        planner_model="p",
        writer_model="w",
        checkpointer=kw.pop("checkpointer", InMemorySaver()),
        **kw,
    )


def test_validate_plan_drops_bad_steps(runtime: Runtime) -> None:
    raw = json.dumps(
        {
            "rationale": "r",
            "steps": [
                {"id": "1", "tool": "send_email", "purpose": "x", "args_json": "{}"},
                {
                    "id": "2",
                    "tool": "timeline_stats",
                    "purpose": "x",
                    "args_json": '{"project_type": 1}',
                },
                {"id": "3", "tool": "timeline_stats", "purpose": "x", "args_json": "not json"},
                {
                    "id": "4",
                    "tool": "timeline_stats",
                    "purpose": "x",
                    "args_json": '{"project_type": "solar"}',
                },
            ],
        }
    )
    steps, problems = validate_plan(raw, runtime.toolbox)
    assert [s.id for s in steps] == ["4"]
    assert len(problems) == 4  # three bad steps + "no search_law step"
    assert validate_plan("{oops", runtime.toolbox)[1][0].startswith("plan is not JSON")


def test_default_plan_adds_siting_step_for_transmission() -> None:
    assert len(default_plan(BRIEF)) == 6
    assert len(default_plan(BRIEF.model_copy(update={"project_type": "solar"}))) == 5
    assert fake_plan([{"content": [{"text": "no brief"}]}])["steps"] == []


def test_risk_level_and_number_grounding() -> None:
    assert risk_level({})["level"] == "unknown"
    assert risk_level({"n": 5, "litigation_rate": 0.66, "median_years": 6})["level"] == "high"
    assert risk_level({"n": 5, "litigation_rate": 0.1, "median_years": 1})["level"] == "low"
    assert ungrounded_numbers("It takes 4.72 years and 99 pages, step 3.", "median 4.72") == ["99"]


def test_rates_written_as_percent_are_grounded() -> None:
    # Regression from the live eval: g01, g03 and g05 failed on 44.3, 46.3 and 39.6, which are
    # the tool's litigation rates (0.443, 0.463, 0.396) written as percentages.
    evidence = '{"litigation_rate": 0.463, "median_years": 5.36}'
    assert (
        ungrounded_numbers("About 46.3% (roughly 46%) of reviews were litigated.", evidence) == []
    )
    assert ungrounded_numbers("About 47.1% were litigated.", evidence) == ["47.1"]


def test_full_run_pauses_for_review_then_revises_and_approves(runtime: Runtime) -> None:
    agent = _agent(runtime)
    snap = agent.start("run-1", BRIEF)
    assert snap["status"] == "awaiting_review" and snap["waiting_for"] == ["human_review"]
    assert snap["verification"]["passed"] is True
    assert snap["risk"]["level"] in {"low", "medium", "high"}
    assert [e["node"] for e in snap["events"]] == ["plan", "execute", "write", "verify"]
    snap = agent.resume("run-1", {"decision": "revise", "note": "add siting", "reviewer": "r"})
    assert snap["status"] == "awaiting_review" and snap["revisions"] == 1
    snap = agent.resume("run-1", {"decision": "approve", "note": "", "reviewer": "r"})
    assert snap["status"] == "approved" and snap["waiting_for"] == []
    with pytest.raises(ValueError):
        agent.resume("run-1", {"decision": "approve"})
    with pytest.raises(KeyError):
        agent.snapshot("never-started")


def test_invalid_review_payload_rejects(runtime: Runtime) -> None:
    agent = _agent(runtime)
    agent.start("run-2", BRIEF)
    assert agent.resume("run-2", {"decision": "ship it"})["status"] == "rejected"


def test_revision_limit(runtime: Runtime) -> None:
    agent = _agent(runtime)
    agent.start("run-3", BRIEF)
    for _ in range(3):
        snap = agent.resume("run-3", {"decision": "revise", "note": "again"})
    assert snap["status"] == "rejected"  # third revise exceeds MAX_REVISIONS


def test_failed_steps_trigger_one_replan(runtime: Runtime) -> None:
    def bad_plan(messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "rationale": "r",
            "steps": [
                {
                    "id": "s1",
                    "tool": "search_law",
                    "purpose": "p",
                    "args_json": json.dumps({"query": "chocolate cake frosting recipe"}),
                }
            ],
        }

    snap = _agent(runtime, FakeLLM(planner=bad_plan)).start("run-4", BRIEF)
    nodes = [e["node"] for e in snap["events"]]
    assert nodes[:5] == ["plan", "execute", "replan", "plan", "execute"]
    assert snap["replans"] == 1


def test_empty_plan_falls_back_to_default(runtime: Runtime) -> None:
    snap = _agent(runtime, FakeLLM(planner=lambda m: {"rationale": "", "steps": []})).start(
        "run-5", BRIEF
    )
    assert "no valid steps; using the default plan" in snap["plan_problems"]
    assert snap["status"] == "awaiting_review"


def test_budget_stops_before_writing(runtime: Runtime) -> None:
    snap = _agent(runtime, budget_usd=0.0).start("run-6", BRIEF)
    assert snap["status"] == "budget_exceeded" and "memo" not in snap


def test_state_survives_a_restart_with_sqlite(runtime: Runtime, tmp_path: Path) -> None:
    db = tmp_path / "cp.sqlite"
    _agent(runtime, checkpointer=sqlite_checkpointer(db)).start("run-7", BRIEF)
    fresh = _agent(runtime, checkpointer=sqlite_checkpointer(db))  # "after a restart"
    assert fresh.snapshot("run-7")["status"] == "awaiting_review"
    assert fresh.resume("run-7", {"decision": "approve"})["status"] == "approved"


def test_verify_counts_brief_and_computed_score_as_grounded(runtime: Runtime) -> None:
    # Regression from the first live eval: every memo failed verification because the
    # project name ("345-kV") and the risk score computed in code (73) were not part of the
    # evidence, so the number check called them invented.
    agent = _agent(runtime)
    state: dict[str, Any] = {
        "brief": BRIEF.model_copy(update={"name": "Prairie Link 345-kV line"}).model_dump(),
        "risk": {"score": 73, "level": "high", "basis": "synthetic"},
        "memo": "Prairie Link 345-kV line: risk is high (score 73). Reviews took 2025 days.",
        "citations": [{"cited_text": t} for t in ("a", "b", "c")],
        "results": [],
    }
    v = agent.verify(state)["verification"]  # type: ignore[arg-type]
    assert v["ungrounded_numbers"] == ["2025"]
    assert v["failed_checks"] == ["ungrounded_numbers"]
    assert v["passed"] is False
