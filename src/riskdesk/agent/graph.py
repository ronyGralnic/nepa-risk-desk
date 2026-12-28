"""Risk-memo agent as a LangGraph state machine (planner-executor + human approval).

    plan -> execute -> (replan once if steps failed) -> write -> verify -> human_review
                                                          ^                    |
                                                          +---- revise --------+
    human_review -> finalize (approve / reject / too many revisions)

LangGraph gives us three things the plain-SDK loop of project 01 did by hand:
- explicit graph structure (easy to test node by node, easy to draw),
- a checkpointer that persists state after every node, so a run survives a restart,
- `interrupt()`, which pauses the graph until a human resumes it with Command(resume=...).
"""

from __future__ import annotations

import json
import operator
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from riskdesk import telemetry
from riskdesk.agent.memo import (
    WRITER_SYSTEM,
    risk_level,
    ungrounded_numbers,
    writer_messages,
)
from riskdesk.agent.planning import (
    PLAN_SCHEMA,
    PLANNER_SYSTEM,
    default_plan,
    planner_messages,
    validate_plan,
)
from riskdesk.answer import parse_response
from riskdesk.llm import LLM
from riskdesk.models import ProjectBrief
from riskdesk.security import output_violations
from riskdesk.tools import Toolbox, ToolError

MAX_REPLANS = 1
MAX_REVISIONS = 2


class MemoState(TypedDict, total=False):
    brief: dict[str, Any]
    plan: list[dict[str, Any]]
    plan_problems: list[str]
    plan_feedback: str
    replans: int
    results: list[dict[str, Any]]
    memo: str
    citations: list[dict[str, Any]]
    risk: dict[str, Any]
    verification: dict[str, Any]
    review: dict[str, Any]
    revisions: int
    status: str
    # Reducers: values returned by nodes are added, not overwritten.
    cost_usd: Annotated[float, operator.add]
    events: Annotated[list[dict[str, Any]], operator.add]


class MemoAgent:
    def __init__(
        self,
        toolbox: Toolbox,
        llm: LLM,
        *,
        planner_model: str,
        writer_model: str,
        budget_usd: float = 0.5,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        self.toolbox = toolbox
        self.llm = llm
        self.planner_model = planner_model
        self.writer_model = writer_model
        self.budget_usd = budget_usd
        self.graph = self._build().compile(checkpointer=checkpointer or InMemorySaver())

    # ------------------------------------------------------------------ nodes
    def plan(self, state: MemoState) -> dict[str, Any]:
        brief = ProjectBrief(**state["brief"])
        with telemetry.span("agent.plan", project_type=brief.project_type) as s:
            resp = self.llm.create(
                model=self.planner_model,
                system=PLANNER_SYSTEM,
                messages=planner_messages(brief, self.toolbox, state.get("plan_feedback", "")),
                max_tokens=1200,
                output_schema=PLAN_SCHEMA,
            )
            telemetry.record_llm(s, resp, operation="plan")
            steps, problems = validate_plan(resp.text, self.toolbox)
            if not steps:
                problems.append("no valid steps; using the default plan")
                steps = default_plan(brief)
            s.set_attribute("riskdesk.plan_steps", len(steps))
        return {
            "plan": [st.model_dump() for st in steps],
            "plan_problems": problems,
            "cost_usd": resp.cost_usd,
            "events": [{"node": "plan", "steps": len(steps), "problems": problems}],
        }

    def execute(self, state: MemoState) -> dict[str, Any]:
        results = []
        for step in state["plan"]:
            with telemetry.span("agent.tool", tool=step["tool"]) as s:
                try:
                    out = self.toolbox.call(step["tool"], step["args"])
                    ok = not (step["tool"] == "search_law" and not out)
                    results.append(
                        {
                            **step,
                            "ok": ok,
                            "result": out,
                            "error": None if ok else "no evidence found",
                        }
                    )
                except ToolError as exc:
                    results.append({**step, "ok": False, "result": None, "error": str(exc)})
                s.set_attribute("riskdesk.ok", results[-1]["ok"])
        failed = [r for r in results if not r["ok"]]
        return {
            "results": results,
            "events": [{"node": "execute", "steps": len(results), "failed": len(failed)}],
        }

    def route_after_execute(self, state: MemoState) -> Literal["replan", "write"]:
        failed = [r for r in state["results"] if not r["ok"]]
        return "replan" if failed and state.get("replans", 0) < MAX_REPLANS else "write"

    def replan(self, state: MemoState) -> dict[str, Any]:
        failed = [
            f"{r['tool']}({r['args']}): {r['error']}" for r in state["results"] if not r["ok"]
        ]
        return {
            "replans": state.get("replans", 0) + 1,
            "plan_feedback": "; ".join(failed),
            "events": [{"node": "replan", "failed": failed}],
        }

    def write(self, state: MemoState) -> dict[str, Any]:
        brief = ProjectBrief(**state["brief"])
        if state.get("cost_usd", 0.0) >= self.budget_usd:
            return {"status": "budget_exceeded", "events": [{"node": "write", "skipped": "budget"}]}
        passages: dict[str, dict[str, Any]] = {}
        tool_results = []
        stats: dict[str, Any] = {}
        for r in state["results"]:
            if not r["ok"]:
                continue
            if r["tool"] == "search_law":
                for p in r["result"]:
                    passages.setdefault(p["chunk_id"], p)
            elif r["tool"] in ("timeline_stats", "baaja_scenario"):
                tool_results.append((r["tool"], r["args"], r["result"]))
                if r["tool"] == "timeline_stats":
                    stats = r["result"]
        risk = risk_level(stats)
        note = state.get("review", {}).get("note", "") if state.get("review") else ""
        messages = writer_messages(brief, list(passages.values()), tool_results, risk, note)
        allowed = {b["source"] for b in messages[0]["content"] if b["type"] == "search_result"}
        with telemetry.span("agent.write", passages=len(passages)) as s:
            resp = self.llm.create(
                model=self.writer_model, system=WRITER_SYSTEM, messages=messages, max_tokens=1800
            )
            telemetry.record_llm(s, resp, operation="write")
        answer = parse_response(resp, allowed)
        return {
            "memo": answer.text,
            "citations": [c.model_dump() for c in answer.citations],
            "risk": risk,
            "cost_usd": resp.cost_usd,
            "status": "drafted",
            "events": [
                {"node": "write", "citations": len(answer.citations), "warnings": answer.warnings}
            ],
        }

    def route_after_write(self, state: MemoState) -> Literal["verify", "end"]:
        return "end" if state.get("status") == "budget_exceeded" else "verify"

    def verify(self, state: MemoState) -> dict[str, Any]:
        memo = state["memo"]
        evidence = " ".join(c["cited_text"] for c in state.get("citations", []))
        evidence += " " + " ".join(str(r["result"]) for r in state["results"] if r["ok"])
        # The brief (e.g. "345-kV") and the risk score computed in code are grounded inputs,
        # not model inventions; leaving them out made every live memo fail this check.
        evidence += " " + json.dumps(state.get("brief", {}))
        evidence += " " + json.dumps(state.get("risk", {}))
        with telemetry.span("agent.verify"):
            checks = [c.model_dump() for c in self.toolbox.verifier.verify(memo)]
        bad_cites = [c["citation"] for c in checks if c["status"] in ("not_found", "invalid")]
        numbers = ungrounded_numbers(memo, evidence)
        violations = output_violations(memo)
        level = state.get("risk", {}).get("level", "unknown")
        citation_count = len(state.get("citations", []))
        verification: dict[str, Any] = {
            "case_citations": checks,
            "unverified_case_citations": bad_cites,
            "ungrounded_numbers": numbers,
            "output_violations": violations,
            "states_risk_level": level in memo.lower(),
            "citation_count": citation_count,
        }
        failed = [
            name
            for name, ok in (
                ("case_citations", not bad_cites),
                ("ungrounded_numbers", not numbers),
                ("output_violations", not violations),
                ("states_risk_level", verification["states_risk_level"]),
                ("min_citations", citation_count >= 3),
            )
            if not ok
        ]
        # Named failures, so the reviewer and the eval report say *which* check failed.
        verification["failed_checks"] = failed
        verification["passed"] = not failed
        return {
            "verification": verification,
            "status": "awaiting_review",
            "events": [{"node": "verify", "passed": verification["passed"]}],
        }

    def human_review(self, state: MemoState) -> dict[str, Any]:
        # Execution stops here. The value passed to interrupt() is what the reviewer sees;
        # Command(resume=...) supplies the return value when the run continues.
        decision = interrupt(
            {
                "memo": state["memo"],
                "risk": state["risk"],
                "verification": state["verification"],
                "cost_usd": state.get("cost_usd", 0.0),
            }
        )
        if not isinstance(decision, dict) or decision.get("decision") not in {
            "approve",
            "revise",
            "reject",
        }:
            decision = {"decision": "reject", "note": "invalid review payload"}
        return {
            "review": decision,
            "revisions": state.get("revisions", 0) + (1 if decision["decision"] == "revise" else 0),
            "events": [{"node": "human_review", **decision}],
        }

    def route_after_review(self, state: MemoState) -> Literal["write", "finalize"]:
        if state["review"]["decision"] == "revise" and state.get("revisions", 0) <= MAX_REVISIONS:
            return "write"
        return "finalize"

    def finalize(self, state: MemoState) -> dict[str, Any]:
        approved = state["review"]["decision"] == "approve"
        return {
            "status": "approved" if approved else "rejected",
            "events": [{"node": "finalize", "approved": approved}],
        }

    # ------------------------------------------------------------------ wiring
    def _build(self) -> StateGraph:
        g = StateGraph(MemoState)
        for name in ("plan", "execute", "replan", "write", "verify", "human_review", "finalize"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "plan")
        g.add_edge("plan", "execute")
        g.add_conditional_edges(
            "execute", self.route_after_execute, {"replan": "replan", "write": "write"}
        )
        g.add_edge("replan", "plan")
        g.add_conditional_edges("write", self.route_after_write, {"verify": "verify", "end": END})
        g.add_edge("verify", "human_review")
        g.add_conditional_edges(
            "human_review", self.route_after_review, {"write": "write", "finalize": "finalize"}
        )
        g.add_edge("finalize", END)
        return g

    # ------------------------------------------------------------------ public API
    @staticmethod
    def _config(run_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": run_id}}

    def start(self, run_id: str, brief: ProjectBrief) -> dict[str, Any]:
        with telemetry.span("agent.run", run_id=run_id):
            self.graph.invoke(
                {"brief": brief.model_dump(), "cost_usd": 0.0, "events": []}, self._config(run_id)
            )
        return self.snapshot(run_id)

    def resume(self, run_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        if self.snapshot(run_id)["status"] != "awaiting_review":
            raise ValueError("run is not waiting for review")
        with telemetry.span("agent.resume", run_id=run_id, decision=decision.get("decision")):
            self.graph.invoke(Command(resume=decision), self._config(run_id))
        return self.snapshot(run_id)

    def snapshot(self, run_id: str) -> dict[str, Any]:
        st = self.graph.get_state(self._config(run_id))
        if not st.values:
            raise KeyError(run_id)
        values = dict(st.values)
        values["run_id"] = run_id
        values["waiting_for"] = list(st.next)
        return values


def sqlite_checkpointer(path: Path) -> SqliteSaver:
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
