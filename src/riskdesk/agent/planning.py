"""Planner: the model proposes a plan as JSON; code validates it before anything runs.

Planner-executor splits thinking from doing. The planner sees the brief and the tool
catalogue and returns steps. The executor (plain Python) runs them. The model never calls a
tool directly, so a prompt-injected document cannot make it call one: tools only run if
they appear in a plan that passed validation, and plans are made before any document is read.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from riskdesk.models import ProjectBrief
from riskdesk.tools import Toolbox

MAX_STEPS = 8
# verify_citations runs in the verify node on the finished memo, not as a plan step.
PLANNABLE = ("search_law", "timeline_stats", "baaja_scenario", "get_document")

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "tool": {"type": "string", "enum": list(PLANNABLE)},
                    "purpose": {"type": "string"},
                    # Arguments differ per tool, so they travel as a JSON string and are
                    # validated against the tool's own Pydantic model.
                    "args_json": {"type": "string"},
                },
                "required": ["id", "tool", "purpose", "args_json"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["rationale", "steps"],
    "additionalProperties": False,
}

PLANNER_SYSTEM = """You plan research for a federal-permitting risk memo about one project.
Return a plan of 3 to 8 steps. Each step calls one tool with JSON arguments that match the \
tool's schema exactly. Cover: the review pathway and statutory deadlines, litigation exposure \
for this project type, timeline statistics, the Senate-passed bill (BAAJA, not yet law) and, \
for transmission projects, siting and cost allocation. Do not plan steps that are not needed."""


class PlanStep(BaseModel):
    id: str
    tool: str
    purpose: str
    args: dict[str, Any]


def planner_messages(
    brief: ProjectBrief, toolbox: Toolbox, feedback: str = ""
) -> list[dict[str, Any]]:
    catalogue = [
        {
            "name": n,
            "description": toolbox.specs[n].description,
            "input_schema": toolbox.specs[n].input_schema,
        }
        for n in PLANNABLE
    ]
    text = f"<brief>{brief.model_dump_json()}</brief>\n<tools>{json.dumps(catalogue)}</tools>"
    if feedback:
        text += f"\n<feedback>The previous plan had problems: {feedback}</feedback>"
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def validate_plan(raw: str, toolbox: Toolbox) -> tuple[list[PlanStep], list[str]]:
    """Returns (valid steps, problems). Invalid steps are dropped, never 'fixed'."""
    problems: list[str] = []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [], [f"plan is not JSON: {exc.msg}"]
    steps: list[PlanStep] = []
    for i, s in enumerate(data.get("steps", [])[:MAX_STEPS]):
        tool = s.get("tool")
        if tool not in PLANNABLE:
            problems.append(f"step {i}: tool {tool!r} is not allowed")
            continue
        try:
            args = json.loads(s.get("args_json") or "{}")
            toolbox.specs[tool].args_model.model_validate(args)
        except (json.JSONDecodeError, ValidationError) as exc:
            problems.append(f"step {i} ({tool}): bad arguments: {str(exc)[:200]}")
            continue
        steps.append(
            PlanStep(
                id=str(s.get("id") or f"s{i + 1}"),
                tool=tool,
                purpose=str(s.get("purpose", ""))[:200],
                args=args,
            )
        )
    if len(data.get("steps", [])) > MAX_STEPS:
        problems.append(f"plan truncated to {MAX_STEPS} steps")
    if not any(s.tool == "search_law" for s in steps):
        problems.append("plan has no search_law step, so the memo would have no legal sources")
    return steps, problems


def default_plan(brief: ProjectBrief) -> list[PlanStep]:
    """Deterministic fallback, also used by the fake model."""
    pt, lvl = brief.project_type, brief.expected_review
    readable = pt.replace("_", " ")
    steps = [
        PlanStep(
            id="s1",
            tool="search_law",
            purpose="Review pathway, deadlines, page limits",
            args={
                "query": f"{lvl} deadline page limit lead agency environmental review",
                "doc_types": ["statute", "regulation"],
                "k": 4,
            },
        ),
        PlanStep(
            id="s2",
            tool="search_law",
            purpose="Litigation exposure and standard of review",
            args={
                "query": f"how often are {readable} projects sued litigation delay "
                "statute of limitations deference",
                "k": 5,
            },
        ),
        PlanStep(
            id="s3",
            tool="timeline_stats",
            purpose="Historical timeline baseline",
            args={"project_type": pt, "review_level": lvl},
        ),
        PlanStep(
            id="s4",
            tool="baaja_scenario",
            purpose="What-if under the Senate bill",
            args={"project_type": pt, "review_level": lvl},
        ),
        PlanStep(
            id="s5",
            tool="search_law",
            purpose="What the Senate bill would change",
            args={
                "query": "Senate permitting bill BAAJA 150 days remand vacatur deadlines",
                "doc_types": ["bill"],
                "k": 4,
            },
        ),
    ]
    if pt == "transmission":
        steps.append(
            PlanStep(
                id="s6",
                tool="search_law",
                purpose="Siting and cost allocation",
                args={
                    "query": "FERC backstop siting interregional transmission cost allocation",
                    "k": 4,
                },
            )
        )
    return steps


def fake_plan(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """FakeLLM planner: parses the brief out of the prompt and returns default_plan as JSON."""
    text = messages[0]["content"][0]["text"]
    match = re.search(r"<brief>(.*?)</brief>", text, re.S)
    brief = ProjectBrief.model_validate_json(match.group(1)) if match else None
    if brief is None:
        return {"rationale": "no brief", "steps": []}
    return {
        "rationale": "standard coverage for this project type",
        "steps": [
            {"id": s.id, "tool": s.tool, "purpose": s.purpose, "args_json": json.dumps(s.args)}
            for s in default_plan(brief)
        ],
    }
