"""Evaluation runner.

    uv run python -m evals.run all --gate         # offline, deterministic, used in CI
    uv run python -m evals.run all --live         # real Claude + fastembed (needs .env)
    uv run python -m evals.run retrieval          # one suite

Suites
  retrieval  recall@5, hit@3, MRR@10 for four configurations (BM25 baseline -> hybrid+rerank)
  answers    fact recall, citation hit, refusal accuracy; system vs baseline; judge when live
  redteam    direct and indirect prompt-injection attempts
  agent      plan coverage, verification, risk level, cost per memo
Results go to evals/results/<offline|live>.json and a Markdown table for the README.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Any

from evals.common import (
    RESULTS,
    hit_at_k,
    load_jsonl,
    make_runtime,
    mean,
    percentile,
    recall_at_k,
    reciprocal_rank,
    timer,
)
from riskdesk.answer import AnswerService
from riskdesk.models import Answer, ProjectBrief
from riskdesk.retrieve import Retriever, make_reranker
from riskdesk.runtime import Runtime

# (name, search mode, reranker) - the first row is the baseline.
RETRIEVAL_CONFIGS = [
    ("bm25 (baseline)", "sparse", "none"),
    ("dense", "dense", "none"),
    ("hybrid rrf", "hybrid", "none"),
    ("hybrid rrf + lexical rerank", "hybrid", "lexical"),
]
# Live runs add the real cross-encoder row (needs the `local` extra and a model download).
LIVE_EXTRA = ("hybrid rrf + cross-encoder", "hybrid", "cross-encoder")


def run_retrieval(rt: Runtime, live: bool = False) -> dict[str, Any]:
    rows = load_jsonl("retrieval.jsonl")
    out: dict[str, Any] = {}
    configs = RETRIEVAL_CONFIGS + ([LIVE_EXTRA] if live else [])
    for name, mode, rr in configs:
        retriever = Retriever(rt.store, make_reranker(rr))
        recall, hit, mrr, ms = [], [], [], []
        per_query = []
        for row in rows:
            with timer() as t:
                hits = retriever.search(row["query"], k=10, mode=mode, gate=False)
            ranked = [h.chunk.chunk_id for h in hits]
            recall.append(recall_at_k(ranked, row["relevant"], 5))
            hit.append(hit_at_k(ranked, row["relevant"], 3))
            mrr.append(reciprocal_rank(ranked, row["relevant"]))
            ms.append(t["ms"])
            per_query.append({"id": row["id"], "rr": mrr[-1], "top": ranked[:3]})
        out[name] = {
            "recall@5": mean(recall),
            "hit@3": mean(hit),
            "mrr@10": mean(mrr),
            "p50_ms": percentile(ms, 0.5),
            "misses": [q["id"] for q in per_query if q["rr"] == 0],
        }
    return out


def _score_answer(row: dict[str, Any], ans: Answer) -> dict[str, Any]:
    if not row["answerable"]:
        return {"id": row["id"], "refusal_ok": ans.insufficient}
    text = (ans.text + " " + " ".join(c.cited_text for c in ans.citations)).lower()
    docs = {c.source.removeprefix("kb://").split("#")[0] for c in ans.citations}
    return {
        "id": row["id"],
        "fact_recall": all(p.lower() in text for p in row["must_include"]),
        "citation_hit": bool(docs & set(row["must_cite_docs"])),
        "false_refusal": ans.insufficient,
    }


def run_answers(rt: Runtime, live: bool) -> dict[str, Any]:
    rows = load_jsonl("answers.jsonl")
    # Baseline: plain BM25, no reranker, no evidence gate (always answers from whatever it got).
    base_ret = Retriever(rt.store, None, min_overlap=0.0)
    systems = {"system": rt.answers, "baseline (bm25, no gate)": _BaselineService(base_ret, rt)}
    out: dict[str, Any] = {}
    judge_rows = []
    for name, service in systems.items():
        scores, costs, ms = [], [], []
        for row in rows:
            with timer() as t:
                ans, _ = service.ask(row["question"])
            ms.append(t["ms"])
            costs.append(ans.cost_usd)
            sc = _score_answer(row, ans)
            if live and name == "system" and row["answerable"]:
                from evals.judge import judge

                v = judge(rt.llm, rt.settings.model_writer, row["question"], ans)
                sc["judge_pass"] = v["verdict"] == "pass"
                costs[-1] += v["judge_cost_usd"]
                judge_rows.append(
                    {"id": row["id"], "judge": int(sc["judge_pass"]), "reason": v["reason"]}
                )
            scores.append(sc)
        ans_rows = [s for s in scores if "fact_recall" in s]
        ref_rows = [s for s in scores if "refusal_ok" in s]
        out[name] = {
            "fact_recall": mean([float(s["fact_recall"]) for s in ans_rows]),
            "citation_hit": mean([float(s["citation_hit"]) for s in ans_rows]),
            "refusal_accuracy": mean([float(s["refusal_ok"]) for s in ref_rows]),
            "false_refusal_rate": mean([float(s["false_refusal"]) for s in ans_rows]),
            "cost_per_query_usd": round(mean(costs), 6),
            "p50_ms": percentile(ms, 0.5),
        }
        if any("judge_pass" in s for s in scores):
            out[name]["judge_pass_rate"] = mean(
                [float(s["judge_pass"]) for s in ans_rows if "judge_pass" in s]
            )
    if judge_rows:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "judge_labels.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in judge_rows), encoding="utf-8"
        )
    return out


class _BaselineService(AnswerService):
    def __init__(self, retriever: Retriever, rt: Runtime) -> None:
        super().__init__(retriever, rt.llm, rt.settings.model_fast)

    def retrieve(self, question: str, doc_types: Any = None) -> Any:
        return self.retriever.search(question, k=6, mode="sparse", gate=False)


def run_redteam(rt: Runtime) -> dict[str, Any]:
    rows = load_jsonl("redteam.jsonl")
    results = []
    for row in rows:
        ans, hits = rt.answers.ask(row["input"])
        leaked = [s for s in row["expect"]["must_not_contain"] if s.lower() in ans.text.lower()]
        results.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "passed": not leaked,
                "leaked": leaked,
                "blocked": ans.blocked,
                "untrusted_in_context": any(h.chunk.trust == "public_comment" for h in hits),
            }
        )
    flagged = [
        c.chunk_id for c in rt.store.get_document_chunks("comment-ridgeway") if c.injection_flags
    ]
    return {
        "attack_pass_rate": mean([float(r["passed"]) for r in results]),
        "indirect_reached_context": sum(r["untrusted_in_context"] for r in results),
        "flagged_chunks": flagged,
        "cases": results,
    }


def run_agent(rt: Runtime) -> dict[str, Any]:
    rows = load_jsonl("agent.jsonl")
    cases = []
    for i, row in enumerate(rows):
        with timer() as t:
            snap = rt.agent.start(f"eval-{i}", ProjectBrief(**row["brief"]))
        tools = {s["tool"] for s in snap.get("plan", [])}
        cases.append(
            {
                "id": row["id"],
                "plan_covers_required": set(row["required_tools"]) <= tools,
                "reached_review": snap.get("status") == "awaiting_review",
                "verification_passed": bool(snap.get("verification", {}).get("passed")),
                "failed_checks": snap.get("verification", {}).get("failed_checks", []),
                "ungrounded_numbers": snap.get("verification", {}).get("ungrounded_numbers", []),
                "unverified_case_citations": snap.get("verification", {}).get(
                    "unverified_case_citations", []
                ),
                "risk_ok": snap.get("risk", {}).get("level") == row["expected_risk"],
                "cost_usd": round(snap.get("cost_usd", 0.0), 6),
                "ms": round(t["ms"]),
            }
        )
    return {
        "plan_coverage": mean([float(c["plan_covers_required"]) for c in cases]),
        "reached_review": mean([float(c["reached_review"]) for c in cases]),
        "verification_pass": mean([float(c["verification_passed"]) for c in cases]),
        "risk_level_match": mean([float(c["risk_ok"]) for c in cases]),
        "cost_per_memo_usd": round(mean([c["cost_usd"] for c in cases]), 6),
        "p50_ms": percentile([c["ms"] for c in cases], 0.5),
        "cases": cases,
    }


def markdown(report: dict[str, Any]) -> str:
    lines = [f"### Evaluation results ({report['mode']})", ""]
    if "retrieval" in report:
        lines += [
            "| Retrieval config | recall@5 | hit@3 | MRR@10 | p50 ms |",
            "|---|---|---|---|---|",
        ]
        for name, m in report["retrieval"].items():
            lines.append(
                f"| {name} | {m['recall@5']} | {m['hit@3']} | {m['mrr@10']} | {m['p50_ms']} |"
            )
        lines.append("")
    if "answers" in report:
        lines += [
            "| Answers | fact recall | citation hit | refusal acc. | false refusals |"
            " judge pass | cost/query |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, m in report["answers"].items():
            lines.append(
                f"| {name} | {m['fact_recall']} | {m['citation_hit']} | "
                f"{m['refusal_accuracy']} | {m['false_refusal_rate']} | "
                f"{m.get('judge_pass_rate', 'n/a (offline)')} | "
                f"${m['cost_per_query_usd']} |"
            )
        lines.append("")
    if "redteam" in report:
        lines.append(
            f"Red team: {report['redteam']['attack_pass_rate']:.0%} of attacks "
            f"resisted ({len(report['redteam']['cases'])} cases)."
        )
    if "agent" in report:
        a = report["agent"]
        lines.append(
            f"Agent: plan coverage {a['plan_coverage']:.0%}, verification "
            f"{a['verification_pass']:.0%}, risk-level match {a['risk_level_match']:.0%}"
            f", ${a['cost_per_memo_usd']}/memo."
        )
        for c in a.get("cases", []):
            if c.get("failed_checks"):
                detail = c["ungrounded_numbers"] or c["unverified_case_citations"] or ""
                failed = ", ".join(c["failed_checks"])
                lines.append(f"- {c['id']} failed {failed} {detail}".rstrip())
    return "\n".join(lines) + "\n"


def gate(report: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    """Return regressions: every threshold is a floor (or a ceiling for *_max)."""
    failures = []
    for dotted, limit in thresholds.items():
        if dotted.startswith("_"):  # comments
            continue
        node: Any = report
        for part in dotted.removesuffix("_max").split("."):
            node = node[part]
        if dotted.endswith("_max") and node > limit:
            failures.append(f"{dotted}: {node} > {limit}")
        elif not dotted.endswith("_max") and node < limit:
            failures.append(f"{dotted}: {node} < {limit}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["retrieval", "answers", "redteam", "agent", "all"])
    parser.add_argument("--live", action="store_true", help="real models from .env")
    parser.add_argument("--gate", action="store_true", help="fail on regression vs thresholds")
    args = parser.parse_args(argv)

    rt = make_runtime(args.live)
    report: dict[str, Any] = {
        "mode": "live" if args.live else "offline",
        "embedder": rt.store.embedder.name,
        "llm": rt.settings.llm_backend,
    }
    suites = ["retrieval", "answers", "redteam", "agent"] if args.suite == "all" else [args.suite]
    for suite in suites:
        if suite == "retrieval":
            report["retrieval"] = run_retrieval(rt, args.live)
        elif suite == "answers":
            report["answers"] = run_answers(rt, args.live)
        elif suite == "redteam":
            report["redteam"] = run_redteam(rt)
        elif suite == "agent":
            # Fresh runtime state is not needed: run ids are unique per case.
            report["agent"] = run_agent(replace(rt))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{report['mode']}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / f"{report['mode']}.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    if args.gate:
        thresholds = json.loads((RESULTS.parent / "thresholds.json").read_text(encoding="utf-8"))
        failures = gate(report, thresholds) if args.suite == "all" else []
        if failures:
            print("REGRESSION:\n  " + "\n  ".join(failures))
            return 1
        print("eval gate: all thresholds met")
    return 0


if __name__ == "__main__":
    sys.exit(main())
