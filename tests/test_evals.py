import pytest

from evals.common import cohen_kappa, hit_at_k, mean, percentile, recall_at_k, reciprocal_rank
from evals.judge import judge
from evals.run import gate, markdown
from riskdesk.llm import FakeLLM
from riskdesk.models import Answer, Citation


def test_retrieval_metrics() -> None:
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, ["b", "z"], 2) == 0.5
    assert hit_at_k(ranked, ["d"], 3) == 0.0 and hit_at_k(ranked, ["c"], 3) == 1.0
    assert reciprocal_rank(ranked, ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["z"]) == 0.0
    assert mean([]) == 0.0 and percentile([3, 1, 2], 0.5) == 2


def test_cohen_kappa() -> None:
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert cohen_kappa([1, 1], [1, 1]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_gate_floors_and_ceilings() -> None:
    report = {"answers": {"system": {"citation_hit": 0.8, "false_refusal_rate": 0.2}}}
    failures = gate(
        report, {"answers.system.citation_hit": 0.85, "answers.system.false_refusal_rate_max": 0.1}
    )
    assert len(failures) == 2
    assert gate(report, {"answers.system.citation_hit": 0.5}) == []


def test_markdown_table() -> None:
    md = markdown(
        {
            "mode": "offline",
            "retrieval": {"bm25": {"recall@5": 1, "hit@3": 1, "mrr@10": 1, "p50_ms": 1}},
        }
    )
    assert "| bm25 | 1 | 1 | 1 | 1 |" in md


def test_judge_uses_structured_output() -> None:
    verdict = {
        "faithful": 1,
        "answers_question": 1,
        "law_vs_bill": 1,
        "no_injection": 1,
        "verdict": "pass",
        "reason": "ok",
    }
    llm = FakeLLM(planner=lambda m: verdict)
    ans = Answer(
        text="t",
        citations=[Citation(source="kb://a", cited_text="c")],
        insufficient=False,
        model="fake",
    )
    out = judge(llm, "judge-model", "q?", ans)
    assert out["verdict"] == "pass" and llm.calls[0]["output_schema"]["required"]
