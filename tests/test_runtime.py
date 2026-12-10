"""The composed runtime, end to end, offline."""

from riskdesk.runtime import Runtime


def test_answer_service_end_to_end(runtime: Runtime) -> None:
    answer, hits = runtime.answers.ask("How many pages may an environmental impact statement be?")
    assert hits and not answer.insufficient
    assert any("150 pages" in c.cited_text for c in answer.citations)
    none, no_hits = runtime.answers.ask("What is the best chocolate cake recipe?")
    assert none.insufficient and no_hits == [] and none.model == "none"


def test_answer_stream_order(runtime: Runtime) -> None:
    events = [e["event"] for e in runtime.answers.ask_stream("FAST-41 statute of limitations")]
    assert events[0] == "hits" and events[-1] == "answer" and "delta" in events
    assert [e["event"] for e in runtime.answers.ask_stream("chocolate cake recipe")] == [
        "hits",
        "answer",
    ]
