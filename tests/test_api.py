from typing import Any

import pytest
from fastapi.testclient import TestClient

from riskdesk.api.app import TokenBucket, create_app
from riskdesk.runtime import Runtime

BRIEF = {
    "name": "Mesa Solar",
    "project_type": "solar",
    "state": "NV",
    "federal_nexus": "BLM right-of-way",
}


@pytest.fixture
def client(runtime: Runtime) -> Any:
    with TestClient(create_app(runtime)) as c:
        yield c


def test_basic_routes_and_security_headers(client: TestClient) -> None:
    health = client.get("/healthz").json()
    assert health["status"] == "ok"
    assert health["version"] not in ("", None)  # the deploy job waits for this exact string
    info = client.get("/api/info").json()
    assert info["statistics"] == "synthetic" and info["mcp_http"] is True
    page = client.get("/")
    assert page.status_code == 200 and "What's new here: WebMCP" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200


def test_ask_json_and_stream(client: TestClient) -> None:
    r = client.post("/api/ask", json={"question": "What are the EIS page limits?"}).json()
    assert r["answer"]["citations"] and r["hits"]
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422
    with client.stream("GET", "/api/ask/stream", params={"q": "FAST-41 limitations"}) as s:
        body = "".join(s.iter_text())
    assert body.index("event: hits") < body.index("event: delta") < body.index("event: answer")


def test_stats_routes(client: TestClient) -> None:
    assert client.get("/api/stats/solar").json()["synthetic"] is True
    assert "assumptions" in client.get("/api/scenario/mining?review_level=EA").json()
    assert client.get("/api/stats/nuclear").status_code == 422


def test_memo_flow_requires_reviewer_token(client: TestClient) -> None:
    run = client.post("/api/memos", json=BRIEF).json()
    rid = run["run_id"]
    assert run["status"] == "awaiting_review"
    assert client.get(f"/api/memos/{rid}").json()["run_id"] == rid
    assert client.get("/api/memos/nope").status_code == 404
    body = {"decision": "approve", "reviewer": "Dana"}
    assert client.post(f"/api/memos/{rid}/review", json=body).status_code == 401
    bad = {"Authorization": "Bearer wrong"}
    assert client.post(f"/api/memos/{rid}/review", json=body, headers=bad).status_code == 401
    good = {"Authorization": "Bearer rev-token"}
    assert (
        client.post(f"/api/memos/{rid}/review", json=body, headers=good).json()["status"]
        == "approved"
    )
    assert client.post(f"/api/memos/{rid}/review", json=body, headers=good).status_code == 409
    assert client.post("/api/memos/nope/review", json=body, headers=good).status_code == 404
    assert client.post("/api/memos", json={**BRIEF, "project_type": "nuclear"}).status_code == 422


def test_mcp_http_requires_bearer_token(client: TestClient) -> None:
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "1"},
        },
    }
    h = {"Accept": "application/json, text/event-stream"}
    assert client.post("/mcp/", json=init, headers=h).status_code == 401
    ok = client.post("/mcp/", json=init, headers={**h, "Authorization": "Bearer mcp-token"})
    assert ok.status_code == 200 and "nepa-risk-desk" in ok.text


def test_token_bucket() -> None:
    bucket = TokenBucket(rate_per_minute=2)
    assert [bucket.allow("a"), bucket.allow("a"), bucket.allow("a")] == [True, True, False]
    assert bucket.allow("b")  # buckets are per client


def test_rate_limit_returns_429(runtime: Runtime) -> None:
    from dataclasses import replace

    limited = replace(runtime, settings=replace(runtime.settings, rate_per_minute=1))
    with TestClient(create_app(limited)) as c:
        q = {"question": "What are the EIS page limits?"}
        assert c.post("/api/ask", json=q).status_code == 200
        assert c.post("/api/ask", json=q).status_code == 429
