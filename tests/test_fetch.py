from pathlib import Path

import httpx
import pytest

from riskdesk.ingest import fetch
from riskdesk.ingest.parse import parse_markdown

# Recorded-shape responses (trimmed). The real endpoints are not reachable from CI.
USCODE_HTML = (
    "<html><body><h3>§4336a. Timely and unified Federal reviews</h3>"
    "<p>(g) Deadlines.</p></body></html>"
)
FR_JSON = {
    "results": [
        {
            "title": "Removal of NEPA Implementing Regulations",
            "abstract": "CEQ removes its regulations.",
            "type": "Rule",
            "html_url": "https://www.federalregister.gov/d/2025-03014",
            "publication_date": "2025-02-25",
            "document_number": "2025-03014",
            "raw_text_url": "https://www.federalregister.gov/raw/2025-03014.txt",
        }
    ]
}
CL_SEARCH = {
    "results": [
        {
            "caseName": "Seven County Infrastructure Coalition v. Eagle County",
            "cluster_id": 101,
            "court_id": "scotus",
            "dateFiled": "2025-05-29",
            "citation": ["605 U.S. 168"],
            "absolute_url": "/opinion/101/seven/",
            "opinions": [{"id": 9}],
            "snippet": "NEPA",
        }
    ]
}
CONGRESS = {
    "textVersions": [
        {
            "type": "Engrossed Amendment Senate",
            "date": "2026-11-19T00:00:00Z",
            "formats": [{"type": "Formatted Text", "url": "https://x/bill.htm"}],
        }
    ]
}


def handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "govinfo.gov" in url:
        return httpx.Response(200, text=USCODE_HTML, headers={"last-modified": "2024-01-01"})
    if "documents.json" in url:
        assert request.url.params["conditions[term]"] == "NEPA"
        return httpx.Response(200, json=FR_JSON)
    if "/raw/" in url:
        return httpx.Response(200, text="Full rule text.")
    if "/search/" in url:
        assert request.headers["Authorization"] == "Token tok"
        return httpx.Response(200, json=CL_SEARCH)
    if "/opinions/9/" in url:
        return httpx.Response(200, json={"plain_text": "We reverse."})
    if "api.congress.gov" in url:
        return httpx.Response(200, json=CONGRESS)
    if url == "https://x/bill.htm":
        return httpx.Response(200, text="<h2>SEC. 101</h2><p>150 days.</p>")
    return httpx.Response(404)


@pytest.fixture
def client() -> httpx.Client:
    return fetch.make_client(httpx.MockTransport(handler))


def test_fetchers_produce_documents(client: httpx.Client) -> None:
    us = fetch.fetch_uscode(client, ["4336a"])
    assert us[0].id == "uscode-42-4336a" and "## §4336a" in us[0].body
    fr = fetch.fetch_federal_register(client, "NEPA")
    assert fr[0].authority == "binding" and "Full rule text." in fr[0].body
    cl = fetch.fetch_courtlistener(client, "q", "tok")
    assert cl[0].citation == "605 U.S. 168" and "We reverse." in cl[0].body
    bill = fetch.fetch_congress_bill(client, "key")
    assert bill[0].doc_type == "bill" and bill[0].date == "2026-11-19"


def test_written_documents_round_trip(client: httpx.Client, tmp_path: Path) -> None:
    paths = fetch.write_documents(fetch.fetch_uscode(client, ["4336a"]), tmp_path)
    doc = parse_markdown(paths[0].read_text(encoding="utf-8"))
    assert doc.citation == "42 U.S.C. 4336a"


def test_http_errors_raise(client: httpx.Client) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        fetch.make_client(httpx.MockTransport(lambda r: httpx.Response(503))).get(
            "https://www.govinfo.gov/x"
        ).raise_for_status()


def test_env_or_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(SystemExit):
        fetch.env_or_fail("NOPE_KEY")
