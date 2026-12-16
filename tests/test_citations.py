import httpx
import pytest

from riskdesk.citations import (
    CourtListenerVerifier,
    OfflineVerifier,
    extract,
    make_verifier,
)


def test_extract_normalises_spacing() -> None:
    text = "See 490 U. S. 332 and 490 U.S. 332, also 121 F.4th 902 and 12 S. Ct. 5."
    assert extract(text) == ["490 U.S. 332", "121 F.4th 902", "12 S. Ct. 5"]


def test_offline_verifier() -> None:
    checks = OfflineVerifier().verify("Methow Valley, 490 U.S. 332; fake 999 U.S. 999.")
    assert [(c.citation, c.status) for c in checks] == [
        ("490 U.S. 332", "found"),
        ("999 U.S. 999", "not_found"),
    ]
    assert isinstance(make_verifier("offline"), OfflineVerifier)
    with pytest.raises(RuntimeError):
        make_verifier("courtlistener", "")


def _client(handler: object) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]


def test_courtlistener_parses_lookup_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Token t"
        return httpx.Response(
            200,
            json=[
                {
                    "citation": "490 U.S. 332",
                    "status": 200,
                    "clusters": [
                        {"case_name": "Robertson v. Methow Valley", "absolute_url": "/o/1/"}
                    ],
                },
                {"citation": "999 U.S. 999", "status": 404, "clusters": []},
            ],
        )

    checks = CourtListenerVerifier("t", _client(handler)).verify("490 U.S. 332; 999 U.S. 999")
    assert checks[0].status == "found" and checks[0].url == "https://www.courtlistener.com/o/1/"
    assert checks[1].status == "not_found"


def test_courtlistener_retries_once_on_429_then_degrades() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, headers={"Retry-After": "0"})

    checks = CourtListenerVerifier("t", _client(handler), max_wait_s=0).verify("490 U.S. 332")
    assert calls["n"] == 2 and checks[0].status == "unchecked"


def test_courtlistener_skips_text_without_citations() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not be called")

    assert CourtListenerVerifier("t", _client(handler)).verify("no citations here") == []
