"""Verify that case citations in generated text point to real decisions.

CourtListener's Citation Lookup API (Free Law Project) extracts reporter citations from a
block of text and resolves each against its database. It was built to catch hallucinated
case law, which is exactly the failure mode of an LLM-written memo.

Offline mode uses the same extractor shape against the citations our corpus actually
contains, so CI exercises the flow without a token. Its verdicts are labelled as such.
"""

from __future__ import annotations

import re
import time
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel

Status = Literal["found", "not_found", "ambiguous", "invalid", "unchecked"]

# "<volume> <reporter> <page>" for the reporters that matter in NEPA work.
CITATION_RE = re.compile(
    r"\b(\d{1,4})\s+(U\.\s?S\.|S\.\s?Ct\.|F\.\s?4th|F\.\s?3d|F\.\s?2d|F\.\s?Supp\.\s?(?:2d|3d)?)"
    r"\s+(\d{1,5})\b"
)

# Citations present in the curated corpus (data/corpus). Offline "found" means "in our corpus".
KNOWN_CITATIONS = {
    "435 U.S. 519": "Vermont Yankee Nuclear Power Corp. v. NRDC",
    "490 U.S. 332": "Robertson v. Methow Valley Citizens Council",
    "490 U.S. 360": "Marsh v. Oregon Natural Resources Council",
    "541 U.S. 752": "Department of Transportation v. Public Citizen",
    "561 U.S. 139": "Monsanto Co. v. Geertson Seed Farms",
}


class CitationCheck(BaseModel):
    citation: str
    status: Status
    case_name: str | None = None
    url: str | None = None
    checked_by: str


_CANONICAL = {
    "U.S.": "U.S.",
    "S.Ct.": "S. Ct.",
    "F.4th": "F.4th",
    "F.3d": "F.3d",
    "F.2d": "F.2d",
    "F.Supp.": "F. Supp.",
    "F.Supp.2d": "F. Supp. 2d",
    "F.Supp.3d": "F. Supp. 3d",
}


def normalise(volume: str, reporter: str, page: str) -> str:
    """'490 U. S. 332' and '490 U.S. 332' are the same citation."""
    compact = re.sub(r"\s+", "", reporter)
    return f"{volume} {_CANONICAL.get(compact, reporter)} {page}"


def extract(text: str) -> list[str]:
    seen: list[str] = []
    for m in CITATION_RE.finditer(text):
        c = normalise(*m.groups())
        if c not in seen:
            seen.append(c)
    return seen


class Verifier(Protocol):
    def verify(self, text: str) -> list[CitationCheck]: ...


class OfflineVerifier:
    def verify(self, text: str) -> list[CitationCheck]:
        return [
            CitationCheck(
                citation=c,
                status="found" if c in KNOWN_CITATIONS else "not_found",
                case_name=KNOWN_CITATIONS.get(c),
                checked_by="offline-corpus",
            )
            for c in extract(text)
        ]


_STATUS = {200: "found", 404: "not_found", 300: "ambiguous", 400: "invalid"}


class CourtListenerVerifier:
    URL = "https://www.courtlistener.com/api/rest/v4/citation-lookup/"

    def __init__(
        self, token: str, client: httpx.Client | None = None, max_wait_s: float = 30.0
    ) -> None:
        self.client = client or httpx.Client(timeout=30.0)
        self.headers = {"Authorization": f"Token {token}"}
        self.max_wait_s = max_wait_s

    def verify(self, text: str) -> list[CitationCheck]:
        if not extract(text):
            return []  # don't spend a rate-limited call on text with no citations
        resp = self.client.post(self.URL, data={"text": text[:64_000]}, headers=self.headers)
        if resp.status_code == 429:
            # The API says when to retry; wait once if it is soon enough, else give up.
            time.sleep(min(float(resp.headers.get("Retry-After", "5")), self.max_wait_s))
            resp = self.client.post(self.URL, data={"text": text[:64_000]}, headers=self.headers)
        if resp.status_code != 200:
            return [
                CitationCheck(citation=c, status="unchecked", checked_by="courtlistener")
                for c in extract(text)
            ]
        checks = []
        for item in resp.json():
            clusters = item.get("clusters") or []
            first = clusters[0] if clusters else {}
            checks.append(
                CitationCheck(
                    citation=item.get("citation", ""),
                    status=_STATUS.get(int(item.get("status", 0)), "unchecked"),  # type: ignore[arg-type]
                    case_name=first.get("case_name"),
                    url=("https://www.courtlistener.com" + first["absolute_url"])
                    if first.get("absolute_url")
                    else None,
                    checked_by="courtlistener",
                )
            )
        return checks


def make_verifier(backend: str, token: str = "") -> Verifier:
    if backend == "courtlistener":
        if not token:
            raise RuntimeError("RISKDESK_CITATIONS=courtlistener needs COURTLISTENER_TOKEN")
        return CourtListenerVerifier(token)
    return OfflineVerifier()
