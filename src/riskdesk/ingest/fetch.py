"""Fetch official public-domain sources and store them as corpus Markdown.

Each fetcher returns Document objects and never writes outside the target directory.
The HTTP client is injected so tests can replay recorded responses with httpx.MockTransport.
US federal government works are public domain; court opinions come via CourtListener
(Free Law Project) under its terms.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import httpx
import yaml

from riskdesk.ingest.chunk import slugify
from riskdesk.ingest.parse import html_to_text
from riskdesk.models import Document

USER_AGENT = "nepa-risk-desk/0.1 (+https://github.com/; research tool)"
USCODE_SECTIONS = ["4332", "4336", "4336a", "4336e", "4370m-6"]


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(30.0),
        follow_redirects=True,
        transport=transport,
    )


def fetch_uscode(client: httpx.Client, sections: Iterable[str] = USCODE_SECTIONS) -> list[Document]:
    docs = []
    for section in sections:
        url = f"https://www.govinfo.gov/link/uscode/42/{section}?link-type=html"
        resp = client.get(url)
        resp.raise_for_status()
        docs.append(
            Document(
                id=f"uscode-42-{section}",
                title=f"42 U.S.C. {section} (official text)",
                doc_type="statute",
                authority="binding",
                jurisdiction="US-federal",
                date=resp.headers.get("last-modified", "unknown"),
                citation=f"42 U.S.C. {section}",
                source_url=url,
                trust="official",
                body=html_to_text(resp.text),
            )
        )
    return docs


def fetch_federal_register(client: httpx.Client, term: str, per_page: int = 5) -> list[Document]:
    resp = client.get(
        "https://www.federalregister.gov/api/v1/documents.json",
        params={
            "conditions[term]": term,
            "per_page": per_page,
            "order": "newest",
            "fields[]": [
                "title",
                "abstract",
                "html_url",
                "publication_date",
                "document_number",
                "raw_text_url",
                "type",
            ],
        },
    )
    resp.raise_for_status()
    docs = []
    for item in resp.json().get("results", []):
        body = f"## Abstract\n{item.get('abstract') or ''}"
        if item.get("raw_text_url"):
            raw = client.get(item["raw_text_url"])
            if raw.status_code == 200:
                body += "\n\n## Full text\n" + html_to_text(raw.text)
        docs.append(
            Document(
                id=f"fr-{item['document_number']}",
                title=item["title"],
                doc_type="regulation",
                authority="binding" if item.get("type") == "Rule" else "secondary",
                jurisdiction="US-federal",
                date=item["publication_date"],
                citation=f"Fed. Reg. doc. {item['document_number']}",
                source_url=item["html_url"],
                trust="official",
                body=body,
            )
        )
    return docs


def fetch_courtlistener(
    client: httpx.Client, query: str, token: str, limit: int = 3
) -> list[Document]:
    headers = {"Authorization": f"Token {token}"}
    resp = client.get(
        "https://www.courtlistener.com/api/rest/v4/search/",
        params={"q": query, "type": "o", "order_by": "score desc"},
        headers=headers,
    )
    resp.raise_for_status()
    docs = []
    for result in resp.json().get("results", [])[:limit]:
        opinions = result.get("opinions") or []
        text = ""
        if opinions:
            op = client.get(
                f"https://www.courtlistener.com/api/rest/v4/opinions/{opinions[0]['id']}/",
                params={"fields": "plain_text,html_with_citations"},
                headers=headers,
            )
            if op.status_code == 200:
                data = op.json()
                text = data.get("plain_text") or html_to_text(data.get("html_with_citations", ""))
        name = result.get("caseName", "Unknown case")
        docs.append(
            Document(
                id=f"cl-{result.get('cluster_id')}",
                title=name,
                doc_type="case",
                authority="binding" if result.get("court_id") == "scotus" else "persuasive",
                jurisdiction=result.get("court_id", "unknown"),
                date=result.get("dateFiled", "unknown"),
                citation="; ".join(result.get("citation") or []) or name,
                source_url="https://www.courtlistener.com" + result.get("absolute_url", ""),
                trust="official",
                body=f"## Opinion\n{text}" if text else "## Summary\n" + result.get("snippet", ""),
            )
        )
    return docs


def fetch_congress_bill(
    client: httpx.Client,
    api_key: str,
    congress: int = 119,
    bill_type: str = "hr",
    number: int = 2347,
) -> list[Document]:
    meta = client.get(
        f"https://api.congress.gov/v3/bill/{congress}/{bill_type}/{number}/text",
        params={"api_key": api_key, "format": "json"},
    )
    meta.raise_for_status()
    versions = meta.json().get("textVersions", [])
    if not versions:
        return []
    latest = versions[0]
    html_url = next(
        (f["url"] for f in latest.get("formats", []) if f.get("type") == "Formatted Text"), None
    )
    if not html_url:
        return []
    text = client.get(html_url)
    text.raise_for_status()
    return [
        Document(
            id=f"bill-{congress}-{bill_type}{number}",
            title=f"{bill_type.upper()} {number} ({congress}th Congress), {latest.get('type', '')}",
            doc_type="bill",
            authority="pending",
            jurisdiction="US-federal",
            date=(latest.get("date") or "unknown")[:10],
            citation=f"{bill_type.upper()}. {number}, {congress}th Cong.",
            source_url=html_url,
            trust="official",
            body=html_to_text(text.text),
        )
    ]


def write_documents(docs: Iterable[Document], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for doc in docs:
        meta = doc.model_dump(exclude={"body"})
        path = directory / f"{slugify(doc.id)}.md"
        path.write_text(
            "---\n" + yaml.safe_dump(meta, sort_keys=False) + "---\n" + doc.body + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def env_or_fail(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"{name} is not set; add it to .env (see .env.example)")
    return value
