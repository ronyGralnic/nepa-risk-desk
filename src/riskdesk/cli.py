"""Command line: `uv run riskdesk <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from riskdesk.config import get_settings


def _fetch(source: str, out: Path) -> None:
    from riskdesk.ingest import fetch

    client = fetch.make_client()
    if source == "uscode":
        docs = fetch.fetch_uscode(client)
    elif source == "federal-register":
        docs = fetch.fetch_federal_register(client, "National Environmental Policy Act procedures")
    elif source == "courtlistener":
        docs = fetch.fetch_courtlistener(
            client,
            '"National Environmental Policy Act" Seven County',
            fetch.env_or_fail("COURTLISTENER_TOKEN"),
        )
    elif source == "congress":
        docs = fetch.fetch_congress_bill(client, fetch.env_or_fail("CONGRESS_API_KEY"))
    else:
        raise SystemExit(f"unknown source {source}")
    for path in fetch.write_documents(docs, out):
        print(f"wrote {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="riskdesk", description="NEPA Risk Desk")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="chunk the corpus and index it in Qdrant")
    p.add_argument("--recreate", action="store_true")
    p = sub.add_parser("ask", help="ask a question and print the cited answer")
    p.add_argument("question")
    p = sub.add_parser("stats", help="timeline statistics for a project type")
    p.add_argument("project_type")
    p.add_argument("--level", default="EIS")
    sub.add_parser("check-data", help="run data-quality checks on the reviews table")
    p = sub.add_parser("fetch", help="download official sources into data/corpus/fetched")
    p.add_argument("source", choices=["uscode", "federal-register", "courtlistener", "congress"])
    p = sub.add_parser("serve", help="run the API and UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    sub.add_parser("mcp", help="run the MCP server on stdio")
    args = parser.parse_args(argv)
    s = get_settings()

    if args.cmd == "ingest":
        from riskdesk.index.embed import make_embedder
        from riskdesk.index.store import QdrantStore, make_client
        from riskdesk.ingest.pipeline import ingest

        store = QdrantStore(make_client(s), s.collection, make_embedder(s.embedder))
        print(json.dumps(ingest(store, s.corpus_dir, recreate=args.recreate)))
    elif args.cmd == "ask":
        from riskdesk.runtime import build_runtime

        answer, _ = build_runtime().answers.ask(args.question)
        print(answer.text)
        for c in answer.citations:
            print(f"  [{c.source}] {c.cited_text[:100]}")
        print(
            f"  cost ${answer.cost_usd:.5f} · {answer.input_tokens} in / {answer.output_tokens} out"
        )
    elif args.cmd == "stats":
        from riskdesk.data.timelines import ReviewStats

        print(json.dumps(ReviewStats(s.reviews_csv).stats(args.project_type, args.level), indent=2))
    elif args.cmd == "check-data":
        from riskdesk.data.timelines import ReviewStats

        failures = ReviewStats(s.reviews_csv).quality_checks()
        print("\n".join(failures) or "all data checks passed")
        sys.exit(1 if failures else 0)
    elif args.cmd == "fetch":
        _fetch(args.source, s.corpus_dir / "fetched")
    elif args.cmd == "serve":
        import uvicorn

        from riskdesk.api.app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
    elif args.cmd == "mcp":
        from riskdesk.mcp_server import run_stdio

        run_stdio()


if __name__ == "__main__":
    main()
