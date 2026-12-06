"""Runtime settings, read once from environment variables.

Everything configurable lives here so the rest of the code never calls os.environ.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Models (verified against platform.claude.com/docs/en/models/overview on 2026-12-04)
    llm_backend: str = field(default_factory=lambda: _env("RISKDESK_LLM", "fake"))
    model_fast: str = field(default_factory=lambda: _env("RISKDESK_MODEL_FAST", "claude-haiku-5-5"))
    model_writer: str = field(
        default_factory=lambda: _env("RISKDESK_MODEL_WRITER", "claude-sonnet-5-5")
    )
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY"))

    # Retrieval
    embedder: str = field(default_factory=lambda: _env("RISKDESK_EMBEDDER", "hashing"))
    reranker: str = field(default_factory=lambda: _env("RISKDESK_RERANKER", "none"))
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL"))
    qdrant_api_key: str = field(default_factory=lambda: _env("QDRANT_API_KEY"))
    qdrant_path: str = field(default_factory=lambda: _env("QDRANT_PATH", ":memory:"))
    collection: str = field(default_factory=lambda: _env("RISKDESK_COLLECTION", "permitting"))

    # Data
    corpus_dir: Path = field(
        default_factory=lambda: Path(_env("RISKDESK_CORPUS", str(ROOT / "data" / "corpus")))
    )
    reviews_csv: Path = field(
        default_factory=lambda: Path(
            _env("RISKDESK_REVIEWS_CSV", str(ROOT / "data" / "reviews_synthetic.csv"))
        )
    )
    var_dir: Path = field(default_factory=lambda: Path(_env("RISKDESK_VAR", str(ROOT / "var"))))

    # External APIs
    courtlistener_token: str = field(default_factory=lambda: _env("COURTLISTENER_TOKEN"))
    citations_backend: str = field(default_factory=lambda: _env("RISKDESK_CITATIONS", "offline"))

    # Auth for the HTTP API and the MCP endpoint
    reviewer_token: str = field(default_factory=lambda: _env("RISKDESK_REVIEWER_TOKEN"))
    mcp_token: str = field(default_factory=lambda: _env("RISKDESK_MCP_TOKEN"))
    # Host headers the MCP endpoint accepts (DNS-rebinding protection). Add your public host.
    allowed_hosts: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            h.strip()
            for h in _env("RISKDESK_ALLOWED_HOSTS", "127.0.0.1:*,localhost:*").split(",")
            if h.strip()
        )
    )

    # Ops
    otel_exporter: str = field(default_factory=lambda: _env("RISKDESK_OTEL", "none"))
    rate_per_minute: int = field(default_factory=lambda: int(_env("RISKDESK_RATE_PER_MIN", "30")))
    budget_usd_per_run: float = field(
        default_factory=lambda: float(_env("RISKDESK_BUDGET_USD", "0.50"))
    )


def get_settings() -> Settings:
    return Settings()
