"""E2E fixtures: a real uvicorn server (offline runtime) and Chromium with WebMCP enabled."""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import replace

import pytest
import uvicorn
from langgraph.checkpoint.memory import InMemorySaver
from playwright.sync_api import Browser, Page, sync_playwright

from riskdesk.agent.planning import fake_plan
from riskdesk.api.app import create_app
from riskdesk.config import Settings
from riskdesk.llm import FakeLLM
from riskdesk.runtime import build_runtime

REVIEWER_TOKEN = "e2e-reviewer"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="session")
def base_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    settings = replace(
        Settings(),
        llm_backend="fake",
        embedder="hashing",
        qdrant_url="",
        qdrant_path=":memory:",
        reviewer_token=REVIEWER_TOKEN,
        mcp_token="",
        var_dir=tmp_path_factory.mktemp("var"),
        rate_per_minute=1000,
    )
    rt = build_runtime(settings, llm=FakeLLM(planner=fake_plan), checkpointer=InMemorySaver())
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(rt), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    # WebMCP is behind a Chromium feature flag. CHROME_PATH lets CI or a sandbox point at a
    # specific Chromium build; normally Playwright's bundled one is used.
    with sync_playwright() as p:
        b = p.chromium.launch(
            args=["--enable-features=WebMCP"], executable_path=os.environ.get("CHROME_PATH") or None
        )
        yield b
        b.close()


@pytest.fixture
def page(browser: Browser, base_url: str) -> Iterator[Page]:
    context = browser.new_context(base_url=base_url)
    pg = context.new_page()
    pg.goto("/")
    yield pg
    context.close()
