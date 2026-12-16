"""Record docs/demo.gif: the UI flow driven by Playwright, offline (no keys needed).

    uv run python scripts/record_demo.py
CHROME_PATH may point at a specific Chromium build (WebMCP flag is enabled either way).
"""

from __future__ import annotations

import io
import os
import socket
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import uvicorn
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image
from playwright.sync_api import Page, sync_playwright

from riskdesk.agent.planning import fake_plan
from riskdesk.api.app import create_app
from riskdesk.config import ROOT, Settings
from riskdesk.llm import FakeLLM
from riskdesk.runtime import build_runtime

OUT = ROOT / "docs" / "demo.gif"
TOKEN = "demo-reviewer"  # noqa: S105 - throwaway token for a local demo server


def serve() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings = replace(
        Settings(),
        llm_backend="fake",
        reviewer_token=TOKEN,
        mcp_token="",
        var_dir=Path(tempfile.mkdtemp()),
    )
    rt = build_runtime(settings, llm=FakeLLM(planner=fake_plan), checkpointer=InMemorySaver())
    server = uvicorn.Server(uvicorn.Config(create_app(rt), port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"


def main() -> None:
    frames: list[Image.Image] = []

    def snap(page: Page, repeat: int = 1) -> None:
        img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
        img = img.resize((img.width // 2, img.height // 2))
        frames.extend([img] * repeat)

    base = serve()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--enable-features=WebMCP"], executable_path=os.environ.get("CHROME_PATH") or None
        )
        page = browser.new_page(viewport={"width": 1100, "height": 900})
        page.goto(base)
        snap(page, 2)
        page.get_by_label("Question").fill("How long may an EIS take, and how many pages?")
        page.get_by_role("button", name="Ask").click()
        page.locator("#citations li").first.wait_for()
        snap(page, 3)
        page.get_by_role("button", name="Show").click()
        page.locator("#stats-table tr").first.wait_for()
        page.locator("#stats-title").scroll_into_view_if_needed()
        snap(page, 3)
        page.get_by_role("button", name="Draft memo").click()
        page.locator("#review-form").wait_for(state="visible")
        page.locator("#memo-title").scroll_into_view_if_needed()
        snap(page, 3)
        page.locator("#token").fill(TOKEN)
        page.get_by_role("button", name="Approve").click()
        page.get_by_text("status: approved").wait_for()
        snap(page, 4)
        browser.close()
    OUT.parent.mkdir(exist_ok=True)
    frames[0].save(
        OUT, save_all=True, append_images=frames[1:], duration=900, loop=0, optimize=True
    )
    print(f"wrote {OUT} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
