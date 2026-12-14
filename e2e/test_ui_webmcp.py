"""Browser tests: the human UI and the same features as WebMCP tools for an in-browser agent."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, expect

from e2e.conftest import REVIEWER_TOKEN

pytestmark = pytest.mark.e2e


def test_streaming_answer_with_citations(page: Page) -> None:
    page.get_by_label("Question").fill("How many pages may an environmental impact statement have?")
    page.get_by_role("button", name="Ask").click()
    expect(page.locator("#citations li").first).to_be_visible()
    expect(page.locator("#answer")).to_contain_text("150 pages")


def test_page_registers_webmcp_tools_without_approval(page: Page) -> None:
    expect(page.locator("#webmcp-status")).to_have_text("3 tools registered")
    names = {t["name"] for t in page.webmcp.tools()}
    assert names == {"search_permitting_law", "timeline_and_bill_scenario", "draft_risk_memo"}
    assert not any("approve" in n for n in names)


def _result(raw: object) -> dict:
    """execute() returns a JSON string; Playwright 1.64 hands it back already parsed.

    Older builds wrapped results as MCP content ({"content": [{"text": ...}]}), so both
    shapes are accepted.
    """
    if isinstance(raw, dict) and "content" in raw:
        raw = raw["content"][0]["text"]
    if isinstance(raw, str):
        raw = json.loads(raw)
    assert isinstance(raw, dict)
    return raw


def test_agent_calls_tools_and_human_approves(page: Page) -> None:
    answer = _result(
        page.webmcp.call_tool(
            "search_permitting_law", {"question": "How long do agencies have to finish an EIS?"}
        )
    )
    assert answer["citations"] and not answer["insufficient"]

    stats = _result(page.webmcp.call_tool("timeline_and_bill_scenario", {"project_type": "solar"}))
    assert stats["stats"]["synthetic"] is True

    memo = _result(
        page.webmcp.call_tool(
            "draft_risk_memo",
            {
                "name": "Mesa Verde Solar",
                "project_type": "solar",
                "state": "NV",
                "federal_nexus": "BLM right-of-way grant",
            },
        )
    )
    assert memo["status"] == "awaiting_review"

    # The agent stops here. A person approves in the page with the reviewer token.
    expect(page.locator("#review-form")).to_be_visible()
    page.locator("#token").fill(REVIEWER_TOKEN)
    page.get_by_role("button", name="Approve").click()
    expect(page.locator("#memo")).to_contain_text("status: approved")


def test_wrong_reviewer_token_is_refused(page: Page) -> None:
    page.get_by_role("button", name="Draft memo").click()
    expect(page.locator("#review-form")).to_be_visible()
    page.locator("#token").fill("wrong")
    page.get_by_role("button", name="Approve").click()
    expect(page.locator("#memo")).to_contain_text("Review failed")


def test_review_form_hides_after_decision(page: Page) -> None:
    """Regression: a CSS `display: flex` rule kept the hidden form on screen."""
    page.get_by_role("button", name="Draft memo").click()
    page.locator("#token").fill(REVIEWER_TOKEN)
    page.get_by_role("button", name="Reject").click()
    expect(page.locator("#memo")).to_contain_text("status: rejected")
    expect(page.locator("#review-form")).to_be_hidden()
