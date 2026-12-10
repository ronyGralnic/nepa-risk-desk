from mcp.client import Client

from riskdesk.mcp_server import StaticTokenVerifier, build_mcp
from riskdesk.runtime import Runtime

BRIEF = {
    "name": "Mesa Solar",
    "project_type": "solar",
    "state": "NV",
    "federal_nexus": "BLM right-of-way",
}


async def test_mcp_tools_resources_prompts(runtime: Runtime) -> None:
    async with Client(build_mcp(runtime)) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert set(tools) == {
            "search_permitting_law",
            "timeline_stats",
            "baaja_scenario",
            "verify_case_citations",
        }
        assert tools["timeline_stats"].annotations.read_only_hint is True
        assert "approve" not in " ".join(tools)  # approval is never exposed to AI clients
        stats = await c.call_tool("timeline_stats", {"project_type": "solar"})
        assert stats.structured_content["synthetic"] is True
        bad = await c.call_tool("timeline_stats", {"project_type": "nuclear"})
        assert bad.is_error
        found = await c.call_tool("search_permitting_law", {"query": "EIS page limits", "k": 2})
        assert "4336a" in found.content[0].text
        doc = await c.read_resource("doc://nepa-4336a")
        assert "150 pages" in doc.contents[0].text
        prompt = await c.get_prompt(
            "risk_memo_brief",
            {
                "project_name": "X line",
                "project_type": "transmission",
                "state": "ND",
                "federal_nexus": "BLM land",
            },
        )
        assert "verify_case_citations" in prompt.messages[0].content.text


async def test_static_token_verifier() -> None:
    v = StaticTokenVerifier("secret")
    assert (await v.verify_token("secret")) is not None
    assert (await v.verify_token("wrong")) is None
    assert (await StaticTokenVerifier("").verify_token("")) is None
