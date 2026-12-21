import pytest
from qdrant_client import QdrantClient

from riskdesk.citations import OfflineVerifier
from riskdesk.config import ROOT
from riskdesk.data.timelines import ReviewStats
from riskdesk.index.embed import HashingEmbedder
from riskdesk.index.store import QdrantStore
from riskdesk.ingest.pipeline import ingest
from riskdesk.retrieve import Retriever
from riskdesk.tools import Toolbox, ToolError


@pytest.fixture(scope="module")
def toolbox() -> Toolbox:
    store = QdrantStore(QdrantClient(":memory:"), "tools", HashingEmbedder())
    ingest(store, ROOT / "data" / "corpus")
    return Toolbox(
        Retriever(store), ReviewStats(ROOT / "data" / "reviews_synthetic.csv"), OfflineVerifier()
    )


def test_toolbox_validates_names_and_arguments(toolbox: Toolbox) -> None:
    with pytest.raises(ToolError, match="unknown tool"):
        toolbox.call("delete_everything", {})
    with pytest.raises(ToolError, match="invalid arguments"):
        toolbox.call("timeline_stats", {"project_type": "nuclear"})
    with pytest.raises(ToolError, match="invalid arguments"):
        toolbox.call("search_law", {"query": "ok query", "extra": 1})
    with pytest.raises(ToolError, match="no document"):
        toolbox.call("get_document", {"doc_id": "missing-doc"})
    assert toolbox.call("get_document", {"doc_id": "fast41"})
    assert toolbox.specs["search_law"].input_schema["properties"]["k"]["maximum"] == 8


def test_search_law_returns_serialisable_passages(toolbox: Toolbox) -> None:
    out = toolbox.call("search_law", {"query": "EIS page limits", "k": 2})
    assert len(out) == 2 and {"chunk_id", "citation", "untrusted", "text"} <= set(out[0])
