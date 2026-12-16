"""The tool layer: one registry used by the agent, the MCP server and the HTTP API.

Each tool has a Pydantic argument model (validation + JSON Schema in one place), a plain
function, and a `read_only` flag. Nothing here writes or sends data, so the permission story
is simple: every tool is read-only, and approval of a memo is not a tool at all (only a
human with the reviewer token can approve, through the API).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from riskdesk.citations import Verifier
from riskdesk.data.timelines import ReviewStats
from riskdesk.models import Hit, ProjectType, ReviewLevel
from riskdesk.retrieve import Retriever

DocTypeArg = Literal["statute", "regulation", "case", "bill", "research", "comment"]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchLawArgs(_Args):
    query: str = Field(min_length=3, max_length=300, description="Natural-language question")
    doc_types: list[DocTypeArg] | None = Field(
        default=None, description="Optional filter, e.g. ['statute','case']"
    )
    k: int = Field(default=5, ge=1, le=8)


class TimelineArgs(_Args):
    project_type: ProjectType
    review_level: ReviewLevel = "EIS"


class VerifyArgs(_Args):
    text: str = Field(min_length=1, max_length=20_000)


class DocumentArgs(_Args):
    doc_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,60}$")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[_Args]
    fn: Callable[..., Any]
    read_only: bool = True

    @property
    def input_schema(self) -> dict[str, Any]:
        return self.args_model.model_json_schema()


class ToolError(Exception):
    pass


def hit_to_dict(h: Hit, max_chars: int = 900) -> dict[str, Any]:
    c = h.chunk
    return {
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,
        "title": c.title,
        "section": c.section,
        "doc_type": c.doc_type,
        "authority": c.authority,
        "citation": c.citation,
        "source_url": c.source_url,
        "untrusted": c.trust == "public_comment",
        "text": c.text.split("\n\n", 1)[-1][:max_chars],
        "score": round(h.score, 4),
    }


class Toolbox:
    def __init__(self, retriever: Retriever, stats: ReviewStats, verifier: Verifier) -> None:
        self.retriever = retriever
        self.stats = stats
        self.verifier = verifier
        self.specs: dict[str, ToolSpec] = {
            s.name: s
            for s in [
                ToolSpec(
                    "search_law",
                    "Hybrid search over NEPA statutes, regulations, court decisions, the "
                    "Senate permitting bill and research. Returns cited passages.",
                    SearchLawArgs,
                    self._search_law,
                ),
                ToolSpec(
                    "timeline_stats",
                    "Review duration and litigation statistics for a project type and review "
                    "level, from a SYNTHETIC table calibrated to published aggregates.",
                    TimelineArgs,
                    self._timeline_stats,
                ),
                ToolSpec(
                    "baaja_scenario",
                    "Illustrative what-if: expected time to a final decision under current "
                    "law vs. the Senate-passed bill, with explicit assumptions.",
                    TimelineArgs,
                    self._baaja_scenario,
                ),
                ToolSpec(
                    "verify_citations",
                    "Check that case citations in a text resolve to real court decisions.",
                    VerifyArgs,
                    self._verify,
                ),
                ToolSpec(
                    "get_document",
                    "Return every section of one corpus document by id.",
                    DocumentArgs,
                    self._get_document,
                ),
            ]
        }

    def call(self, name: str, args: dict[str, Any]) -> Any:
        spec = self.specs.get(name)
        if spec is None:
            raise ToolError(f"unknown tool {name!r}; allowed: {sorted(self.specs)}")
        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as exc:
            raise ToolError(
                f"invalid arguments for {name}: {exc.errors(include_url=False)}"
            ) from exc
        return spec.fn(**parsed.model_dump())

    # ------------------------------------------------------------ implementations
    def _search_law(self, query: str, doc_types: list[str] | None, k: int) -> list[dict[str, Any]]:
        hits = self.retriever.search(query, k=k, doc_types=doc_types)
        return [hit_to_dict(h) for h in hits]

    def _timeline_stats(self, project_type: str, review_level: str) -> dict[str, Any]:
        return self.stats.stats(project_type, review_level)  # type: ignore[arg-type]

    def _baaja_scenario(self, project_type: str, review_level: str) -> dict[str, Any]:
        return self.stats.baaja_scenario(project_type, review_level)  # type: ignore[arg-type]

    def _verify(self, text: str) -> list[dict[str, Any]]:
        return [c.model_dump() for c in self.verifier.verify(text)]

    def _get_document(self, doc_id: str) -> list[dict[str, Any]]:
        chunks = self.retriever.store.get_document_chunks(doc_id)
        if not chunks:
            raise ToolError(f"no document {doc_id!r}")
        return [
            {"chunk_id": c.chunk_id, "section": c.section, "text": c.text.split("\n\n", 1)[-1]}
            for c in chunks
        ]
