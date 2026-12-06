"""Domain models shared by every layer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["statute", "regulation", "case", "bill", "research", "comment"]
ProjectType = Literal[
    "solar", "onshore_wind", "offshore_wind", "transmission", "gas_pipeline", "mining", "geothermal"
]
ReviewLevel = Literal["CE", "EA", "EIS"]

# Higher means more authoritative. Used for ranking ties and in the prompt.
AUTHORITY_RANK: dict[str, int] = {
    "binding": 4,
    "pending": 2,
    "secondary": 2,
    "persuasive": 1,
    "untrusted": 0,
}


class Document(BaseModel):
    id: str
    title: str
    doc_type: DocType
    authority: str
    jurisdiction: str
    date: str
    citation: str
    source_url: str
    trust: Literal["official", "secondary", "public_comment"]
    fixture: bool = False
    body: str


class Chunk(BaseModel):
    chunk_id: str  # "<doc_id>#<section_slug>-<n>"
    doc_id: str
    section: str
    text: str  # chunk text as stored (with contextual header)
    title: str
    doc_type: DocType
    authority: str
    trust: str
    date: str
    citation: str
    source_url: str
    content_hash: str
    injection_flags: list[str] = Field(default_factory=list)


class Hit(BaseModel):
    chunk: Chunk
    score: float
    rank: int


class Citation(BaseModel):
    source: str  # kb://<chunk_id> or tool://<name>
    title: str | None = None
    cited_text: str


class Answer(BaseModel):
    text: str
    citations: list[Citation]
    insufficient: bool
    blocked: bool = False
    warnings: list[str] = Field(default_factory=list)
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class ProjectBrief(BaseModel):
    name: str = Field(min_length=3, max_length=120)
    project_type: ProjectType
    state: str = Field(min_length=2, max_length=40)
    federal_nexus: str = Field(min_length=3, max_length=300)
    expected_review: ReviewLevel = "EIS"
    notes: str = Field(default="", max_length=2000)
