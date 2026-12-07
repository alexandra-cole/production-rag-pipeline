"""Pydantic schemas for every piece of RAG state that moves between modules."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal["internal_doc", "web"]
Route = Literal["INTERNAL_RAG", "WEB_FALLBACK"]
GateStatus = Literal["HIGH_CONFIDENCE", "LOW_CONFIDENCE"]


# --------------------------------------------------------------------------- #
# Required by the assignment
# --------------------------------------------------------------------------- #
class RetrievedChunk(BaseModel):
    """A piece of evidence handed to the generator (internal doc chunk OR web snippet)."""

    chunk_id: str
    content: str
    score: float
    source: SourceType
    url: str | None = None
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation_label(self) -> str:
        """What the user sees as the citation: a chunk ID for docs, a URL for the web."""
        return self.url if self.source == "web" and self.url else self.chunk_id


class RAGResponse(BaseModel):
    answer: str
    citations: list[str]
    route_taken: Route
    confidence_score: float = Field(ge=0.0, le=1.0)
    transformed_query: str
    # Extra (not required): the numbered evidence list, so citation [n] -> sources[n-1].
    sources: list[RetrievedChunk] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Pipeline internals / telemetry
# --------------------------------------------------------------------------- #
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class RewriteResult(BaseModel):
    original_query: str
    transformed_query: str
    method: Literal["llm", "heuristic", "passthrough"]
    preserved_tokens: list[str] = Field(default_factory=list)
    error: str | None = None


class Stage1Candidate(BaseModel):
    rank: int
    chunk_id: str
    content: str
    distance: float  # cosine distance from Chroma (lower = closer)
    similarity: float  # 1 - distance
    metadata: dict[str, Any] = Field(default_factory=dict)


class RerankedCandidate(BaseModel):
    chunk_id: str
    content: str
    logit: float  # raw cross-encoder output (unbounded, roughly -11..+11)
    confidence: float  # sigmoid(logit), in [0, 1]
    stage1_rank: int
    stage2_rank: int
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def rank_shift(self) -> int:
        """Positive = moved UP after re-ranking."""
        return self.stage1_rank - self.stage2_rank


class GateDecision(BaseModel):
    status: GateStatus
    top_confidence: float
    threshold: float
    route: Route


class WebResultTrace(BaseModel):
    title: str
    url: str
    snippet: str
    injection_flagged: bool = False


class PipelineTrace(BaseModel):
    rewrite: RewriteResult
    stage1: list[Stage1Candidate] = Field(default_factory=list)
    stage2: list[RerankedCandidate] = Field(default_factory=list)
    gate: GateDecision
    web_results: list[WebResultTrace] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    llm_enabled: bool = False


class PipelineResult(BaseModel):
    response: RAGResponse
    trace: PipelineTrace
