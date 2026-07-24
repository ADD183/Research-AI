from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class PaperIngestRequest(BaseModel):
    query: str | None = None
    category: str | None = None
    arxiv_ids: list[str] = Field(default_factory=list)
    max_results: int = Field(default=20, ge=1, le=100)


class PaperSummaryResponse(BaseModel):
    paper_id: int
    summary: str
    extractive_sentences: list[str]


class PaperView(BaseModel):
    id: int
    arxiv_id: str | None
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    source_url: str | None
    published_at: datetime | None
    bookmarked: bool = False


class PapersResponse(BaseModel):
    items: list[PaperView]


class IngestResponse(BaseModel):
    ingested: int
    fetched: int
    skipped: int
    failed: int


class GraphResponse(BaseModel):
    nodes: list[dict[str, object]]
    edges: list[dict[str, object]]


class EvalRunRequest(BaseModel):
    label: str = Field(default="manual-run", min_length=2, max_length=128)


class EvalRunResponse(BaseModel):
    label: str
    metrics: dict[str, float]


class EvalResultItem(BaseModel):
    id: int
    label: str
    metrics: dict[str, float]
    created_at: datetime


class EvalResultsResponse(BaseModel):
    runs: list[EvalResultItem]
