from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class PaperRecord(BaseModel):
    arxiv_id: str | None = None
    doi: str | None = None
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str
    categories: list[str] = Field(default_factory=list)
    published_at: datetime | None = None
    source_url: str | None = None
    pdf_path: str | None = None


class ParsedPage(BaseModel):
    page_number: int
    section: str
    text: str


class ParsedDocument(BaseModel):
    paper_id: str
    source_path: str
    pages: list[ParsedPage]


class ChunkRecord(BaseModel):
    vector_id: str
    paper_id: str
    chunk_index: int
    section: str
    page_number: int | None
    token_count: int
    text: str


class RetrievalHit(BaseModel):
    vector_id: str
    score: float
    text: str
    metadata: dict[str, str | int | float | None]
