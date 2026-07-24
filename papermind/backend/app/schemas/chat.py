from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ChatQueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=5000)
    session_id: int | None = None
    ask_mode: str = Field(default="across_papers", pattern="^(across_papers|paper_only)$")
    paper_id: int | None = None
    explain_for_beginner: bool = False


class CitationView(BaseModel):
    paper_id: str
    section: str
    chunk_index: int
    excerpt: str


class ChatQueryResponse(BaseModel):
    session_id: int
    answer: str
    citations: list[CitationView]
    confidence: str
    cached: bool
    related_papers: list[int]


class ChatMessageView(BaseModel):
    id: int
    role: str
    content: str
    citations: list[dict[str, object]]
    confidence: str
    is_cached: bool
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    session_id: int
    messages: list[ChatMessageView]
