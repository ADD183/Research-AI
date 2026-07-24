from __future__ import annotations

import hashlib
import json
import time
from collections.abc import AsyncGenerator

from diskcache import Cache
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.api.v1.deps import get_current_user_id
from app.citation.citation_mapper import map_citations
from app.core.config import get_settings
from app.db.crud import (
    add_chat_message,
    create_chat_session,
    get_chat_session,
    list_chat_messages,
)
from app.db.session import get_db_session
from app.embeddings.embedder import Embedder
from app.generation.guardrails import has_required_citations, is_prompt_safe
from app.generation.llm_client import LLMClient
from app.generation.prompt_templates import GROUNDED_QA_PROMPT
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.multihop import decompose_query
from app.retrieval.reranker import Reranker
from app.schemas.chat import ChatHistoryResponse, ChatMessageView, ChatQueryRequest, ChatQueryResponse, CitationView
from app.vectorstore.faiss_store import FaissStore

router = APIRouter(prefix="/chat", tags=["chat"])
settings = get_settings()
cache = Cache(settings.cache_dir)


def _confidence_from_scores(scores: list[float]) -> str:
    if not scores:
        return "Low"
    avg = sum(scores) / len(scores)
    if avg >= 0.6:
        return "High"
    if avg >= 0.35:
        return "Medium"
    return "Low"


def _cache_key(query: str, ask_mode: str, paper_id: int | None) -> str:
    normalized = " ".join(query.lower().split())
    base = f"{normalized}|{ask_mode}|{paper_id or 'all'}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()


def _format_context(hits) -> str:
    blocks = []
    for hit in hits:
        paper_id = hit.metadata.get("paper_id", "unknown")
        section = hit.metadata.get("section", "unknown")
        chunk = hit.metadata.get("chunk_index", "?")
        blocks.append(f"[paper_id={paper_id}, section={section}, chunk={chunk}]\n{hit.text}")
    return "\n\n".join(blocks)


async def _build_answer(payload: ChatQueryRequest) -> tuple[str, list[dict[str, object]], str, list[int], bool]:
    if not is_prompt_safe(payload.question):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Prompt rejected by safety guardrails")

    key = _cache_key(payload.question, payload.ask_mode, payload.paper_id)
    cached = cache.get(key)
    if cached:
        return (
            str(cached["answer"]),
            list(cached["citations"]),
            str(cached["confidence"]),
            list(cached.get("related_papers", [])),
            True,
        )

    embedder = Embedder(model_name=settings.embedding_model, batch_size=settings.embedding_batch_size)
    store = FaissStore(index_dir=settings.faiss_index_dir)
    store.load()

    retriever = HybridRetriever(embedder=embedder, store=store)
    reranker = Reranker(model_name=settings.reranker_model)

    candidate_hits = []
    for sub_query in decompose_query(payload.question):
        candidate_hits.extend(
            retriever.retrieve(
                sub_query,
                top_k=settings.retrieval_top_k,
                paper_id=payload.paper_id if payload.ask_mode == "paper_only" else None,
            )
        )

    dedup = {}
    for hit in candidate_hits:
        dedup[hit.vector_id] = hit
    merged_hits = list(dedup.values())

    ranked_hits = reranker.rerank(payload.question, merged_hits, top_k=settings.rerank_top_k)
    if not ranked_hits:
        refusal = "I don't have enough information in the indexed papers to answer this"
        return refusal, [], "Low", [], False

    context = _format_context(ranked_hits)
    question = payload.question
    if payload.explain_for_beginner:
        question += "\n\nExplain simply for a beginner while staying faithful to sources."

    prompt = GROUNDED_QA_PROMPT.format(question=question, context=context)
    llm = LLMClient()
    answer = await llm.generate(prompt, stream=False)
    if not isinstance(answer, str):
        answer = "".join([token async for token in answer])

    citations = map_citations(answer, ranked_hits, max_items=settings.rerank_top_k)
    if not has_required_citations(answer) and citations:
        suffix = " ".join([f"[{c['paper_id']}, {c['section']}]" for c in citations[:2]])
        answer = f"{answer.strip()} {suffix}".strip()

    related_ids: list[int] = []
    for hit in ranked_hits:
        db_paper_id = hit.metadata.get("db_paper_id")
        if isinstance(db_paper_id, int) and db_paper_id not in related_ids:
            related_ids.append(db_paper_id)

    confidence = _confidence_from_scores([h.score for h in ranked_hits])
    cache.set(
        key,
        {
            "answer": answer,
            "citations": citations,
            "confidence": confidence,
            "related_papers": related_ids[:5],
        },
        expire=settings.cache_ttl_seconds,
    )
    return answer, citations, confidence, related_ids[:5], False


async def _sse_stream(payload: ChatQueryRequest) -> AsyncGenerator[str, None]:
    start = time.perf_counter()
    answer, citations, confidence, related_papers, cached = await _build_answer(payload)
    for token in answer.split():
        chunk = json.dumps({"type": "token", "value": token + " "})
        yield f"data: {chunk}\n\n"
    end_ms = (time.perf_counter() - start) * 1000.0
    final_payload = {
        "type": "final",
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "related_papers": related_papers,
        "cached": cached,
        "latency_ms": round(end_ms, 2),
    }
    yield f"data: {json.dumps(final_payload)}\n\n"


@router.post("/query", response_model=ChatQueryResponse)
async def query_chat(payload: ChatQueryRequest, user_id: int = Depends(get_current_user_id)):
    with get_db_session() as db:
        if payload.session_id is None:
            chat_session = create_chat_session(
                db,
                user_id=user_id,
                title=payload.question[:50],
                ask_mode=payload.ask_mode,
            )
            session_id = chat_session.id
        else:
            chat_session = get_chat_session(db, payload.session_id, user_id=user_id)
            if chat_session is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found")
            session_id = chat_session.id

        add_chat_message(db, session_id=session_id, role="user", content=payload.question, citations=[])

    if payload.question.lower().startswith("stream:"):
        return StreamingResponse(_sse_stream(payload), media_type="text/event-stream")

    answer, citations, confidence, related_papers, cached = await _build_answer(payload)
    with get_db_session() as db:
        add_chat_message(
            db,
            session_id=session_id,
            role="assistant",
            content=answer,
            citations=citations,
            confidence=confidence,
            is_cached=cached,
        )

    return ChatQueryResponse(
        session_id=session_id,
        answer=answer,
        citations=[CitationView(**c) for c in citations],
        confidence=confidence,
        cached=cached,
        related_papers=related_papers,
    )


@router.get("/history/{session_id}", response_model=ChatHistoryResponse)
def get_chat_history(session_id: int, user_id: int = Depends(get_current_user_id)) -> ChatHistoryResponse:
    with get_db_session() as db:
        session = get_chat_session(db, session_id=session_id, user_id=user_id)
        if session is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found")
        rows = list_chat_messages(db, session_id=session_id)

    messages: list[ChatMessageView] = []
    for row in rows:
        messages.append(
            ChatMessageView(
                id=row.id,
                role=row.role,
                content=row.content,
                citations=json.loads(row.citations_json),
                confidence=row.confidence,
                is_cached=row.is_cached,
                created_at=row.created_at,
            )
        )
    return ChatHistoryResponse(session_id=session_id, messages=messages)
