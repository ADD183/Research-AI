from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.db.models import (
    ChatMessage,
    ChatSession,
    CollectionPaper,
    EvaluationRun,
    Paper,
    PaperBookmark,
    PaperChunk,
    PaperCollection,
    User,
)
from app.schemas.paper import ChunkRecord, PaperRecord


def get_paper_by_identity(db: Session, arxiv_id: str | None, doi: str | None) -> Paper | None:
    clauses = []
    if arxiv_id:
        clauses.append(Paper.arxiv_id == arxiv_id)
    if doi:
        clauses.append(Paper.doi == doi)
    if not clauses:
        return None
    stmt = select(Paper).where(or_(*clauses))
    return db.execute(stmt).scalars().first()


def upsert_paper(db: Session, data: PaperRecord) -> Paper:
    existing = get_paper_by_identity(db, data.arxiv_id, data.doi)
    if existing:
        existing.title = data.title
        existing.authors = ", ".join(data.authors)
        existing.abstract = data.abstract
        existing.categories = ",".join(data.categories)
        existing.source_url = data.source_url
        existing.pdf_path = data.pdf_path
        existing.published_at = data.published_at
        db.add(existing)
        db.commit()
        db.refresh(existing)
        return existing

    paper = Paper(
        arxiv_id=data.arxiv_id,
        doi=data.doi,
        title=data.title,
        authors=", ".join(data.authors),
        abstract=data.abstract,
        categories=",".join(data.categories),
        source_url=data.source_url,
        pdf_path=data.pdf_path,
        published_at=data.published_at,
    )
    db.add(paper)
    db.commit()
    db.refresh(paper)
    return paper


def store_chunks(db: Session, chunks: list[ChunkRecord], paper_id: int, embedding_model: str) -> int:
    created = 0
    for chunk in chunks:
        row = PaperChunk(
            vector_id=chunk.vector_id,
            paper_id=paper_id,
            chunk_index=chunk.chunk_index,
            section=chunk.section,
            page_number=chunk.page_number,
            token_count=chunk.token_count,
            text=chunk.text,
            embedding_model=embedding_model,
            created_at=datetime.utcnow(),
        )
        db.add(row)
        created += 1
    db.commit()
    return created


def list_papers(db: Session, query: str | None = None, offset: int = 0, limit: int = 20) -> list[Paper]:
    stmt = select(Paper).order_by(Paper.created_at.desc()).offset(offset).limit(limit)
    if query:
        stmt = stmt.where(or_(Paper.title.ilike(f"%{query}%"), Paper.abstract.ilike(f"%{query}%")))
    return list(db.execute(stmt).scalars().all())


def get_paper(db: Session, paper_id: int) -> Paper | None:
    return db.get(Paper, paper_id)


def get_paper_chunks(db: Session, paper_id: int) -> list[PaperChunk]:
    stmt = select(PaperChunk).where(PaperChunk.paper_id == paper_id).order_by(PaperChunk.chunk_index.asc())
    return list(db.execute(stmt).scalars().all())


def create_user(db: Session, email: str, password_hash: str, display_name: str) -> User:
    user = User(email=email.lower().strip(), password_hash=password_hash, display_name=display_name.strip())
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_user_by_email(db: Session, email: str) -> User | None:
    stmt = select(User).where(User.email == email.lower().strip())
    return db.execute(stmt).scalars().first()


def create_chat_session(db: Session, user_id: int, title: str, ask_mode: str) -> ChatSession:
    session = ChatSession(user_id=user_id, title=title, ask_mode=ask_mode)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_chat_session(db: Session, session_id: int, user_id: int) -> ChatSession | None:
    stmt = select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user_id)
    return db.execute(stmt).scalars().first()


def list_chat_sessions(db: Session, user_id: int) -> list[ChatSession]:
    stmt = select(ChatSession).where(ChatSession.user_id == user_id).order_by(ChatSession.created_at.desc())
    return list(db.execute(stmt).scalars().all())


def add_chat_message(
    db: Session,
    session_id: int,
    role: str,
    content: str,
    citations: list[dict[str, object]] | None = None,
    confidence: str = "Low",
    is_cached: bool = False,
) -> ChatMessage:
    message = ChatMessage(
        session_id=session_id,
        role=role,
        content=content,
        citations_json=json.dumps(citations or []),
        confidence=confidence,
        is_cached=is_cached,
    )
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def list_chat_messages(db: Session, session_id: int) -> list[ChatMessage]:
    stmt = select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at.asc())
    return list(db.execute(stmt).scalars().all())


def set_bookmark(db: Session, user_id: int, paper_id: int, bookmarked: bool) -> None:
    stmt = select(PaperBookmark).where(PaperBookmark.user_id == user_id, PaperBookmark.paper_id == paper_id)
    row = db.execute(stmt).scalars().first()
    if bookmarked and row is None:
        db.add(PaperBookmark(user_id=user_id, paper_id=paper_id))
    if not bookmarked and row is not None:
        db.execute(delete(PaperBookmark).where(PaperBookmark.id == row.id))
    db.commit()


def create_collection(db: Session, user_id: int, name: str) -> PaperCollection:
    collection = PaperCollection(user_id=user_id, name=name.strip())
    db.add(collection)
    db.commit()
    db.refresh(collection)
    return collection


def add_paper_to_collection(db: Session, collection_id: int, paper_id: int) -> None:
    existing = db.execute(
        select(CollectionPaper).where(CollectionPaper.collection_id == collection_id, CollectionPaper.paper_id == paper_id)
    ).scalars().first()
    if existing is None:
        db.add(CollectionPaper(collection_id=collection_id, paper_id=paper_id))
        db.commit()


def create_evaluation_run(db: Session, label: str, payload: dict[str, float]) -> EvaluationRun:
    row = EvaluationRun(
        label=label,
        ragas_faithfulness=float(payload.get("faithfulness", 0.0)),
        ragas_answer_relevancy=float(payload.get("answer_relevancy", 0.0)),
        ragas_context_precision=float(payload.get("context_precision", 0.0)),
        ragas_context_recall=float(payload.get("context_recall", 0.0)),
        rouge1=float(payload.get("rouge1", 0.0)),
        rouge2=float(payload.get("rouge2", 0.0)),
        rougeL=float(payload.get("rougeL", 0.0)),
        retrieval_precision_at_k=float(payload.get("precision_at_k", 0.0)),
        retrieval_ms=float(payload.get("retrieval_ms", 0.0)),
        rerank_ms=float(payload.get("rerank_ms", 0.0)),
        generation_ms=float(payload.get("generation_ms", 0.0)),
        created_at=datetime.utcnow(),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def list_evaluation_runs(db: Session, limit: int = 50) -> list[EvaluationRun]:
    stmt = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit)
    return list(db.execute(stmt).scalars().all())
