from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from app.api.v1.deps import get_current_user_id
from app.chunking.chunker import Chunker, ChunkingConfig
from app.core.config import get_settings
from app.db.crud import get_paper, get_paper_chunks, list_papers, set_bookmark, upsert_paper
from app.db.session import get_db_session
from app.embeddings.embedder import Embedder
from app.generation.llm_client import LLMClient
from app.generation.prompt_templates import GROUNDED_QA_PROMPT
from app.ingestion.arxiv_fetcher import ArxivFetcher
from app.ingestion.pdf_parser import PDFParser
from app.schemas.api import IngestResponse, PaperIngestRequest, PapersResponse, PaperSummaryResponse, PaperView
from app.schemas.paper import PaperRecord
from app.vectorstore.faiss_store import FaissStore

router = APIRouter(prefix="/papers", tags=["papers"])


def _paper_to_view(row) -> PaperView:
    return PaperView(
        id=row.id,
        arxiv_id=row.arxiv_id,
        title=row.title,
        authors=[a.strip() for a in row.authors.split(",") if a.strip()],
        abstract=row.abstract,
        categories=[c.strip() for c in row.categories.split(",") if c.strip()],
        source_url=row.source_url,
        published_at=row.published_at,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest_papers(
    payload: PaperIngestRequest,
    user_id: int = Depends(get_current_user_id),
) -> IngestResponse:
    _ = user_id
    settings = get_settings()
    fetcher = ArxivFetcher(raw_dir=settings.raw_data_dir)

    query = payload.query
    if payload.category:
        query = f"cat:{payload.category}" if not query else f"({query}) AND cat:{payload.category}"

    if payload.arxiv_ids:
        results = fetcher.by_ids(payload.arxiv_ids)
    elif query:
        results = fetcher.search(query, max_results=payload.max_results)
    else:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provide query/category or arxiv_ids")

    result = fetcher.ingest(results)
    with get_db_session() as db:
        for record in result.records:
            upsert_paper(db, record)

    return IngestResponse(
        ingested=len(result.records),
        fetched=result.fetched,
        skipped=result.skipped,
        failed=result.failed,
    )


@router.post("/upload", response_model=IngestResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    title: str = Form("Uploaded Paper"),
    user_id: int = Depends(get_current_user_id),
) -> IngestResponse:
    _ = user_id
    settings = get_settings()
    data = await file.read()
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only PDF files are supported")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File exceeds max upload size")

    dest = Path(settings.upload_data_dir) / file.filename
    dest.write_bytes(data)

    record = PaperRecord(
        title=title,
        abstract="",
        authors=["Unknown"],
        categories=["uploaded"],
        source_url=None,
        pdf_path=str(dest),
    )
    with get_db_session() as db:
        upsert_paper(db, record)

    return IngestResponse(ingested=1, fetched=1, skipped=0, failed=0)


@router.get("/", response_model=PapersResponse)
def list_papers_endpoint(
    q: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    user_id: int = Depends(get_current_user_id),
) -> PapersResponse:
    _ = user_id
    with get_db_session() as db:
        rows = list_papers(db, query=q, offset=offset, limit=limit)
        return PapersResponse(items=[_paper_to_view(row) for row in rows])


@router.post("/{paper_id}/bookmark")
def bookmark_paper(
    paper_id: int,
    bookmarked: bool = Query(default=True),
    user_id: int = Depends(get_current_user_id),
) -> dict[str, object]:
    with get_db_session() as db:
        if get_paper(db, paper_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Paper not found")
        set_bookmark(db, user_id=user_id, paper_id=paper_id, bookmarked=bookmarked)
    return {"paper_id": paper_id, "bookmarked": bookmarked}


@router.post("/{paper_id}/summarize", response_model=PaperSummaryResponse)
async def summarize_paper(
    paper_id: int,
    user_id: int = Depends(get_current_user_id),
) -> PaperSummaryResponse:
    _ = user_id
    settings = get_settings()
    parser = PDFParser()
    chunker = Chunker(ChunkingConfig(target_tokens=settings.chunk_target_tokens, overlap_ratio=settings.chunk_overlap_ratio))

    with get_db_session() as db:
        paper = get_paper(db, paper_id)
        if paper is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Paper not found")

        extracted: list[str] = []
        if paper.pdf_path:
            parsed = parser.parse(str(paper.id), paper.pdf_path)
            chunks = chunker.chunk(parsed)
            extracted = [c.text for c in chunks[:8]]

        if not extracted:
            chunks_db = get_paper_chunks(db, paper_id)
            extracted = [c.text for c in chunks_db[:8]]

    if not extracted:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No content available for summarization")

    context = "\n\n".join(extracted)
    prompt = GROUNDED_QA_PROMPT.format(
        question="Provide a concise scientific summary with key contributions and limitations.",
        context=context,
    )
    llm = LLMClient()
    summary = await llm.generate(prompt, stream=False)
    if not isinstance(summary, str):
        summary = "".join([token async for token in summary])

    return PaperSummaryResponse(paper_id=paper_id, summary=summary.strip(), extractive_sentences=extracted)
