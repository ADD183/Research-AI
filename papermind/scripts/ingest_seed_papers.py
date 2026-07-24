from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from app.chunking.chunker import Chunker, ChunkingConfig
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.crud import store_chunks, upsert_paper
from app.db.session import get_db_session, init_db
from app.embeddings.embedder import Embedder
from app.ingestion.arxiv_fetcher import ArxivFetcher
from app.ingestion.pdf_parser import PDFParser
from app.vectorstore.faiss_store import FaissStore


def run(topic: str, max_results: int) -> dict[str, object]:
    settings = get_settings()
    init_db()
    start = time.time()

    fetcher = ArxivFetcher(raw_dir=settings.raw_data_dir)
    parser = PDFParser()
    chunker = Chunker(
        ChunkingConfig(target_tokens=settings.chunk_target_tokens, overlap_ratio=settings.chunk_overlap_ratio)
    )
    embedder = Embedder(model_name=settings.embedding_model, batch_size=settings.embedding_batch_size)
    store = FaissStore(index_dir=settings.faiss_index_dir)
    store.load()

    results = fetcher.search(topic, max_results=max_results)
    ingest_result = fetcher.ingest(results)

    total_chunks = 0
    all_texts: list[str] = []
    all_vector_ids: list[str] = []
    all_metadata: list[dict[str, object]] = []

    with get_db_session() as db:
        for record in ingest_result.records:
            paper_row = upsert_paper(db, record)
            parsed = parser.parse(paper_id=record.arxiv_id or str(paper_row.id), pdf_path=record.pdf_path or "")
            chunks = chunker.chunk(parsed)
            if not chunks:
                continue

            total_chunks += len(chunks)
            for chunk in chunks:
                all_texts.append(chunk.text)
                all_vector_ids.append(chunk.vector_id)
                all_metadata.append(
                    {
                        "paper_id": chunk.paper_id,
                        "db_paper_id": paper_row.id,
                        "section": chunk.section,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    }
                )
            store_chunks(db, chunks=chunks, paper_id=paper_row.id, embedding_model=settings.embedding_model)

    if all_texts:
        vectors = embedder.embed_texts(all_texts, show_progress=True)
        store.upsert(vectors=vectors, vector_ids=all_vector_ids, metadata=all_metadata)
        store.save()

    duration = time.time() - start
    summary = {
        "run_id": datetime.utcnow().strftime("run-%Y%m%d-%H%M%S"),
        "topic": topic,
        "papers_total": len(ingest_result.records),
        "papers_fetched": ingest_result.fetched,
        "papers_skipped": ingest_result.skipped,
        "papers_failed": ingest_result.failed,
        "chunks_total": total_chunks,
        "duration_seconds": round(duration, 2),
        "embedding_model": settings.embedding_model,
    }
    manifest = Path(settings.processed_data_dir) / f"{summary['run_id']}.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Ingest arXiv papers and build FAISS index.")
    parser.add_argument("--topic", default="retrieval-augmented generation", help="Search topic for arXiv ingestion")
    parser.add_argument("--max-results", type=int, default=20, help="Max papers to ingest")
    args = parser.parse_args()

    summary = run(topic=args.topic, max_results=args.max_results)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
