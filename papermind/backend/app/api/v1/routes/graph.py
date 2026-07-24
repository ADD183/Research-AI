from __future__ import annotations

from collections import defaultdict

import numpy as np
from fastapi import APIRouter, Depends

from app.api.v1.deps import get_current_user_id
from app.citation.citation_graph import build_similarity_graph
from app.core.config import get_settings
from app.db.crud import list_papers
from app.db.session import get_db_session
from app.embeddings.embedder import Embedder

router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/{paper_id}")
def paper_graph(paper_id: int, user_id: int = Depends(get_current_user_id)) -> dict[str, object]:
    _ = user_id
    settings = get_settings()
    with get_db_session() as db:
        papers = list_papers(db, query=None, offset=0, limit=500)

    if not papers:
        return {"nodes": [], "edges": []}

    embedder = Embedder(model_name=settings.embedding_model, batch_size=settings.embedding_batch_size)
    by_paper_chunks: dict[int, list[str]] = defaultdict(list)
    for paper in papers:
        joined = f"{paper.title}\n{paper.abstract}"
        by_paper_chunks[paper.id].append(joined)

    embeddings: dict[int, np.ndarray] = {}
    for pid, texts in by_paper_chunks.items():
        vec = embedder.embed_texts(["\n".join(texts)], show_progress=False)[0]
        embeddings[pid] = vec

    graph = build_similarity_graph(
        papers=[{"id": p.id, "title": p.title, "arxiv_id": p.arxiv_id} for p in papers],
        embeddings=embeddings,
        similarity_threshold=settings.graph_similarity_threshold,
    )

    return {
        "focus_paper_id": paper_id,
        "nodes": graph["nodes"],
        "edges": graph["edges"],
    }
