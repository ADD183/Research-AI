from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.v1.deps import get_current_user_id
from app.db.crud import list_papers
from app.db.session import get_db_session

router = APIRouter(prefix="/search", tags=["search"])


@router.get("/")
def search_papers(
    q: str = Query(min_length=2),
    limit: int = Query(default=10, ge=1, le=50),
    user_id: int = Depends(get_current_user_id),
) -> dict[str, object]:
    _ = user_id
    with get_db_session() as db:
        rows = list_papers(db, query=q, limit=limit)
    return {
        "query": q,
        "results": [
            {
                "id": row.id,
                "title": row.title,
                "arxiv_id": row.arxiv_id,
                "abstract": row.abstract[:300],
            }
            for row in rows
        ],
    }
